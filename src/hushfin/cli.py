"""Main CLI entrypoint for Hushfin (`hushfin doctor|status|listen|daemon|stop|bench`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import threading
import time
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

from hushfin import __version__
from hushfin.audio.ducking import pactl_available
from hushfin.audio.pipewire import PipeWireAudioIO, PipeWireDiscovery, PipeWireError
from hushfin.bench import run_m1_benchmarks
from hushfin.clipboard.paste import (
    AtspiDictationPaster,
    DictationPaster,
    DryRunDictationPaster,
    probe_dictate_paste_capabilities,
)
from hushfin.clipboard.portal import (
    PortalTokenStoreError,
    RemoteDesktopPortalBackend,
)
from hushfin.clipboard.wayland import (
    ClipboardAdapter,
    DryRunClipboard,
    WaylandClipboard,
    is_notify_send_available,
    is_wl_copy_available,
)
from hushfin.config import (
    HushfinConfig,
    TtsProviderName,
    load_config,
    resolve_piper_voice_model_path,
)
from hushfin.control.socket import ControlSocketError, ControlSocketServer, send_control_command
from hushfin.daemon import DaemonDryRunAudioIO, DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import (
    AudioHealth,
    AudioIO,
    LanguageCode,
    OrcaReadAdapter,
    PcmChunk,
    SpokenLanguage,
    SttProvider,
    TtsProvider,
)
from hushfin.orca.adapter import OrcaAdapterError, OrcaCliReadAdapter, resolve_orca_cli_binary
from hushfin.orca.bridge import OrcaVoiceBridge
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor, is_mcp_cordon_available
from hushfin.turn.manager import TurnManager, run_interactive_listen
from hushfin.voice.stt import MockStt, OnnxAsrStt, is_local_stt_available
from hushfin.voice.tts import (
    BilingualTtsRouter,
    KartoffelTinyVocaTts,
    LocalOnnxTts,
    MockTts,
    SynthToneTts,
    is_kartoffel_tts_available,
    is_local_tts_available,
)


class DryRunAudioIO:
    """In-memory audio I/O for `--dry-run` verification without touching hardware devices."""

    def __init__(self, *, discovery: PipeWireDiscovery | None = None) -> None:
        self._discovery = discovery
        self._flush_event = threading.Event()

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("dry-run-input", "dry-run-output")

    def check_health(self) -> AudioHealth:
        if self._discovery is not None:
            return self._discovery.check_health()
        return AudioHealth(ok=True, input_device=None, output_device=None)

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 30.0,
    ) -> bytearray:
        stop_event.wait(timeout=min(0.05, max_seconds))
        return bytearray(3200)

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        t0 = time.perf_counter()
        self._flush_event.clear()
        for chunk in chunks:
            if self._flush_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                break
            _ = len(chunk.data)
        return (time.perf_counter() - t0) * 1000.0

    def flush(self) -> float:
        t0 = time.perf_counter()
        self._flush_event.set()
        return (time.perf_counter() - t0) * 1000.0


def run_doctor(config: HushfinConfig) -> dict[str, Any]:
    """Run non-mutating environment, PipeWire, Orca CLI, and dependency diagnostics."""
    discovery = PipeWireDiscovery(
        input_pattern=config.input_node_pattern,
        output_pattern=config.output_node_pattern,
    )
    audio_health = discovery.check_health()

    orca_ok = False
    orca_binary: str | None = None
    orca_error: str | None = None
    try:
        orca_binary = resolve_orca_cli_binary(config.orca_cli_path)
        orca_ok = True
    except OrcaAdapterError as exc:
        orca_error = str(exc)

    pw_record = shutil.which("pw-record")
    pw_play = shutil.which("pw-play")
    pactl = shutil.which("pactl")
    wl_copy_available = is_wl_copy_available()
    notify_send_available = is_notify_send_available()
    paste_caps = probe_dictate_paste_capabilities()
    portal_status = RemoteDesktopPortalBackend(
        token_path=config.portal_paste_token_path,
    ).probe_status()

    daemon_socket_reachable = False
    daemon_state: str | None = None
    daemon_status_extra: dict[str, Any] | None = None
    try:
        ping_resp = send_control_command(config.control_socket_path, "PING", timeout=0.3)
        daemon_socket_reachable = bool(ping_resp.ok)
        daemon_state = ping_resp.state or None
        if daemon_socket_reachable:
            try:
                status_resp = send_control_command(
                    config.control_socket_path, "STATUS", timeout=0.3
                )
                if status_resp.ok and isinstance(status_resp.extra, dict):
                    daemon_status_extra = status_resp.extra
            except ControlSocketError:
                daemon_status_extra = None
    except ControlSocketError:
        daemon_socket_reachable = False
        daemon_state = None

    redactor = HushfinRedactor(exclude_projects=config.exclude_projects)
    cordon_available = is_mcp_cordon_available()
    local_stt_available = is_local_stt_available()
    local_tts_available = is_local_tts_available()
    huggingface_hub_available = importlib.util.find_spec("huggingface_hub") is not None
    kartoffel_tts_available = is_kartoffel_tts_available()
    bilingual_tts = _inspect_bilingual_tts(
        config,
        redactor=redactor,
        local_tts_available=local_tts_available,
        kartoffel_tts_available=kartoffel_tts_available,
        daemon_status=daemon_status_extra,
    )

    checks_ok = bool(
        pw_record is not None
        and pw_play is not None
        and pactl is not None
        and audio_health.ok
        and orca_ok
    )

    atspi_avail = bool(paste_caps["atspi_available"])
    portal_ready = bool(
        portal_status.portal_available
        and portal_status.keyboard_supported
        and portal_status.enrolled
    )
    if atspi_avail and config.dictate_paste_portal and portal_ready:
        effective_backend = "atspi_editable_text+wayland_remote_desktop_portal"
    elif atspi_avail:
        effective_backend = "atspi_editable_text"
    else:
        effective_backend = "none"

    return {
        "ok": checks_ok,
        "version": __version__,
        "python": {
            "version": platform.python_version(),
            "ok": sys.version_info >= (3, 12),
        },
        "binaries": {
            "pw_record": pw_record is not None,
            "pw_play": pw_play is not None,
            "pactl": pactl is not None,
        },
        "clipboard": {
            "wl_copy_available": wl_copy_available,
            "notify_send_available": notify_send_available,
        },
        "dictate_paste": {
            "dictate_auto_paste": config.dictate_auto_paste,
            "dictate_paste_portal": config.dictate_paste_portal,
            "atspi_available": atspi_avail,
            "session_type": str(paste_caps["session_type"]),
            "supported_backend": effective_backend,
            "orca_native_wayland_ready": bool(atspi_avail and portal_ready),
            "portal_available": portal_status.portal_available,
            "portal_version": portal_status.portal_version,
            "portal_keyboard_supported": portal_status.keyboard_supported,
            "portal_has_local_token": portal_status.has_local_token,
            "portal_enrolled": portal_status.enrolled,
            "portal_permission_store_state": portal_status.permission_store_state,
            "portal_caller_app_id": portal_status.caller_app_id,
        },
        "daemon": {
            "socket_reachable": daemon_socket_reachable,
            "daemon_state": daemon_state,
        },
        "pipewire": {
            "ok": audio_health.ok,
            "input_pattern": config.input_node_pattern,
            "output_pattern": config.output_node_pattern,
            "input_device": asdict(audio_health.input_device)
            if audio_health.input_device
            else None,
            "output_device": asdict(audio_health.output_device)
            if audio_health.output_device
            else None,
            "warnings": list(audio_health.warnings),
            "errors": list(audio_health.errors),
        },
        "orca": {
            "ok": orca_ok,
            "binary_resolved": orca_binary is not None,
            "not_gnome_screen_reader": orca_ok,
            "bot_name": config.orca_bot_name,
            "prompt_bridge_enabled": config.orca_prompt_bridge,
            "error": orca_error,
        },
        "security": {
            "mcp_cordon_available": cordon_available,
            "active_redaction_backend": redactor.backend,
            "keep_audio": config.keep_audio,
            "audit_dir": str(config.audit_dir),
            "control_socket_path": str(config.control_socket_path),
        },
        "ducking": {
            "duck_other_apps": config.duck_other_apps,
            "duck_level_percent": config.duck_level_percent,
            "pactl_available": pactl_available(),
        },
        "voice_extras": {
            "local_stt_available": local_stt_available,
            "local_tts_available": local_tts_available,
            "huggingface_hub_available": huggingface_hub_available,
            "kartoffel_tts_available": kartoffel_tts_available,
            "tts_provider": config.tts_provider,
            "tts_voice": config.tts_voice,
            "tts_bilingual": config.tts_bilingual,
            "tts_en_provider": config.tts_en_provider,
            "tts_en_voice": config.tts_en_voice,
        },
        "bilingual_tts": bilingual_tts,
    }


def _resolve_english_piper_model_path(config: HushfinConfig) -> Path | None:
    if config.tts_en_model_path is not None:
        return config.tts_en_model_path
    try:
        return resolve_piper_voice_model_path(
            config.tts_en_voice,
            voices_dir=config.tts_voices_dir,
        )
    except ValueError:
        return None


def _validate_piper_model_assets(
    model_path: Path | None,
) -> tuple[bool, bool, bool, str | None]:
    """Validate Piper `.onnx` model and mandatory `<model_path>.json` config sidecar.

    Returns `(model_exists, sidecar_exists, sidecar_valid, error_reason)`.
    """
    if model_path is None:
        return False, False, False, "english Piper voice model path is invalid"
    if not model_path.is_file():
        return False, False, False, f"english Piper voice model not found: {model_path}"
    sidecar_path = Path(f"{model_path}.json")
    if not sidecar_path.is_file():
        return (
            True,
            False,
            False,
            f"english Piper voice config sidecar not found: {sidecar_path}",
        )
    try:
        parsed = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return (
            True,
            True,
            False,
            f"english Piper voice config sidecar is invalid JSON ({sidecar_path}): {exc}",
        )
    if (
        not isinstance(parsed, dict)
        or not isinstance(parsed.get("audio"), dict)
        or not isinstance(parsed.get("phoneme_id_map"), dict)
        or not isinstance(parsed.get("num_symbols"), int)
        or isinstance(parsed.get("num_symbols"), bool)
        or not isinstance(parsed.get("num_speakers"), int)
        or isinstance(parsed.get("num_speakers"), bool)
    ):
        return (
            True,
            True,
            False,
            f"english Piper voice config sidecar missing required Piper metadata: {sidecar_path}",
        )
    return True, True, True, None


def _inspect_bilingual_tts(
    config: HushfinConfig,
    *,
    redactor: HushfinRedactor,
    local_tts_available: bool,
    kartoffel_tts_available: bool,
    daemon_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build read-only bilingual DE/EN TTS readiness diagnostics (redacted)."""
    de_provider: str = config.tts_provider
    de_ready: bool
    if config.tts_provider == "kartoffel":
        de_ready = kartoffel_tts_available
    elif config.tts_provider == "piper":
        de_model_ok, _de_cfg_exists, de_cfg_ok, _de_err = _validate_piper_model_assets(
            config.tts_model_path
        )
        de_ready = bool(local_tts_available and de_model_ok and de_cfg_ok)
    elif config.tts_provider == "synth":
        de_ready = True
    else:
        if config.tts_bilingual and config.tts_model_path is None and kartoffel_tts_available:
            de_provider = "kartoffel"
            de_ready = True
        elif config.tts_model_path is not None:
            de_provider = "piper"
            de_model_ok, _de_cfg_exists, de_cfg_ok, _de_err = _validate_piper_model_assets(
                config.tts_model_path
            )
            de_ready = bool(local_tts_available and de_model_ok and de_cfg_ok)
        else:
            de_provider = "synth"
            de_ready = True

    en_provider: str
    en_model_path: Path | None = None
    en_model_exists: bool | None = None
    en_config_exists: bool | None = None
    en_config_valid: bool | None = None
    en_ready: bool
    fallback_reason: str | None = None

    if config.tts_en_provider in ("auto", "piper"):
        en_provider = "piper"
        en_model_path = _resolve_english_piper_model_path(config)
        en_model_exists, en_config_exists, en_config_valid, asset_err = (
            _validate_piper_model_assets(en_model_path)
        )
        en_ready = bool(local_tts_available and en_model_exists and en_config_valid)
        if not local_tts_available:
            fallback_reason = "piper-tts ([local-tts]) is not installed"
        elif asset_err is not None:
            fallback_reason = asset_err
    elif config.tts_en_provider == "synth":
        en_provider = "synth"
        en_ready = True
    else:
        en_provider = "kartoffel"
        en_ready = kartoffel_tts_available
        if not en_ready:
            fallback_reason = "kartoffel-tts ([kartoffel-tts]) is not installed"

    safe_en_model = (
        redactor.redact_text(str(en_model_path)).text if en_model_path is not None else None
    )
    safe_fallback_reason = (
        redactor.redact_text(fallback_reason).text if fallback_reason is not None else None
    )

    daemon_tts_provider: str | None = None
    daemon_tts_bilingual: bool | None = None
    daemon_tts_language: str | None = None
    daemon_tts_backend: str | None = None
    daemon_tts_sample_rate: int | None = None
    if isinstance(daemon_status, dict):
        raw_prov = daemon_status.get("tts_provider")
        if isinstance(raw_prov, str):
            daemon_tts_provider = redactor.redact_text(raw_prov).text
        raw_bi = daemon_status.get("tts_bilingual")
        if isinstance(raw_bi, bool):
            daemon_tts_bilingual = raw_bi
        raw_lang = (
            daemon_status.get("tts_active_language") or daemon_status.get("tts_last_language")
        )
        if isinstance(raw_lang, str):
            daemon_tts_language = raw_lang
        raw_backend = (
            daemon_status.get("tts_active_backend") or daemon_status.get("tts_last_backend")
        )
        if isinstance(raw_backend, str):
            daemon_tts_backend = redactor.redact_text(raw_backend).text
        raw_sr = daemon_status.get("tts_last_sample_rate")
        if isinstance(raw_sr, int):
            daemon_tts_sample_rate = raw_sr

    return {
        "enabled": config.tts_bilingual,
        "ready": bool(de_ready and en_ready),
        "de_provider": de_provider,
        "de_voice": config.tts_voice,
        "de_ready": de_ready,
        "en_provider": en_provider,
        "en_voice": config.tts_en_voice,
        "en_model_path": safe_en_model,
        "en_model_exists": en_model_exists,
        "en_config_exists": en_config_exists,
        "en_config_valid": en_config_valid,
        "en_ready": en_ready,
        "fallback_active": bool(config.tts_bilingual and not en_ready),
        "fallback_reason": safe_fallback_reason if config.tts_bilingual or not en_ready else None,
        "active_daemon_tts_provider": daemon_tts_provider,
        "active_daemon_tts_bilingual": daemon_tts_bilingual,
        "active_daemon_tts_language": daemon_tts_language,
        "active_daemon_tts_backend": daemon_tts_backend,
        "active_daemon_tts_sample_rate": daemon_tts_sample_rate,
    }


def _print_doctor_human(report: dict[str, Any]) -> None:
    print(f"Hushfin doctor (v{report['version']}) — overall ok={report['ok']}")
    print(f"  Python: {report['python']['version']}")
    bins = report["binaries"]
    print(
        f"  PipeWire CLI: pactl={bins['pactl']} pw-record={bins['pw_record']} "
        f"pw-play={bins['pw_play']}"
    )
    clip = report["clipboard"]
    print(
        f"  Clipboard: wl-copy={clip['wl_copy_available']} "
        f"notify-send={clip['notify_send_available']}"
    )
    dp = report["dictate_paste"]
    print(
        f"  Dictate paste: dictate_auto_paste={dp['dictate_auto_paste']} "
        f"dictate_paste_portal={dp['dictate_paste_portal']} "
        f"atspi_available={dp['atspi_available']} "
        f"portal_v={dp['portal_version']} portal_kbd={dp['portal_keyboard_supported']} "
        f"portal_enrolled={dp['portal_enrolled']} "
        f"permission_store={dp['portal_permission_store_state']} "
        f"orca_wayland_ready={dp['orca_native_wayland_ready']} "
        f"backend={dp['supported_backend']} session={dp['session_type']}"
    )
    dmn = report["daemon"]
    print(
        f"  Daemon: socket_reachable={dmn['socket_reachable']} "
        f"state={dmn['daemon_state'] or 'stopped'}"
    )
    pw = report["pipewire"]
    in_dev = pw["input_device"]
    out_dev = pw["output_device"]
    print(
        f"  PipeWire input ({pw['input_pattern']}): "
        f"{in_dev['name'] + ' (muted=' + str(in_dev['mute']) + ')' if in_dev else 'NOT FOUND'}"
    )
    print(
        f"  PipeWire output ({pw['output_pattern']}): "
        f"{out_dev['name'] + ' (muted=' + str(out_dev['mute']) + ')' if out_dev else 'NOT FOUND'}"
    )
    for warn in pw["warnings"]:
        print(f"  WARNING: {warn}")
    for err in pw["errors"]:
        print(f"  ERROR: {err}")
    orca = report["orca"]
    print(
        f"  Orca CLI: ok={orca['ok']} "
        f"not_screen_reader={orca['not_gnome_screen_reader']} "
        f"prompt_bridge_enabled={orca['prompt_bridge_enabled']}"
    )
    if orca["error"]:
        print(f"  Orca error: {orca['error']}")
    sec = report["security"]
    print(
        f"  Security: redaction={sec['active_redaction_backend']} "
        f"mcp_cordon={sec['mcp_cordon_available']} keep_audio={sec['keep_audio']}"
    )
    duck = report["ducking"]
    print(
        f"  Ducking: duck_other_apps={duck['duck_other_apps']} "
        f"level={duck['duck_level_percent']}% pactl_available={duck['pactl_available']}"
    )
    vx = report["voice_extras"]
    print(
        f"  Voice extras: local_stt={vx['local_stt_available']} "
        f"local_tts={vx['local_tts_available']} "
        f"huggingface_hub={vx['huggingface_hub_available']} "
        f"kartoffel_tts={vx['kartoffel_tts_available']} "
        f"(tts_provider={vx['tts_provider']}, tts_voice={vx['tts_voice']})"
    )
    bi = report["bilingual_tts"]
    print(
        f"  Bilingual TTS: enabled={bi['enabled']} ready={bi['ready']} "
        f"de={bi['de_provider']}({bi['de_voice']}, ready={bi['de_ready']}) "
        f"en={bi['en_provider']}({bi['en_voice']}, ready={bi['en_ready']}) "
        f"fallback_active={bi['fallback_active']}"
    )


def _apply_bilingual_cli_overrides(
    config: HushfinConfig,
    *,
    tts_bilingual: bool | None = None,
    tts_en_provider: str | None = None,
    tts_en_voice: str | None = None,
    tts_en_model: Path | None = None,
) -> HushfinConfig:
    updates: dict[str, Any] = {}
    if tts_bilingual is not None:
        updates["tts_bilingual"] = tts_bilingual
    if tts_en_provider is not None:
        updates["tts_en_provider"] = cast(TtsProviderName, tts_en_provider)
    if tts_en_voice is not None:
        updates["tts_en_voice"] = tts_en_voice
    if tts_en_model is not None:
        updates["tts_en_model_path"] = tts_en_model.expanduser()
    return replace(config, **updates) if updates else config


def _build_single_tts_provider(
    config: HushfinConfig,
    *,
    tts_provider: str | None = None,
    tts_model: Path | None = None,
    tts_voice: str | None = None,
) -> TtsProvider:
    effective_provider = tts_provider or config.tts_provider
    effective_model = tts_model if tts_model is not None else config.tts_model_path
    effective_voice = tts_voice if tts_voice is not None else config.tts_voice

    if effective_provider == "kartoffel":
        cleaned_voice = effective_voice.strip()
        if not cleaned_voice:
            raise ValueError(
                "TTS provider 'kartoffel' requires a non-empty --tts-voice or `tts_voice`."
            )
        return KartoffelTinyVocaTts(
            voice=cleaned_voice,
            model_dir=config.kartoffel_model_dir,
        )
    if effective_provider == "piper":
        if effective_model is None:
            raise ValueError(
                "TTS provider 'piper' requires --tts-model or `tts_model_path` in config.toml."
            )
        return LocalOnnxTts(model_path=effective_model)
    if effective_provider == "synth":
        return SynthToneTts()
    if effective_provider == "auto":
        if effective_model is not None:
            return LocalOnnxTts(model_path=effective_model)
        return SynthToneTts()
    raise ValueError(
        f"Unsupported TTS provider {effective_provider!r}. "
        "Expected one of: auto, synth, piper, kartoffel."
    )


def _build_english_tts_provider(config: HushfinConfig) -> tuple[TtsProvider | None, str | None]:
    """Construct the English TTS backend for bilingual routing, or return a fallback reason."""
    en_provider = config.tts_en_provider
    if en_provider in ("auto", "piper"):
        if not is_local_tts_available():
            return None, "piper-tts ([local-tts]) is not installed"
        en_model = _resolve_english_piper_model_path(config)
        model_ok, _cfg_exists, cfg_ok, asset_err = _validate_piper_model_assets(en_model)
        if not (model_ok and cfg_ok) or en_model is None:
            return None, asset_err or f"english Piper voice model not found: {en_model}"
        return LocalOnnxTts(model_path=en_model), None
    if en_provider == "synth":
        return SynthToneTts(), None
    if not is_kartoffel_tts_available():
        return None, "kartoffel-tts ([kartoffel-tts]) is not installed"
    cleaned_voice = config.tts_en_voice.strip()
    if not cleaned_voice:
        return None, "english Kartoffel voice is empty"
    return (
        KartoffelTinyVocaTts(
            voice=cleaned_voice,
            model_dir=config.kartoffel_model_dir,
        ),
        None,
    )


def _build_tts_provider(
    config: HushfinConfig,
    *,
    tts_provider: str | None = None,
    tts_model: Path | None = None,
    tts_voice: str | None = None,
) -> TtsProvider:
    if not config.tts_bilingual:
        return _build_single_tts_provider(
            config,
            tts_provider=tts_provider,
            tts_model=tts_model,
            tts_voice=tts_voice,
        )

    effective_provider = tts_provider or config.tts_provider
    effective_model = tts_model if tts_model is not None else config.tts_model_path
    effective_voice = tts_voice if tts_voice is not None else config.tts_voice

    if (
        effective_provider == "auto"
        and effective_model is None
        and is_kartoffel_tts_available()
    ):
        de_tts: TtsProvider = _build_single_tts_provider(
            config,
            tts_provider="kartoffel",
            tts_model=effective_model,
            tts_voice=effective_voice,
        )
    else:
        de_tts = _build_single_tts_provider(
            config,
            tts_provider=effective_provider,
            tts_model=effective_model,
            tts_voice=effective_voice,
        )

    en_tts, en_fallback_reason = _build_english_tts_provider(config)
    default_spoken_lang: SpokenLanguage = "en" if config.default_language == "en" else "de"
    return BilingualTtsRouter(
        de_tts=de_tts,
        en_tts=en_tts,
        default_language=default_spoken_lang,
        en_fallback_reason=en_fallback_reason,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hushfin",
        description="Hushfin — Voice and Wayland companion for Orca NEXUS.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hushfin {__version__}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to optional config.toml (default: $XDG_CONFIG_HOME/hushfin/config.toml).",
    )

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_doctor = subparsers.add_parser("doctor", help="Inspect PipeWire, Orca CLI, and voice extras.")
    p_doctor.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_status = subparsers.add_parser(
        "status",
        help="Fetch a strictly read-only Orca NEXUS status snapshot.",
    )
    p_status.add_argument(
        "--speak",
        action="store_true",
        help="Play a status notification tone/speech to the matched PipeWire headset output only.",
    )
    p_status.add_argument(
        "--lang",
        choices=("en", "de", "auto"),
        default=None,
        help="Language override for status phrasing (en, de, or auto).",
    )
    p_status.add_argument(
        "--tts-model",
        type=Path,
        default=None,
        help="Optional Piper ONNX voice model path; defaults to SynthToneTts if omitted.",
    )
    p_status.add_argument(
        "--tts-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="TTS provider override (auto, synth, piper, or kartoffel).",
    )
    p_status.add_argument(
        "--tts-voice",
        default=None,
        help="Voice identifier override for neural TTS providers (e.g. m10 for kartoffel).",
    )
    p_status.add_argument(
        "--tts-bilingual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable per-turn bilingual DE/EN TTS routing.",
    )
    p_status.add_argument(
        "--tts-en-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="English TTS provider override for bilingual mode (auto, synth, piper, or kartoffel).",
    )
    p_status.add_argument(
        "--tts-en-voice",
        default=None,
        help="English voice identifier override for bilingual mode (e.g. en_US-lessac-medium).",
    )
    p_status.add_argument(
        "--tts-en-model",
        type=Path,
        default=None,
        help="Optional explicit Piper ONNX model path for English replies in bilingual mode.",
    )
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_listen = subparsers.add_parser("listen", help="Start Push-to-Talk local voice loop.")
    p_listen.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with MockStt + SynthToneTts/in-memory audio for unattended verification.",
    )
    p_listen.add_argument(
        "--lang",
        choices=("en", "de", "auto"),
        default=None,
        help="Language override (en, de, or auto).",
    )
    p_listen.add_argument(
        "--once",
        action="store_true",
        help="Execute a single PTT turn and exit.",
    )
    p_listen.add_argument(
        "--stt-model",
        default="parakeet:v3",
        help="Local STT model alias (parakeet:v3 or canary:180m-flash).",
    )
    p_listen.add_argument(
        "--tts-model",
        type=Path,
        default=None,
        help="Optional Piper ONNX voice model path; defaults to SynthToneTts if omitted.",
    )
    p_listen.add_argument(
        "--tts-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="TTS provider override (auto, synth, piper, or kartoffel).",
    )
    p_listen.add_argument(
        "--tts-voice",
        default=None,
        help="Voice identifier override for neural TTS providers (e.g. m10 for kartoffel).",
    )
    p_listen.add_argument(
        "--tts-bilingual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable per-turn bilingual DE/EN TTS routing.",
    )
    p_listen.add_argument(
        "--tts-en-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="English TTS provider override for bilingual mode (auto, synth, piper, or kartoffel).",
    )
    p_listen.add_argument(
        "--tts-en-voice",
        default=None,
        help="English voice identifier override for bilingual mode (e.g. en_US-lessac-medium).",
    )
    p_listen.add_argument(
        "--tts-en-model",
        type=Path,
        default=None,
        help="Optional explicit Piper ONNX model path for English replies in bilingual mode.",
    )
    p_listen.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Override local Unix control socket path.",
    )

    p_daemon = subparsers.add_parser(
        "daemon",
        help="Run the warm Hushfin background daemon listening on the local control socket.",
    )
    p_daemon.add_argument(
        "--lang",
        choices=("en", "de", "auto"),
        default=None,
        help="Language override (en, de, or auto; defaults to `default_language` in config.toml).",
    )
    p_daemon.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with MockStt + SynthToneTts + in-memory PipeWire/clipboard/Orca doubles.",
    )
    p_daemon.add_argument(
        "--no-preload",
        action="store_true",
        help="Skip eager STT/TTS model preloading on daemon startup.",
    )
    p_daemon.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Override local Unix control socket path.",
    )
    p_daemon.add_argument(
        "--stt-model",
        default="auto",
        help="Local STT model alias (auto, parakeet:v3, or canary:180m-flash).",
    )
    p_daemon.add_argument(
        "--tts-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="TTS provider override (auto, synth, piper, or kartoffel).",
    )
    p_daemon.add_argument(
        "--tts-voice",
        default=None,
        help="Voice identifier override for neural TTS providers (e.g. m10 for kartoffel).",
    )
    p_daemon.add_argument(
        "--tts-model",
        type=Path,
        default=None,
        help="Optional Piper ONNX voice model path; defaults to SynthToneTts if omitted.",
    )
    p_daemon.add_argument(
        "--tts-bilingual",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable per-turn bilingual DE/EN TTS routing.",
    )
    p_daemon.add_argument(
        "--tts-en-provider",
        choices=("auto", "synth", "piper", "kartoffel"),
        default=None,
        help="English TTS provider override for bilingual mode (auto, synth, piper, or kartoffel).",
    )
    p_daemon.add_argument(
        "--tts-en-voice",
        default=None,
        help="English voice identifier override for bilingual mode (e.g. en_US-lessac-medium).",
    )
    p_daemon.add_argument(
        "--tts-en-model",
        type=Path,
        default=None,
        help="Optional explicit Piper ONNX model path for English replies in bilingual mode.",
    )

    p_stop = subparsers.add_parser("stop", help="Send emergency STOP to running Hushfin daemon.")
    p_stop.add_argument("--socket", type=Path, default=None, help="Override control socket path.")
    p_stop.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_bench = subparsers.add_parser(
        "bench",
        help="Run non-destructive Milestone 1 latency benchmarks.",
    )
    p_bench.add_argument("--runs", type=int, default=20, help="Measured runs per metric.")
    p_bench.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write JSON benchmark report to this path.",
    )
    p_bench.add_argument(
        "--mock-audio",
        action="store_true",
        help="Use in-memory audio instead of PipeWire output node (for headless CI).",
    )

    p_portal = subparsers.add_parser(
        "portal-paste",
        help="Manage explicit GNOME Wayland RemoteDesktop keyboard-only enrollment for Ctrl+V.",
    )
    portal_sub = p_portal.add_subparsers(dest="portal_action", required=True)
    p_portal_status = portal_sub.add_parser(
        "status",
        help="Inspect read-only RemoteDesktop v2 keyboard portal readiness and local enrollment.",
    )
    p_portal_status.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_portal_enroll = portal_sub.add_parser(
        "enroll",
        help="Initiate the GNOME Remote Desktop keyboard-only approval dialog and save token.",
    )
    p_portal_enroll.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for personal approval in the GNOME dialog (default: 60).",
    )
    p_portal_enroll.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_portal_revoke = portal_sub.add_parser(
        "revoke",
        help="Delete Hushfin's local private Remote Desktop restore token.",
    )
    p_portal_revoke.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    return parser


def _cmd_doctor(config: HushfinConfig, *, as_json: bool) -> int:
    report = run_doctor(config)
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_doctor_human(report)
    return 0 if report["ok"] else 1


def _cmd_status(
    config: HushfinConfig,
    *,
    speak: bool,
    as_json: bool,
    lang: LanguageCode | None = None,
    tts_model: Path | None = None,
    tts_provider: str | None = None,
    tts_voice: str | None = None,
    tts_bilingual: bool | None = None,
    tts_en_provider: str | None = None,
    tts_en_voice: str | None = None,
    tts_en_model: Path | None = None,
) -> int:
    try:
        effective_config = _apply_bilingual_cli_overrides(
            config,
            tts_bilingual=tts_bilingual,
            tts_en_provider=tts_en_provider,
            tts_en_voice=tts_en_voice,
            tts_en_model=tts_en_model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    active_lang: LanguageCode = lang if lang is not None else effective_config.language
    redactor = HushfinRedactor(exclude_projects=effective_config.exclude_projects)
    orca = OrcaCliReadAdapter(
        cli_path=effective_config.orca_cli_path,
        bot_name=effective_config.orca_bot_name,
        redactor=redactor,
    )
    snapshot = orca.fetch_status_snapshot(language=active_lang)
    audit = AuditLogger(effective_config.audit_dir, redactor=redactor)
    audit.log_event(
        "orca_readonly_status",
        {
            "ok": snapshot.ok,
            "language": active_lang,
            "open_item_count": snapshot.open_item_count,
            "waiting_item_count": snapshot.waiting_item_count,
            "working_agent_count": snapshot.working_agent_count,
            "query_latency_ms": round(snapshot.query_latency_ms, 3),
            "speech_summary": snapshot.speech_summary,
        },
    )

    speak_error: str | None = None
    if speak and snapshot.speech_summary:
        try:
            tts = _build_tts_provider(
                effective_config,
                tts_provider=tts_provider,
                tts_model=tts_model,
                tts_voice=tts_voice,
            )
            audio = PipeWireAudioIO(
                input_pattern=effective_config.input_node_pattern,
                output_pattern=effective_config.output_node_pattern,
                keep_audio=effective_config.keep_audio,
            )
            audio.play_stream(tts.synthesize_stream(snapshot.speech_summary))
        except (ValueError, ImportError, OSError, PipeWireError) as exc:
            speak_error = str(exc)

    if as_json:
        print(json.dumps(asdict(snapshot), indent=2))
    else:
        print(snapshot.speech_summary)
        for err in snapshot.errors:
            print(f"error: {err}", file=sys.stderr)
    if speak_error is not None:
        print(f"error: {speak_error}", file=sys.stderr)
        return 1
    return 0 if snapshot.ok else 1


def _cmd_listen(
    config: HushfinConfig,
    *,
    dry_run: bool,
    lang: LanguageCode | None,
    once: bool,
    stt_model: str,
    tts_model: Path | None,
    tts_provider: str | None,
    tts_voice: str | None,
    socket_override: Path | None,
    tts_bilingual: bool | None = None,
    tts_en_provider: str | None = None,
    tts_en_voice: str | None = None,
    tts_en_model: Path | None = None,
) -> int:
    try:
        effective_config = _apply_bilingual_cli_overrides(
            config,
            tts_bilingual=tts_bilingual,
            tts_en_provider=tts_en_provider,
            tts_en_voice=tts_en_voice,
            tts_en_model=tts_en_model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    active_lang: LanguageCode = lang if lang is not None else effective_config.language
    redactor = HushfinRedactor(exclude_projects=effective_config.exclude_projects)
    audit = AuditLogger(effective_config.audit_dir, redactor=redactor)
    orca = OrcaCliReadAdapter(
        cli_path=effective_config.orca_cli_path,
        bot_name=effective_config.orca_bot_name,
        redactor=redactor,
    )

    audio: PipeWireAudioIO | DryRunAudioIO
    stt: SttProvider
    tts: TtsProvider
    if dry_run:
        audio = DryRunAudioIO()
        stt = MockStt(("What is NEXUS waiting on?",))
        tts = (
            BilingualTtsRouter(
                de_tts=MockTts(sample_rate=24000),
                en_tts=MockTts(sample_rate=22050),
                default_language="en" if effective_config.default_language == "en" else "de",
            )
            if effective_config.tts_bilingual
            else MockTts()
        )
    else:
        try:
            tts = _build_tts_provider(
                effective_config,
                tts_provider=tts_provider,
                tts_model=tts_model,
                tts_voice=tts_voice,
            )
        except (ValueError, ImportError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        audio = PipeWireAudioIO(
            input_pattern=effective_config.input_node_pattern,
            output_pattern=effective_config.output_node_pattern,
            keep_audio=effective_config.keep_audio,
        )
        stt = OnnxAsrStt(model=stt_model)

    manager = TurnManager(
        audio=audio,
        stt=stt,
        tts=tts,
        redactor=redactor,
        audit_logger=audit,
        orca_read=orca,
        keep_audio=config.keep_audio,
        language=active_lang,
    )

    sock_path = socket_override if socket_override is not None else config.control_socket_path
    try:
        with ControlSocketServer(
            sock_path,
            on_stop=manager.emergency_stop,
            on_status=manager.status_dict,
        ):
            run_interactive_listen(
                manager,
                dry_run=dry_run,
                once=once,
                language=active_lang,
                orca_read=orca,
            )
    except (ValueError, ImportError, OSError, PipeWireError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_daemon(
    config: HushfinConfig,
    *,
    dry_run: bool,
    no_preload: bool,
    lang: LanguageCode | None,
    stt_model: str,
    tts_model: Path | None,
    tts_provider: str | None,
    tts_voice: str | None,
    socket_override: Path | None,
    tts_bilingual: bool | None = None,
    tts_en_provider: str | None = None,
    tts_en_voice: str | None = None,
    tts_en_model: Path | None = None,
) -> int:
    try:
        effective_config = _apply_bilingual_cli_overrides(
            config,
            tts_bilingual=tts_bilingual,
            tts_en_provider=tts_en_provider,
            tts_en_voice=tts_en_voice,
            tts_en_model=tts_en_model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    active_lang: LanguageCode = lang if lang is not None else effective_config.default_language
    redactor = HushfinRedactor(exclude_projects=effective_config.exclude_projects)
    audit = AuditLogger(effective_config.audit_dir, redactor=redactor)

    audio: AudioIO
    stt: SttProvider
    tts: TtsProvider
    orca_read: OrcaReadAdapter
    clipboard: ClipboardAdapter
    paster: DictationPaster | None = None
    orca_bridge = OrcaVoiceBridge(
        enabled=effective_config.orca_prompt_bridge,
        cli_path=effective_config.orca_cli_path,
        bot_name=effective_config.orca_bot_name,
        reply_timeout_s=effective_config.orca_reply_timeout_s,
        worktree=effective_config.orca_bridge_worktree,
        redactor=redactor,
        audit_logger=audit,
    )

    if dry_run:
        audio = DaemonDryRunAudioIO()
        stt = MockStt(("What is NEXUS waiting on?",))
        tts = (
            BilingualTtsRouter(
                de_tts=SynthToneTts(sample_rate=24000),
                en_tts=SynthToneTts(sample_rate=22050, frequency_hz=520.0),
                default_language="en" if effective_config.default_language == "en" else "de",
            )
            if effective_config.tts_bilingual
            else SynthToneTts()
        )
        orca_read = DryRunOrcaReadAdapter(bot_name=effective_config.orca_bot_name)
        clipboard = DryRunClipboard(
            redactor=redactor,
            redact_dictation=effective_config.redact_dictation,
        )
        paster = DryRunDictationPaster()
    else:
        try:
            tts = _build_tts_provider(
                effective_config,
                tts_provider=tts_provider,
                tts_model=tts_model,
                tts_voice=tts_voice,
            )
        except (ValueError, ImportError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        audio = PipeWireAudioIO(
            input_pattern=effective_config.input_node_pattern,
            output_pattern=effective_config.output_node_pattern,
            keep_audio=effective_config.keep_audio,
        )
        stt = OnnxAsrStt(model=stt_model)
        orca_read = OrcaCliReadAdapter(
            cli_path=effective_config.orca_cli_path,
            bot_name=effective_config.orca_bot_name,
            redactor=redactor,
        )
        clipboard = WaylandClipboard(
            redactor=redactor,
            redact_dictation=effective_config.redact_dictation,
            desktop_notifications=effective_config.desktop_notifications,
            track_ownership=(
                effective_config.dictate_auto_paste and effective_config.dictate_paste_portal
            ),
        )
        if effective_config.dictate_auto_paste:
            portal_backend = (
                RemoteDesktopPortalBackend(
                    token_path=effective_config.portal_paste_token_path,
                    redactor=redactor,
                )
                if effective_config.dictate_paste_portal
                else None
            )
            paster = AtspiDictationPaster(
                redactor=redactor,
                portal_backend=portal_backend,
            )

    sock_path = socket_override if socket_override is not None else config.control_socket_path
    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        redactor=redactor,
        audit_logger=audit,
        orca_read=orca_read,
        orca_bridge=orca_bridge,
        clipboard=clipboard,
        paster=paster,
        socket_path=sock_path,
        language=active_lang,
        keep_audio=config.keep_audio,
        max_capture_seconds=config.max_capture_seconds,
        audio_cues=config.audio_cues,
        audit_dictation_text=config.audit_dictation_text,
        dictate_auto_paste=config.dictate_auto_paste,
        dictate_paste_portal=(
            config.dictate_auto_paste and config.dictate_paste_portal and not dry_run
        ),
        orca_prompt_bridge=config.orca_prompt_bridge,
        duck_other_apps=config.duck_other_apps and not dry_run,
        duck_level_percent=config.duck_level_percent,
        preload=not no_preload,
        dry_run=dry_run,
    )

    try:
        return daemon.serve_forever()
    except (ControlSocketError, ValueError, ImportError, OSError, PipeWireError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_stop(config: HushfinConfig, *, socket_override: Path | None, as_json: bool) -> int:
    sock_path = socket_override if socket_override is not None else config.control_socket_path
    try:
        resp = send_control_command(sock_path, "STOP")
    except ControlSocketError as exc:
        if as_json:
            print(json.dumps({"ok": False, "command": "STOP", "detail": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        print(json.dumps(asdict(resp)))
    else:
        print(f"STOP: {resp.detail} (state={resp.state})")
    return 0 if resp.ok else 1


def _cmd_bench(
    config: HushfinConfig,
    *,
    runs: int,
    output: Path | None,
    mock_audio: bool,
) -> int:
    audio = DryRunAudioIO() if mock_audio else None
    report = run_m1_benchmarks(
        config,
        runs=max(1, runs),
        audio=audio,
        output_path=output,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_portal_paste(
    config: HushfinConfig,
    *,
    action: str,
    timeout_s: float = 60.0,
    as_json: bool = False,
) -> int:
    redactor = HushfinRedactor(exclude_projects=config.exclude_projects)
    backend = RemoteDesktopPortalBackend(
        token_path=config.portal_paste_token_path,
        redactor=redactor,
    )
    if action == "status":
        status = backend.probe_status()
        payload = {
            "dictate_auto_paste": config.dictate_auto_paste,
            "dictate_paste_portal": config.dictate_paste_portal,
            **status.to_dict(),
        }
        if as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Portal paste: available={status.portal_available} "
                f"version={status.portal_version} keyboard={status.keyboard_supported} "
                f"has_local_token={status.has_local_token} enrolled={status.enrolled} "
                f"permission_store={status.permission_store_state} "
                f"caller_app_id={status.caller_app_id!r}"
            )
            print(
                f"Config opt-in: dictate_auto_paste={config.dictate_auto_paste} "
                f"dictate_paste_portal={config.dictate_paste_portal}"
            )
            if status.detail:
                print(f"Detail: {status.detail}")
        return 0 if status.portal_available and status.keyboard_supported else 1

    if action == "enroll":
        result = backend.enroll(timeout_s=timeout_s)
        if as_json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(
                f"Portal enroll: ok={result.ok} enrolled={result.enrolled} "
                f"reason={result.reason}"
            )
            if result.detail:
                print(result.detail)
        return 0 if result.ok and result.enrolled else 1

    if action == "revoke":
        try:
            removed = backend.revoke()
        except PortalTokenStoreError as exc:
            err_msg = redactor.redact_text(str(exc)).text
            if as_json:
                print(json.dumps({"ok": False, "revoked": False, "detail": err_msg}, indent=2))
            else:
                print(f"error: {err_msg}", file=sys.stderr)
            return 1
        out = {
            "ok": True,
            "revoked": removed,
            "gnome_permission_store_modified": False,
            "token_path": str(config.portal_paste_token_path),
            "detail": (
                "Removed Hushfin's local private restore token (Hushfin will no longer attempt "
                "portal paste). GNOME's PermissionStore entry is not modified by Hushfin and "
                "remains managed by GNOME until revoked or expired there."
                if removed
                else (
                    "No local restore token was stored. GNOME's PermissionStore was not modified."
                )
            ),
        }
        if as_json:
            print(json.dumps(out, indent=2))
        else:
            print(out["detail"])
        return 0

    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (ValueError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.subcommand == "doctor":
        return _cmd_doctor(config, as_json=args.as_json)
    if args.subcommand == "status":
        return _cmd_status(
            config,
            speak=args.speak,
            as_json=args.as_json,
            lang=args.lang,
            tts_model=args.tts_model,
            tts_provider=args.tts_provider,
            tts_voice=args.tts_voice,
            tts_bilingual=args.tts_bilingual,
            tts_en_provider=args.tts_en_provider,
            tts_en_voice=args.tts_en_voice,
            tts_en_model=args.tts_en_model,
        )
    if args.subcommand == "listen":
        return _cmd_listen(
            config,
            dry_run=args.dry_run,
            lang=args.lang,
            once=args.once,
            stt_model=args.stt_model,
            tts_model=args.tts_model,
            tts_provider=args.tts_provider,
            tts_voice=args.tts_voice,
            socket_override=args.socket,
            tts_bilingual=args.tts_bilingual,
            tts_en_provider=args.tts_en_provider,
            tts_en_voice=args.tts_en_voice,
            tts_en_model=args.tts_en_model,
        )
    if args.subcommand == "daemon":
        return _cmd_daemon(
            config,
            dry_run=args.dry_run,
            no_preload=args.no_preload,
            lang=args.lang,
            stt_model=args.stt_model,
            tts_model=args.tts_model,
            tts_provider=args.tts_provider,
            tts_voice=args.tts_voice,
            socket_override=args.socket,
            tts_bilingual=args.tts_bilingual,
            tts_en_provider=args.tts_en_provider,
            tts_en_voice=args.tts_en_voice,
            tts_en_model=args.tts_en_model,
        )
    if args.subcommand == "stop":
        return _cmd_stop(config, socket_override=args.socket, as_json=args.as_json)
    if args.subcommand == "bench":
        return _cmd_bench(
            config,
            runs=args.runs,
            output=args.output,
            mock_audio=args.mock_audio,
        )
    if args.subcommand == "portal-paste":
        return _cmd_portal_paste(
            config,
            action=args.portal_action,
            timeout_s=float(getattr(args, "timeout", 60.0)),
            as_json=bool(args.as_json),
        )
    return 2


if __name__ == "__main__":
    sys.exit(main())
