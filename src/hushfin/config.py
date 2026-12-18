"""XDG-compliant configuration resolution and TOML loading for Hushfin."""

from __future__ import annotations

import math
import os
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from hushfin.interfaces import DEFAULT_KARTOFFEL_VOICE, DEFAULT_PIPER_EN_VOICE, LanguageCode

DEFAULT_INPUT_NODE_PATTERN = "Logitech_H570e"
DEFAULT_OUTPUT_NODE_PATTERN = "Logitech_H570e"
DEFAULT_BOT_NAME = "NEXUS"
DEFAULT_DUCK_LEVEL_PERCENT = 15
MAX_DUCK_LEVEL_PERCENT = 90
VALID_LANGUAGES: frozenset[str] = frozenset({"en", "de", "auto"})
VALID_TTS_PROVIDERS: frozenset[str] = frozenset({"auto", "synth", "piper", "kartoffel"})
TtsProviderName = Literal["auto", "synth", "piper", "kartoffel"]


def resolve_xdg_config_home(env: Mapping[str, str] | None = None) -> Path:
    """Resolve XDG_CONFIG_HOME with standard ~/.config fallback."""
    source = env if env is not None else os.environ
    raw = source.get("XDG_CONFIG_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".config"


def resolve_xdg_data_home(env: Mapping[str, str] | None = None) -> Path:
    """Resolve XDG_DATA_HOME with standard ~/.local/share fallback."""
    source = env if env is not None else os.environ
    raw = source.get("XDG_DATA_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "share"


def resolve_xdg_state_home(env: Mapping[str, str] | None = None) -> Path:
    """Resolve XDG_STATE_HOME with standard ~/.local/state fallback."""
    source = env if env is not None else os.environ
    raw = source.get("XDG_STATE_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "state"


def resolve_xdg_runtime_dir(env: Mapping[str, str] | None = None) -> Path:
    """Resolve XDG_RUNTIME_DIR with /run/user/<uid> or user-scoped tempdir fallback."""
    source = env if env is not None else os.environ
    raw = source.get("XDG_RUNTIME_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    uid = os.getuid()
    run_user = Path(f"/run/user/{uid}")
    try:
        st = os.lstat(run_user)
        if not os.path.islink(run_user) and run_user.is_dir() and st.st_uid == uid:
            return run_user
    except OSError:
        pass
    return Path(tempfile.gettempdir()) / f"hushfin-runtime-{uid}"


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the default user configuration TOML path."""
    return resolve_xdg_config_home(env) / "hushfin" / "config.toml"


def default_audit_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the default XDG state directory for redacted JSONL audit logs."""
    return resolve_xdg_state_home(env) / "hushfin" / "audit"


def default_duck_state_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the crash-recovery journal path for background-audio ducking (runtime dir)."""
    return resolve_xdg_runtime_dir(env) / "hushfin" / "duck-state.json"


def default_portal_paste_token_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the private XDG state file for the RemoteDesktop keyboard-only restore token."""
    return resolve_xdg_state_home(env) / "hushfin" / "remote-desktop-paste.json"


def default_voices_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the default XDG data directory for local Piper ONNX voice files."""
    return resolve_xdg_data_home(env) / "hushfin" / "voices"


def resolve_piper_voice_model_path(
    voice: str,
    *,
    voices_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a Piper voice name (e.g. `en_US-lessac-medium`) inside the XDG voices directory."""
    cleaned = _as_non_empty_str(voice, "tts_en_voice")
    if cleaned.endswith(".onnx"):
        cleaned = cleaned[:-5]
    if (
        not cleaned
        or cleaned.startswith(".")
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(
            f"Config field 'tts_en_voice' must be a plain voice name without path separators "
            f"(got {voice!r}); use 'tts_en_model_path' for custom file paths."
        )
    base_dir = voices_dir if voices_dir is not None else default_voices_dir(env)
    return base_dir / f"{cleaned}.onnx"


def default_control_socket_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the default user-private Unix domain socket path."""
    return resolve_xdg_runtime_dir(env) / "hushfin" / "control.sock"


@dataclass(frozen=True, slots=True)
class HushfinConfig:
    """Runtime configuration for Hushfin."""

    keep_audio: bool = False
    input_node_pattern: str = DEFAULT_INPUT_NODE_PATTERN
    output_node_pattern: str = DEFAULT_OUTPUT_NODE_PATTERN
    exclude_projects: tuple[str, ...] = ()
    language: LanguageCode = "en"
    default_language: LanguageCode = "auto"
    orca_cli_path: str | None = None
    orca_bot_name: str = DEFAULT_BOT_NAME
    orca_prompt_bridge: bool = False
    orca_reply_timeout_s: float = 90.0
    orca_bridge_worktree: str | None = None
    max_capture_seconds: float = 120.0
    audio_cues: bool = True
    redact_dictation: bool = True
    audit_dictation_text: bool = False
    desktop_notifications: bool = False
    dictate_auto_paste: bool = False
    dictate_paste_portal: bool = False
    duck_other_apps: bool = False
    duck_level_percent: int = DEFAULT_DUCK_LEVEL_PERCENT
    tts_provider: TtsProviderName = "auto"
    tts_model_path: Path | None = None
    tts_voice: str = DEFAULT_KARTOFFEL_VOICE
    kartoffel_model_dir: Path | None = None
    tts_bilingual: bool = False
    tts_en_provider: TtsProviderName = "auto"
    tts_en_voice: str = DEFAULT_PIPER_EN_VOICE
    tts_en_model_path: Path | None = None
    tts_voices_dir: Path = field(default_factory=default_voices_dir)
    audit_dir: Path = field(default_factory=default_audit_dir)
    control_socket_path: Path = field(default_factory=default_control_socket_path)
    portal_paste_token_path: Path = field(default_factory=default_portal_paste_token_path)

    def __post_init__(self) -> None:
        _as_bool(self.keep_audio, "keep_audio")
        _as_non_empty_str(self.input_node_pattern, "input_node_pattern")
        _as_non_empty_str(self.output_node_pattern, "output_node_pattern")
        if self.language not in VALID_LANGUAGES:
            raise ValueError(
                f"Config field 'language' must be one of {sorted(VALID_LANGUAGES)}."
            )
        if self.default_language not in VALID_LANGUAGES:
            raise ValueError(
                f"Config field 'default_language' must be one of {sorted(VALID_LANGUAGES)}."
            )
        _as_non_empty_str(self.orca_bot_name, "orca_bot_name")
        _as_bool(self.orca_prompt_bridge, "orca_prompt_bridge")
        _as_bounded_float(
            self.orca_reply_timeout_s,
            "orca_reply_timeout_s",
            min_val=1.0,
            max_val=600.0,
        )
        if self.orca_bridge_worktree is not None:
            _as_non_empty_str(self.orca_bridge_worktree, "orca_bridge_worktree")
        _as_bounded_float(
            self.max_capture_seconds,
            "max_capture_seconds",
            min_val=5.0,
            max_val=600.0,
        )
        _as_bool(self.audio_cues, "audio_cues")
        _as_bool(self.redact_dictation, "redact_dictation")
        _as_bool(self.audit_dictation_text, "audit_dictation_text")
        _as_bool(self.desktop_notifications, "desktop_notifications")
        _as_bool(self.dictate_auto_paste, "dictate_auto_paste")
        _as_bool(self.dictate_paste_portal, "dictate_paste_portal")
        _as_bool(self.duck_other_apps, "duck_other_apps")
        _as_int_in_range(
            self.duck_level_percent,
            "duck_level_percent",
            min_val=0,
            max_val=MAX_DUCK_LEVEL_PERCENT,
        )
        if self.tts_provider not in VALID_TTS_PROVIDERS:
            raise ValueError(
                f"Config field 'tts_provider' must be one of {sorted(VALID_TTS_PROVIDERS)}."
            )
        _as_non_empty_str(self.tts_voice, "tts_voice")
        _as_bool(self.tts_bilingual, "tts_bilingual")
        if self.tts_en_provider not in VALID_TTS_PROVIDERS:
            raise ValueError(
                f"Config field 'tts_en_provider' must be one of {sorted(VALID_TTS_PROVIDERS)}."
            )
        _as_non_empty_str(self.tts_en_voice, "tts_en_voice")
        if self.tts_en_provider in ("auto", "piper") and self.tts_en_model_path is None:
            resolve_piper_voice_model_path(self.tts_en_voice, voices_dir=self.tts_voices_dir)


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Config field {name!r} must be a boolean.")


def _as_int_in_range(value: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config field {name!r} must be an integer.")
    if value < min_val or value > max_val:
        raise ValueError(
            f"Config field {name!r} must be between {min_val} and {max_val} (got {value})."
        )
    return value


def _as_bounded_float(value: Any, name: str, *, min_val: float, max_val: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config field {name!r} must be a number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Config field {name!r} must be finite.")
    if parsed < min_val or parsed > max_val:
        raise ValueError(
            f"Config field {name!r} must be between {min_val} and {max_val} (got {parsed})."
        )
    return parsed


def _as_non_empty_str(value: Any, name: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"Config field {name!r} must be a non-empty string.")


def _as_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(item.strip() for item in value if item.strip())
    raise ValueError(f"Config field {name!r} must be a list of strings.")


def load_config(
    config_path: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> HushfinConfig:
    """Load HushfinConfig from an optional TOML file with XDG defaults."""
    resolved_path = config_path if config_path is not None else default_config_path(env)
    audit_dir = default_audit_dir(env)
    control_socket_path = default_control_socket_path(env)
    portal_paste_token_path = default_portal_paste_token_path(env)
    tts_voices_dir = default_voices_dir(env)

    if not resolved_path.exists():
        return HushfinConfig(
            tts_voices_dir=tts_voices_dir,
            audit_dir=audit_dir,
            control_socket_path=control_socket_path,
            portal_paste_token_path=portal_paste_token_path,
        )

    with resolved_path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    section: Mapping[str, Any]
    if "hushfin" in raw and isinstance(raw["hushfin"], Mapping):
        section = raw["hushfin"]
    else:
        section = raw

    keep_audio = (
        _as_bool(section["keep_audio"], "keep_audio") if "keep_audio" in section else False
    )
    input_node_pattern = (
        _as_non_empty_str(section["input_node_pattern"], "input_node_pattern")
        if "input_node_pattern" in section
        else DEFAULT_INPUT_NODE_PATTERN
    )
    output_node_pattern = (
        _as_non_empty_str(section["output_node_pattern"], "output_node_pattern")
        if "output_node_pattern" in section
        else DEFAULT_OUTPUT_NODE_PATTERN
    )
    exclude_projects = (
        _as_str_tuple(section["exclude_projects"], "exclude_projects")
        if "exclude_projects" in section
        else ()
    )

    raw_lang = section.get("language", "en")
    if not isinstance(raw_lang, str) or raw_lang not in VALID_LANGUAGES:
        raise ValueError(f"Config field 'language' must be one of {sorted(VALID_LANGUAGES)}.")
    language = cast(LanguageCode, raw_lang)

    raw_default_lang = section.get("default_language", "auto")
    if not isinstance(raw_default_lang, str) or raw_default_lang not in VALID_LANGUAGES:
        raise ValueError(
            f"Config field 'default_language' must be one of {sorted(VALID_LANGUAGES)}."
        )
    default_language = cast(LanguageCode, raw_default_lang)

    orca_cli_path: str | None = None
    if "orca_cli_path" in section and section["orca_cli_path"] is not None:
        orca_cli_path = _as_non_empty_str(section["orca_cli_path"], "orca_cli_path")

    orca_bot_name = (
        _as_non_empty_str(section["orca_bot_name"], "orca_bot_name")
        if "orca_bot_name" in section
        else DEFAULT_BOT_NAME
    )

    orca_prompt_bridge = (
        _as_bool(section["orca_prompt_bridge"], "orca_prompt_bridge")
        if "orca_prompt_bridge" in section
        else False
    )
    orca_reply_timeout_s = (
        _as_bounded_float(
            section["orca_reply_timeout_s"],
            "orca_reply_timeout_s",
            min_val=1.0,
            max_val=600.0,
        )
        if "orca_reply_timeout_s" in section
        else 90.0
    )
    orca_bridge_worktree: str | None = None
    if "orca_bridge_worktree" in section and section["orca_bridge_worktree"] is not None:
        orca_bridge_worktree = _as_non_empty_str(
            section["orca_bridge_worktree"], "orca_bridge_worktree"
        )
    max_capture_seconds = (
        _as_bounded_float(
            section["max_capture_seconds"],
            "max_capture_seconds",
            min_val=5.0,
            max_val=600.0,
        )
        if "max_capture_seconds" in section
        else 120.0
    )
    audio_cues = (
        _as_bool(section["audio_cues"], "audio_cues")
        if "audio_cues" in section
        else True
    )
    redact_dictation = (
        _as_bool(section["redact_dictation"], "redact_dictation")
        if "redact_dictation" in section
        else True
    )
    audit_dictation_text = (
        _as_bool(section["audit_dictation_text"], "audit_dictation_text")
        if "audit_dictation_text" in section
        else False
    )
    desktop_notifications = (
        _as_bool(section["desktop_notifications"], "desktop_notifications")
        if "desktop_notifications" in section
        else False
    )
    dictate_auto_paste = (
        _as_bool(section["dictate_auto_paste"], "dictate_auto_paste")
        if "dictate_auto_paste" in section
        else False
    )
    dictate_paste_portal = (
        _as_bool(section["dictate_paste_portal"], "dictate_paste_portal")
        if "dictate_paste_portal" in section
        else False
    )

    duck_other_apps = (
        _as_bool(section["duck_other_apps"], "duck_other_apps")
        if "duck_other_apps" in section
        else False
    )
    duck_level_percent = (
        _as_int_in_range(
            section["duck_level_percent"],
            "duck_level_percent",
            min_val=0,
            max_val=MAX_DUCK_LEVEL_PERCENT,
        )
        if "duck_level_percent" in section
        else DEFAULT_DUCK_LEVEL_PERCENT
    )

    raw_tts_provider = section.get("tts_provider", "auto")
    if not isinstance(raw_tts_provider, str) or raw_tts_provider not in VALID_TTS_PROVIDERS:
        raise ValueError(
            f"Config field 'tts_provider' must be one of {sorted(VALID_TTS_PROVIDERS)}."
        )
    tts_provider = cast(TtsProviderName, raw_tts_provider)

    tts_model_path: Path | None = None
    if "tts_model_path" in section and section["tts_model_path"] is not None:
        tts_model_path = Path(
            _as_non_empty_str(section["tts_model_path"], "tts_model_path")
        ).expanduser()

    tts_voice = (
        _as_non_empty_str(section["tts_voice"], "tts_voice")
        if "tts_voice" in section
        else DEFAULT_KARTOFFEL_VOICE
    )

    kartoffel_model_dir: Path | None = None
    if "kartoffel_model_dir" in section and section["kartoffel_model_dir"] is not None:
        kartoffel_model_dir = Path(
            _as_non_empty_str(section["kartoffel_model_dir"], "kartoffel_model_dir")
        ).expanduser()

    tts_bilingual = (
        _as_bool(section["tts_bilingual"], "tts_bilingual")
        if "tts_bilingual" in section
        else False
    )

    raw_tts_en_provider = section.get("tts_en_provider", "auto")
    if not isinstance(raw_tts_en_provider, str) or raw_tts_en_provider not in VALID_TTS_PROVIDERS:
        raise ValueError(
            f"Config field 'tts_en_provider' must be one of {sorted(VALID_TTS_PROVIDERS)}."
        )
    tts_en_provider = cast(TtsProviderName, raw_tts_en_provider)

    tts_en_voice = (
        _as_non_empty_str(section["tts_en_voice"], "tts_en_voice")
        if "tts_en_voice" in section
        else DEFAULT_PIPER_EN_VOICE
    )

    tts_en_model_path: Path | None = None
    if "tts_en_model_path" in section and section["tts_en_model_path"] is not None:
        tts_en_model_path = Path(
            _as_non_empty_str(section["tts_en_model_path"], "tts_en_model_path")
        ).expanduser()

    if "tts_voices_dir" in section and section["tts_voices_dir"] is not None:
        tts_voices_dir = Path(
            _as_non_empty_str(section["tts_voices_dir"], "tts_voices_dir")
        ).expanduser()

    if "audit_dir" in section and section["audit_dir"] is not None:
        audit_dir = Path(_as_non_empty_str(section["audit_dir"], "audit_dir")).expanduser()
    if "control_socket_path" in section and section["control_socket_path"] is not None:
        control_socket_path = Path(
            _as_non_empty_str(section["control_socket_path"], "control_socket_path")
        ).expanduser()

    return HushfinConfig(
        keep_audio=keep_audio,
        input_node_pattern=input_node_pattern,
        output_node_pattern=output_node_pattern,
        exclude_projects=exclude_projects,
        language=language,
        default_language=default_language,
        orca_cli_path=orca_cli_path,
        orca_bot_name=orca_bot_name,
        orca_prompt_bridge=orca_prompt_bridge,
        orca_reply_timeout_s=orca_reply_timeout_s,
        orca_bridge_worktree=orca_bridge_worktree,
        max_capture_seconds=max_capture_seconds,
        audio_cues=audio_cues,
        redact_dictation=redact_dictation,
        audit_dictation_text=audit_dictation_text,
        desktop_notifications=desktop_notifications,
        dictate_auto_paste=dictate_auto_paste,
        dictate_paste_portal=dictate_paste_portal,
        duck_other_apps=duck_other_apps,
        duck_level_percent=duck_level_percent,
        tts_provider=tts_provider,
        tts_model_path=tts_model_path,
        tts_voice=tts_voice,
        kartoffel_model_dir=kartoffel_model_dir,
        tts_bilingual=tts_bilingual,
        tts_en_provider=tts_en_provider,
        tts_en_voice=tts_en_voice,
        tts_en_model_path=tts_en_model_path,
        tts_voices_dir=tts_voices_dir,
        audit_dir=audit_dir,
        control_socket_path=control_socket_path,
        portal_paste_token_path=portal_paste_token_path,
    )
