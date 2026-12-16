"""XDG-compliant configuration resolution and TOML loading for Hushfin."""

from __future__ import annotations

import os
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from hushfin.interfaces import DEFAULT_KARTOFFEL_VOICE, LanguageCode

DEFAULT_INPUT_NODE_PATTERN = "Logitech_H570e"
DEFAULT_OUTPUT_NODE_PATTERN = "Logitech_H570e"
DEFAULT_BOT_NAME = "NEXUS"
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


def default_control_socket_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the default user-private Unix domain socket path."""
    return resolve_xdg_runtime_dir(env) / "hushfin" / "control.sock"


@dataclass(frozen=True, slots=True)
class HushfinConfig:
    """Runtime configuration for Hushfin Milestone 1."""

    keep_audio: bool = False
    input_node_pattern: str = DEFAULT_INPUT_NODE_PATTERN
    output_node_pattern: str = DEFAULT_OUTPUT_NODE_PATTERN
    exclude_projects: tuple[str, ...] = ()
    language: LanguageCode = "en"
    orca_cli_path: str | None = None
    orca_bot_name: str = DEFAULT_BOT_NAME
    tts_provider: TtsProviderName = "auto"
    tts_model_path: Path | None = None
    tts_voice: str = DEFAULT_KARTOFFEL_VOICE
    kartoffel_model_dir: Path | None = None
    audit_dir: Path = field(default_factory=default_audit_dir)
    control_socket_path: Path = field(default_factory=default_control_socket_path)


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Config field {name!r} must be a boolean.")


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

    if not resolved_path.exists():
        return HushfinConfig(
            audit_dir=audit_dir,
            control_socket_path=control_socket_path,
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

    orca_cli_path: str | None = None
    if "orca_cli_path" in section and section["orca_cli_path"] is not None:
        orca_cli_path = _as_non_empty_str(section["orca_cli_path"], "orca_cli_path")

    orca_bot_name = (
        _as_non_empty_str(section["orca_bot_name"], "orca_bot_name")
        if "orca_bot_name" in section
        else DEFAULT_BOT_NAME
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
        orca_cli_path=orca_cli_path,
        orca_bot_name=orca_bot_name,
        tts_provider=tts_provider,
        tts_model_path=tts_model_path,
        tts_voice=tts_voice,
        kartoffel_model_dir=kartoffel_model_dir,
        audit_dir=audit_dir,
        control_socket_path=control_socket_path,
    )
