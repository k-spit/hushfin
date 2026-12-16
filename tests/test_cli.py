"""End-to-end CLI subprocess smoke tests for `hushfin` and `hushfin-ctl`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hushfin import __version__
from hushfin.cli import _build_tts_provider, _cmd_status, build_parser
from hushfin.config import HushfinConfig
from hushfin.control.socket import ControlSocketServer
from hushfin.interfaces import LanguageCode, OrcaStatusSnapshot
from hushfin.security.redaction import is_mcp_cordon_available
from hushfin.voice.tts import KartoffelTinyVocaTts, LocalOnnxTts, SynthToneTts


def _require_cordon() -> bool:
    return os.environ.get("HUSHFIN_REQUIRE_CORDON", "").strip().lower() in ("1", "true", "yes")


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["XDG_RUNTIME_DIR"] = str(tmp_path / "run")
    return env


def test_cli_version_and_module_entrypoint(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hushfin", "--version"],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout


def test_cli_doctor_json_outputs_structured_report(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hushfin", "doctor", "--json"],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    # In headless CI without PipeWire/Orca, exit code may be 1, but JSON must stay valid.
    assert proc.returncode in (0, 1)
    data = json.loads(proc.stdout)
    assert data["version"] == __version__
    assert "pipewire" in data
    assert "orca" in data
    assert "security" in data
    assert "voice_extras" in data
    assert isinstance(data["voice_extras"]["huggingface_hub_available"], bool)
    assert isinstance(data["voice_extras"]["kartoffel_tts_available"], bool)
    assert data["voice_extras"]["tts_provider"] == "auto"
    assert data["voice_extras"]["tts_voice"] == "m10"
    if _require_cordon() or is_mcp_cordon_available():
        assert data["security"]["mcp_cordon_available"] is True
        assert data["security"]["active_redaction_backend"] == "mcp-cordon"
    else:
        assert data["security"]["mcp_cordon_available"] is False
        assert data["security"]["active_redaction_backend"] == "builtin-fallback"


def test_cli_listen_dry_run_once(tmp_path: Path, short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "c.sock"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hushfin",
            "listen",
            "--dry-run",
            "--once",
            "--lang",
            "en",
            "--socket",
            str(sock_path),
        ],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc.returncode == 0
    assert "[dry-run]" in proc.stdout
    assert (tmp_path / "state" / "hushfin" / "audit" / "events.jsonl").exists()


def test_cli_hushfin_ctl_subprocess_ping_and_stop(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "c.sock"
    with ControlSocketServer(sock_path, on_stop=lambda: 2.1, install_sigusr1=False):
        ping = subprocess.run(
            [sys.executable, "-m", "hushfin.ctl", "ping", "--socket", str(sock_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ping.returncode == 0
        assert json.loads(ping.stdout)["detail"] == "pong"

        stop = subprocess.run(
            [sys.executable, "-m", "hushfin.ctl", "stop", "--socket", str(sock_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert stop.returncode == 0
        assert json.loads(stop.stdout)["ok"] is True

        hushfin_stop = subprocess.run(
            [sys.executable, "-m", "hushfin", "stop", "--socket", str(sock_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert hushfin_stop.returncode == 0
        assert json.loads(hushfin_stop.stdout)["ok"] is True


def test_cli_bench_mock_audio_writes_json_report(tmp_path: Path) -> None:
    out_file = tmp_path / "bench.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hushfin",
            "bench",
            "--runs",
            "3",
            "--mock-audio",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc.returncode == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["milestone"] == "m1"
    assert data["runs"] == 3
    assert data["benchmarks"]["barge_in_stop_flush"]["passed"] is True
    assert data["benchmarks"]["redaction"]["passed"] is True
    expected_backend = (
        "mcp-cordon" if (_require_cordon() or is_mcp_cordon_available()) else "builtin-fallback"
    )
    assert data["benchmarks"]["redaction"]["backend"] == expected_backend


def test_cli_build_tts_provider_and_parser_flags(tmp_path: Path) -> None:
    cfg = HushfinConfig()
    assert isinstance(_build_tts_provider(cfg), SynthToneTts)
    assert isinstance(_build_tts_provider(cfg, tts_provider="synth"), SynthToneTts)

    kartoffel = _build_tts_provider(cfg, tts_provider="kartoffel", tts_voice=" f03 ")
    assert isinstance(kartoffel, KartoffelTinyVocaTts)
    assert kartoffel.name == "kartoffel-tinyvoca"
    assert kartoffel._voice == "f03"

    # NIT-2: Empty or whitespace-only --tts-voice fails fast before model load.
    with pytest.raises(ValueError, match="kartoffel"):
        _build_tts_provider(cfg, tts_provider="kartoffel", tts_voice="   ")

    model_file = tmp_path / "voice.onnx"
    piper = _build_tts_provider(cfg, tts_provider="piper", tts_model=model_file)
    assert isinstance(piper, LocalOnnxTts)

    auto_piper = _build_tts_provider(cfg, tts_provider="auto", tts_model=model_file)
    assert isinstance(auto_piper, LocalOnnxTts)

    with pytest.raises(ValueError, match="piper"):
        _build_tts_provider(cfg, tts_provider="piper")

    parser = build_parser()
    status_args = parser.parse_args(
        [
            "status",
            "--speak",
            "--lang",
            "de",
            "--tts-provider",
            "kartoffel",
            "--tts-voice",
            "m10",
            "--tts-model",
            str(model_file),
        ]
    )
    assert status_args.speak is True
    assert status_args.lang == "de"
    assert status_args.tts_provider == "kartoffel"
    assert status_args.tts_voice == "m10"
    assert status_args.tts_model == model_file

    listen_args = parser.parse_args(
        [
            "listen",
            "--lang",
            "de",
            "--stt-model",
            "canary:180m-flash",
            "--tts-provider",
            "kartoffel",
            "--tts-voice",
            "f01",
        ]
    )
    assert listen_args.lang == "de"
    assert listen_args.stt_model == "canary:180m-flash"
    assert listen_args.tts_provider == "kartoffel"
    assert listen_args.tts_voice == "f01"


def test_cli_listen_piper_without_model_fails_cleanly(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hushfin", "listen", "--tts-provider", "piper"],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc.returncode == 1
    assert "error:" in proc.stderr
    assert "piper" in proc.stderr


def test_cli_status_forwards_tts_model_and_catches_oserror(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # NB-3 & NIT-3: `_cmd_status` forwards `tts_model` and cleanly handles OSError subclasses.
    import hushfin.cli as cli_mod

    class _FakeOrca:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fetch_status_snapshot(self, *, language: LanguageCode = "en") -> OrcaStatusSnapshot:
            del language
            return OrcaStatusSnapshot(
                ok=True,
                bot_name="NEXUS",
                home_chat_present=True,
                open_item_count=0,
                waiting_item_count=0,
                in_progress_item_count=0,
                speech_summary="NEXUS has no open items.",
            )

    seen_models: list[Path | None] = []

    def _spy_build_tts(
        config: HushfinConfig,
        *,
        tts_provider: str | None = None,
        tts_model: Path | None = None,
        tts_voice: str | None = None,
    ) -> SynthToneTts:
        del config, tts_provider, tts_voice
        seen_models.append(tts_model)
        raise PermissionError("offline cache permission denied")

    monkeypatch.setattr(cli_mod, "OrcaCliReadAdapter", _FakeOrca)
    monkeypatch.setattr(cli_mod, "_build_tts_provider", _spy_build_tts)

    model_file = tmp_path / "voice.onnx"
    cfg = HushfinConfig(audit_dir=tmp_path / "audit")
    rc = _cmd_status(
        cfg,
        speak=True,
        as_json=False,
        tts_provider="piper",
        tts_model=model_file,
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert seen_models == [model_file]
    assert "error: offline cache permission denied" in captured.err


def test_cli_invalid_or_malformed_config_returns_1_without_traceback(tmp_path: Path) -> None:
    # NIT-1: Invalid config values and malformed TOML exit cleanly with rc=1 and no Traceback.
    bad_value_cfg = tmp_path / "bad_value.toml"
    bad_value_cfg.write_text('tts_provider = "bogus"\n', encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, "-m", "hushfin", "--config", str(bad_value_cfg), "doctor", "--json"],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "error:" in proc_bad.stderr
    assert "Traceback" not in proc_bad.stderr

    malformed_cfg = tmp_path / "malformed.toml"
    malformed_cfg.write_text("[broken\n", encoding="utf-8")
    proc_toml = subprocess.run(
        [sys.executable, "-m", "hushfin", "--config", str(malformed_cfg), "doctor", "--json"],
        capture_output=True,
        text=True,
        env=_isolated_env(tmp_path),
        check=False,
    )
    assert proc_toml.returncode == 1
    assert "error:" in proc_toml.stderr
    assert "Traceback" not in proc_toml.stderr
