"""End-to-end CLI subprocess smoke tests for `hushfin` and `hushfin-ctl`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from hushfin import __version__
from hushfin.control.socket import ControlSocketServer
from hushfin.security.redaction import is_mcp_cordon_available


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
