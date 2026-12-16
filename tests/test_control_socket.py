"""Tests for Unix domain control socket permissions, SO_PEERCRED, SIGUSR1, and hushfin-ctl."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import threading
from pathlib import Path

import pytest

from hushfin.control.socket import (
    ControlSocketError,
    ControlSocketInUseError,
    ControlSocketServer,
    send_control_command,
)
from hushfin.ctl import main as ctl_main


def test_socket_permissions_and_commands(short_sock_dir: Path) -> None:
    sock_dir = short_sock_dir / "rt"
    sock_path = sock_dir / "c.sock"
    stop_calls: list[int] = []

    def _on_stop() -> float:
        stop_calls.append(1)
        return 4.25

    def _on_status() -> dict[str, object]:
        return {"state": "speaking", "turns_completed": 2}

    with ControlSocketServer(
        sock_path,
        on_stop=_on_stop,
        on_status=_on_status,
        install_sigusr1=False,
    ):
        assert stat.S_IMODE(sock_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(sock_path.stat().st_mode) == 0o600

        ping_resp = send_control_command(sock_path, "PING")
        assert ping_resp.ok is True
        assert ping_resp.command == "PING"
        assert ping_resp.detail == "pong"
        assert ping_resp.state == "speaking"

        status_resp = send_control_command(sock_path, "STATUS")
        assert status_resp.ok is True
        assert status_resp.extra.get("turns_completed") == 2

        stop_resp = send_control_command(sock_path, "STOP")
        assert stop_resp.ok is True
        assert stop_resp.command == "STOP"
        assert stop_resp.flush_latency_ms == pytest.approx(4.25)
        assert len(stop_calls) == 1

    assert not sock_path.exists()


def test_peercred_rejects_mismatched_uid(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "p" / "c.sock"
    stop_called = False

    def _on_stop() -> float:
        nonlocal stop_called
        stop_called = True
        return 0.0

    with ControlSocketServer(
        sock_path,
        on_stop=_on_stop,
        allowed_uid=os.getuid(),
        install_sigusr1=False,
        peer_uid_getter=lambda _conn: os.getuid() + 999,
    ):
        resp = send_control_command(sock_path, "STOP")
        assert resp.ok is False
        assert "unauthorized peer uid" in resp.detail
        assert stop_called is False


def test_stale_socket_cleanup_vs_active_server_conflict(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "s" / "c.sock"
    sock_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a dead/unlistening Unix socket file simulating a crashed prior process.
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(sock_path))
    dead.close()
    assert sock_path.exists()

    with ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False):
        assert send_control_command(sock_path, "PING").ok is True

        # A second server attempting to bind the same live socket MUST fail closed.
        second = ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False)
        with pytest.raises(ControlSocketInUseError):
            second.start()


def test_sigusr1_triggers_emergency_stop_callback(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "g" / "c.sock"
    triggered = threading.Event()

    def _on_stop() -> float:
        triggered.set()
        return 1.0

    with ControlSocketServer(sock_path, on_stop=_on_stop, install_sigusr1=True):
        os.kill(os.getpid(), signal.SIGUSR1)
        assert triggered.wait(timeout=1.0) is True


def test_hushfin_ctl_cli_roundtrip_and_missing_socket(
    short_sock_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sock_path = short_sock_dir / "k" / "c.sock"

    rc_missing = ctl_main(["ping", "--socket", str(sock_path), "--json"])
    assert rc_missing == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["ok"] is False

    with ControlSocketServer(sock_path, on_stop=lambda: 3.5, install_sigusr1=False):
        rc_ping = ctl_main(["ping", "--socket", str(sock_path), "--json"])
        assert rc_ping == 0
        ping_data = json.loads(capsys.readouterr().out)
        assert ping_data["ok"] is True
        assert ping_data["command"] == "PING"

        rc_stop = ctl_main(["stop", "--socket", str(sock_path), "--json"])
        assert rc_stop == 0
        stop_data = json.loads(capsys.readouterr().out)
        assert stop_data["ok"] is True
        assert stop_data["flush_latency_ms"] == pytest.approx(3.5)

    with pytest.raises(ControlSocketError):
        send_control_command(sock_path, "PING")
