"""Tests for Unix domain control socket permissions, SO_PEERCRED, SIGUSR1, and hushfin-ctl."""

from __future__ import annotations

import json
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hushfin.control.socket import (
    _PEERCRED_STRUCT,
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


def test_peercred_struct_unsigned_and_rejects_mismatched_uid(short_sock_dir: Path) -> None:
    # N-1: Linux struct ucred uses signed pid (i) and unsigned uid/gid (I, I).
    assert _PEERCRED_STRUCT.format == "iII"
    high_uid = 2**31 + 42
    packed = _PEERCRED_STRUCT.pack(1234, high_uid, high_uid)
    pid, uid, gid = _PEERCRED_STRUCT.unpack(packed)
    assert pid == 1234
    assert uid == high_uid
    assert gid == high_uid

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


def test_stale_socket_cleanup_vs_active_server_conflict_and_close_safety(
    short_sock_dir: Path,
) -> None:
    sock_path = short_sock_dir / "s" / "c.sock"
    sock_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a dead/unlistening Unix socket file simulating a crashed prior process.
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(sock_path))
    dead.close()
    assert sock_path.exists()

    with ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False):
        assert send_control_command(sock_path, "PING").ok is True

        # A second server attempting to bind the same live socket MUST fail closed,
        # and calling close() on the failed instance MUST NOT unlink Server 1's socket (NB-4).
        second = ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False)
        with pytest.raises(ControlSocketInUseError):
            second.start()
        second.close()

        assert sock_path.exists()
        assert send_control_command(sock_path, "PING").ok is True


def test_symlink_socket_and_symlink_parent_rejected(short_sock_dir: Path) -> None:
    # NB-4: Symlinks at socket_path or parent directory must be refused without unlinking targets.
    real_dir = short_sock_dir / "real_dir"
    real_dir.mkdir(mode=0o700)
    target_sock = real_dir / "target.sock"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(target_sock))
    dead.close()

    link_sock = real_dir / "link.sock"
    link_sock.symlink_to(target_sock)
    srv = ControlSocketServer(link_sock, on_stop=lambda: 0.0, install_sigusr1=False)
    with pytest.raises(ControlSocketError, match="symlink"):
        srv.start()
    srv.close()
    assert target_sock.exists()
    assert link_sock.is_symlink()

    link_dir = short_sock_dir / "link_dir"
    link_dir.symlink_to(real_dir)
    srv_parent = ControlSocketServer(
        link_dir / "c.sock", on_stop=lambda: 0.0, install_sigusr1=False
    )
    with pytest.raises(ControlSocketError, match="symlink"):
        srv_parent.start()
    srv_parent.close()


def test_runtime_fallback_grandparent_created_0700_and_validated_before_parent(
    short_sock_dir: Path,
) -> None:
    # R-4: `hushfin-runtime-<uid>` grandparent must be created with 0o700 and validated BEFORE
    # creating the nested `hushfin/` parent directory.
    uid = os.getuid()
    gp_dir = short_sock_dir / f"hushfin-runtime-{uid}"
    sock_path = gp_dir / "hushfin" / "c.sock"
    assert not gp_dir.exists()

    with ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False):
        assert stat.S_IMODE(gp_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(sock_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(sock_path.stat().st_mode) == 0o600

    # If the `hushfin-runtime-<uid>` grandparent is a symlink, start() must fail closed WITHOUT
    # creating `hushfin/` inside the symlink target.
    decoy_target = short_sock_dir / "decoy_target"
    decoy_target.mkdir(mode=0o700)
    symlink_base = short_sock_dir / "sym_base"
    symlink_base.mkdir(mode=0o700)
    symlink_gp = symlink_base / f"hushfin-runtime-{uid}"
    symlink_gp.symlink_to(decoy_target)

    bad_srv = ControlSocketServer(
        symlink_gp / "hushfin" / "c.sock",
        on_stop=lambda: 0.0,
        install_sigusr1=False,
    )
    with pytest.raises(ControlSocketError, match="real directory"):
        bad_srv.start()
    bad_srv.close()
    assert not (decoy_target / "hushfin").exists()


def test_idle_and_slowloris_clients_do_not_crash_or_block_stop(short_sock_dir: Path) -> None:
    # B-1: Idle/non-newline/slowloris peers must never crash server or delay STOP >= 50 ms.
    sock_path = short_sock_dir / "b1" / "c.sock"
    stop_calls: list[int] = []

    def _on_stop() -> float:
        stop_calls.append(1)
        return 1.2

    with ControlSocketServer(
        sock_path,
        on_stop=_on_stop,
        install_sigusr1=False,
        client_timeout=0.15,
    ) as srv:
        # Open an idle non-newline peer and a slowloris peer dripping 1 byte every 25 ms.
        idle_peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        idle_peer.connect(str(sock_path))
        idle_peer.sendall(b'{"command":"PING"}')  # intentionally no trailing newline

        slow_peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        slow_peer.connect(str(sock_path))
        drip_stop = threading.Event()

        def _drip() -> None:
            for ch in b'{"command":"PING"}':
                if drip_stop.is_set():
                    break
                try:
                    slow_peer.sendall(bytes([ch]))
                except OSError:
                    break
                time.sleep(0.025)

        dripper = threading.Thread(target=_drip, daemon=True)
        dripper.start()

        try:
            # While both malicious peers are open, STOP must execute in < 50 ms.
            t0 = time.perf_counter()
            stop_resp = send_control_command(sock_path, "STOP")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert stop_resp.ok is True
            assert stop_resp.command == "STOP"
            assert elapsed_ms < 50.0
            assert len(stop_calls) == 1

            # Wait past client_timeout (0.15s) to ensure deadline eviction doesn't crash server.
            time.sleep(0.25)
            assert srv._thread is not None and srv._thread.is_alive()

            ping_resp = send_control_command(sock_path, "PING")
            assert ping_resp.ok is True
        finally:
            drip_stop.set()
            dripper.join(timeout=0.5)
            idle_peer.close()
            slow_peer.close()


def test_oversized_request_and_oversized_response_rejected(short_sock_dir: Path) -> None:
    # N-2: Server enforces strict _MAX_LINE_BYTES and client caps oversized responses cleanly.
    sock_path = short_sock_dir / "n2" / "c.sock"
    with ControlSocketServer(sock_path, on_stop=lambda: 0.0, install_sigusr1=False):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(1.0)
        try:
            client.connect(str(sock_path))
            client.sendall(b"A" * 5000 + b"\n")
            raw = client.recv(4096).decode("utf-8")
        finally:
            client.close()
        parsed = json.loads(raw.splitlines()[0])
        assert parsed["ok"] is False
        assert parsed["detail"] == "request exceeds max line length"

        # Server must still be alive and responsive afterward.
        assert send_control_command(sock_path, "PING").ok is True

    # Verify client caps oversized response from a misbehaving server.
    fake_sock = short_sock_dir / "n2" / "big.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(fake_sock))
    listener.listen(1)

    def _serve_huge() -> None:
        conn, _ = listener.accept()
        try:
            _ = conn.recv(1024)
            conn.sendall(b"x" * 70000 + b"\n")
        except OSError:
            pass
        finally:
            conn.close()

    t = threading.Thread(target=_serve_huge, daemon=True)
    t.start()
    try:
        with pytest.raises(ControlSocketError, match="exceeded max length"):
            send_control_command(fake_sock, "PING", timeout=1.0)
    finally:
        t.join(timeout=1.0)
        listener.close()
        fake_sock.unlink(missing_ok=True)


def test_sigusr1_triggers_emergency_stop_callback(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "g" / "c.sock"
    triggered = threading.Event()

    def _on_stop() -> float:
        triggered.set()
        return 1.0

    with ControlSocketServer(sock_path, on_stop=_on_stop, install_sigusr1=True):
        os.kill(os.getpid(), signal.SIGUSR1)
        assert triggered.wait(timeout=1.0) is True


def test_sigusr1_does_not_deadlock_when_main_thread_holds_turn_manager_lock(
    short_sock_dir: Path,
) -> None:
    # B-2: Delivering SIGUSR1 while main thread holds TurnManager._lock must not self-deadlock.
    sock_path = short_sock_dir / "sig" / "c.sock"
    script = (
        "import os, signal, threading, time\n"
        "from pathlib import Path\n"
        "from hushfin.cli import DryRunAudioIO\n"
        "from hushfin.control.socket import ControlSocketServer\n"
        "from hushfin.turn.manager import TurnManager\n"
        "from hushfin.voice.stt import MockStt\n"
        "from hushfin.voice.tts import MockTts\n"
        "mgr = TurnManager(audio=DryRunAudioIO(), stt=MockStt(), tts=MockTts())\n"
        "done = threading.Event()\n"
        "def _on_stop():\n"
        "    ms = mgr.emergency_stop()\n"
        "    done.set()\n"
        "    return ms\n"
        f"sock = Path({str(sock_path)!r})\n"
        "with ControlSocketServer(sock, on_stop=_on_stop, install_sigusr1=True):\n"
        "    with mgr._lock:\n"
        "        os.kill(os.getpid(), signal.SIGUSR1)\n"
        "        time.sleep(0.05)\n"
        "    assert done.wait(timeout=1.0), 'SIGUSR1 stop did not complete'\n"
        "print('NO_DEADLOCK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert "NO_DEADLOCK" in proc.stdout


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


def test_send_control_command_drains_early_rejection_after_broken_pipe_and_fails_on_silent_close(
    short_sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drain queued JSON rejection on early EPIPE, but never hide a silent or invalid close."""
    import hushfin.control.socket as sock_mod

    sock_path = short_sock_dir / "epipe" / "c.sock"
    toggle_called = False
    cancel_called = False
    saw_broken_pipe = False
    real_socket_cls = socket.socket

    def _on_toggle(_mode: str) -> dict[str, object]:
        nonlocal toggle_called
        toggle_called = True
        return {"ok": True}

    def _on_cancel() -> float:
        nonlocal cancel_called
        cancel_called = True
        return 0.0

    class _WaitCloseBeforeSendSocket(real_socket_cls):
        def connect(self, address: object) -> None:
            super().connect(address)  # type: ignore[arg-type]
            # Synchronize deterministically on peer close (POLLHUP) before calling sendall().
            poller = select.poll()
            poller.register(self.fileno(), select.POLLHUP)
            events = poller.poll(2000)
            assert any(mask & (select.POLLHUP | select.POLLERR) for _fd, mask in events), (
                f"peer did not close before sendall (events={events!r})"
            )

        def sendall(self, data: bytes, flags: int = 0) -> None:  # type: ignore[override]
            nonlocal saw_broken_pipe
            try:
                super().sendall(data, flags)
            except (BrokenPipeError, ConnectionResetError):
                saw_broken_pipe = True
                raise

    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 0.0,
        on_toggle=_on_toggle,
        on_cancel=_on_cancel,
        allowed_uid=os.getuid(),
        peer_uid_getter=lambda _conn: os.getuid() + 1234,
        install_sigusr1=False,
    ):
        monkeypatch.setattr(sock_mod.socket, "socket", _WaitCloseBeforeSendSocket)
        for cmd in ("TOGGLE NEXUS", "CANCEL"):
            saw_broken_pipe = False
            resp = send_control_command(sock_path, cmd)
            assert saw_broken_pipe is True, f"expected deterministic EPIPE race for {cmd}"
            assert resp.ok is False
            assert "unauthorized peer uid" in resp.detail
        monkeypatch.setattr(sock_mod.socket, "socket", real_socket_cls)

    assert toggle_called is False
    assert cancel_called is False

    # Negative controls: after EPIPE, only a valid JSON object with `"ok": false` (boolean) is
    # accepted; silent close, malformed JSON, non-object JSON, `"ok": true`, and missing or
    # non-boolean `"ok"` must all raise ControlSocketError preserving the write-error cause.
    silent_sock = short_sock_dir / "epipe" / "silent.sock"
    listener = real_socket_cls(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(silent_sock))
    listener.listen(8)

    def _accept_and_close(reply: bytes | None) -> None:
        conn, _ = listener.accept()
        try:
            if reply is not None:
                conn.sendall(reply)
        finally:
            conn.close()

    negative_cases: list[tuple[bytes | None, str, str]] = [
        (None, "TOGGLE NEXUS", "Failed to communicate"),
        (b"   \n", "TOGGLE NEXUS", "Failed to communicate"),
        (b"not-json\n", "CANCEL", "Invalid JSON response"),
        (b'["ok", false]\n', "CANCEL", "must be a JSON object"),
        (
            b'{"ok":true,"command":"STOP","state":"idle","detail":"stopped"}\n',
            "STOP",
            "Failed to communicate",
        ),
        (b"{}\n", "TOGGLE NEXUS", "Failed to communicate"),
        (b'{"ok":0,"detail":"non-bool zero"}\n', "TOGGLE NEXUS", "Failed to communicate"),
        (b'{"ok":"","detail":"non-bool empty"}\n', "CANCEL", "Failed to communicate"),
        (b'{"ok":null,"detail":"non-bool null"}\n', "CANCEL", "Failed to communicate"),
        (b'{"ok":"false","detail":"non-bool str"}\n', "CANCEL", "Failed to communicate"),
    ]

    try:
        monkeypatch.setattr(sock_mod.socket, "socket", _WaitCloseBeforeSendSocket)
        for reply, cmd, expected_msg in negative_cases:
            t = threading.Thread(target=_accept_and_close, args=(reply,), daemon=True)
            t.start()
            saw_broken_pipe = False
            with pytest.raises(ControlSocketError, match=expected_msg) as exc_info:
                send_control_command(silent_sock, cmd)
            assert saw_broken_pipe is True, f"expected EPIPE for reply={reply!r}"
            assert isinstance(exc_info.value.__cause__, (BrokenPipeError, ConnectionResetError))
            t.join(timeout=1.0)
    finally:
        monkeypatch.setattr(sock_mod.socket, "socket", real_socket_cls)
        listener.close()
        silent_sock.unlink(missing_ok=True)
