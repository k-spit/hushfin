"""User-private Unix domain socket server/client with SO_PEERCRED UID verification and SIGUSR1."""

from __future__ import annotations

import errno
import json
import os
import signal
import socket
import stat
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hushfin.interfaces import ControlResponse

_PEERCRED_STRUCT = struct.Struct("3i")
_MAX_LINE_BYTES = 4096


class ControlSocketError(RuntimeError):
    """Base error for local control socket communication."""


class ControlSocketInUseError(ControlSocketError):
    """Raised when an active Hushfin server is already bound to the socket path."""


def get_peer_uid(conn: socket.socket) -> int:
    """Return the connecting process's UID via Linux SO_PEERCRED."""
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED_STRUCT.size)
    _pid, uid, _gid = _PEERCRED_STRUCT.unpack(raw)
    return int(uid)


class ControlSocketServer:
    """User-private Unix socket server (`0700` dir, `0600` socket) for STOP/PING/STATUS."""

    def __init__(
        self,
        socket_path: Path,
        *,
        on_stop: Callable[[], float | None],
        on_status: Callable[[], dict[str, Any]] | None = None,
        allowed_uid: int | None = None,
        install_sigusr1: bool = True,
        peer_uid_getter: Callable[[socket.socket], int] | None = None,
    ) -> None:
        self._socket_path = socket_path
        self._on_stop = on_stop
        self._on_status = on_status
        self._allowed_uid = os.getuid() if allowed_uid is None else allowed_uid
        self._install_sigusr1 = install_sigusr1
        self._peer_uid_getter = peer_uid_getter if peer_uid_getter is not None else get_peer_uid

        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._prev_sigusr1: Any = None
        self._sigusr1_installed = False

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    def _prepare_socket_path(self) -> None:
        parent = self._socket_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        os.chmod(parent, stat.S_IRWXU)

        if self._socket_path.exists() or self._socket_path.is_symlink():
            if not self._socket_path.is_socket():
                raise ControlSocketError(
                    f"Control path {self._socket_path} exists and is not a Unix socket."
                )
            if self._is_live_socket(self._socket_path):
                raise ControlSocketInUseError(
                    f"Active Hushfin control server already listening on {self._socket_path}."
                )
            self._socket_path.unlink(missing_ok=True)

    @staticmethod
    def _is_live_socket(path: Path) -> bool:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.2)
        try:
            probe.connect(str(path))
            return True
        except OSError as exc:
            if exc.errno in (errno.ECONNREFUSED, errno.ENOENT):
                return False
            return True
        finally:
            probe.close()

    def start(self) -> None:
        """Bind socket (`0600`), start accept thread, and optionally register SIGUSR1."""
        if self._sock is not None:
            return
        self._prepare_socket_path()

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)
        try:
            sock.bind(str(self._socket_path))
        finally:
            os.umask(old_umask)

        os.chmod(self._socket_path, stat.S_IRUSR | stat.S_IWUSR)
        sock.listen(16)
        sock.settimeout(0.1)
        self._sock = sock
        self._stop_event.clear()

        if self._install_sigusr1 and threading.current_thread() is threading.main_thread():
            self._prev_sigusr1 = signal.getsignal(signal.SIGUSR1)
            signal.signal(signal.SIGUSR1, self._handle_sigusr1)
            self._sigusr1_installed = True

        self._thread = threading.Thread(
            target=self._serve_loop,
            name="hushfin-control-socket",
            daemon=True,
        )
        self._thread.start()

    def _handle_sigusr1(self, _signum: int, _frame: Any) -> None:
        self._on_stop()

    def _serve_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                self._handle_connection(conn)
            finally:
                conn.close()

    def _handle_connection(self, conn: socket.socket) -> None:
        conn.settimeout(1.0)
        try:
            peer_uid = self._peer_uid_getter(conn)
        except OSError as exc:
            self._send_json(
                conn,
                {
                    "ok": False,
                    "command": "",
                    "detail": f"peer credential verification failed: {exc}",
                },
            )
            return

        if peer_uid != self._allowed_uid:
            self._send_json(
                conn,
                {
                    "ok": False,
                    "command": "",
                    "detail": f"unauthorized peer uid {peer_uid}",
                },
            )
            return

        raw = self._read_line(conn)
        if not raw:
            return

        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json(
                conn,
                {"ok": False, "command": "", "detail": "invalid JSON request"},
            )
            return

        if not isinstance(request, dict):
            self._send_json(
                conn,
                {"ok": False, "command": "", "detail": "request must be a JSON object"},
            )
            return

        cmd = str(request.get("command", "")).strip().upper()
        if cmd == "PING":
            status_info = self._on_status() if self._on_status is not None else {}
            self._send_json(
                conn,
                {
                    "ok": True,
                    "command": "PING",
                    "state": str(status_info.get("state", "idle")),
                    "detail": "pong",
                    "extra": status_info,
                },
            )
        elif cmd == "STATUS":
            status_info = self._on_status() if self._on_status is not None else {}
            self._send_json(
                conn,
                {
                    "ok": True,
                    "command": "STATUS",
                    "state": str(status_info.get("state", "idle")),
                    "detail": "ok",
                    "extra": status_info,
                },
            )
        elif cmd == "STOP":
            flush_ms = self._on_stop()
            status_info = self._on_status() if self._on_status is not None else {}
            self._send_json(
                conn,
                {
                    "ok": True,
                    "command": "STOP",
                    "state": str(status_info.get("state", "idle")),
                    "detail": "stopped",
                    "flush_latency_ms": flush_ms,
                    "extra": status_info,
                },
            )
        else:
            self._send_json(
                conn,
                {
                    "ok": False,
                    "command": cmd,
                    "detail": f"unsupported command {cmd!r}; expected STOP, PING, or STATUS",
                },
            )

    @staticmethod
    def _read_line(conn: socket.socket) -> str:
        chunks: list[bytes] = []
        total = 0
        while total < _MAX_LINE_BYTES:
            data = conn.recv(1024)
            if not data:
                break
            nl = data.find(b"\n")
            if nl != -1:
                chunks.append(data[:nl])
                break
            chunks.append(data)
            total += len(data)
        return b"".join(chunks).decode("utf-8", errors="replace").strip()

    @staticmethod
    def _send_json(conn: socket.socket, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            conn.sendall(encoded)
        except OSError:
            pass

    def close(self) -> None:
        """Stop serving, restore SIGUSR1, and remove the socket file."""
        self._stop_event.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sigusr1_installed and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGUSR1, self._prev_sigusr1)
            self._sigusr1_installed = False
        self._socket_path.unlink(missing_ok=True)

    def __enter__(self) -> ControlSocketServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def send_control_command(
    socket_path: Path,
    command: str,
    *,
    timeout: float = 2.0,
) -> ControlResponse:
    """Send a JSON-line command (`STOP`, `PING`, or `STATUS`) to the Hushfin control socket."""
    normalized = command.strip().upper()
    if not socket_path.exists():
        raise ControlSocketError(f"Control socket not found at {socket_path}")

    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(timeout)
    try:
        client.connect(str(socket_path))
        payload = (json.dumps({"command": normalized}) + "\n").encode("utf-8")
        client.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = client.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    except OSError as exc:
        raise ControlSocketError(f"Failed to communicate with {socket_path}: {exc}") from exc
    finally:
        client.close()

    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise ControlSocketError(f"Empty response from control socket {socket_path}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ControlSocketError(f"Invalid JSON response from control socket: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ControlSocketError("Control socket response must be a JSON object.")

    flush_raw = parsed.get("flush_latency_ms")
    flush_ms = float(flush_raw) if isinstance(flush_raw, (int, float)) else None
    extra = parsed.get("extra")
    return ControlResponse(
        ok=bool(parsed.get("ok", False)),
        command=str(parsed.get("command", normalized)),
        state=str(parsed.get("state", "")),
        detail=str(parsed.get("detail", "")),
        flush_latency_ms=flush_ms,
        extra=dict(extra) if isinstance(extra, dict) else {},
    )
