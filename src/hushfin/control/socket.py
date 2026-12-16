"""User-private Unix domain socket server/client with SO_PEERCRED UID verification and SIGUSR1."""

from __future__ import annotations

import errno
import json
import os
import selectors
import signal
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hushfin.interfaces import ControlResponse

# Linux `struct ucred { pid_t pid; uid_t uid; gid_t gid; }` (signed pid, unsigned uid/gid).
_PEERCRED_STRUCT = struct.Struct("iII")
_MAX_LINE_BYTES = 4096
_MAX_RESPONSE_BYTES = 65536
_DEFAULT_CLIENT_DEADLINE_S = 0.25
_MAX_CONCURRENT_CLIENTS = 64


class ControlSocketError(RuntimeError):
    """Base error for local control socket communication."""


class ControlSocketInUseError(ControlSocketError):
    """Raised when an active Hushfin server is already bound to the socket path."""


def get_peer_uid(conn: socket.socket) -> int:
    """Return the connecting process's UID via Linux SO_PEERCRED."""
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEERCRED_STRUCT.size)
    _pid, uid, _gid = _PEERCRED_STRUCT.unpack(raw)
    return int(uid)


@dataclass(slots=True)
class _ClientState:
    """Non-blocking per-client read buffer and strict monotonic connection deadline."""

    conn: socket.socket
    deadline: float
    buf: bytearray = field(default_factory=bytearray)


class ControlSocketServer:
    """User-private Unix socket server (`0700` dir, `0600` socket) for daemon & PTT control."""

    def __init__(
        self,
        socket_path: Path,
        *,
        on_stop: Callable[[], float | None],
        on_status: Callable[[], dict[str, Any]] | None = None,
        on_toggle: Callable[[str], ControlResponse | dict[str, Any]] | None = None,
        on_cancel: Callable[[], ControlResponse | dict[str, Any] | float | None] | None = None,
        allowed_uid: int | None = None,
        install_sigusr1: bool = True,
        peer_uid_getter: Callable[[socket.socket], int] | None = None,
        client_timeout: float = _DEFAULT_CLIENT_DEADLINE_S,
    ) -> None:
        self._socket_path = socket_path
        self._on_stop = on_stop
        self._on_status = on_status
        self._on_toggle = on_toggle
        self._on_cancel = on_cancel
        self._allowed_uid = os.getuid() if allowed_uid is None else allowed_uid
        self._install_sigusr1 = install_sigusr1
        self._peer_uid_getter = peer_uid_getter if peer_uid_getter is not None else get_peer_uid
        self._client_timeout = max(0.05, float(client_timeout))

        self._sock: socket.socket | None = None
        self._bound_socket: bool = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._prev_sigusr1: Any = None
        self._sigusr1_installed = False
        self._sig_pipe_r: int | None = None
        self._sig_pipe_w: int | None = None

    @property
    def socket_path(self) -> Path:
        return self._socket_path

    def _prepare_socket_path(self) -> None:
        uid = os.getuid()
        parent = self._socket_path.parent
        grandparent = parent.parent

        # If using the predictable tempdir fallback `hushfin-runtime-<uid>`, create and validate
        # it with mode 0700 BEFORE creating `parent` inside it.
        if grandparent.name == f"hushfin-runtime-{uid}":
            try:
                grandparent.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
            except OSError as exc:
                raise ControlSocketError(
                    f"Failed creating runtime fallback directory {grandparent}: {exc}"
                ) from exc
            try:
                gp_st = os.lstat(grandparent)
            except OSError as exc:
                raise ControlSocketError(
                    f"Failed inspecting runtime fallback directory {grandparent}: {exc}"
                ) from exc
            if stat.S_ISLNK(gp_st.st_mode) or not stat.S_ISDIR(gp_st.st_mode):
                raise ControlSocketError(
                    f"Runtime fallback directory {grandparent} must be a real directory."
                )
            if gp_st.st_uid != uid:
                raise ControlSocketError(
                    f"Runtime fallback directory {grandparent} is owned by uid {gp_st.st_uid}, "
                    f"expected {uid}."
                )
            if stat.S_IMODE(gp_st.st_mode) != stat.S_IRWXU:
                os.chmod(grandparent, stat.S_IRWXU)

        try:
            parent.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        except OSError as exc:
            raise ControlSocketError(
                f"Failed creating control socket directory {parent}: {exc}"
            ) from exc
        try:
            parent_st = os.lstat(parent)
        except OSError as exc:
            raise ControlSocketError(
                f"Failed inspecting control socket directory {parent}: {exc}"
            ) from exc
        if stat.S_ISLNK(parent_st.st_mode):
            raise ControlSocketError(f"Control socket directory {parent} must not be a symlink.")
        if not stat.S_ISDIR(parent_st.st_mode):
            raise ControlSocketError(f"Control socket parent {parent} is not a directory.")
        if parent_st.st_uid != uid:
            raise ControlSocketError(
                f"Control socket directory {parent} is owned by uid {parent_st.st_uid}, "
                f"expected {uid}."
            )
        if stat.S_IMODE(parent_st.st_mode) != stat.S_IRWXU:
            os.chmod(parent, stat.S_IRWXU)

        try:
            sock_st = os.lstat(self._socket_path)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ControlSocketError(
                f"Failed inspecting control socket path {self._socket_path}: {exc}"
            ) from exc

        if stat.S_ISLNK(sock_st.st_mode):
            raise ControlSocketError(
                f"Control socket path {self._socket_path} must not be a symlink."
            )
        if not stat.S_ISSOCK(sock_st.st_mode):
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

    def bind(self) -> None:
        """Validate and bind the control socket (`0600`) without starting the accept loop yet."""
        if self._sock is not None:
            return
        self._prepare_socket_path()

        r_fd, w_fd = os.pipe()
        try:
            os.set_blocking(r_fd, False)
            os.set_blocking(w_fd, False)
            os.set_inheritable(r_fd, False)
            os.set_inheritable(w_fd, False)
        except OSError:
            os.close(r_fd)
            os.close(w_fd)
            raise

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            # Parent dir is verified 0700 and uid-owned; avoid process-wide os.umask() mutation.
            sock.bind(str(self._socket_path))
            self._bound_socket = True
            os.chmod(self._socket_path, stat.S_IRUSR | stat.S_IWUSR)
            sock.listen(16)
            sock.setblocking(False)
        except OSError as exc:
            sock.close()
            if self._bound_socket:
                self._socket_path.unlink(missing_ok=True)
                self._bound_socket = False
            os.close(r_fd)
            os.close(w_fd)
            if exc.errno == errno.EADDRINUSE:
                raise ControlSocketInUseError(
                    f"Active Hushfin control server already listening on {self._socket_path}."
                ) from exc
            raise

        self._sig_pipe_r = r_fd
        self._sig_pipe_w = w_fd
        self._sock = sock
        self._stop_event.clear()

    def start(self) -> None:
        """Bind socket (`0600`), start selector thread, and optionally register SIGUSR1."""
        if self._thread is not None:
            return
        if self._sock is None:
            self.bind()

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
        """Async-signal-safe SIGUSR1 handler: only writes 1 byte to non-blocking self-pipe."""
        w_fd = self._sig_pipe_w
        if w_fd is not None:
            try:
                os.write(w_fd, b"\x01")
            except OSError:
                pass

    def _close_client(
        self,
        selector: selectors.BaseSelector,
        clients: dict[socket.socket, _ClientState],
        conn: socket.socket,
    ) -> None:
        clients.pop(conn, None)
        try:
            selector.unregister(conn)
        except (KeyError, ValueError, OSError):
            pass
        try:
            conn.close()
        except OSError:
            pass

    def _serve_loop(self) -> None:
        sock = self._sock
        sig_r = self._sig_pipe_r
        if sock is None or sig_r is None:
            return

        selector = selectors.DefaultSelector()
        clients: dict[socket.socket, _ClientState] = {}
        try:
            selector.register(sock, selectors.EVENT_READ, data="accept")
            selector.register(sig_r, selectors.EVENT_READ, data="signal")

            while not self._stop_event.is_set():
                now = time.monotonic()
                if clients:
                    nearest = min(c.deadline for c in clients.values())
                    timeout = max(0.005, min(0.05, nearest - now))
                else:
                    timeout = 0.1

                try:
                    events = selector.select(timeout=timeout)
                except OSError:
                    if self._stop_event.is_set():
                        break
                    continue

                for key, _mask in events:
                    if key.data == "signal":
                        self._drain_signal_pipe(sig_r)
                    elif key.data == "accept":
                        self._accept_pending(sock, selector, clients)
                    elif isinstance(key.data, _ClientState):
                        self._read_client(selector, clients, key.data)

                # Enforce strict total monotonic deadline on all active client connections.
                now = time.monotonic()
                expired = [conn for conn, st in clients.items() if now >= st.deadline]
                for conn in expired:
                    self._close_client(selector, clients, conn)
        finally:
            for conn in list(clients):
                self._close_client(selector, clients, conn)
            try:
                selector.unregister(sock)
            except (KeyError, ValueError, OSError):
                pass
            try:
                selector.unregister(sig_r)
            except (KeyError, ValueError, OSError):
                pass
            selector.close()

    def _drain_signal_pipe(self, sig_r: int) -> None:
        saw_sigusr1 = False
        while True:
            try:
                chunk = os.read(sig_r, 64)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            if b"\x01" in chunk:
                saw_sigusr1 = True

        if saw_sigusr1 and not self._stop_event.is_set():
            try:
                self._on_stop()
            except Exception:
                pass

    def _accept_pending(
        self,
        sock: socket.socket,
        selector: selectors.BaseSelector,
        clients: dict[socket.socket, _ClientState],
    ) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = sock.accept()
            except BlockingIOError:
                break
            except OSError:
                break

            try:
                conn.setblocking(False)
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
                try:
                    conn.close()
                except OSError:
                    pass
                continue

            if peer_uid != self._allowed_uid:
                self._send_json(
                    conn,
                    {
                        "ok": False,
                        "command": "",
                        "detail": f"unauthorized peer uid {peer_uid}",
                    },
                )
                try:
                    conn.close()
                except OSError:
                    pass
                continue

            if len(clients) >= _MAX_CONCURRENT_CLIENTS:
                # Evict oldest connection so legitimate STOP commands are never starved.
                oldest_conn = min(clients.values(), key=lambda st: st.deadline).conn
                self._close_client(selector, clients, oldest_conn)

            state = _ClientState(conn=conn, deadline=time.monotonic() + self._client_timeout)
            try:
                selector.register(conn, selectors.EVENT_READ, data=state)
                clients[conn] = state
            except OSError:
                try:
                    conn.close()
                except OSError:
                    pass

    def _read_client(
        self,
        selector: selectors.BaseSelector,
        clients: dict[socket.socket, _ClientState],
        state: _ClientState,
    ) -> None:
        conn = state.conn
        try:
            data = conn.recv(4096)
        except (BlockingIOError, InterruptedError):
            return
        except (TimeoutError, OSError):
            self._close_client(selector, clients, conn)
            return

        if not data:
            # Peer closed without sending newline; process only if buffer has content within limit.
            raw_bytes = bytes(state.buf)
            if raw_bytes:
                if len(raw_bytes) > _MAX_LINE_BYTES:
                    self._send_json(
                        conn,
                        {"ok": False, "command": "", "detail": "request exceeds max line length"},
                    )
                else:
                    raw = raw_bytes.decode("utf-8", errors="replace").strip()
                    if raw:
                        self._dispatch_request(conn, raw)
            self._close_client(selector, clients, conn)
            return

        nl = data.find(b"\n")
        if nl != -1:
            line_len = len(state.buf) + nl
            if line_len > _MAX_LINE_BYTES:
                self._send_json(
                    conn,
                    {"ok": False, "command": "", "detail": "request exceeds max line length"},
                )
                self._close_client(selector, clients, conn)
                return
            state.buf.extend(data[:nl])
            raw = state.buf.decode("utf-8", errors="replace").strip()
            if raw:
                self._dispatch_request(conn, raw)
            self._close_client(selector, clients, conn)
            return

        state.buf.extend(data)
        if len(state.buf) > _MAX_LINE_BYTES:
            self._send_json(
                conn,
                {"ok": False, "command": "", "detail": "request exceeds max line length"},
            )
            self._close_client(selector, clients, conn)

    @staticmethod
    def _serialize_callback_response(
        result: ControlResponse | dict[str, Any],
        *,
        default_command: str,
        default_state: str,
        default_detail: str,
    ) -> dict[str, Any]:
        if isinstance(result, ControlResponse):
            payload: dict[str, Any] = {
                "ok": result.ok,
                "command": result.command or default_command,
                "state": result.state or default_state,
                "detail": result.detail or default_detail,
                "extra": dict(result.extra),
            }
            if result.flush_latency_ms is not None:
                payload["flush_latency_ms"] = result.flush_latency_ms
            return payload
        payload = {
            "ok": bool(result.get("ok", True)),
            "command": str(result.get("command", default_command)),
            "state": str(result.get("state", default_state)),
            "detail": str(result.get("detail", default_detail)),
            "extra": dict(result.get("extra", {}))
            if isinstance(result.get("extra"), dict)
            else {},
        }
        if "flush_latency_ms" in result and result["flush_latency_ms"] is not None:
            payload["flush_latency_ms"] = result["flush_latency_ms"]
        return payload

    def _dispatch_request(self, conn: socket.socket, raw: str) -> None:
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

        cmd = " ".join(str(request.get("command", "")).strip().upper().split())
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
        elif cmd in ("TOGGLE", "TOGGLE NEXUS", "TOGGLE DICTATE"):
            raw_mode = request.get("mode")
            if cmd == "TOGGLE" and raw_mode is not None:
                mode = str(raw_mode).strip().lower()
                if mode not in ("nexus", "dictate"):
                    self._send_json(
                        conn,
                        {
                            "ok": False,
                            "command": cmd,
                            "detail": (
                                f"unsupported toggle mode {raw_mode!r}; expected 'nexus' or "
                                "'dictate'"
                            ),
                        },
                    )
                    return
            elif cmd == "TOGGLE DICTATE":
                mode = "dictate"
            else:
                mode = "nexus"

            canonical_cmd = f"TOGGLE {mode.upper()}"
            if self._on_toggle is None:
                status_info = self._on_status() if self._on_status is not None else {}
                self._send_json(
                    conn,
                    {
                        "ok": False,
                        "command": canonical_cmd,
                        "state": str(status_info.get("state", "idle")),
                        "detail": "toggle command is not supported by this server",
                        "extra": status_info,
                    },
                )
                return

            toggle_res = self._on_toggle(mode)
            status_info = self._on_status() if self._on_status is not None else {}
            self._send_json(
                conn,
                self._serialize_callback_response(
                    toggle_res,
                    default_command=canonical_cmd,
                    default_state=str(status_info.get("state", "idle")),
                    default_detail="toggled",
                ),
            )
        elif cmd == "CANCEL":
            if self._on_cancel is None:
                status_info = self._on_status() if self._on_status is not None else {}
                self._send_json(
                    conn,
                    {
                        "ok": False,
                        "command": "CANCEL",
                        "state": str(status_info.get("state", "idle")),
                        "detail": "cancel command is not supported by this server",
                        "extra": status_info,
                    },
                )
                return

            cancel_res = self._on_cancel()
            status_info = self._on_status() if self._on_status is not None else {}
            if isinstance(cancel_res, (ControlResponse, dict)):
                self._send_json(
                    conn,
                    self._serialize_callback_response(
                        cancel_res,
                        default_command="CANCEL",
                        default_state=str(status_info.get("state", "idle")),
                        default_detail="cancelled",
                    ),
                )
            else:
                self._send_json(
                    conn,
                    {
                        "ok": True,
                        "command": "CANCEL",
                        "state": str(status_info.get("state", "idle")),
                        "detail": "cancelled",
                        "flush_latency_ms": cancel_res,
                        "extra": status_info,
                    },
                )
        else:
            self._send_json(
                conn,
                {
                    "ok": False,
                    "command": cmd,
                    "detail": (
                        f"unsupported command {cmd!r}; expected STOP, PING, STATUS, "
                        "TOGGLE [NEXUS|DICTATE], or CANCEL"
                    ),
                },
            )

    @staticmethod
    def _send_json(conn: socket.socket, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            conn.settimeout(0.1)
            conn.sendall(encoded)
        except (TimeoutError, OSError):
            pass

    def close(self) -> None:
        """Stop serving, restore SIGUSR1, close self-pipe, and remove only our bound socket."""
        if self._sigusr1_installed and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGUSR1, self._prev_sigusr1)
            self._sigusr1_installed = False

        self._stop_event.set()
        w_fd = self._sig_pipe_w
        if w_fd is not None:
            try:
                os.write(w_fd, b"\x02")
            except OSError:
                pass

        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

        self._sig_pipe_w = None
        if w_fd is not None:
            try:
                os.close(w_fd)
            except OSError:
                pass

        r_fd = self._sig_pipe_r
        self._sig_pipe_r = None
        if r_fd is not None:
            try:
                os.close(r_fd)
            except OSError:
                pass

        if self._bound_socket:
            self._socket_path.unlink(missing_ok=True)
            self._bound_socket = False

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
    """Send a JSON-line command (`STOP`, `PING`, `STATUS`, `TOGGLE [NEXUS|DICTATE]`, `CANCEL`)."""
    normalized = " ".join(command.strip().upper().split())
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError as exc:
        raise ControlSocketError(f"Control socket not found at {socket_path}") from exc
    except OSError as exc:
        raise ControlSocketError(f"Failed inspecting control socket {socket_path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        raise ControlSocketError(
            f"Refusing to connect to non-socket or symlink path {socket_path}"
        )

    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.monotonic() + max(0.05, float(timeout))
    buf = bytearray()
    try:
        client.settimeout(max(0.01, deadline - time.monotonic()))
        client.connect(str(socket_path))
        payload = (json.dumps({"command": normalized}) + "\n").encode("utf-8")
        write_err: OSError | None = None
        try:
            client.sendall(payload)
        except (BrokenPipeError, ConnectionResetError) as exc:
            # The server rejects unauthorized peers immediately on accept() by queuing a JSON
            # error reply and closing; drain any already-queued reply before failing.
            write_err = exc
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out")
            client.settimeout(remaining)
            data = client.recv(4096)
            if not data:
                break
            nl = data.find(b"\n")
            if nl != -1:
                if len(buf) + nl > _MAX_RESPONSE_BYTES:
                    err = ControlSocketError(
                        f"Response from control socket {socket_path} exceeded max length."
                    )
                    if write_err is not None:
                        raise err from write_err
                    raise err
                buf.extend(data[:nl])
                break
            if len(buf) + len(data) > _MAX_RESPONSE_BYTES:
                err = ControlSocketError(
                    f"Response from control socket {socket_path} exceeded max length."
                )
                if write_err is not None:
                    raise err from write_err
                raise err
            buf.extend(data)
        if not buf.strip() and write_err is not None:
            raise write_err
    except ControlSocketError:
        raise
    except (TimeoutError, OSError) as exc:
        raise ControlSocketError(f"Failed to communicate with {socket_path}: {exc}") from exc
    finally:
        client.close()

    raw = buf.decode("utf-8", errors="replace").strip()
    if not raw:
        raise ControlSocketError(f"Empty response from control socket {socket_path}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        if write_err is not None:
            raise ControlSocketError(
                f"Invalid JSON response from control socket after write error ({write_err}): {exc}"
            ) from write_err
        raise ControlSocketError(f"Invalid JSON response from control socket: {exc}") from exc
    if not isinstance(parsed, dict):
        if write_err is not None:
            raise ControlSocketError(
                f"Control socket response must be a JSON object (write error: {write_err})."
            ) from write_err
        raise ControlSocketError("Control socket response must be a JSON object.")
    # After a write failure the command was not reliably delivered; only an explicit JSON denial
    # (`"ok": false`, strictly boolean) may be returned instead of surfacing the write error.
    if write_err is not None and parsed.get("ok") is not False:
        raise ControlSocketError(
            f"Failed to communicate with {socket_path}: {write_err}"
        ) from write_err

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
