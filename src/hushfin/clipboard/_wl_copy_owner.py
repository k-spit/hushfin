"""Pure-stdlib Linux child-subreaper ownership monitor for plain UTF-8 `wl-copy`.

Why this exists on GNOME 46 Mutter (which lacks `zwlr_data_control_manager_v1`):
- `wl-copy --foreground` omits `daemonize()` and exposes no readiness signal for when
  `wl_data_device_set_selection()` has completed.
- Normal `wl-copy` exits `0` strictly AFTER selection ownership is established and forks a
  selection-serving child that exits immediately when Mutter fires `wl_data_source.cancelled`
  (any other copy — plain, identical text, rich HTML, image, clear, or clipboard manager).
- Running `wl-copy` inside this isolated `PR_SET_CHILD_SUBREAPER` helper captures BOTH:
  1. Exact readiness when the `wl-copy` parent exits `0`.
  2. Zero-focus-stealing live ownership via an inherited `alive` pipe FD (`alive_fd`) kept open
     exclusively while the reparented `wl-copy` daemon remains alive (`wl-copy` is spawned with
     `close_fds=True` so it never inherits `alive_fd`).
- On `SIGTERM` (turn finished / detached), this monitor exits via `os._exit(0)` WITHOUT killing
  the `start_new_session=True` `wl-copy` daemon so manual `Ctrl+V` continues working.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PR_SET_CHILD_SUBREAPER = 36
PLAIN_UTF8_MIME_TYPE = "text/plain;charset=utf-8"
_MAX_STDERR_BYTES = 4096


def _enable_child_subreaper() -> bool:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = int(libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0))
        return rc == 0
    except OSError:
        return False


def _find_alive_reparented_children() -> list[int]:
    pid = os.getpid()
    children_file = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        raw = children_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    alive: list[int] = []
    for token in raw.split():
        if not token.isdigit():
            continue
        child_pid = int(token)
        try:
            waited_pid, _status = os.waitpid(child_pid, os.WNOHANG)
            if waited_pid == 0:
                alive.append(child_pid)
        except ChildProcessError:
            continue
    return alive


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _close_fd_quiet(fd: int | None) -> None:
    if fd is None or fd < 0:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hushfin-wl-copy-owner")
    parser.add_argument("--wl-copy", required=True, help="Path to wl-copy binary.")
    parser.add_argument("--timeout", type=float, default=5.0, help="Readiness timeout in seconds.")
    parser.add_argument(
        "--alive-fd",
        type=int,
        default=-1,
        help="Inherited pipe write FD kept open exclusively while selection ownership is live.",
    )
    args = parser.parse_args(argv)
    alive_fd: int | None = int(args.alive_fd) if int(args.alive_fd) >= 0 else None

    if not _enable_child_subreaper():
        _close_fd_quiet(alive_fd)
        _emit({"ok": False, "reason": "subreaper_unavailable", "stderr": ""})
        return 1

    payload_bytes = sys.stdin.buffer.read()
    timeout_s = max(0.2, float(args.timeout))

    stderr_text = ""
    returncode = 1
    with tempfile.TemporaryFile() as err_file:
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                [args.wl_copy, "--type", PLAIN_UTF8_MIME_TYPE],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                close_fds=True,
                start_new_session=True,
            )
            assert proc.stdin is not None
            try:
                proc.stdin.write(payload_bytes)
                proc.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            returncode = int(proc.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.3)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                        proc.wait(timeout=0.3)
                    except (OSError, subprocess.SubprocessError):
                        pass
            _close_fd_quiet(alive_fd)
            _emit({"ok": False, "reason": "timeout", "stderr": ""})
            return 1
        except OSError as exc:
            _close_fd_quiet(alive_fd)
            _emit({"ok": False, "reason": "exec_error", "stderr": str(exc)})
            return 1

        if returncode != 0:
            err_file.seek(0)
            stderr_text = err_file.read(_MAX_STDERR_BYTES).decode("utf-8", errors="replace").strip()

    if returncode != 0:
        _close_fd_quiet(alive_fd)
        _emit(
            {
                "ok": False,
                "reason": "exit_nonzero",
                "returncode": returncode,
                "stderr": stderr_text,
            }
        )
        return 1

    # Reap any already-exited reparented child and verify an alive selection-serving daemon exists.
    alive_kids = _find_alive_reparented_children()
    if not alive_kids:
        _close_fd_quiet(alive_fd)
        _emit({"ok": True, "owned": False})
        return 0

    # Detach cleanly on SIGTERM without killing `wl-copy`, preserving manual Ctrl+V fallback.
    def _detach(_signum: int, _frame: Any) -> None:
        _close_fd_quiet(alive_fd)
        os._exit(0)

    signal.signal(signal.SIGTERM, _detach)
    signal.signal(signal.SIGINT, _detach)

    _emit({"ok": True, "owned": True, "owner_pid": alive_kids[0]})

    # Block passively until reparented wl-copy daemon children exit (`wl_data_source.cancelled`).
    try:
        for kid in alive_kids:
            try:
                os.waitpid(kid, 0)
            except ChildProcessError:
                continue
    finally:
        _close_fd_quiet(alive_fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
