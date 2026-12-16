"""Pure-stdlib Wayland clipboard adapter (`wl-copy`) with explicit UTF-8 MIME and ownership."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from hushfin.interfaces import Redactor
from hushfin.security.redaction import HushfinRedactor

PLAIN_UTF8_MIME_TYPE = "text/plain;charset=utf-8"
_MAX_STDERR_BYTES = 4096
_WL_COPY_OWNER_SCRIPT = Path(__file__).with_name("_wl_copy_owner.py")


class ClipboardError(RuntimeError):
    """Raised when copying text to the Wayland clipboard fails closed."""


class ClipboardOwnershipHandle:
    """Non-focus-stealing live ownership handle bound to a single turn's `wl-copy` selection.

    Backed by a kernel pipe whose write-end is held exclusively by `_wl_copy_owner.py` while its
    reparented `wl-copy` selection-serving daemon remains alive. The instant Mutter cancels our
    selection (any other copy, rich HTML takeover, same-text copy, clear, or clipboard manager),
    `wl-copy` exits -> `_wl_copy_owner.py` closes the write-end -> `select()` sees EOF immediately.
    """

    __slots__ = ("_lock", "_proc", "_alive_r_fd", "_lost", "_detached", "_static_owned")

    def __init__(
        self,
        *,
        proc: subprocess.Popen[bytes] | None = None,
        alive_r_fd: int | None = None,
        static_owned: bool | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._proc = proc
        self._alive_r_fd = alive_r_fd
        self._lost = False
        self._detached = False
        self._static_owned = static_owned

    @classmethod
    def lost(cls) -> ClipboardOwnershipHandle:
        """Create an already-lost ownership handle (fails closed on automatic paste)."""
        return cls(static_owned=False)

    @classmethod
    def from_pipe_fd(
        cls,
        alive_r_fd: int,
        *,
        proc: subprocess.Popen[bytes] | None = None,
    ) -> ClipboardOwnershipHandle:
        """Create an ownership handle backed by an explicit pipe read FD."""
        return cls(proc=proc, alive_r_fd=alive_r_fd)

    def is_owned(self) -> bool:
        """Return True iff this turn's selection owner is still actively serving the clipboard."""
        with self._lock:
            if self._detached or self._lost:
                return False
            if self._static_owned is not None:
                return self._static_owned
            fd = self._alive_r_fd
            if fd is None:
                return False
            try:
                readable, _, _ = select.select([fd], [], [], 0.0)
            except (OSError, ValueError):
                self._lost = True
                return False
            if readable:
                self._lost = True
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.wait(timeout=0.05)
                    except (OSError, subprocess.SubprocessError):
                        pass
                return False
            return True

    def ownership_fd(self) -> int | None:
        """Return the inheritable pipe read FD while still owned, or None if lost/unavailable."""
        if not self.is_owned():
            return None
        with self._lock:
            return self._alive_r_fd

    def detach(self) -> None:
        """Stop monitoring ownership and close local FDs WITHOUT killing `wl-copy`."""
        with self._lock:
            if self._detached:
                return
            self._detached = True
            fd = self._alive_r_fd
            self._alive_r_fd = None
            proc = self._proc
            self._proc = None

        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.25)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                        proc.wait(timeout=0.2)
                    except (OSError, subprocess.SubprocessError):
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass


@dataclass(frozen=True, slots=True)
class ClipboardCopyResult:
    """Outcome of a dictation clipboard copy operation."""

    copied_text: str
    redacted: bool
    match_count: int
    rule_ids: tuple[str, ...] = ()
    char_count: int = 0
    notified: bool = False
    mime_type: str = PLAIN_UTF8_MIME_TYPE
    ownership: ClipboardOwnershipHandle | None = None


@runtime_checkable
class ClipboardAdapter(Protocol):
    """Protocol for dictation clipboard sinks."""

    def copy_text(self, text: str) -> ClipboardCopyResult:
        """Copy dictated text to the clipboard, applying configured redaction."""
        ...


ClipboardRunner = Callable[
    [list[str], bytes | None, float],
    subprocess.CompletedProcess[bytes],
]


def _default_clipboard_runner(
    args: list[str],
    stdin_bytes: bytes | None,
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    # Redirect stdout to DEVNULL and stderr to an unlinked private temporary file (never a PIPE)
    # so wl-copy's forked Wayland selection daemon cannot hold an inherited pipe open and block
    # subprocess.run() until timeout, while still capturing bounded stderr on non-zero exit.
    with tempfile.TemporaryFile() as err_file:
        if stdin_bytes is None:
            proc = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                timeout=timeout,
                check=False,
            )
        else:
            proc = subprocess.run(
                args,
                input=stdin_bytes,
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                timeout=timeout,
                check=False,
            )
        stderr_bytes = b""
        if proc.returncode != 0:
            err_file.seek(0)
            stderr_bytes = err_file.read(_MAX_STDERR_BYTES)
    return subprocess.CompletedProcess(
        proc.args,
        proc.returncode,
        stdout=b"",
        stderr=stderr_bytes,
    )


def _read_single_line_bounded(
    fd: int,
    *,
    timeout_s: float,
    max_bytes: int = 8192,
) -> bytes | None:
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        rlist, _, _ = select.select([fd], [], [], min(0.05, remaining))
        if not rlist:
            continue
        chunk = os.read(fd, max(1, min(4096, max_bytes - len(buf))))
        if not chunk:
            return bytes(buf)
        nl = chunk.find(b"\n")
        if nl != -1:
            buf.extend(chunk[:nl])
            return bytes(buf)
        buf.extend(chunk)
        if len(buf) >= max_bytes:
            return bytes(buf)


def is_wl_copy_available(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Return True if `wl-copy` is available in PATH."""
    return which_fn("wl-copy") is not None


def is_notify_send_available(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Return True if `notify-send` is available in PATH."""
    return which_fn("notify-send") is not None


def _safe_notification_summary(text: str, redactor: Redactor) -> str:
    """Build a short, always-redacted single-line summary safe for desktop notifications."""
    redacted = redactor.redact_text(text).text
    compact = " ".join(redacted.split())
    if not compact:
        return "Copied empty text to clipboard."
    if len(compact) > 96:
        compact = compact[:93].rstrip() + "..."
    return f"Copied to clipboard ({len(text)} chars): {compact}"


class WaylandClipboard:
    """Wayland clipboard adapter invoking `wl-copy --type text/plain;charset=utf-8` via stdin."""

    def __init__(
        self,
        *,
        redactor: Redactor | None = None,
        redact_dictation: bool = True,
        desktop_notifications: bool = False,
        track_ownership: bool = False,
        timeout: float = 5.0,
        wl_copy_binary: str | None = None,
        notify_send_binary: str | None = None,
        owner_script: Path | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        runner: ClipboardRunner | None = None,
    ) -> None:
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._redact_dictation = bool(redact_dictation)
        self._desktop_notifications = bool(desktop_notifications)
        self._track_ownership = bool(track_ownership)
        self._timeout = max(0.2, float(timeout))
        self._wl_copy_binary = wl_copy_binary
        self._notify_send_binary = notify_send_binary
        self._owner_script = owner_script if owner_script is not None else _WL_COPY_OWNER_SCRIPT
        self._which = which_fn
        self._custom_runner = runner
        self._runner = runner if runner is not None else _default_clipboard_runner

    def _resolve_wl_copy(self) -> str:
        if self._wl_copy_binary:
            return self._wl_copy_binary
        found = self._which("wl-copy")
        if not found:
            raise ClipboardError(
                "`wl-copy` binary not found in PATH; install `wl-clipboard` for dictation mode."
            )
        return found

    def _resolve_notify_send(self) -> str | None:
        if self._notify_send_binary:
            return self._notify_send_binary
        return self._which("notify-send")

    def _send_notification(self, copied_text: str) -> bool:
        if not self._desktop_notifications:
            return False
        notify_bin = self._resolve_notify_send()
        if not notify_bin:
            return False
        summary = _safe_notification_summary(copied_text, self._redactor)
        cmd = [
            notify_bin,
            "--app-name=Hushfin",
            "--",
            "Hushfin Dictation",
            summary,
        ]
        try:
            proc = self._runner(cmd, None, min(2.0, self._timeout))
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    def _copy_with_tracked_ownership(
        self,
        wl_copy: str,
        payload_bytes: bytes,
    ) -> ClipboardOwnershipHandle:
        if not self._owner_script.is_file():
            raise ClipboardError("Clipboard ownership helper script is missing.")
        alive_r, alive_w = os.pipe()
        proc: subprocess.Popen[bytes] | None = None
        handed_off = False
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(self._owner_script),
                    "--wl-copy",
                    wl_copy,
                    "--timeout",
                    f"{self._timeout:.2f}",
                    "--alive-fd",
                    str(alive_w),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                pass_fds=(alive_w,),
            )
        except OSError as exc:
            os.close(alive_r)
            os.close(alive_w)
            safe_exc = self._redactor.redact_text(str(exc)).text
            raise ClipboardError(
                f"Failed executing clipboard ownership monitor: {safe_exc}"
            ) from exc

        # Close write-end in parent immediately so EOF reflects child lifetime exclusively.
        os.close(alive_w)
        try:
            assert proc.stdin is not None and proc.stdout is not None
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

            raw_line = _read_single_line_bounded(
                proc.stdout.fileno(),
                timeout_s=self._timeout + 0.5,
            )
            if raw_line is None:
                raise ClipboardError(
                    f"`wl-copy` timed out after {self._timeout:.1f}s while updating clipboard."
                )
            text_line = raw_line.decode("utf-8", errors="replace").strip()
            if not text_line:
                raise ClipboardError("`wl-copy` ownership monitor exited without readiness status.")
            try:
                parsed = json.loads(text_line)
            except json.JSONDecodeError as exc:
                raise ClipboardError("`wl-copy` ownership monitor returned invalid JSON.") from exc
            if not isinstance(parsed, dict):
                raise ClipboardError("`wl-copy` ownership monitor returned unexpected payload.")

            if not parsed.get("ok", False):
                reason = str(parsed.get("reason", "error"))
                if reason == "timeout":
                    raise ClipboardError(
                        f"`wl-copy` timed out after {self._timeout:.1f}s while updating clipboard."
                    )
                safe_err = self._redactor.redact_text(str(parsed.get("stderr", "")).strip()).text
                rc = parsed.get("returncode")
                if rc is not None:
                    detail = f": {safe_err}" if safe_err else ""
                    raise ClipboardError(f"`wl-copy` exited with status {rc}{detail}")
                detail = f": {safe_err}" if safe_err else ""
                raise ClipboardError(f"Failed executing `wl-copy` ({reason}){detail}")

            if not parsed.get("owned", False):
                # Copy succeeded, but ownership was already taken over (e.g. clipboard manager).
                return ClipboardOwnershipHandle.lost()

            handed_off = True
            return ClipboardOwnershipHandle.from_pipe_fd(alive_r, proc=proc)
        finally:
            if not handed_off:
                try:
                    os.close(alive_r)
                except OSError:
                    pass
                if proc is not None:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=0.25)
                        except (OSError, subprocess.SubprocessError):
                            try:
                                proc.kill()
                                proc.wait(timeout=0.2)
                            except (OSError, subprocess.SubprocessError):
                                pass
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass

    def copy_text(self, text: str) -> ClipboardCopyResult:
        """Redact (by default) and copy plain UTF-8 text via `wl-copy` stdin."""
        if self._redact_dictation:
            red_res = self._redactor.redact_text(text)
            payload_text = red_res.text
            was_redacted = red_res.redacted
            match_count = red_res.match_count
            rule_ids = red_res.rule_ids
        else:
            payload_text = text
            was_redacted = False
            match_count = 0
            rule_ids = ()

        wl_copy = self._resolve_wl_copy()
        payload_bytes = payload_text.encode("utf-8")
        ownership: ClipboardOwnershipHandle | None = None

        if self._track_ownership and self._custom_runner is None:
            ownership = self._copy_with_tracked_ownership(wl_copy, payload_bytes)
        else:
            cmd = [wl_copy, "--type", PLAIN_UTF8_MIME_TYPE]
            try:
                proc = self._runner(cmd, payload_bytes, self._timeout)
            except subprocess.TimeoutExpired as exc:
                raise ClipboardError(
                    f"`wl-copy` timed out after {self._timeout:.1f}s while updating clipboard."
                ) from exc
            except (OSError, subprocess.SubprocessError) as exc:
                safe_exc = self._redactor.redact_text(str(exc)).text
                raise ClipboardError(f"Failed executing `wl-copy`: {safe_exc}") from exc

            if proc.returncode != 0:
                raw_stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                safe_stderr = self._redactor.redact_text(raw_stderr).text
                detail = f": {safe_stderr}" if safe_stderr else ""
                raise ClipboardError(f"`wl-copy` exited with status {proc.returncode}{detail}")

        notified = self._send_notification(payload_text)
        return ClipboardCopyResult(
            copied_text=payload_text,
            redacted=was_redacted,
            match_count=match_count,
            rule_ids=rule_ids,
            char_count=len(payload_text),
            notified=notified,
            mime_type=PLAIN_UTF8_MIME_TYPE,
            ownership=ownership,
        )


class DryRunClipboard:
    """In-memory clipboard double for `--dry-run` daemon and automated tests."""

    def __init__(
        self,
        *,
        redactor: Redactor | None = None,
        redact_dictation: bool = True,
    ) -> None:
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._redact_dictation = bool(redact_dictation)
        self.history: list[ClipboardCopyResult] = []

    @property
    def last_text(self) -> str | None:
        return self.history[-1].copied_text if self.history else None

    def copy_text(self, text: str) -> ClipboardCopyResult:
        if self._redact_dictation:
            red_res = self._redactor.redact_text(text)
            result = ClipboardCopyResult(
                copied_text=red_res.text,
                redacted=red_res.redacted,
                match_count=red_res.match_count,
                rule_ids=red_res.rule_ids,
                char_count=len(red_res.text),
                notified=False,
            )
        else:
            result = ClipboardCopyResult(
                copied_text=text,
                redacted=False,
                match_count=0,
                rule_ids=(),
                char_count=len(text),
                notified=False,
            )
        self.history.append(result)
        return result
