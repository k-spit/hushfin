"""Pure-stdlib Wayland clipboard adapter (`wl-copy`) with redaction and optional notifications."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hushfin.interfaces import Redactor
from hushfin.security.redaction import HushfinRedactor

_MAX_STDERR_BYTES = 4096


class ClipboardError(RuntimeError):
    """Raised when copying text to the Wayland clipboard fails closed."""


@dataclass(frozen=True, slots=True)
class ClipboardCopyResult:
    """Outcome of a dictation clipboard copy operation."""

    copied_text: str
    redacted: bool
    match_count: int
    rule_ids: tuple[str, ...] = ()
    char_count: int = 0
    notified: bool = False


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
    """Wayland clipboard adapter invoking `wl-copy` via stdin bytes only (never argv/shell)."""

    def __init__(
        self,
        *,
        redactor: Redactor | None = None,
        redact_dictation: bool = True,
        desktop_notifications: bool = False,
        timeout: float = 5.0,
        wl_copy_binary: str | None = None,
        notify_send_binary: str | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        runner: ClipboardRunner | None = None,
    ) -> None:
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._redact_dictation = bool(redact_dictation)
        self._desktop_notifications = bool(desktop_notifications)
        self._timeout = max(0.2, float(timeout))
        self._wl_copy_binary = wl_copy_binary
        self._notify_send_binary = notify_send_binary
        self._which = which_fn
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

    def copy_text(self, text: str) -> ClipboardCopyResult:
        """Redact (by default) and copy UTF-8 text to Wayland clipboard via `wl-copy` stdin."""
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

        try:
            proc = self._runner([wl_copy], payload_bytes, self._timeout)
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
