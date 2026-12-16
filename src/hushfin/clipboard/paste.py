"""Safe focus-pinned dictation paste policy and AT-SPI EditableText backend.

Design invariants:
- Never synthesizes generic keyboard input (`Ctrl+V`, `Enter`, XTest, uinput, etc.).
- Never requests or grants new desktop input-control privileges.
- Prioritizes the focused Orca Chat composer (`orca-ide`), and rejects terminals, password
  managers/fields, code editors, search/URL bars, and non-chat controls fail-closed.
- Pins the intended focused target when dictation finishes and re-verifies identity before pasting.
- Never logs or surfaces transcript text in status, error messages, or audit metadata.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from hushfin.clipboard.wayland import ClipboardOwnershipHandle
from hushfin.interfaces import Redactor
from hushfin.security.redaction import HushfinRedactor

PasteStatus = Literal["pasted", "skipped", "failed", "disabled"]

_WORKER_SCRIPT = Path(__file__).with_name("_atspi_worker.py")
_MAX_STDERR_BYTES = 2048

_BLOCKED_PASSWORD_APPS: frozenset[str] = frozenset(
    {
        "keepassxc",
        "org.keepassxc.keepassxc",
        "1password",
        "bitwarden",
        "dashlane",
        "lastpass",
        "nordpass",
        "proton pass",
        "proton-pass",
        "gnome-keyring",
        "gcr-prompter",
        "seahorse",
        "polkit-gnome-authentication-agent-1",
        "polkit",
        "pinentry",
        "pinentry-gnome3",
        "pinentry-gtk-2",
    }
)

_BLOCKED_TERMINAL_APPS: frozenset[str] = frozenset(
    {
        "gnome-terminal",
        "gnome-terminal-server",
        "konsole",
        "alacritty",
        "kitty",
        "wezterm",
        "wezterm-gui",
        "tilix",
        "terminator",
        "xterm",
        "uxterm",
        "urxvt",
        "foot",
        "ghostty",
        "ptyxis",
        "xfce4-terminal",
        "mate-terminal",
        "lxterminal",
        "st",
        "sakura",
    }
)

_KNOWN_CHAT_APPS: frozenset[str] = frozenset(
    {
        "chat-on-steroids",
        "discord",
        "slack",
        "element",
        "signal",
        "telegram-desktop",
        "hushfin-scratch-chat",
    }
)

_EDITABLE_TEXT_ROLES: frozenset[str] = frozenset(
    {
        "entry",
        "text",
        "paragraph",
        "document web",
    }
)

_PASSWORD_ROLES: frozenset[str] = frozenset({"password text", "password-text"})
_CODE_EDITOR_CLASS_MARKERS: frozenset[str] = frozenset(
    {
        "monaco-editor",
        "monaco-mouse-cursor-text",
        "cm-content",
        "cm-editor",
        "ace_text-input",
        "ace_editor",
        "view-lines",
    }
)
_DISALLOWED_INPUT_TYPES: frozenset[str] = frozenset(
    {"password", "search", "url", "email", "number", "tel"}
)
_DISALLOWED_XML_ROLES: frozenset[str] = frozenset({"searchbox", "combobox"})


@dataclass(frozen=True, slots=True)
class TargetSnapshot:
    """Sanitized AT-SPI structural snapshot of the currently focused desktop control.

    Never stores raw draft/field contents or window titles — only structural metadata and
    short hashes for focus-pin comparison.
    """

    app_name: str
    app_pid: int
    toolkit: str = ""
    window_index: int = 0
    window_active: bool = False
    title_hash: str = ""
    focused_found: bool = True
    node_path: tuple[int, ...] = ()
    role: str = ""
    states: tuple[str, ...] = ()
    interfaces: tuple[str, ...] = ()
    tag: str = ""
    xml_roles: str = ""
    css_class_tokens: tuple[str, ...] = ()
    normalized_class_tokens: tuple[str, ...] = ()
    element_id: str = ""
    input_type: str = ""
    ancestor_roles: tuple[str, ...] = ()
    ancestor_class_tokens: tuple[str, ...] = ()
    name_hash: str = ""
    name_hints: Mapping[str, bool] = field(default_factory=dict)
    has_editable_text_iface: bool = False

    def to_pin_dict(self) -> dict[str, Any]:
        """Serialize minimal structural identity sent back to the local AT-SPI worker."""
        return {
            "app_name": self.app_name,
            "app_pid": self.app_pid,
            "window_index": self.window_index,
            "window_active": self.window_active,
            "title_hash": self.title_hash,
            "node_path": list(self.node_path),
            "role": self.role,
            "tag": self.tag,
            "xml_roles": self.xml_roles,
            "element_id": self.element_id,
            "input_type": self.input_type,
            "normalized_class_tokens": list(self.normalized_class_tokens),
            "name_hash": self.name_hash,
        }

    @classmethod
    def from_worker_dict(cls, raw: Mapping[str, Any]) -> TargetSnapshot:
        """Build a TargetSnapshot from validated AT-SPI worker JSON output."""
        hints_raw = raw.get("name_hints")
        hints: dict[str, bool] = {}
        if isinstance(hints_raw, Mapping):
            for key, value in hints_raw.items():
                if isinstance(key, str):
                    hints[key] = bool(value)

        def _str_tuple(field_name: str) -> tuple[str, ...]:
            val = raw.get(field_name)
            if isinstance(val, list):
                return tuple(str(item) for item in val if isinstance(item, str))
            return ()

        path_raw = raw.get("node_path")
        node_path = (
            tuple(int(item) for item in path_raw if isinstance(item, int))
            if isinstance(path_raw, list)
            else ()
        )

        return cls(
            app_name=str(raw.get("app_name", "")).strip(),
            app_pid=int(raw.get("app_pid", -1)) if isinstance(raw.get("app_pid"), int) else -1,
            toolkit=str(raw.get("toolkit", "")).strip(),
            window_index=(
                int(raw.get("window_index", 0))
                if isinstance(raw.get("window_index"), int)
                else 0
            ),
            window_active=bool(raw.get("window_active", False)),
            title_hash=str(raw.get("title_hash", "")),
            focused_found=bool(raw.get("focused_found", False)),
            node_path=node_path,
            role=str(raw.get("role", "")).strip().lower(),
            states=_str_tuple("states"),
            interfaces=_str_tuple("interfaces"),
            tag=str(raw.get("tag", "")).strip().lower(),
            xml_roles=str(raw.get("xml_roles", "")).strip().lower(),
            css_class_tokens=_str_tuple("css_class_tokens"),
            normalized_class_tokens=_str_tuple("normalized_class_tokens"),
            element_id=str(raw.get("element_id", "")).strip(),
            input_type=str(raw.get("input_type", "")).strip().lower(),
            ancestor_roles=_str_tuple("ancestor_roles"),
            ancestor_class_tokens=_str_tuple("ancestor_class_tokens"),
            name_hash=str(raw.get("name_hash", "")),
            name_hints=hints,
            has_editable_text_iface=bool(raw.get("has_editable_text_iface", False)),
        )


@dataclass(frozen=True, slots=True)
class TargetClassification:
    """Result of fail-closed target eligibility classification."""

    eligible: bool
    reason: str
    target_kind: str = ""
    priority: int = 99


def classify_paste_target(snapshot: TargetSnapshot | None) -> TargetClassification:
    """Classify whether an AT-SPI focused snapshot is an eligible chat composer target.

    Priority 1: Focused Orca Chat composer (`orca-ide`).
    Priority 2: Focused editable chat composer in a supported chat/scratch surface.
    All terminals, password managers/fields, code editors, search bars, and generic non-chat
    controls are rejected fail-closed.
    """
    if snapshot is None or not snapshot.app_name:
        return TargetClassification(eligible=False, reason="target_unavailable")
    if not snapshot.window_active:
        return TargetClassification(eligible=False, reason="window_not_active")

    app_low = snapshot.app_name.strip().lower()
    if app_low in _BLOCKED_PASSWORD_APPS or any(
        frag in app_low for frag in ("keepass", "1password", "bitwarden", "polkit", "keyring")
    ):
        return TargetClassification(eligible=False, reason="blocked_password_app")

    if app_low in _BLOCKED_TERMINAL_APPS or (
        "terminal" in app_low and app_low != "orca-ide"
    ):
        return TargetClassification(eligible=False, reason="blocked_terminal_control")

    if not snapshot.focused_found:
        return TargetClassification(eligible=False, reason="target_unavailable")

    states = set(snapshot.states)
    role = snapshot.role.strip().lower()
    all_classes = set(snapshot.css_class_tokens) | set(snapshot.ancestor_class_tokens)
    el_id_low = snapshot.element_id.lower()
    hints = snapshot.name_hints

    # Reject password/protected fields unconditionally in every app.
    if (
        role in _PASSWORD_ROLES
        or "protected" in states
        or snapshot.input_type == "password"
        or bool(hints.get("password_label"))
        or any(tok in el_id_low for tok in ("password", "passwort", "passphrase"))
        or any(
            any(frag in cls for frag in ("password", "passwort", "passphrase"))
            for cls in snapshot.css_class_tokens
        )
    ):
        return TargetClassification(eligible=False, reason="blocked_password_control")

    # Reject terminal controls unconditionally, including embedded xterm panes inside orca-ide.
    if (
        role == "terminal"
        or "terminal" in snapshot.ancestor_roles
        or bool(hints.get("terminal_label"))
        or any(
            "xterm" in cls or cls == "terminal" or "vte" in cls
            for cls in all_classes
        )
        or "xterm" in el_id_low
        or "terminal" in el_id_low
    ):
        return TargetClassification(eligible=False, reason="blocked_terminal_control")

    # Must be an active, focused, editable, visible, enabled text control.
    required_states = {"focused", "editable", "sensitive", "showing", "visible"}
    if not required_states.issubset(states) or role not in _EDITABLE_TEXT_ROLES:
        return TargetClassification(eligible=False, reason="target_not_editable")

    # Reject code editors and search/URL/combo fields.
    if any(marker in all_classes for marker in _CODE_EDITOR_CLASS_MARKERS):
        return TargetClassification(eligible=False, reason="blocked_non_chat_control")
    if (
        snapshot.input_type in _DISALLOWED_INPUT_TYPES
        or snapshot.xml_roles in _DISALLOWED_XML_ROLES
        or bool(hints.get("search_label"))
    ):
        return TargetClassification(eligible=False, reason="blocked_non_chat_control")

    # Priority 1: Focused Orca Chat composer inside `orca-ide`.
    if app_low == "orca-ide":
        is_prosemirror = "prosemirror" in all_classes or "tiptap" in all_classes
        is_multiline_textbox = snapshot.xml_roles == "textbox" and "multi-line" in states
        has_chat_marker = (
            bool(hints.get("chat_label"))
            or any("composer" in cls or "chat" in cls for cls in all_classes)
            or "composer" in el_id_low
            or "chat" in el_id_low
        )
        if is_prosemirror or is_multiline_textbox or has_chat_marker:
            return TargetClassification(
                eligible=True,
                reason="ok",
                target_kind="orca_chat_composer",
                priority=1,
            )
        return TargetClassification(eligible=False, reason="blocked_non_chat_control")

    # Priority 2: Supported local chat app or explicitly identified chat composer (incl. scratch).
    has_explicit_chat_label = bool(hints.get("chat_label"))
    has_chat_class = any("composer" in cls or "chat-input" in cls for cls in all_classes)
    is_known_chat_app = app_low in _KNOWN_CHAT_APPS
    if has_explicit_chat_label or (
        is_known_chat_app
        and (
            "multi-line" in states
            or snapshot.xml_roles == "textbox"
            or has_chat_class
            or bool(hints.get("chat_window"))
        )
    ):
        return TargetClassification(
            eligible=True,
            reason="ok",
            target_kind="chat_composer",
            priority=2,
        )

    return TargetClassification(eligible=False, reason="blocked_non_chat_control")


def targets_match(pinned: TargetSnapshot, current: TargetSnapshot | None) -> bool:
    """Return True only if `current` is the exact same still-focused eligible target as `pinned`."""
    if current is None or not current.focused_found or not current.window_active:
        return False
    if not classify_paste_target(current).eligible:
        return False
    return (
        pinned.app_name.lower() == current.app_name.lower()
        and pinned.app_pid == current.app_pid
        and pinned.window_index == current.window_index
        and pinned.title_hash == current.title_hash
        and pinned.node_path == current.node_path
        and pinned.role == current.role
        and pinned.tag == current.tag
        and pinned.xml_roles == current.xml_roles
        and pinned.element_id == current.element_id
        and pinned.input_type == current.input_type
        and pinned.normalized_class_tokens == current.normalized_class_tokens
        and pinned.name_hash == current.name_hash
    )


class PinnedPasteTarget:
    """Single-use pinned target token captured when dictation finishes."""

    __slots__ = ("snapshot", "target_kind", "priority", "_lock", "_consumed")

    def __init__(
        self,
        snapshot: TargetSnapshot,
        *,
        target_kind: str,
        priority: int,
    ) -> None:
        self.snapshot = snapshot
        self.target_kind = target_kind
        self.priority = priority
        self._lock = threading.Lock()
        self._consumed = False

    @property
    def consumed(self) -> bool:
        with self._lock:
            return self._consumed

    def consume(self) -> bool:
        """Atomically mark this pin as consumed; returns False on any duplicate attempt."""
        with self._lock:
            if self._consumed:
                return False
            self._consumed = True
            return True


@dataclass(frozen=True, slots=True)
class PinResult:
    """Outcome of pinning the focused control when dictation stops."""

    pinned: PinnedPasteTarget | None
    reason: str
    target_app: str = ""
    target_role: str = ""
    target_kind: str = ""
    supports_editable_text: bool = False
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PasteResult:
    """Outcome of a single dictation paste attempt (metadata only; never contains transcript)."""

    status: PasteStatus
    reason: str
    backend: str = "none"
    target_app: str = ""
    target_role: str = ""
    target_kind: str = ""
    verified: bool = False
    replaced_selection: bool = False
    detail: str = ""

    def to_status_dict(self) -> dict[str, Any]:
        """Serialize strictly transcript-free paste metadata for STATUS and audit logs."""
        payload: dict[str, Any] = {
            "status": self.status,
            "reason": self.reason,
            "backend": self.backend,
            "target_app": self.target_app,
            "target_role": self.target_role,
            "target_kind": self.target_kind,
            "verified": self.verified,
            "replaced_selection": self.replaced_selection,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


@runtime_checkable
class DictationPaster(Protocol):
    """Protocol for focus-pinned dictation pasting."""

    def pin_focused_target(
        self,
        *,
        cancel_event: threading.Event | None = None,
    ) -> PinResult:
        """Capture and validate the currently focused editable chat target."""
        ...

    def paste_pinned_target(
        self,
        target: PinnedPasteTarget,
        text: str,
        *,
        clipboard_ownership: ClipboardOwnershipHandle | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        """Re-verify the pinned target and insert `text` exactly once if valid."""
        ...


@runtime_checkable
class PortalCtrlVBackend(Protocol):
    """Protocol for an opt-in pre-enrolled GNOME Wayland RemoteDesktop Ctrl+V backend."""

    def paste_ctrl_v(
        self,
        target: PinnedPasteTarget,
        *,
        ownership: ClipboardOwnershipHandle | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        """Re-verify pinned Orca chat focus + active selection ownership and send Ctrl+V once."""
        ...


WorkerRunner = Callable[
    [list[str], bytes, float],
    subprocess.CompletedProcess[bytes],
]


class WorkerCancelledError(RuntimeError):
    """Raised internally when a cancellable worker subprocess is aborted by cancel_event."""

    def __init__(self, stdout: bytes = b"") -> None:
        super().__init__("worker cancelled")
        self.stdout = stdout


def _default_worker_runner(
    args: list[str],
    stdin_bytes: bytes,
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    return run_cancellable_worker(args, stdin_bytes, timeout)


def run_cancellable_worker(
    args: list[str],
    stdin_bytes: bytes,
    timeout: float,
    *,
    cancel_event: threading.Event | None = None,
    pass_fds: tuple[int, ...] = (),
    grace_s: float = 0.35,
) -> subprocess.CompletedProcess[bytes]:
    """Run a helper subprocess with polling cancellation (SIGTERM -> orderly cleanup -> SIGKILL)."""
    if cancel_event is not None and cancel_event.is_set():
        raise WorkerCancelledError()

    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=pass_fds,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _feed_stdin() -> None:
        assert proc.stdin is not None
        try:
            if stdin_bytes:
                proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _read_pipe(stream: Any, target: list[bytes], limit: int) -> None:
        total = 0
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if total < limit:
                    keep = chunk[: limit - total]
                    target.append(keep)
                    total += len(keep)
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_in = threading.Thread(target=_feed_stdin, daemon=True)
    t_out = threading.Thread(target=_read_pipe, args=(proc.stdout, out_chunks, 262144), daemon=True)
    t_err = threading.Thread(target=_read_pipe, args=(proc.stderr, err_chunks, 16384), daemon=True)
    t_in.start()
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + max(0.05, float(timeout))
    cancelled = False
    timed_out = False
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            time.sleep(0.01)

        if cancelled or timed_out:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=max(0.05, float(grace_s)))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        t_in.join(timeout=0.2)
        t_out.join(timeout=0.3)
        t_err.join(timeout=0.3)

    stdout_data = b"".join(out_chunks)
    stderr_data = b"".join(err_chunks)
    if cancelled:
        raise WorkerCancelledError(stdout=stdout_data)
    if timed_out:
        raise subprocess.TimeoutExpired(
            cmd=args, timeout=timeout, output=stdout_data, stderr=stderr_data
        )
    return subprocess.CompletedProcess(
        args,
        int(proc.returncode if proc.returncode is not None else 1),
        stdout=stdout_data,
        stderr=stderr_data,
    )


def resolve_atspi_python(
    *,
    configured_python: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    runner: WorkerRunner = _default_worker_runner,
) -> str | None:
    """Locate a Python interpreter capable of importing `gi.repository.Atspi`."""
    candidates: list[str] = []
    if configured_python and configured_python.strip():
        candidates.append(configured_python.strip())
    else:
        for candidate in (sys.executable, "/usr/bin/python3", which_fn("python3")):
            if candidate and candidate not in candidates:
                candidates.append(candidate)

    probe_code = (
        "import importlib, sys; "
        "gi = importlib.import_module('gi'); "
        "gi.require_version('Atspi', '2.0'); "
        "importlib.import_module('gi.repository.Atspi'); "
        "sys.stdout.write('ok')"
    )
    for python_bin in candidates:
        if not Path(python_bin).exists():
            continue
        try:
            proc = runner([python_bin, "-c", probe_code], b"", 1.5)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip() == b"ok":
            return python_bin
    return None


def probe_dictate_paste_capabilities(
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    runner: WorkerRunner = _default_worker_runner,
    configured_python: str | None = None,
) -> dict[str, Any]:
    """Non-mutating diagnostic probe of Wayland/AT-SPI paste readiness for `hushfin doctor`."""
    source_env = env if env is not None else os.environ
    session_type = source_env.get("XDG_SESSION_TYPE", "").strip().lower() or (
        "wayland" if source_env.get("WAYLAND_DISPLAY") else "unknown"
    )
    atspi_python = resolve_atspi_python(
        configured_python=configured_python,
        which_fn=which_fn,
        runner=runner,
    )
    atspi_bus_reachable = False
    if atspi_python is not None and _WORKER_SCRIPT.is_file():
        try:
            proc = runner(
                [atspi_python, str(_WORKER_SCRIPT)],
                json.dumps({"action": "probe"}).encode("utf-8"),
                1.5,
            )
            if proc.returncode == 0:
                parsed = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
                atspi_bus_reachable = bool(
                    isinstance(parsed, dict) and parsed.get("atspi_available")
                )
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            atspi_bus_reachable = False

    return {
        "session_type": session_type,
        "atspi_available": atspi_python is not None and atspi_bus_reachable,
        "atspi_python": atspi_python,
        "supported_backend": "atspi_editable_text" if atspi_bus_reachable else "none",
    }


class AtspiDictationPaster:
    """Focus-pinned Wayland dictation paster using isolated AT-SPI inspection & EditableText."""

    def __init__(
        self,
        *,
        redactor: Redactor | None = None,
        portal_backend: PortalCtrlVBackend | None = None,
        python_binary: str | None = None,
        worker_script: Path | None = None,
        pin_timeout_s: float = 1.2,
        paste_timeout_s: float = 2.0,
        which_fn: Callable[[str], str | None] = shutil.which,
        runner: WorkerRunner | None = None,
    ) -> None:
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._portal_backend = portal_backend
        self._configured_python = python_binary
        self._resolved_python: str | None = None
        self._python_checked = False
        self._worker_script = worker_script if worker_script is not None else _WORKER_SCRIPT
        self._pin_timeout_s = max(0.2, float(pin_timeout_s))
        self._paste_timeout_s = max(0.2, float(paste_timeout_s))
        self._which = which_fn
        self._custom_runner = runner
        self._runner: WorkerRunner = runner if runner is not None else _default_worker_runner
        self._lock = threading.Lock()

    def _get_python(self) -> str | None:
        with self._lock:
            if self._python_checked:
                return self._resolved_python
            resolved = resolve_atspi_python(
                configured_python=self._configured_python,
                which_fn=self._which,
                runner=self._runner,
            )
            self._resolved_python = resolved
            self._python_checked = True
            return resolved

    def _run_worker(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:
        if cancel_event is not None and cancel_event.is_set():
            return None, "cancelled", ""
        python_bin = self._get_python()
        if python_bin is None:
            return None, "backend_unavailable", "AT-SPI Python runtime (PyGObject/Atspi) not found."
        if not self._worker_script.is_file():
            return None, "backend_unavailable", "AT-SPI worker script is missing."

        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            if self._custom_runner is not None:
                proc = self._custom_runner(
                    [python_bin, str(self._worker_script)], encoded, timeout_s
                )
            else:
                proc = run_cancellable_worker(
                    [python_bin, str(self._worker_script)],
                    encoded,
                    timeout_s,
                    cancel_event=cancel_event,
                )
        except WorkerCancelledError:
            return None, "cancelled", ""
        except subprocess.TimeoutExpired:
            return None, "timeout", f"AT-SPI worker timed out after {timeout_s:.1f}s."
        except (OSError, subprocess.SubprocessError) as exc:
            safe = self._redactor.redact_text(str(exc)).text
            return None, "process_error", f"Failed executing AT-SPI worker: {safe}"

        if cancel_event is not None and cancel_event.is_set():
            return None, "cancelled", ""

        if proc.returncode != 0:
            raw_err = (proc.stderr or b"")[:_MAX_STDERR_BYTES].decode("utf-8", errors="replace")
            safe_err = self._redactor.redact_text(raw_err.strip()).text
            detail = f"AT-SPI worker exited with status {proc.returncode}"
            if safe_err:
                detail = f"{detail}: {safe_err}"
            return None, "process_error", detail

        raw_out = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        if not raw_out:
            return None, "process_error", "AT-SPI worker returned empty output."
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            return None, "process_error", "AT-SPI worker returned invalid JSON."
        if not isinstance(parsed, dict):
            return None, "process_error", "AT-SPI worker returned unexpected JSON type."
        return parsed, None, None

    def pin_focused_target(
        self,
        *,
        cancel_event: threading.Event | None = None,
    ) -> PinResult:
        """Inspect and pin the currently focused editable chat composer via AT-SPI."""
        data, err_reason, err_detail = self._run_worker(
            {"action": "inspect"},
            timeout_s=self._pin_timeout_s,
            cancel_event=cancel_event,
        )
        if data is None:
            return PinResult(
                pinned=None,
                reason=err_reason or "backend_unavailable",
                detail=err_detail or "",
            )

        if not data.get("ok", False):
            return PinResult(
                pinned=None,
                reason=str(data.get("reason", "backend_unavailable")),
                detail=self._redactor.redact_text(str(data.get("detail", ""))).text,
            )

        raw_snap = data.get("snapshot")
        if not isinstance(raw_snap, Mapping):
            raw_reason = str(data.get("reason", "target_unavailable") or "target_unavailable")
            return PinResult(pinned=None, reason=raw_reason)

        snapshot = TargetSnapshot.from_worker_dict(raw_snap)
        verdict = classify_paste_target(snapshot)
        if not verdict.eligible:
            return PinResult(
                pinned=None,
                reason=verdict.reason,
                target_app=snapshot.app_name,
                target_role=snapshot.role,
                supports_editable_text=snapshot.has_editable_text_iface,
            )

        pinned = PinnedPasteTarget(
            snapshot,
            target_kind=verdict.target_kind,
            priority=verdict.priority,
        )
        return PinResult(
            pinned=pinned,
            reason="pinned",
            target_app=snapshot.app_name,
            target_role=snapshot.role,
            target_kind=verdict.target_kind,
            supports_editable_text=snapshot.has_editable_text_iface,
        )

    def paste_pinned_target(
        self,
        target: PinnedPasteTarget,
        text: str,
        *,
        clipboard_ownership: ClipboardOwnershipHandle | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        """Re-verify the pinned target and insert `text` once via AT-SPI EditableText or portal."""
        snap = target.snapshot
        if cancel_event is not None and cancel_event.is_set():
            return PasteResult(
                status="skipped",
                reason="cancelled",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if not text:
            return PasteResult(
                status="skipped",
                reason="empty_text",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if not target.consume():
            return PasteResult(
                status="skipped",
                reason="duplicate_paste_prevented",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        # If the pinned target does not expose AT-SPI EditableText (e.g. Chromium/Electron
        # contenteditable ProseMirror on Wayland):
        # 1. For a confirmed Orca Chat composer when the opt-in pre-enrolled RemoteDesktop
        #    keyboard portal backend is enabled, pass ONLY this turn's non-focus-stealing
        #    clipboard ownership handle (never transcript text, never `wl-paste`).
        # 2. Otherwise, run a text-free AT-SPI focus re-check to distinguish `focus_changed`
        #    from `backend_unavailable_editable_text_unsupported`, leaving text in clipboard.
        if not snap.has_editable_text_iface:
            if (
                self._portal_backend is not None
                and target.target_kind == "orca_chat_composer"
            ):
                return self._portal_backend.paste_ctrl_v(
                    target,
                    ownership=clipboard_ownership,
                    cancel_event=cancel_event,
                )
            verify_data, err_reason, err_detail = self._run_worker(
                {"action": "inspect", "preferred_pid": snap.app_pid},
                timeout_s=self._pin_timeout_s,
                cancel_event=cancel_event,
            )
            if err_reason == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
                return PasteResult(
                    status="skipped",
                    reason="cancelled",
                    target_app=snap.app_name,
                    target_role=snap.role,
                    target_kind=target.target_kind,
                )
            if verify_data is None:
                return PasteResult(
                    status="failed",
                    reason=err_reason or "process_error",
                    target_app=snap.app_name,
                    target_role=snap.role,
                    target_kind=target.target_kind,
                    detail=err_detail or "",
                )
            if verify_data.get("reason") == "ambiguous_active_window":
                return PasteResult(
                    status="skipped",
                    reason="ambiguous_active_window",
                    target_app=snap.app_name,
                    target_role=snap.role,
                    target_kind=target.target_kind,
                )
            raw_cur = verify_data.get("snapshot")
            cur_snap = (
                TargetSnapshot.from_worker_dict(raw_cur) if isinstance(raw_cur, Mapping) else None
            )
            if not targets_match(snap, cur_snap):
                return PasteResult(
                    status="skipped",
                    reason="focus_changed",
                    target_app=snap.app_name,
                    target_role=snap.role,
                    target_kind=target.target_kind,
                )
            return PasteResult(
                status="skipped",
                reason="backend_unavailable_editable_text_unsupported",
                backend="none",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
                detail=(
                    "Focused chat composer confirmed via AT-SPI, but target does not expose "
                    "AT-SPI EditableText on Wayland; text kept in clipboard for Ctrl+V."
                ),
            )

        data, err_reason, err_detail = self._run_worker(
            {
                "action": "paste",
                "pinned": snap.to_pin_dict(),
                "text": text,
            },
            timeout_s=self._paste_timeout_s,
            cancel_event=cancel_event,
        )
        if err_reason == "cancelled":
            return PasteResult(
                status="skipped",
                reason="cancelled",
                backend="atspi_editable_text",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )
        if data is None:
            return PasteResult(
                status="failed",
                reason=err_reason or "process_error",
                backend="atspi_editable_text",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
                detail=err_detail or "",
            )

        status_raw = str(data.get("status", "failed"))
        status: PasteStatus = (
            "pasted"
            if status_raw == "pasted" and bool(data.get("ok"))
            else "skipped"
            if status_raw == "skipped"
            else "failed"
        )
        return PasteResult(
            status=status,
            reason=str(data.get("reason", "unknown")),
            backend=str(data.get("backend", "atspi_editable_text")),
            target_app=snap.app_name,
            target_role=snap.role,
            target_kind=target.target_kind,
            verified=bool(data.get("verified", False)),
            replaced_selection=bool(data.get("replaced_selection", False)),
            detail=self._redactor.redact_text(str(data.get("detail", ""))).text,
        )


class DryRunDictationPaster:
    """No-op dictation paster for `--dry-run` mode (never inspects or mutates real windows)."""

    def pin_focused_target(
        self,
        *,
        cancel_event: threading.Event | None = None,
    ) -> PinResult:
        del cancel_event
        return PinResult(pinned=None, reason="dry_run")

    def paste_pinned_target(
        self,
        target: PinnedPasteTarget,
        text: str,
        *,
        clipboard_ownership: ClipboardOwnershipHandle | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        del text, clipboard_ownership, cancel_event
        return PasteResult(
            status="skipped",
            reason="dry_run",
            backend="dry_run",
            target_app=target.snapshot.app_name,
            target_role=target.snapshot.role,
            target_kind=target.target_kind,
        )
