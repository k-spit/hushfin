"""Private restore-token store and GNOME Wayland RemoteDesktop keyboard-only paste backend."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hushfin.clipboard.paste import (
    PasteResult,
    PasteStatus,
    PinnedPasteTarget,
    WorkerCancelledError,
    WorkerRunner,
    _default_worker_runner,
    run_cancellable_worker,
)
from hushfin.clipboard.wayland import ClipboardOwnershipHandle
from hushfin.config import default_portal_paste_token_path
from hushfin.interfaces import Redactor
from hushfin.security.redaction import HushfinRedactor

_PORTAL_WORKER_SCRIPT = Path(__file__).with_name("_portal_worker.py")
_MAX_STDERR_BYTES = 2048


class PortalTokenStoreError(RuntimeError):
    """Raised when reading/writing the private portal restore token fails closed."""


def _scrub_secrets(text: str, *secrets_to_scrub: str | None) -> str:
    cleaned = text
    for secret in secrets_to_scrub:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED:PORTAL_SECRET]")
    return cleaned


class PortalTokenStore:
    """Private `0600` (in `0700` dir, no symlinks) storage for a RemoteDesktop restore_token."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path if path is not None else default_portal_paste_token_path()

    @property
    def path(self) -> Path:
        return self._path

    def _validate_parent(self, *, create: bool) -> None:
        parent = self._path.parent
        uid = os.getuid()
        if create:
            parent.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        st = os.lstat(parent)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise PortalTokenStoreError("Portal token parent directory must be a real directory.")
        if st.st_uid != uid:
            raise PortalTokenStoreError(
                "Portal token parent directory is not owned by current uid."
            )
        if stat.S_IMODE(st.st_mode) != stat.S_IRWXU:
            if create:
                os.chmod(parent, stat.S_IRWXU)
            elif stat.S_IMODE(st.st_mode) & (stat.S_IRWXG | stat.S_IRWXO):
                raise PortalTokenStoreError(
                    "Portal token parent directory permissions are too broad."
                )

    def read_token(self) -> str | None:
        """Read saved restore_token if present and strictly private; fail closed otherwise."""
        try:
            self._validate_parent(create=False)
        except FileNotFoundError:
            return None
        except (OSError, PortalTokenStoreError):
            return None

        uid = os.getuid()
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self._path, flags)
        except FileNotFoundError:
            return None
        except OSError:
            return None

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            if st.st_uid != uid:
                return None
            if stat.S_IMODE(st.st_mode) & (stat.S_IRWXG | stat.S_IRWXO):
                return None
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                fd = -1
                raw = fh.read(16384)
        except OSError:
            return None
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        token = parsed.get("restore_token")
        if not isinstance(token, str) or not token.strip():
            return None
        return token.strip()

    def write_token(self, restore_token: str, *, caller_app_id: str = "") -> None:
        """Atomically persist `restore_token` with `0600` permissions (refusing symlinks)."""
        cleaned = restore_token.strip()
        if not cleaned:
            raise PortalTokenStoreError("Cannot persist an empty restore token.")
        self._validate_parent(create=True)
        try:
            existing = os.lstat(self._path)
            if stat.S_ISLNK(existing.st_mode):
                raise PortalTokenStoreError("Refusing to write portal token through a symlink.")
        except FileNotFoundError:
            pass

        payload = json.dumps(
            {
                "version": 1,
                "portal": "org.freedesktop.portal.RemoteDesktop",
                "devices": "keyboard_only",
                "caller_app_id": caller_app_id,
                "restore_token": cleaned,
                "updated_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        tmp_path = self._path.parent / f".{self._path.name}.{secrets.token_hex(8)}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = -1
        try:
            fd = os.open(tmp_path, flags, stat.S_IRUSR | stat.S_IWUSR)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = -1
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(tmp_path, self._path)
        except Exception as exc:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise PortalTokenStoreError(f"Failed persisting private portal token: {exc}") from exc

    def delete_token(self) -> bool:
        """Remove the local private restore token file if present (refuses symlinks)."""
        try:
            st = os.lstat(self._path)
        except FileNotFoundError:
            return False
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise PortalTokenStoreError("Refusing to unlink a symlink at portal token path.")
        try:
            self._path.unlink()
            return True
        except FileNotFoundError:
            return False


@dataclass(frozen=True, slots=True)
class PortalPasteStatus:
    """Transcript-free, token-free status summary for `hushfin portal-paste status` and `doctor`."""

    portal_available: bool
    portal_version: int | None
    keyboard_supported: bool
    enrolled: bool
    permission_store_state: str
    token_path: str
    has_local_token: bool = False
    caller_app_id: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "portal_available": self.portal_available,
            "portal_version": self.portal_version,
            "keyboard_supported": self.keyboard_supported,
            "has_local_token": self.has_local_token,
            "enrolled": self.enrolled,
            "permission_store_state": self.permission_store_state,
            "caller_app_id": self.caller_app_id,
            "token_path": self.token_path,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class PortalEnrollmentResult:
    """Token-free result of explicit `hushfin portal-paste enroll`."""

    ok: bool
    enrolled: bool
    reason: str
    devices: int = 0
    caller_app_id: str = ""
    token_path: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "enrolled": self.enrolled,
            "reason": self.reason,
            "devices": self.devices,
            "caller_app_id": self.caller_app_id,
            "token_path": self.token_path,
            "detail": self.detail,
        }


def resolve_portal_python(
    *,
    configured_python: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    runner: WorkerRunner = _default_worker_runner,
) -> str | None:
    """Locate a Python interpreter capable of importing Gio, GLib, AND Atspi 2.0."""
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
        "importlib.import_module('gi.repository.Gio'); "
        "importlib.import_module('gi.repository.GLib'); "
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


class RemoteDesktopPortalBackend:
    """Keyboard-only GNOME Wayland RemoteDesktop v2 Ctrl+V backend with explicit enrollment."""

    def __init__(
        self,
        *,
        token_path: Path | None = None,
        token_store: PortalTokenStore | None = None,
        redactor: Redactor | None = None,
        python_binary: str | None = None,
        worker_script: Path | None = None,
        start_timeout_s: float = 1.2,
        paste_timeout_s: float = 3.0,
        which_fn: Callable[[str], str | None] = shutil.which,
        runner: WorkerRunner | None = None,
    ) -> None:
        self._store = token_store if token_store is not None else PortalTokenStore(token_path)
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._configured_python = python_binary
        self._resolved_python: str | None = None
        self._python_checked = False
        self._worker_script = (
            worker_script if worker_script is not None else _PORTAL_WORKER_SCRIPT
        )
        self._start_timeout_s = max(0.2, float(start_timeout_s))
        self._paste_timeout_s = max(0.5, float(paste_timeout_s))
        self._which = which_fn
        self._custom_runner = runner
        self._runner: WorkerRunner = runner if runner is not None else _default_worker_runner
        self._lock = threading.Lock()

    @property
    def token_store(self) -> PortalTokenStore:
        return self._store

    def _get_python(self) -> str | None:
        with self._lock:
            if self._python_checked:
                return self._resolved_python
            resolved = resolve_portal_python(
                configured_python=self._configured_python,
                which_fn=self._which,
                runner=self._runner,
            )
            self._resolved_python = resolved
            self._python_checked = True
            return resolved

    def _safe_detail(self, raw: str, *secrets_to_scrub: str | None) -> str:
        scrubbed = _scrub_secrets(raw, *secrets_to_scrub)
        return self._redactor.redact_text(scrubbed).text

    def _run_worker(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float,
        cancel_event: threading.Event | None = None,
        pass_fds: tuple[int, ...] = (),
        secrets_to_scrub: tuple[str | None, ...] = (),
    ) -> tuple[dict[str, Any] | None, str | None, str | None]:
        if cancel_event is not None and cancel_event.is_set():
            return None, "cancelled", ""
        python_bin = self._get_python()
        if python_bin is None:
            return (
                None,
                "portal_unavailable",
                "Python runtime with PyGObject Gio/GLib/Atspi not found.",
            )
        if not self._worker_script.is_file():
            return None, "portal_unavailable", "Portal worker script is missing."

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
                    pass_fds=pass_fds,
                )
        except WorkerCancelledError as exc:
            # Preserve any rotated token if the worker flushed clean JSON during orderly SIGTERM.
            partial: dict[str, Any] | None = None
            raw_partial = (exc.stdout or b"").decode("utf-8", errors="replace").strip()
            if raw_partial:
                try:
                    parsed_partial = json.loads(raw_partial)
                    if isinstance(parsed_partial, dict):
                        partial = parsed_partial
                except json.JSONDecodeError:
                    partial = None
            return partial, "cancelled", ""
        except subprocess.TimeoutExpired:
            return (
                None,
                "timeout",
                f"Remote Desktop portal worker timed out after {timeout_s:.1f}s.",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return (
                None,
                "process_error",
                f"Failed executing portal worker: {self._safe_detail(str(exc), *secrets_to_scrub)}",
            )

        if proc.returncode != 0:
            raw_err = (proc.stderr or b"")[:_MAX_STDERR_BYTES].decode("utf-8", errors="replace")
            safe_err = self._safe_detail(raw_err.strip(), *secrets_to_scrub)
            detail = f"Portal worker exited with status {proc.returncode}"
            if safe_err:
                detail = f"{detail}: {safe_err}"
            return None, "process_error", detail

        raw_out = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        if not raw_out:
            return None, "process_error", "Portal worker returned empty output."
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError:
            return None, "process_error", "Portal worker returned invalid JSON."
        if not isinstance(parsed, dict):
            return None, "process_error", "Portal worker returned unexpected JSON type."
        return parsed, None, None

    def probe_status(self) -> PortalPasteStatus:
        """Strictly read-only status probe (never opens a GNOME dialog or modifies permissions)."""
        saved_token = self._store.read_token()
        has_local_token = saved_token is not None
        payload: dict[str, Any] = {"action": "probe"}
        if saved_token is not None:
            payload["restore_token"] = saved_token
        data, err_reason, err_detail = self._run_worker(
            payload,
            timeout_s=2.0,
            secrets_to_scrub=(saved_token,),
        )
        if data is None:
            return PortalPasteStatus(
                portal_available=False,
                portal_version=None,
                keyboard_supported=False,
                has_local_token=has_local_token,
                enrolled=False,
                permission_store_state="unknown" if has_local_token else "not_enrolled",
                token_path=str(self._store.path),
                detail=err_detail or err_reason or "",
            )

        version_raw = data.get("portal_version")
        version = int(version_raw) if isinstance(version_raw, int) else None
        perm_state = str(
            data.get("permission_store_state", "unknown" if has_local_token else "not_enrolled")
        )
        # Truthful enrollment: requires BOTH a local private token AND a valid PermissionStore
        # entry matching this caller's app_id.
        effective_enrolled = bool(has_local_token and perm_state == "valid")
        return PortalPasteStatus(
            portal_available=bool(data.get("portal_available", False)),
            portal_version=version,
            keyboard_supported=bool(data.get("keyboard_supported", False)),
            has_local_token=has_local_token,
            enrolled=effective_enrolled,
            permission_store_state=perm_state,
            caller_app_id=str(data.get("caller_app_id", "") or ""),
            token_path=str(self._store.path),
            detail=self._safe_detail(str(data.get("detail", "")), saved_token),
        )

    def enroll(self, *, timeout_s: float = 60.0) -> PortalEnrollmentResult:
        """Explicitly initiate the GNOME Remote Desktop keyboard-only approval dialog."""
        bounded_timeout = max(5.0, min(300.0, float(timeout_s)))
        data, err_reason, err_detail = self._run_worker(
            {"action": "enroll", "timeout_s": bounded_timeout},
            timeout_s=bounded_timeout + 5.0,
        )
        if data is None:
            return PortalEnrollmentResult(
                ok=False,
                enrolled=False,
                reason=err_reason or "portal_error",
                token_path=str(self._store.path),
                detail=err_detail or "",
            )

        if data.get("invalidate_token"):
            try:
                self._store.delete_token()
            except PortalTokenStoreError:
                pass

        token = str(data.get("restore_token", "") or "").strip()
        caller_app_id = str(data.get("caller_app_id", "") or "")
        devices = int(data.get("devices", 0) or 0) if isinstance(data.get("devices"), int) else 0
        if bool(data.get("ok")) and bool(data.get("enrolled")) and token:
            try:
                self._store.write_token(token, caller_app_id=caller_app_id)
            except PortalTokenStoreError as exc:
                return PortalEnrollmentResult(
                    ok=False,
                    enrolled=False,
                    reason="token_store_error",
                    devices=devices,
                    caller_app_id=caller_app_id,
                    token_path=str(self._store.path),
                    detail=self._safe_detail(str(exc), token),
                )
            return PortalEnrollmentResult(
                ok=True,
                enrolled=True,
                reason="enrolled",
                devices=devices,
                caller_app_id=caller_app_id,
                token_path=str(self._store.path),
                detail=(
                    "Saved keyboard-only GNOME Remote Desktop restore token privately (0600). "
                    "Enable `dictate_auto_paste = true` and `dictate_paste_portal = true` in "
                    "config.toml to paste into the focused Orca Chat composer."
                ),
            )

        return PortalEnrollmentResult(
            ok=False,
            enrolled=False,
            reason=str(data.get("reason", "portal_error")),
            devices=devices,
            caller_app_id=caller_app_id,
            token_path=str(self._store.path),
            detail=self._safe_detail(str(data.get("detail", "")), token),
        )

    def revoke(self) -> bool:
        """Delete Hushfin's local private restore token (does not mutate GNOME PermissionStore)."""
        return self._store.delete_token()

    def paste_ctrl_v(
        self,
        target: PinnedPasteTarget,
        *,
        ownership: ClipboardOwnershipHandle | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        """Send Ctrl+V once into a confirmed pinned Orca Chat composer via pre-enrolled portal."""
        snap = target.snapshot
        if cancel_event is not None and cancel_event.is_set():
            return PasteResult(
                status="skipped",
                reason="cancelled",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if target.target_kind != "orca_chat_composer":
            return PasteResult(
                status="skipped",
                reason="portal_target_not_orca_chat",
                backend="none",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if ownership is None:
            return PasteResult(
                status="skipped",
                reason="clipboard_ownership_unverified",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if not ownership.is_owned():
            return PasteResult(
                status="skipped",
                reason="clipboard_ownership_lost",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        ownership_fd = ownership.ownership_fd()
        if ownership_fd is None and self._custom_runner is None:
            return PasteResult(
                status="skipped",
                reason="clipboard_ownership_unverified",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        saved_token = self._store.read_token()
        if not saved_token:
            return PasteResult(
                status="skipped",
                reason="portal_enrollment_required",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
                detail=(
                    "Focused Orca Chat composer confirmed, but no enrolled GNOME Remote Desktop "
                    "keyboard grant exists; run `hushfin portal-paste enroll` or press Ctrl+V."
                ),
            )

        if cancel_event is not None and cancel_event.is_set():
            return PasteResult(
                status="skipped",
                reason="cancelled",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        pass_fds: tuple[int, ...] = (ownership_fd,) if ownership_fd is not None else ()
        data, err_reason, err_detail = self._run_worker(
            {
                "action": "paste_ctrl_v",
                "pinned": snap.to_pin_dict(),
                "restore_token": saved_token,
                "ownership_fd": ownership_fd if ownership_fd is not None else -1,
                "start_timeout_s": self._start_timeout_s,
            },
            timeout_s=max(self._paste_timeout_s, self._start_timeout_s + 1.5),
            cancel_event=cancel_event,
            pass_fds=pass_fds,
            secrets_to_scrub=(saved_token,),
        )

        # Rotate token even if cancelled after Start already rotated it in PermissionStore.
        rotated_token = (
            str(data.get("new_restore_token", "") or "").strip()
            if isinstance(data, dict)
            else ""
        )
        if rotated_token and rotated_token != saved_token:
            try:
                self._store.write_token(rotated_token)
            except PortalTokenStoreError:
                pass
        elif isinstance(data, dict) and data.get("invalidate_token"):
            try:
                self._store.delete_token()
            except PortalTokenStoreError:
                pass

        if err_reason == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
            return PasteResult(
                status="skipped",
                reason="cancelled",
                backend="wayland_remote_desktop_portal",
                target_app=snap.app_name,
                target_role=snap.role,
                target_kind=target.target_kind,
            )

        if data is None:
            return PasteResult(
                status="failed",
                reason=err_reason or "process_error",
                backend="wayland_remote_desktop_portal",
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
        raw_detail = str(data.get("detail", ""))
        safe_detail = self._safe_detail(raw_detail, saved_token, rotated_token)
        return PasteResult(
            status=status,
            reason=str(data.get("reason", "portal_error")),
            backend=str(data.get("backend", "wayland_remote_desktop_portal")),
            target_app=snap.app_name,
            target_role=snap.role,
            target_kind=target.target_kind,
            verified=bool(data.get("verified", False)),
            replaced_selection=bool(data.get("replaced_selection", False)),
            detail=safe_detail,
        )
