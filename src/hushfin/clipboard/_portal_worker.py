"""Isolated GNOME Wayland RemoteDesktop v2 keyboard-only Ctrl+V worker for Hushfin.

Invoked as a short-lived subprocess (preferring system Python with `gi.repository.Gio`,
`gi.repository.GLib`, and `gi.repository.Atspi`) using UTF-8 JSON on stdin/stdout only.

Strict safety invariants:
- Requests ONLY `types = 1` (KEYBOARD) — never pointer, touchscreen, or ScreenCast — and
  verifies granted `devices == 1`.
- Never receives or emits dictated transcript text; clipboard verification compares only a
  bounded SHA-256 digest of live `wl-paste --no-newline` bytes without logging clipboard content
  or digest and without overwriting user clipboard changes.
- Never echoes `restore_token` in error strings or logs.
- Validates caller `app_id` against non-empty applicable `PermissionStore` data and fails closed
  for absent, unknown, mismatched, or revoked entries without starting an interactive portal call.
- Cancellation-aware across all waits and right at the output boundary; orderly `Request.Close`,
  modifier release (`v`, `Control_L`), and `Session.Close` in `finally:`; never retries uncertain
  input delivery and never sends `Enter`/submit.
"""

from __future__ import annotations

import configparser
import ctypes
import hashlib
import hmac
import importlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PORTAL_BUS_NAME = "org.freedesktop.portal.Desktop"
PORTAL_OBJECT_PATH = "/org/freedesktop/portal/desktop"
REMOTE_DESKTOP_IFACE = "org.freedesktop.portal.RemoteDesktop"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"
PROPERTIES_IFACE = "org.freedesktop.DBus.Properties"

PERMISSION_STORE_BUS_NAME = "org.freedesktop.impl.portal.PermissionStore"
PERMISSION_STORE_PATH = "/org/freedesktop/impl/portal/PermissionStore"
PERMISSION_STORE_IFACE = "org.freedesktop.impl.portal.PermissionStore"

DEVICE_TYPE_KEYBOARD = 1
PERSIST_MODE_UNTIL_REVOKED = 2

KEYSYM_CONTROL_L = 0xFFE3
KEYSYM_V = 0x0076
KEY_STATE_RELEASED = 0
KEY_STATE_PRESSED = 1

_DEFAULT_NONINTERACTIVE_START_TIMEOUT_S = 1.2
_DEFAULT_ENROLL_TIMEOUT_S = 60.0
_KEY_CHORD_HOLD_S = 0.015
_POST_KEY_SETTLE_S = 0.04

# Matches xdg-desktop-portal 1.18.4 `_xdp_parse_app_id_from_unit_name()`.
_UNIT_SCOPE_RE = re.compile(r"^app-(?:[A-Za-z0-9]+-)?(.+?)(?:-[A-Za-z0-9]*)?\.(?:scope|slice)$")
_UNIT_SERVICE_RE = re.compile(
    r"^app-(?:[A-Za-z0-9]+-)?(.+?)(?:@[A-Za-z0-9]*|-autostart)?\.service$"
)
_HEX_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
_DENY_PERM_VALUES: frozenset[str] = frozenset({"no", "deny"})
_NON_GRANT_PERM_VALUES: frozenset[str] = frozenset({"", "no", "deny", "ask"})

_CANCELLED = False
_ACTIVE_LOOPS: list[tuple[Any, Any]] = []


def _handle_sigterm(_signum: int, _frame: Any) -> None:
    global _CANCELLED
    _CANCELLED = True
    for glib, loop in list(_ACTIVE_LOOPS):
        try:
            glib.idle_add(loop.quit)
        except Exception:
            pass


def _is_cancelled() -> bool:
    return _CANCELLED


def _load_sibling_atspi_worker() -> Any:
    sibling = Path(__file__).with_name("_atspi_worker.py")
    spec = importlib.util.spec_from_file_location("_hushfin_atspi_worker", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling AT-SPI worker at {sibling}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_hushfin_atspi_worker"] = module
    spec.loader.exec_module(module)
    return module


def _unescape_systemd_unit(value: str) -> str:
    return _HEX_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), value)


def parse_app_id_from_unit_name(unit_name: str) -> str:
    """Mirror `xdg-desktop-portal` `_xdp_parse_app_id_from_unit_name()`."""
    cleaned = unit_name.strip()
    if not cleaned:
        return ""
    for pattern in (_UNIT_SCOPE_RE, _UNIT_SERVICE_RE):
        match = pattern.match(cleaned)
        if match is not None:
            return _unescape_systemd_unit(match.group(1))
    return ""


def _read_systemd_user_unit(cgroup_path: Path) -> str:
    try:
        lib = ctypes.CDLL("libsystemd.so.0")
        unit_ptr = ctypes.c_char_p()
        rc = int(lib.sd_pid_get_user_unit(os.getpid(), ctypes.byref(unit_ptr)))
        if rc >= 0 and unit_ptr.value:
            return unit_ptr.value.decode("utf-8", errors="replace").strip()
    except Exception:
        pass
    try:
        raw = cgroup_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in raw.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            leaf = parts[2].strip().rstrip("/").rsplit("/", 1)[-1]
            if leaf:
                return leaf
    return ""


def detect_caller_app_id(
    *,
    flatpak_info_path: Path | None = None,
    cgroup_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Determine the caller `app_id` as `xdg-desktop-portal` 1.18.4 computes it."""
    fp_path = flatpak_info_path if flatpak_info_path is not None else Path("/.flatpak-info")
    if fp_path.is_file():
        parser = configparser.ConfigParser()
        try:
            parser.read(fp_path, encoding="utf-8")
            name = parser.get("Application", "name", fallback="").strip()
            if name:
                return name
        except (OSError, configparser.Error):
            pass

    source_env = env if env is not None else os.environ
    snap_name = source_env.get("SNAP_INSTANCE_NAME", "").strip()
    if snap_name:
        return f"snap.{snap_name}"

    cg_path = cgroup_path if cgroup_path is not None else Path("/proc/self/cgroup")
    unit = _read_systemd_user_unit(cg_path)
    return parse_app_id_from_unit_name(unit)


def validate_permission_store_lookup(
    permissions: Any,
    data: Any,
    *,
    caller_app_id: str,
) -> str:
    """Validate `(permissions, data)` from `PermissionStore.Lookup('remote-desktop', token)`.

    Returns:
    - `"valid"` only when `caller_app_id` has a non-empty applicable grant AND `data` is non-empty.
    - `"mismatched_app_id"` when non-empty permissions exist only for another `app_id`.
    - `"revoked"` when permissions or data are empty, denied, or malformed.
    """
    if not isinstance(permissions, Mapping) or len(permissions) == 0:
        return "revoked"
    if data is None:
        return "revoked"
    if isinstance(data, (str, bytes, bytearray, Mapping, list, tuple)) and len(data) == 0:
        return "revoked"
    if caller_app_id not in permissions:
        return "mismatched_app_id"
    app_perms = permissions[caller_app_id]
    if not isinstance(app_perms, (list, tuple)) or len(app_perms) == 0:
        return "revoked"
    normalized = [str(item).strip().lower() for item in app_perms if isinstance(item, str)]
    if not normalized:
        return "revoked"
    if any(item in _DENY_PERM_VALUES for item in normalized):
        return "revoked"
    if not any(item not in _NON_GRANT_PERM_VALUES for item in normalized):
        return "revoked"
    return "valid"


def verify_wayland_clipboard_digest(
    expected_sha256: str,
    expected_byte_len: int,
    *,
    wl_paste_binary: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    is_cancelled: Callable[[], bool] | None = None,
    timeout_s: float = 0.5,
) -> str:
    """Verify live Wayland clipboard equals the exact redacted dictation without logging content.

    Returns `"match"`, `"changed"`, `"unavailable"`, or `"cancelled"`.
    Streams at most `expected_byte_len + 1` bytes so a large user copy never consumes memory.
    """
    if is_cancelled is not None and is_cancelled():
        return "cancelled"
    if not expected_sha256 or expected_byte_len < 0:
        return "unavailable"
    wl_paste = wl_paste_binary or which_fn("wl-paste")
    if not wl_paste:
        return "unavailable"

    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [wl_paste, "--no-newline"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        hasher = hashlib.sha256()
        total = 0
        limit = expected_byte_len + 1
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        os.set_blocking(proc.stdout.fileno(), False)

        while True:
            if is_cancelled is not None and is_cancelled():
                return "cancelled"
            if time.monotonic() >= deadline:
                return "unavailable"
            try:
                chunk = proc.stdout.read(min(8192, max(1, limit - total)))
            except BlockingIOError:
                chunk = None
            if chunk is None:
                if proc.poll() is not None:
                    # Drain any remaining buffered bytes after exit.
                    try:
                        tail = proc.stdout.read(max(1, limit - total))
                    except BlockingIOError:
                        tail = b""
                    if tail:
                        total += len(tail)
                        if total > expected_byte_len:
                            return "changed"
                        hasher.update(tail)
                    break
                time.sleep(0.005)
                continue
            if not chunk:
                break
            total += len(chunk)
            if total > expected_byte_len:
                return "changed"
            hasher.update(chunk)

        remaining = max(0.05, deadline - time.monotonic())
        rc = proc.wait(timeout=remaining)
        if rc != 0:
            # Non-zero exit can mean empty clipboard or non-text MIME offer (e.g. image copied).
            return "changed" if expected_byte_len > 0 else "unavailable"
        if total != expected_byte_len:
            return "changed"
        actual_sha256 = hasher.hexdigest()
        return "match" if hmac.compare_digest(actual_sha256, expected_sha256) else "changed"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    finally:
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.15)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                        proc.wait(timeout=0.15)
                    except (OSError, subprocess.SubprocessError):
                        pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass


@dataclass(frozen=True, slots=True)
class PortalResponse:
    """Normalized xdg-desktop-portal Request.Response outcome."""

    response: int
    results: dict[str, Any]
    timed_out: bool = False
    cancelled: bool = False


class PortalProtocolError(RuntimeError):
    """Raised when a portal D-Bus call fails or returns an invalid payload."""


def _load_gio_glib() -> tuple[Any | None, Any | None, str | None]:
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return None, None, "DBUS_SESSION_BUS_ADDRESS is not set"
    try:
        gio = importlib.import_module("gi.repository.Gio")
        glib = importlib.import_module("gi.repository.GLib")
    except (ImportError, ValueError, RuntimeError) as exc:
        return None, None, f"PyGObject Gio/GLib unavailable: {exc}"
    return gio, glib, None


def _sender_token(unique_name: str) -> str:
    return unique_name.lstrip(":").replace(".", "_")


class GioPortalClient:
    """Thin Gio/GLib D-Bus client for org.freedesktop.portal.RemoteDesktop v2."""

    def __init__(self, gio: Any, glib: Any, *, caller_app_id: str | None = None) -> None:
        self._gio = gio
        self._glib = glib
        self._bus = gio.bus_get_sync(gio.BusType.SESSION, None)
        unique_name = str(self._bus.get_unique_name() or "")
        if not unique_name:
            raise PortalProtocolError("Session D-Bus connection has no unique name.")
        self._sender = _sender_token(unique_name)
        self._caller_app_id = (
            caller_app_id if caller_app_id is not None else detect_caller_app_id()
        )

    @property
    def caller_app_id(self) -> str:
        return self._caller_app_id

    def probe_capabilities(self) -> dict[str, Any]:
        """Strictly read-only property read of org.freedesktop.portal.RemoteDesktop."""
        try:
            reply = self._bus.call_sync(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                PROPERTIES_IFACE,
                "GetAll",
                self._glib.Variant("(s)", (REMOTE_DESKTOP_IFACE,)),
                self._glib.VariantType("(a{sv})"),
                self._gio.DBusCallFlags.NONE,
                1500,
                None,
            )
            props = reply.unpack()[0]
        except Exception as exc:
            return {
                "portal_available": False,
                "portal_version": None,
                "available_device_types": 0,
                "keyboard_supported": False,
                "caller_app_id": self._caller_app_id,
                "detail": str(exc),
            }

        version = int(props.get("version", 0)) if isinstance(props.get("version"), int) else 0
        available = (
            int(props.get("AvailableDeviceTypes", 0))
            if isinstance(props.get("AvailableDeviceTypes"), int)
            else 0
        )
        keyboard_supported = bool(version >= 2 and (available & DEVICE_TYPE_KEYBOARD))
        return {
            "portal_available": version >= 2,
            "portal_version": version if version > 0 else None,
            "available_device_types": available,
            "keyboard_supported": keyboard_supported,
            "caller_app_id": self._caller_app_id,
            "detail": "",
        }

    def check_restore_token(self, restore_token: str) -> str:
        """Read-only PermissionStore.Lookup validating caller_app_id and non-empty data."""
        if not restore_token:
            return "revoked"
        try:
            reply = self._bus.call_sync(
                PERMISSION_STORE_BUS_NAME,
                PERMISSION_STORE_PATH,
                PERMISSION_STORE_IFACE,
                "Lookup",
                self._glib.Variant("(ss)", ("remote-desktop", restore_token)),
                self._glib.VariantType("(a{sas}v)"),
                self._gio.DBusCallFlags.NONE,
                1000,
                None,
            )
            permissions, data = reply.unpack()
        except Exception as exc:
            msg = str(exc)
            if "NotFound" in msg or "No entry" in msg:
                return "revoked"
            return "unknown"

        return validate_permission_store_lookup(
            permissions,
            data,
            caller_app_id=self._caller_app_id,
        )

    def _call_request_method(
        self,
        method: str,
        build_args: Callable[[str], Any],
        *,
        timeout_s: float,
    ) -> PortalResponse:
        if _is_cancelled():
            return PortalResponse(response=1, results={}, cancelled=True)

        handle_token = f"hushfin_{uuid.uuid4().hex[:16]}"
        expected_path = f"/org/freedesktop/portal/desktop/request/{self._sender}/{handle_token}"
        loop = self._glib.MainLoop()
        outcome: dict[str, Any] = {}
        active_req_path = [expected_path]
        got_response = [False]
        request_sent = [False]
        timeout_fired = [False]

        def _on_response(
            _conn: Any,
            _sender: str,
            _path: str,
            _iface: str,
            _sig: str,
            parameters: Any,
        ) -> None:
            if "done" in outcome:
                return
            got_response[0] = True
            code, results = parameters.unpack()
            outcome["done"] = PortalResponse(
                response=int(code),
                results=dict(results) if isinstance(results, dict) else {},
                timed_out=False,
            )
            loop.quit()

        sub_id = self._bus.signal_subscribe(
            PORTAL_BUS_NAME,
            REQUEST_IFACE,
            "Response",
            expected_path,
            None,
            self._gio.DBusSignalFlags.NONE,
            _on_response,
        )
        timeout_id = 0
        loop_entry = (self._glib, loop)
        _ACTIVE_LOOPS.append(loop_entry)
        try:
            reply = self._bus.call_sync(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                REMOTE_DESKTOP_IFACE,
                method,
                build_args(handle_token),
                self._glib.VariantType("(o)"),
                self._gio.DBusCallFlags.NONE,
                2000,
                None,
            )
            request_sent[0] = True
            returned_path = str(reply.unpack()[0])
            if returned_path and returned_path != expected_path:
                self._bus.signal_unsubscribe(sub_id)
                active_req_path[0] = returned_path
                sub_id = self._bus.signal_subscribe(
                    PORTAL_BUS_NAME,
                    REQUEST_IFACE,
                    "Response",
                    returned_path,
                    None,
                    self._gio.DBusSignalFlags.NONE,
                    _on_response,
                )

            def _on_timeout() -> bool:
                timeout_fired[0] = True
                if "done" not in outcome:
                    outcome["done"] = PortalResponse(response=2, results={}, timed_out=True)
                    loop.quit()
                return False

            if "done" not in outcome and not _is_cancelled():
                timeout_ms = max(50, int(round(timeout_s * 1000.0)))
                timeout_id = int(self._glib.timeout_add(timeout_ms, _on_timeout))
                loop.run()
        except Exception as exc:
            raise PortalProtocolError(f"RemoteDesktop.{method} failed: {exc}") from exc
        finally:
            try:
                _ACTIVE_LOOPS.remove(loop_entry)
            except ValueError:
                pass
            if timeout_id and not timeout_fired[0]:
                self._glib.source_remove(timeout_id)
            self._bus.signal_unsubscribe(sub_id)
            if request_sent[0] and not got_response[0]:
                self.close_request(active_req_path[0])

        if _is_cancelled() and not got_response[0]:
            return PortalResponse(response=1, results={}, cancelled=True)
        result = outcome.get("done")
        if not isinstance(result, PortalResponse):
            return PortalResponse(response=2, results={}, timed_out=True)
        return result

    def close_request(self, request_path: str) -> None:
        if not request_path:
            return
        try:
            self._bus.call_sync(
                PORTAL_BUS_NAME,
                request_path,
                REQUEST_IFACE,
                "Close",
                None,
                None,
                self._gio.DBusCallFlags.NONE,
                500,
                None,
            )
        except Exception:
            pass

    def create_session(self, *, timeout_s: float = 2.0) -> PortalResponse:
        session_token = f"hushfin_rd_{uuid.uuid4().hex[:16]}"
        return self._call_request_method(
            "CreateSession",
            lambda handle_token: self._glib.Variant(
                "(a{sv})",
                (
                    {
                        "handle_token": self._glib.Variant("s", handle_token),
                        "session_handle_token": self._glib.Variant("s", session_token),
                    },
                ),
            ),
            timeout_s=timeout_s,
        )

    def select_keyboard_only(
        self,
        session_handle: str,
        *,
        restore_token: str | None = None,
        timeout_s: float = 2.0,
    ) -> PortalResponse:
        def _build(handle_token: str) -> Any:
            opts: dict[str, Any] = {
                "handle_token": self._glib.Variant("s", handle_token),
                "types": self._glib.Variant("u", DEVICE_TYPE_KEYBOARD),
                "persist_mode": self._glib.Variant("u", PERSIST_MODE_UNTIL_REVOKED),
            }
            if restore_token:
                opts["restore_token"] = self._glib.Variant("s", restore_token)
            return self._glib.Variant("(oa{sv})", (session_handle, opts))

        return self._call_request_method("SelectDevices", _build, timeout_s=timeout_s)

    def start_session(
        self,
        session_handle: str,
        *,
        timeout_s: float,
    ) -> PortalResponse:
        return self._call_request_method(
            "Start",
            lambda handle_token: self._glib.Variant(
                "(osa{sv})",
                (
                    session_handle,
                    "",
                    {"handle_token": self._glib.Variant("s", handle_token)},
                ),
            ),
            timeout_s=timeout_s,
        )

    def notify_keyboard_keysym(self, session_handle: str, keysym: int, state: int) -> None:
        self._bus.call_sync(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            REMOTE_DESKTOP_IFACE,
            "NotifyKeyboardKeysym",
            self._glib.Variant("(oa{sv}iu)", (session_handle, {}, int(keysym), int(state))),
            None,
            self._gio.DBusCallFlags.NONE,
            1000,
            None,
        )

    def close_session(self, session_handle: str) -> None:
        if not session_handle:
            return
        try:
            self._bus.call_sync(
                PORTAL_BUS_NAME,
                session_handle,
                SESSION_IFACE,
                "Close",
                None,
                None,
                self._gio.DBusCallFlags.NONE,
                500,
                None,
            )
        except Exception:
            pass


def execute_portal_enroll(
    portal: Any,
    *,
    timeout_s: float = _DEFAULT_ENROLL_TIMEOUT_S,
) -> dict[str, Any]:
    """Explicit owner-initiated keyboard-only RemoteDesktop enrollment (never sends keys)."""
    caps = portal.probe_capabilities()
    if not caps.get("portal_available") or not caps.get("keyboard_supported"):
        return {
            "ok": False,
            "enrolled": False,
            "reason": "portal_unavailable",
            "detail": "org.freedesktop.portal.RemoteDesktop v2 keyboard support is unavailable.",
        }

    caller_app_id = str(caps.get("caller_app_id", "") or "")
    session_handle = ""
    try:
        created = portal.create_session(timeout_s=2.0)
        if created.cancelled:
            return {"ok": False, "enrolled": False, "reason": "cancelled"}
        if created.timed_out:
            return {"ok": False, "enrolled": False, "reason": "timeout"}
        if created.response != 0:
            reason = "portal_denied" if created.response == 1 else "portal_error"
            return {"ok": False, "enrolled": False, "reason": reason}
        session_handle = str(created.results.get("session_handle", "") or "")
        if not session_handle:
            return {"ok": False, "enrolled": False, "reason": "portal_error"}

        selected = portal.select_keyboard_only(session_handle, restore_token=None, timeout_s=2.0)
        if selected.cancelled:
            return {"ok": False, "enrolled": False, "reason": "cancelled"}
        if selected.timed_out:
            return {"ok": False, "enrolled": False, "reason": "timeout"}
        if selected.response != 0:
            reason = "portal_denied" if selected.response == 1 else "portal_error"
            return {"ok": False, "enrolled": False, "reason": reason}

        started = portal.start_session(session_handle, timeout_s=max(1.0, float(timeout_s)))
        if started.cancelled:
            return {"ok": False, "enrolled": False, "reason": "cancelled"}
        if started.timed_out:
            return {
                "ok": False,
                "enrolled": False,
                "reason": "timeout",
                "detail": "GNOME Remote Desktop approval dialog timed out.",
            }
        if started.response == 1:
            return {
                "ok": False,
                "enrolled": False,
                "reason": "portal_denied",
                "invalidate_token": True,
                "detail": "GNOME Remote Desktop permission was cancelled or denied.",
            }
        if started.response != 0:
            return {"ok": False, "enrolled": False, "reason": "portal_error"}

        devices = int(started.results.get("devices", 0) or 0)
        if devices != DEVICE_TYPE_KEYBOARD:
            return {
                "ok": False,
                "enrolled": False,
                "reason": "portal_keyboard_denied",
                "devices": devices,
                "detail": (
                    "Exact keyboard-only access (devices=1) was not granted by the GNOME "
                    "Remote Desktop dialog."
                ),
            }

        token = str(started.results.get("restore_token", "") or "").strip()
        if not token:
            return {
                "ok": False,
                "enrolled": False,
                "reason": "portal_no_restore_token",
                "devices": devices,
                "detail": (
                    "Portal did not return a persistent restore token (ensure 'Remember This "
                    "Selection' is checked); cannot enable unattended Ctrl+V without dialogs."
                ),
            }

        return {
            "ok": True,
            "enrolled": True,
            "reason": "enrolled",
            "devices": devices,
            "caller_app_id": caller_app_id,
            "restore_token": token,
        }
    except PortalProtocolError as exc:
        return {"ok": False, "enrolled": False, "reason": "portal_error", "detail": str(exc)}
    finally:
        if session_handle:
            portal.close_session(session_handle)


def execute_portal_ctrl_v(
    portal: Any,
    *,
    focus_check: Callable[[], bool],
    clipboard_check: Callable[[], str],
    restore_token: str,
    is_cancelled: Callable[[], bool] = _is_cancelled,
    start_timeout_s: float = _DEFAULT_NONINTERACTIVE_START_TIMEOUT_S,
    hold_s: float = _KEY_CHORD_HOLD_S,
    settle_s: float = _POST_KEY_SETTLE_S,
) -> dict[str, Any]:
    """Revalidate focus, clipboard & PermissionStore; send Ctrl+V once with strict cleanup."""
    if is_cancelled():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "cancelled",
            "backend": "wayland_remote_desktop_portal",
        }
    if not restore_token or not restore_token.strip():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "portal_enrollment_required",
            "backend": "wayland_remote_desktop_portal",
        }

    # 1. Re-verify exact pinned Orca chat focus AND clipboard binding BEFORE touching the portal.
    if not focus_check():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "focus_changed",
            "backend": "wayland_remote_desktop_portal",
        }
    clip_before = clipboard_check()
    if clip_before != "match":
        clip_reason = (
            "cancelled"
            if clip_before == "cancelled"
            else "clipboard_changed"
            if clip_before == "changed"
            else "clipboard_unverified"
        )
        return {
            "ok": False,
            "status": "skipped",
            "reason": clip_reason,
            "backend": "wayland_remote_desktop_portal",
        }
    if is_cancelled():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "cancelled",
            "backend": "wayland_remote_desktop_portal",
        }

    # 2. Strict fail-closed PermissionStore pre-flight (validates caller app_id + non-empty data).
    perm_state = portal.check_restore_token(restore_token)
    if perm_state != "valid":
        if perm_state == "revoked":
            return {
                "ok": False,
                "status": "skipped",
                "reason": "portal_grant_revoked",
                "backend": "wayland_remote_desktop_portal",
                "invalidate_token": True,
                "detail": (
                    "Saved Remote Desktop grant was revoked, empty, or expired; "
                    "re-enroll to use portal paste."
                ),
            }
        if perm_state == "mismatched_app_id":
            return {
                "ok": False,
                "status": "skipped",
                "reason": "portal_app_id_mismatch",
                "backend": "wayland_remote_desktop_portal",
                "invalidate_token": False,
                "detail": (
                    "Saved Remote Desktop grant belongs to a different systemd/portal app_id "
                    "than the running daemon; enroll from the same context as hushfin.service."
                ),
            }
        return {
            "ok": False,
            "status": "skipped",
            "reason": "portal_permission_unverified",
            "backend": "wayland_remote_desktop_portal",
            "invalidate_token": False,
            "detail": (
                "Could not verify Remote Desktop grant in PermissionStore; refusing to start "
                "a potentially interactive portal session during dictation."
            ),
        }

    if is_cancelled():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "cancelled",
            "backend": "wayland_remote_desktop_portal",
        }

    session_handle = ""
    new_token = ""
    try:
        created = portal.create_session(timeout_s=1.5)
        if created.cancelled or is_cancelled():
            return {
                "ok": False,
                "status": "skipped",
                "reason": "cancelled",
                "backend": "wayland_remote_desktop_portal",
            }
        if created.timed_out:
            return {
                "ok": False,
                "status": "failed",
                "reason": "timeout",
                "backend": "wayland_remote_desktop_portal",
            }
        if created.response != 0:
            reason = "portal_denied" if created.response == 1 else "portal_error"
            return {
                "ok": False,
                "status": "skipped" if created.response == 1 else "failed",
                "reason": reason,
                "backend": "wayland_remote_desktop_portal",
            }
        session_handle = str(created.results.get("session_handle", "") or "")
        if not session_handle:
            return {
                "ok": False,
                "status": "failed",
                "reason": "portal_error",
                "backend": "wayland_remote_desktop_portal",
            }

        selected = portal.select_keyboard_only(
            session_handle,
            restore_token=restore_token,
            timeout_s=1.5,
        )
        if selected.cancelled or is_cancelled():
            return {
                "ok": False,
                "status": "skipped",
                "reason": "cancelled",
                "backend": "wayland_remote_desktop_portal",
            }
        if selected.timed_out:
            return {
                "ok": False,
                "status": "failed",
                "reason": "timeout",
                "backend": "wayland_remote_desktop_portal",
            }
        if selected.response != 0:
            reason = "portal_denied" if selected.response == 1 else "portal_error"
            return {
                "ok": False,
                "status": "skipped" if selected.response == 1 else "failed",
                "reason": reason,
                "backend": "wayland_remote_desktop_portal",
            }

        started = portal.start_session(session_handle, timeout_s=max(0.2, float(start_timeout_s)))
        rotated = str(started.results.get("restore_token", "") or "").strip()
        if rotated:
            new_token = rotated

        if started.cancelled or is_cancelled():
            cancel_res: dict[str, Any] = {
                "ok": False,
                "status": "skipped",
                "reason": "cancelled",
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                cancel_res["new_restore_token"] = new_token
            return cancel_res
        if started.timed_out:
            return {
                "ok": False,
                "status": "skipped",
                "reason": "portal_reauthorization_required",
                "backend": "wayland_remote_desktop_portal",
                "invalidate_token": True,
                "detail": (
                    "Remote Desktop grant did not authorize non-interactively; closed pending "
                    "request and left dictated text in clipboard."
                ),
            }
        if started.response == 1:
            return {
                "ok": False,
                "status": "skipped",
                "reason": "portal_denied",
                "backend": "wayland_remote_desktop_portal",
                "invalidate_token": True,
            }
        if started.response != 0:
            return {
                "ok": False,
                "status": "failed",
                "reason": "portal_error",
                "backend": "wayland_remote_desktop_portal",
            }

        devices = int(started.results.get("devices", 0) or 0)
        if devices != DEVICE_TYPE_KEYBOARD:
            res: dict[str, Any] = {
                "ok": False,
                "status": "skipped",
                "reason": "portal_keyboard_denied",
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                res["new_restore_token"] = new_token
            return res

        # 3. Revalidate focus, clipboard digest, and cancellation IMMEDIATELY before Ctrl+V!
        if not focus_check():
            res = {
                "ok": False,
                "status": "skipped",
                "reason": "focus_changed",
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                res["new_restore_token"] = new_token
            return res

        clip_after = clipboard_check()
        if clip_after != "match":
            clip_reason = (
                "cancelled"
                if clip_after == "cancelled"
                else "clipboard_changed"
                if clip_after == "changed"
                else "clipboard_unverified"
            )
            res = {
                "ok": False,
                "status": "skipped",
                "reason": clip_reason,
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                res["new_restore_token"] = new_token
            return res

        if is_cancelled():
            res = {
                "ok": False,
                "status": "skipped",
                "reason": "cancelled",
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                res["new_restore_token"] = new_token
            return res

        # 4. Send ONLY Ctrl+V ONCE; always release held modifiers on failure; NEVER retry!
        held: list[int] = []
        try:
            portal.notify_keyboard_keysym(session_handle, KEYSYM_CONTROL_L, KEY_STATE_PRESSED)
            held.append(KEYSYM_CONTROL_L)
            if is_cancelled():
                res = {
                    "ok": False,
                    "status": "skipped",
                    "reason": "cancelled",
                    "backend": "wayland_remote_desktop_portal",
                }
                if new_token:
                    res["new_restore_token"] = new_token
                return res
            portal.notify_keyboard_keysym(session_handle, KEYSYM_V, KEY_STATE_PRESSED)
            held.append(KEYSYM_V)
            if hold_s > 0:
                time.sleep(hold_s)
            portal.notify_keyboard_keysym(session_handle, KEYSYM_V, KEY_STATE_RELEASED)
            held.remove(KEYSYM_V)
            portal.notify_keyboard_keysym(session_handle, KEYSYM_CONTROL_L, KEY_STATE_RELEASED)
            held.remove(KEYSYM_CONTROL_L)
        except Exception as exc:
            err_res: dict[str, Any] = {
                "ok": False,
                "status": "failed",
                "reason": "portal_input_error",
                "backend": "wayland_remote_desktop_portal",
                "detail": str(exc),
            }
            if new_token:
                err_res["new_restore_token"] = new_token
            return err_res
        finally:
            for sym in reversed(held):
                try:
                    portal.notify_keyboard_keysym(session_handle, sym, KEY_STATE_RELEASED)
                except Exception:
                    pass

        if settle_s > 0:
            time.sleep(settle_s)

        ok_res: dict[str, Any] = {
            "ok": True,
            "status": "pasted",
            "reason": "ok",
            "backend": "wayland_remote_desktop_portal",
            "verified": False,
            "replaced_selection": False,
        }
        if new_token:
            ok_res["new_restore_token"] = new_token
        return ok_res
    except PortalProtocolError as exc:
        fail_res: dict[str, Any] = {
            "ok": False,
            "status": "failed",
            "reason": "portal_error",
            "backend": "wayland_remote_desktop_portal",
            "detail": str(exc),
        }
        if new_token:
            fail_res["new_restore_token"] = new_token
        return fail_res
    finally:
        if session_handle:
            portal.close_session(session_handle)


def _make_atspi_focus_checker(
    atspi_worker: Any,
    atspi: Any,
    pinned: dict[str, Any],
) -> Callable[[], bool]:
    preferred_pid = pinned.get("app_pid") if isinstance(pinned.get("app_pid"), int) else None

    def _check() -> bool:
        if _is_cancelled():
            return False
        current, node, reason = atspi_worker._inspect_active_target(
            atspi, preferred_pid=preferred_pid
        )
        if reason != "ok" or node is None or not atspi_worker._snapshots_match(pinned, current):
            return False
        if not isinstance(current, dict):
            return False
        if str(current.get("app_name", "")).strip().lower() != "orca-ide":
            return False
        return True

    return _check


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    raw_in = sys.stdin.read()
    try:
        request = json.loads(raw_in) if raw_in.strip() else {}
    except json.JSONDecodeError:
        sys.stdout.write(json.dumps({"ok": False, "reason": "invalid_request"}))
        return 0
    if not isinstance(request, dict):
        sys.stdout.write(json.dumps({"ok": False, "reason": "invalid_request"}))
        return 0

    action = str(request.get("action", "")).strip().lower()
    gio, glib, gio_err = _load_gio_glib()
    if gio is None or glib is None:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "status": "skipped",
                    "reason": "portal_unavailable",
                    "detail": gio_err or "Gio/GLib unavailable",
                }
            )
        )
        return 0

    try:
        portal = GioPortalClient(gio, glib)
    except Exception as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "status": "skipped",
                    "reason": "portal_unavailable",
                    "detail": str(exc),
                }
            )
        )
        return 0

    if action == "probe":
        caps = portal.probe_capabilities()
        token = str(request.get("restore_token", "") or "").strip()
        perm_state = portal.check_restore_token(token) if token else "not_enrolled"
        sys.stdout.write(
            json.dumps(
                {
                    "ok": True,
                    **caps,
                    "permission_store_state": perm_state,
                }
            )
        )
        return 0

    if action == "enroll":
        timeout_raw = request.get("timeout_s", _DEFAULT_ENROLL_TIMEOUT_S)
        timeout_s = (
            float(timeout_raw)
            if isinstance(timeout_raw, (int, float))
            else _DEFAULT_ENROLL_TIMEOUT_S
        )
        res = execute_portal_enroll(portal, timeout_s=timeout_s)
        sys.stdout.write(json.dumps(res))
        return 0

    if action == "paste_ctrl_v":
        pinned = request.get("pinned")
        restore_token = str(request.get("restore_token", "") or "").strip()
        expected_sha256 = str(request.get("clipboard_sha256", "") or "").strip()
        expected_byte_len = request.get("clipboard_byte_len")
        if (
            not isinstance(pinned, dict)
            or not expected_sha256
            or not isinstance(expected_byte_len, int)
            or expected_byte_len <= 0
        ):
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": False,
                        "status": "skipped",
                        "reason": "invalid_paste_request",
                        "backend": "wayland_remote_desktop_portal",
                    }
                )
            )
            return 0

        atspi_worker = _load_sibling_atspi_worker()
        atspi, atspi_err = atspi_worker._load_atspi()
        if atspi is None:
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": False,
                        "status": "skipped",
                        "reason": "backend_unavailable",
                        "backend": "wayland_remote_desktop_portal",
                        "detail": atspi_err or "AT-SPI unavailable for focus revalidation",
                    }
                )
            )
            return 0

        start_to_raw = request.get("start_timeout_s", _DEFAULT_NONINTERACTIVE_START_TIMEOUT_S)
        start_timeout_s = (
            float(start_to_raw)
            if isinstance(start_to_raw, (int, float))
            else _DEFAULT_NONINTERACTIVE_START_TIMEOUT_S
        )
        res = execute_portal_ctrl_v(
            portal,
            focus_check=_make_atspi_focus_checker(atspi_worker, atspi, pinned),
            clipboard_check=lambda: verify_wayland_clipboard_digest(
                expected_sha256,
                expected_byte_len,
                is_cancelled=_is_cancelled,
            ),
            restore_token=restore_token,
            is_cancelled=_is_cancelled,
            start_timeout_s=start_timeout_s,
        )
        sys.stdout.write(json.dumps(res))
        return 0

    sys.stdout.write(json.dumps({"ok": False, "reason": f"unknown_action:{action}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
