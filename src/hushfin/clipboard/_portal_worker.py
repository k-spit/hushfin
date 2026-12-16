"""Isolated GNOME Wayland RemoteDesktop v2 keyboard-only Ctrl+V worker for Hushfin.

Invoked as a short-lived subprocess (preferring system Python with `gi.repository.Gio`,
`gi.repository.GLib`, and `gi.repository.Atspi`) using UTF-8 JSON on stdin/stdout only.

Strict safety invariants:
- Requests ONLY `types = 1` (KEYBOARD) — never pointer, touchscreen, or ScreenCast.
- Never receives or emits dictated transcript text.
- Never echoes `restore_token` in error strings or logs.
- During `paste_ctrl_v`:
  1. Re-verifies the exact pinned active editable Orca chat composer via AT-SPI BEFORE `Start`.
  2. Checks `PermissionStore.Lookup` (read-only) before `Start` to detect revoked grants without
     triggering a surprise GNOME dialog.
  3. Uses a short non-interactive `Start` timeout and calls `Request.Close()` on timeout.
  4. Re-verifies the exact pinned active editable Orca chat composer AGAIN immediately AFTER
     `Start` and BEFORE sending any key event (handles focus change during grant).
  5. Sends ONLY `Ctrl+V` (`Control_L` + `v`) ONCE, never `Enter`/send, never retries uncertain
     input delivery, and always releases held modifiers in `finally:` on failure.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _load_sibling_atspi_worker() -> Any:
    sibling = Path(__file__).with_name("_atspi_worker.py")
    spec = importlib.util.spec_from_file_location("_hushfin_atspi_worker", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling AT-SPI worker at {sibling}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_hushfin_atspi_worker"] = module
    spec.loader.exec_module(module)
    return module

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


@dataclass(frozen=True, slots=True)
class PortalResponse:
    """Normalized xdg-desktop-portal Request.Response outcome."""

    response: int
    results: dict[str, Any]
    timed_out: bool = False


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

    def __init__(self, gio: Any, glib: Any) -> None:
        self._gio = gio
        self._glib = glib
        self._bus = gio.bus_get_sync(gio.BusType.SESSION, None)
        unique_name = str(self._bus.get_unique_name() or "")
        if not unique_name:
            raise PortalProtocolError("Session D-Bus connection has no unique name.")
        self._sender = _sender_token(unique_name)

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
            "detail": "",
        }

    def check_restore_token(self, restore_token: str) -> str:
        """Read-only PermissionStore.Lookup check (`valid` | `revoked` | `unknown`)."""
        if not restore_token:
            return "revoked"
        try:
            self._bus.call_sync(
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
            return "valid"
        except Exception as exc:
            msg = str(exc)
            if "NotFound" in msg or "No entry" in msg:
                return "revoked"
            return "unknown"

    def _call_request_method(
        self,
        method: str,
        build_args: Callable[[str], Any],
        *,
        timeout_s: float,
    ) -> PortalResponse:
        handle_token = f"hushfin_{uuid.uuid4().hex[:16]}"
        expected_path = f"/org/freedesktop/portal/desktop/request/{self._sender}/{handle_token}"
        loop = self._glib.MainLoop()
        outcome: dict[str, Any] = {}
        active_req_path = [expected_path]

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
                if "done" not in outcome:
                    outcome["done"] = PortalResponse(response=2, results={}, timed_out=True)
                    loop.quit()
                return False

            if "done" not in outcome:
                timeout_ms = max(50, int(round(timeout_s * 1000.0)))
                timeout_id = int(self._glib.timeout_add(timeout_ms, _on_timeout))
                loop.run()
        except Exception as exc:
            raise PortalProtocolError(f"RemoteDesktop.{method} failed: {exc}") from exc
        finally:
            if timeout_id:
                self._glib.source_remove(timeout_id)
            self._bus.signal_unsubscribe(sub_id)

        result = outcome.get("done")
        if not isinstance(result, PortalResponse):
            return PortalResponse(response=2, results={}, timed_out=True)
        if result.timed_out:
            self.close_request(active_req_path[0])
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

    session_handle = ""
    try:
        created = portal.create_session(timeout_s=2.0)
        if created.timed_out:
            return {"ok": False, "enrolled": False, "reason": "timeout"}
        if created.response != 0:
            reason = "portal_denied" if created.response == 1 else "portal_error"
            return {"ok": False, "enrolled": False, "reason": reason}
        session_handle = str(created.results.get("session_handle", "") or "")
        if not session_handle:
            return {"ok": False, "enrolled": False, "reason": "portal_error"}

        selected = portal.select_keyboard_only(session_handle, restore_token=None, timeout_s=2.0)
        if selected.timed_out:
            return {"ok": False, "enrolled": False, "reason": "timeout"}
        if selected.response != 0:
            reason = "portal_denied" if selected.response == 1 else "portal_error"
            return {"ok": False, "enrolled": False, "reason": reason}

        started = portal.start_session(session_handle, timeout_s=max(1.0, float(timeout_s)))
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
        if not (devices & DEVICE_TYPE_KEYBOARD):
            return {
                "ok": False,
                "enrolled": False,
                "reason": "portal_keyboard_denied",
                "devices": devices,
                "detail": "Keyboard access was not granted by the GNOME Remote Desktop dialog.",
            }

        token = str(started.results.get("restore_token", "") or "").strip()
        if not token:
            return {
                "ok": False,
                "enrolled": False,
                "reason": "portal_no_restore_token",
                "devices": devices,
                "detail": (
                    "Portal did not return a persistent restore token; cannot enable unattended "
                    "Ctrl+V without triggering dialogs during dictation."
                ),
            }

        return {
            "ok": True,
            "enrolled": True,
            "reason": "enrolled",
            "devices": devices,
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
    restore_token: str,
    start_timeout_s: float = _DEFAULT_NONINTERACTIVE_START_TIMEOUT_S,
    hold_s: float = _KEY_CHORD_HOLD_S,
    settle_s: float = _POST_KEY_SETTLE_S,
) -> dict[str, Any]:
    """Re-verify focus, open pre-authorized keyboard-only session, re-verify, send Ctrl+V once."""
    if not restore_token or not restore_token.strip():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "portal_enrollment_required",
            "backend": "wayland_remote_desktop_portal",
        }

    # 1. Re-verify exact pinned Orca chat focus BEFORE touching the portal.
    if not focus_check():
        return {
            "ok": False,
            "status": "skipped",
            "reason": "focus_changed",
            "backend": "wayland_remote_desktop_portal",
        }

    # 2. Pre-flight read-only PermissionStore check to avoid popping up a dialog if revoked.
    perm_state = portal.check_restore_token(restore_token)
    if perm_state == "revoked":
        return {
            "ok": False,
            "status": "skipped",
            "reason": "portal_grant_revoked",
            "backend": "wayland_remote_desktop_portal",
            "invalidate_token": True,
            "detail": "Saved Remote Desktop grant was revoked or expired; re-enroll to use paste.",
        }

    session_handle = ""
    new_token = ""
    try:
        created = portal.create_session(timeout_s=1.5)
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

        rotated = str(started.results.get("restore_token", "") or "").strip()
        if rotated:
            new_token = rotated

        devices = int(started.results.get("devices", 0) or 0)
        if not (devices & DEVICE_TYPE_KEYBOARD):
            res: dict[str, Any] = {
                "ok": False,
                "status": "skipped",
                "reason": "portal_keyboard_denied",
                "backend": "wayland_remote_desktop_portal",
            }
            if new_token:
                res["new_restore_token"] = new_token
            return res

        # 3. Re-verify exact pinned Orca chat focus AGAIN immediately AFTER Start & BEFORE Ctrl+V!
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

        # 4. Send ONLY Ctrl+V ONCE; always release held modifiers on failure; NEVER retry!
        held: list[int] = []
        try:
            portal.notify_keyboard_keysym(session_handle, KEYSYM_CONTROL_L, KEY_STATE_PRESSED)
            held.append(KEYSYM_CONTROL_L)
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
        current, node = atspi_worker._inspect_active_target(atspi, preferred_pid=preferred_pid)
        if node is None or not atspi_worker._snapshots_match(pinned, current):
            return False
        if not isinstance(current, dict):
            return False
        # Strictly require Orca IDE window as active target for portal Ctrl+V.
        if str(current.get("app_name", "")).strip().lower() != "orca-ide":
            return False
        return True

    return _check


def main() -> int:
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
        if not isinstance(pinned, dict):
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
            restore_token=restore_token,
            start_timeout_s=start_timeout_s,
        )
        sys.stdout.write(json.dumps(res))
        return 0

    sys.stdout.write(json.dumps({"ok": False, "reason": f"unknown_action:{action}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
