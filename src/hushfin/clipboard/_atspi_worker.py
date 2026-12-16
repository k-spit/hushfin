"""Isolated AT-SPI focus inspection and EditableText paste worker for Hushfin.

Invoked as a short-lived subprocess (preferring system Python with `gi.repository.Atspi`) using
UTF-8 JSON on stdin/stdout only. Never accepts dictated text in CLI argv, never emits dictated
text or raw window/field text in stdout/stderr, never synthesizes keyboard input, and never sends
Enter or submit actions.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
import time
from typing import Any

_MAX_DEPTH = 48
_MAX_NODES = 2500
_MAX_CHILDREN_PER_NODE = 200
_ATSPI_METHOD_TIMEOUT_MS = 500
_ATSPI_STARTUP_TIMEOUT_MS = 1500
_CHROMIUM_HYDRATE_WAIT_S = 0.08
_CHROMIUM_HYDRATE_RETRIES = 2

_SAFE_CLASS_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,48}$")
_TRANSIENT_CLASS_TOKENS: frozenset[str] = frozenset(
    {
        "prosemirror-focused",
        "is-empty",
        "is-editor-empty",
        "focused",
        "focus",
        "active",
    }
)
_INTERESTING_STATES: tuple[str, ...] = (
    "active",
    "editable",
    "focusable",
    "focused",
    "multi-line",
    "protected",
    "sensitive",
    "showing",
    "single-line",
    "visible",
)


def _attempt(fn: Any, fallback: Any = None) -> Any:
    try:
        value = fn()
        return fallback if value is None else value
    except Exception:
        return fallback


def _sha256_text(text: str) -> str:
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


def _extract_class_tokens(raw_class: str) -> tuple[list[str], list[str]]:
    raw_tokens: list[str] = []
    normalized: list[str] = []
    seen_raw: set[str] = set()
    seen_norm: set[str] = set()
    for part in raw_class.split():
        if not _SAFE_CLASS_TOKEN_RE.match(part):
            continue
        low = part.lower()
        if low not in seen_raw:
            seen_raw.add(low)
            raw_tokens.append(low)
        if low not in _TRANSIENT_CLASS_TOKENS and low not in seen_norm:
            seen_norm.add(low)
            normalized.append(low)
        if len(raw_tokens) >= 24:
            break
    return raw_tokens, normalized


def _compute_text_hints(
    accessible_name: str,
    window_title: str,
    states: set[str],
) -> dict[str, bool]:
    low_name = " ".join(accessible_name.strip().lower().split())
    low_title = " ".join(window_title.strip().lower().split())
    short_name = low_name if len(low_name) <= 80 else ""
    is_multiline = "multi-line" in states

    password_hint = False
    if not is_multiline and short_name:
        password_hint = any(
            tok in short_name
            for tok in ("password", "passwort", "passphrase", "pin code", "one-time", "otp", "2fa")
        )

    terminal_hint = short_name in {"terminal", "terminal input", "shell", "console"} or (
        short_name.startswith("terminal ") and "chat" not in short_name
    )

    chat_label_hint = bool(
        short_name
        and any(
            phrase in short_name
            for phrase in (
                "chat composer",
                "chat input",
                "message input",
                "reply composer",
                "compose message",
                "ask anything",
                "frag, was du möchtest",
                "send a message",
                "write a message",
                "type a message",
            )
        )
    )
    chat_window_hint = any(
        phrase in low_title for phrase in ("scratch chat", "chat", "orca", "discord", "slack")
    )
    search_hint = bool(
        not is_multiline
        and short_name
        and any(
            phrase in short_name
            for phrase in ("search", "suchen", "filter", "address bar", "url", "find in")
        )
    )
    return {
        "password_label": password_hint,
        "terminal_label": terminal_hint,
        "chat_label": chat_label_hint,
        "chat_window": chat_window_hint,
        "search_label": search_hint,
    }


def _load_atspi() -> tuple[Any | None, str | None]:
    missing = [
        name for name in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if not os.environ.get(name)
    ]
    if missing:
        return None, f"missing desktop session environment: {', '.join(missing)}"
    try:
        gi = importlib.import_module("gi")
        gi.require_version("Atspi", "2.0")
        atspi = importlib.import_module("gi.repository.Atspi")
    except (ImportError, ValueError, RuntimeError) as exc:
        return None, f"PyGObject/Atspi unavailable: {exc}"
    try:
        init_rc = int(atspi.init())
    except Exception as exc:
        return None, f"Atspi.init failed: {exc}"
    if init_rc > 1:
        return None, "AT-SPI accessibility bus is unreachable"
    _attempt(lambda: atspi.set_timeout(_ATSPI_METHOD_TIMEOUT_MS, _ATSPI_STARTUP_TIMEOUT_MS))
    return atspi, None


def _state_names(node: Any) -> set[str]:
    ss = _attempt(node.get_state_set)
    if ss is None:
        return set()
    raw_states = _attempt(ss.get_states, ())
    out: set[str] = set()
    for st in raw_states:
        nick = _attempt(lambda s=st: str(s.value_nick), "")
        if nick in _INTERESTING_STATES:
            out.add(nick)
    return out


def _has_state(node: Any, state_type: Any) -> bool:
    ss = _attempt(node.get_state_set)
    if ss is None:
        return False
    return bool(_attempt(lambda: ss.contains(state_type), False))


def _iter_desktop_apps(desktop: Any, preferred_pid: int | None = None) -> list[Any]:
    count = int(_attempt(desktop.get_child_count, 0))
    apps: list[Any] = []
    for idx in range(min(count, 256)):
        app = _attempt(lambda i=idx: desktop.get_child_at_index(i))
        if app is not None:
            apps.append(app)

    def _priority(app: Any) -> tuple[int, int]:
        pid = int(_attempt(app.get_process_id, -1))
        name = str(_attempt(app.get_name, "") or "").strip().lower()
        if preferred_pid is not None and pid == preferred_pid:
            return (0, 0)
        if name == "orca-ide":
            return (1, 0)
        return (2, 0)

    apps.sort(key=_priority)
    return apps


def _find_active_window(
    atspi: Any,
    desktop: Any,
    *,
    preferred_pid: int | None = None,
) -> tuple[Any | None, Any | None, int]:
    for app in _iter_desktop_apps(desktop, preferred_pid=preferred_pid):
        win_count = int(_attempt(app.get_child_count, 0))
        for win_idx in range(min(win_count, 64)):
            win = _attempt(lambda a=app, idx=win_idx: a.get_child_at_index(idx))
            if win is None:
                continue
            if _has_state(win, atspi.StateType.ACTIVE):
                return app, win, win_idx
    return None, None, -1


def _hydrate_chromium_if_needed(app: Any, window: Any) -> None:
    toolkit = str(_attempt(app.get_toolkit_name, "") or "").lower()
    if "chromium" not in toolkit and str(_attempt(app.get_name, "") or "").lower() != "orca-ide":
        return
    for _ in range(_CHROMIUM_HYDRATE_RETRIES):
        cc = int(_attempt(window.get_child_count, 0))
        if cc <= 0:
            return
        first = _attempt(lambda: window.get_child_at_index(0))
        if first is not None:
            return
        time.sleep(_CHROMIUM_HYDRATE_WAIT_S)


def _find_focused_descendant(
    atspi: Any,
    window: Any,
    window_index: int,
) -> tuple[Any | None, list[int], list[str], list[str]]:
    budget = [_MAX_NODES]
    best: tuple[Any | None, list[int], list[str], list[str]] = (None, [], [], [])

    def _walk(
        node: Any,
        path: list[int],
        ancestor_roles: list[str],
        ancestor_classes: list[str],
        depth: int,
    ) -> bool:
        nonlocal best
        if node is None or depth > _MAX_DEPTH or budget[0] <= 0:
            return False
        budget[0] -= 1

        is_focused = _has_state(node, atspi.StateType.FOCUSED)
        role = str(_attempt(node.get_role_name, "") or "").strip().lower()
        attrs = _attempt(node.get_attributes, {}) or {}
        raw_class = str(attrs.get("class", "") or "")
        class_tokens, _ = _extract_class_tokens(raw_class)

        if is_focused:
            best = (node, list(path), list(ancestor_roles), list(ancestor_classes))

        next_roles = ancestor_roles + ([role] if role else [])
        next_classes = ancestor_classes + [
            tok for tok in class_tokens if tok not in ancestor_classes
        ]
        if len(next_classes) > 32:
            next_classes = next_classes[-32:]

        cc = int(_attempt(node.get_child_count, 0))
        for idx in range(min(cc, _MAX_CHILDREN_PER_NODE)):
            child = _attempt(lambda n=node, i=idx: n.get_child_at_index(i))
            if child is None:
                continue
            if _walk(child, [*path, idx], next_roles, next_classes, depth + 1):
                return True
        return is_focused and best[0] is not None

    _walk(window, [window_index], [], [], 0)
    return best


def _inspect_active_target(
    atspi: Any,
    *,
    preferred_pid: int | None = None,
) -> tuple[dict[str, Any] | None, Any | None]:
    desktop = _attempt(lambda: atspi.get_desktop(0))
    if desktop is None:
        return None, None
    app, window, window_index = _find_active_window(atspi, desktop, preferred_pid=preferred_pid)
    if app is None or window is None:
        return None, None

    _hydrate_chromium_if_needed(app, window)
    node, node_path, ancestor_roles, ancestor_classes = _find_focused_descendant(
        atspi, window, window_index
    )

    app_name = str(_attempt(app.get_name, "") or "").strip()
    app_pid = int(_attempt(app.get_process_id, -1))
    toolkit = str(_attempt(app.get_toolkit_name, "") or "").strip()
    window_title = str(_attempt(window.get_name, "") or "")
    window_active = _has_state(window, atspi.StateType.ACTIVE)

    if node is None:
        return (
            {
                "app_name": app_name,
                "app_pid": app_pid,
                "toolkit": toolkit,
                "window_index": window_index,
                "window_active": window_active,
                "title_hash": _sha256_text(window_title),
                "focused_found": False,
                "node_path": [],
                "role": "",
                "states": [],
                "interfaces": [],
                "tag": "",
                "xml_roles": "",
                "css_class_tokens": [],
                "normalized_class_tokens": [],
                "element_id": "",
                "input_type": "",
                "ancestor_roles": [],
                "ancestor_class_tokens": [],
                "name_hash": "",
                "name_hints": _compute_text_hints("", window_title, set()),
                "has_editable_text_iface": False,
            },
            None,
        )

    states = _state_names(node)
    attrs = _attempt(node.get_attributes, {}) or {}
    raw_class = str(attrs.get("class", "") or "")
    class_tokens, norm_class_tokens = _extract_class_tokens(raw_class)
    accessible_name = str(_attempt(node.get_name, "") or "")
    interfaces_raw = _attempt(node.get_interfaces, ()) or ()
    interfaces = sorted(str(item) for item in interfaces_raw)
    has_editable = _attempt(node.get_editable_text_iface) is not None
    input_type = str(attrs.get("text-input-type", "") or attrs.get("type", "") or "").strip()
    element_id = str(attrs.get("id", "") or "").strip()[:64]
    tag = str(attrs.get("tag", "") or "").strip().lower()
    xml_roles = str(attrs.get("xml-roles", "") or "").strip().lower()
    role = str(_attempt(node.get_role_name, "") or "").strip().lower()

    snapshot = {
        "app_name": app_name,
        "app_pid": app_pid,
        "toolkit": toolkit,
        "window_index": window_index,
        "window_active": window_active,
        "title_hash": _sha256_text(window_title),
        "focused_found": True,
        "node_path": node_path,
        "role": role,
        "states": sorted(states),
        "interfaces": interfaces,
        "tag": tag,
        "xml_roles": xml_roles,
        "css_class_tokens": class_tokens,
        "normalized_class_tokens": norm_class_tokens,
        "element_id": element_id,
        "input_type": input_type,
        "ancestor_roles": ancestor_roles[-16:],
        "ancestor_class_tokens": ancestor_classes[-24:],
        "name_hash": _sha256_text(accessible_name),
        "name_hints": _compute_text_hints(accessible_name, window_title, states),
        "has_editable_text_iface": has_editable,
    }
    return snapshot, node


def _snapshots_match(pinned: dict[str, Any], current: dict[str, Any] | None) -> bool:
    if current is None or not current.get("focused_found"):
        return False
    if not current.get("window_active"):
        return False
    if str(pinned.get("app_name", "")).lower() != str(current.get("app_name", "")).lower():
        return False
    if int(pinned.get("app_pid", -1)) != int(current.get("app_pid", -2)):
        return False
    if int(pinned.get("window_index", -1)) != int(current.get("window_index", -2)):
        return False
    if str(pinned.get("title_hash", "")) != str(current.get("title_hash", "")):
        return False
    if list(pinned.get("node_path", [])) != list(current.get("node_path", [])):
        return False
    if str(pinned.get("role", "")) != str(current.get("role", "")):
        return False
    if str(pinned.get("tag", "")) != str(current.get("tag", "")):
        return False
    if str(pinned.get("xml_roles", "")) != str(current.get("xml_roles", "")):
        return False
    if str(pinned.get("element_id", "")) != str(current.get("element_id", "")):
        return False
    if list(pinned.get("normalized_class_tokens", [])) != list(
        current.get("normalized_class_tokens", [])
    ):
        return False
    if str(pinned.get("name_hash", "")) != str(current.get("name_hash", "")):
        return False
    states = set(current.get("states", ()))
    required = {"focused", "editable", "sensitive", "showing", "visible"}
    if not required.issubset(states):
        return False
    if "protected" in states:
        return False
    return True


def _insert_editable_text(atspi: Any, node: Any, value: str) -> dict[str, Any]:
    if not _has_state(node, atspi.StateType.EDITABLE):
        return {
            "ok": False,
            "status": "skipped",
            "reason": "target_not_editable",
            "backend": "atspi_editable_text",
        }
    editable = _attempt(node.get_editable_text_iface)
    text_iface = _attempt(node.get_text_iface)
    if editable is None or text_iface is None:
        return {
            "ok": False,
            "status": "skipped",
            "reason": "backend_unavailable_editable_text_unsupported",
            "backend": "none",
        }

    original_count = _attempt(lambda: atspi.Text.get_character_count(text_iface))
    if original_count is None or int(original_count) < 0:
        return {
            "ok": False,
            "status": "failed",
            "reason": "text_state_unreadable",
            "backend": "atspi_editable_text",
        }
    original_count = int(original_count)

    sel_count = _attempt(lambda: atspi.Text.get_n_selections(text_iface), 0)
    if sel_count not in (0, 1):
        return {
            "ok": False,
            "status": "skipped",
            "reason": "selection_unsupported",
            "backend": "atspi_editable_text",
        }

    if sel_count == 1:
        sel = _attempt(lambda: atspi.Text.get_selection(text_iface, 0))
        if sel is None:
            return {
                "ok": False,
                "status": "failed",
                "reason": "selection_unreadable",
                "backend": "atspi_editable_text",
            }
        start = int(sel.start_offset)
        end = int(sel.end_offset)
        if not (0 <= start < end <= original_count):
            return {
                "ok": False,
                "status": "failed",
                "reason": "selection_bounds_invalid",
                "backend": "atspi_editable_text",
            }
    else:
        caret = int(_attempt(lambda: atspi.Text.get_caret_offset(text_iface), -1))
        if caret < 0 or caret > original_count:
            return {
                "ok": False,
                "status": "failed",
                "reason": "caret_unavailable",
                "backend": "atspi_editable_text",
            }
        start = end = caret

    replaced_selection = end > start
    char_len = len(value)
    byte_len = len(value.encode("utf-8"))

    # Insert at `end` BEFORE deleting `[start, end)` so a failed insert preserves selected text.
    inserted = bool(
        _attempt(lambda: atspi.EditableText.insert_text(editable, end, value, byte_len), False)
    )
    if not inserted:
        return {
            "ok": False,
            "status": "failed",
            "reason": "editable_insert_rejected",
            "backend": "atspi_editable_text",
        }

    after_insert_count = _attempt(lambda: atspi.Text.get_character_count(text_iface))
    inserted_slice = _attempt(lambda: atspi.Text.get_text(text_iface, end, end + char_len))
    if after_insert_count != original_count + char_len or inserted_slice != value:
        return {
            "ok": False,
            "status": "failed",
            "reason": "editable_insert_unconfirmed",
            "backend": "atspi_editable_text",
        }

    if replaced_selection:
        deleted = bool(
            _attempt(lambda: atspi.EditableText.delete_text(editable, start, end), False)
        )
        expected_final = original_count - (end - start) + char_len
        after_del_count = _attempt(lambda: atspi.Text.get_character_count(text_iface))
        final_slice = _attempt(lambda: atspi.Text.get_text(text_iface, start, start + char_len))
        if not deleted or after_del_count != expected_final or final_slice != value:
            return {
                "ok": False,
                "status": "failed",
                "reason": "selection_replace_unconfirmed",
                "backend": "atspi_editable_text",
            }

    target_caret = start + char_len
    current_caret = _attempt(lambda: atspi.Text.get_caret_offset(text_iface))
    if current_caret != target_caret:
        _attempt(lambda: atspi.Text.set_caret_offset(text_iface, target_caret), False)

    readback = _attempt(lambda: atspi.Text.get_text(text_iface, start, target_caret))
    verified = readback == value
    return {
        "ok": True,
        "status": "pasted",
        "reason": "ok",
        "backend": "atspi_editable_text",
        "verified": verified,
        "replaced_selection": replaced_selection,
        "char_count": char_len,
    }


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
    atspi, err = _load_atspi()
    if atspi is None:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "status": "skipped",
                    "reason": "backend_unavailable",
                    "detail": err or "AT-SPI unavailable",
                }
            )
        )
        return 0

    if action == "probe":
        desktop = _attempt(lambda: atspi.get_desktop(0))
        app_count = int(_attempt(desktop.get_child_count, 0)) if desktop is not None else 0
        sys.stdout.write(
            json.dumps(
                {
                    "ok": desktop is not None,
                    "atspi_available": desktop is not None,
                    "app_count": app_count,
                }
            )
        )
        return 0

    if action == "inspect":
        preferred_pid_raw = request.get("preferred_pid")
        preferred_pid = int(preferred_pid_raw) if isinstance(preferred_pid_raw, int) else None
        snapshot, _node = _inspect_active_target(atspi, preferred_pid=preferred_pid)
        if snapshot is None:
            sys.stdout.write(
                json.dumps({"ok": True, "snapshot": None, "reason": "target_unavailable"})
            )
            return 0
        sys.stdout.write(json.dumps({"ok": True, "snapshot": snapshot, "reason": "ok"}))
        return 0

    if action == "paste":
        pinned = request.get("pinned")
        text = request.get("text")
        if not isinstance(pinned, dict) or not isinstance(text, str) or not text:
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": False,
                        "status": "skipped",
                        "reason": "invalid_paste_request",
                    }
                )
            )
            return 0

        preferred_pid = pinned.get("app_pid") if isinstance(pinned.get("app_pid"), int) else None
        current, node = _inspect_active_target(atspi, preferred_pid=preferred_pid)
        if node is None or not _snapshots_match(pinned, current):
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": False,
                        "status": "skipped",
                        "reason": "focus_changed",
                        "backend": "atspi_editable_text",
                        "current_app": (
                            str(current.get("app_name", "")) if isinstance(current, dict) else ""
                        ),
                    }
                )
            )
            return 0

        result = _insert_editable_text(atspi, node, text)
        sys.stdout.write(json.dumps(result))
        return 0

    sys.stdout.write(json.dumps({"ok": False, "reason": f"unknown_action:{action}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
