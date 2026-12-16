"""Tests for GNOME Wayland RemoteDesktop v2 keyboard-only Ctrl+V paste and all 5 blocker fixes."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hushfin.cli import main as cli_main
from hushfin.cli import run_doctor
from hushfin.clipboard import _atspi_worker, _portal_worker
from hushfin.clipboard.paste import (
    AtspiDictationPaster,
    PasteResult,
    PinnedPasteTarget,
    PinResult,
    TargetSnapshot,
    WorkerCancelledError,
    run_cancellable_worker,
    targets_match,
)
from hushfin.clipboard.portal import (
    PortalTokenStore,
    PortalTokenStoreError,
    RemoteDesktopPortalBackend,
    resolve_portal_python,
)
from hushfin.clipboard.wayland import DryRunClipboard
from hushfin.config import HushfinConfig, load_config
from hushfin.control.socket import send_control_command
from hushfin.daemon import HushfinDaemon
from hushfin.interfaces import AudioDevice, AudioHealth
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts

# ---------------------------------------------------------------------------
# Helpers & Doubles
# ---------------------------------------------------------------------------


def _sha256(text: str) -> tuple[str, int]:
    raw = text.encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _orca_pin(*, has_editable_text_iface: bool = False) -> PinnedPasteTarget:
    snap = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        toolkit="Chromium",
        window_index=0,
        window_active=True,
        title_hash="orca_win",
        focused_found=True,
        node_path=(0, 0, 1, 24),
        role="entry",
        states=(
            "editable",
            "focusable",
            "focused",
            "multi-line",
            "sensitive",
            "showing",
            "visible",
        ),
        interfaces=(
            ("Accessible", "EditableText", "Text")
            if has_editable_text_iface
            else ("Accessible", "Text")
        ),
        tag="div",
        xml_roles="textbox",
        css_class_tokens=("tiptap", "prosemirror"),
        normalized_class_tokens=("tiptap", "prosemirror"),
        input_type="",
        name_hash="orca_draft",
        name_hints={"chat_label": True, "chat_window": True},
        has_editable_text_iface=has_editable_text_iface,
    )
    return PinnedPasteTarget(snap, target_kind="orca_chat_composer", priority=1)


def _scratch_chat_pin(*, has_editable_text_iface: bool = False) -> PinnedPasteTarget:
    snap = TargetSnapshot(
        app_name="chat-on-steroids",
        app_pid=20901,
        toolkit="Chromium",
        window_index=0,
        window_active=True,
        title_hash="cos_win",
        focused_found=True,
        node_path=(0, 1, 5),
        role="entry",
        states=(
            "editable",
            "focusable",
            "focused",
            "multi-line",
            "sensitive",
            "showing",
            "visible",
        ),
        interfaces=("Accessible", "Text"),
        tag="div",
        xml_roles="textbox",
        name_hash="cos_draft",
        name_hints={"chat_label": True, "chat_window": True},
        has_editable_text_iface=has_editable_text_iface,
    )
    return PinnedPasteTarget(snap, target_kind="chat_composer", priority=2)


class _FakePortalClient:
    """In-process deterministic RemoteDesktop v2 portal double."""

    def __init__(
        self,
        *,
        version: int = 2,
        available_devices: int = 7,
        perm_state: str = "valid",
        start_response: int = 0,
        start_devices: int = 1,
        start_token: str = "rotated-secret-token-123",
        start_timed_out: bool = False,
        fail_on_key_call: int | None = None,
        on_start: Any = None,
        on_key_call: Any = None,
    ) -> None:
        self.version = version
        self.available_devices = available_devices
        self.perm_state = perm_state
        self.start_response = start_response
        self.start_devices = start_devices
        self.start_token = start_token
        self.start_timed_out = start_timed_out
        self.fail_on_key_call = fail_on_key_call
        self.on_start = on_start
        self.on_key_call = on_key_call
        self.calls: list[tuple[str, Any]] = []
        self.keysyms: list[tuple[int, int]] = []
        self.closed_sessions: list[str] = []

    def probe_capabilities(self) -> dict[str, Any]:
        return {
            "portal_available": self.version >= 2,
            "portal_version": self.version,
            "available_device_types": self.available_devices,
            "keyboard_supported": bool(self.version >= 2 and (self.available_devices & 1)),
            "caller_app_id": "",
            "detail": "",
        }

    def check_restore_token(self, restore_token: str) -> str:
        self.calls.append(("check_restore_token", bool(restore_token)))
        return self.perm_state

    def create_session(self, *, timeout_s: float = 2.0) -> _portal_worker.PortalResponse:
        del timeout_s
        self.calls.append(("create_session", None))
        return _portal_worker.PortalResponse(
            response=0,
            results={"session_handle": "/org/freedesktop/portal/desktop/session/1_1/s1"},
        )

    def select_keyboard_only(
        self,
        session_handle: str,
        *,
        restore_token: str | None = None,
        timeout_s: float = 2.0,
    ) -> _portal_worker.PortalResponse:
        del timeout_s
        self.calls.append(("select_keyboard_only", (session_handle, restore_token)))
        return _portal_worker.PortalResponse(response=0, results={})

    def start_session(
        self,
        session_handle: str,
        *,
        timeout_s: float,
    ) -> _portal_worker.PortalResponse:
        del timeout_s
        self.calls.append(("start_session", session_handle))
        if callable(self.on_start):
            self.on_start()
        if self.start_timed_out:
            return _portal_worker.PortalResponse(response=2, results={}, timed_out=True)
        res: dict[str, Any] = {"devices": self.start_devices}
        if self.start_token:
            res["restore_token"] = self.start_token
        return _portal_worker.PortalResponse(response=self.start_response, results=res)

    def notify_keyboard_keysym(self, session_handle: str, keysym: int, state: int) -> None:
        del session_handle
        call_idx = len(self.keysyms) + 1
        self.keysyms.append((keysym, state))
        if callable(self.on_key_call):
            self.on_key_call(call_idx, keysym, state)
        if self.fail_on_key_call is not None and call_idx == self.fail_on_key_call:
            raise RuntimeError(f"injected keysym failure on call {call_idx}")

    def close_session(self, session_handle: str) -> None:
        self.closed_sessions.append(session_handle)


# ---------------------------------------------------------------------------
# 1. Blocker 1 — Clipboard Binding & Pre-Ctrl+V Revalidation
# ---------------------------------------------------------------------------


def test_verify_wayland_clipboard_digest_matches_detects_change_and_bounds_oversize(
    tmp_path: Path,
) -> None:
    clip_file = tmp_path / "clip.bin"
    fake_wl_paste = tmp_path / "fake-wl-paste"
    fake_wl_paste.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "assert '--no-newline' in sys.argv[1:]\n"
        f"p = pathlib.Path({str(clip_file)!r})\n"
        "if not p.exists(): sys.exit(1)\n"
        "sys.stdout.buffer.write(p.read_bytes())\n",
        encoding="utf-8",
    )
    fake_wl_paste.chmod(0o755)

    text = "Hallo München € 🚀\nZeile 2"
    digest, byte_len = _sha256(text)
    clip_file.write_bytes(text.encode("utf-8"))

    # 1. Exact match
    assert (
        _portal_worker.verify_wayland_clipboard_digest(
            digest, byte_len, wl_paste_binary=str(fake_wl_paste)
        )
        == "match"
    )

    # 2. Same length or different content -> changed (never modifies clip_file!)
    other = "Other secret password!!"
    clip_file.write_bytes(other.encode("utf-8"))
    assert (
        _portal_worker.verify_wayland_clipboard_digest(
            digest, byte_len, wl_paste_binary=str(fake_wl_paste)
        )
        == "changed"
    )
    assert clip_file.read_bytes() == other.encode("utf-8")

    # 3. Oversized user copy (1 MB blob) -> bounded early exit as "changed"
    clip_file.write_bytes(b"X" * 1_000_000)
    assert (
        _portal_worker.verify_wayland_clipboard_digest(
            digest, byte_len, wl_paste_binary=str(fake_wl_paste)
        )
        == "changed"
    )

    # 4. Missing wl-paste -> unavailable (fail-closed)
    assert (
        _portal_worker.verify_wayland_clipboard_digest(
            digest, byte_len, wl_paste_binary=None, which_fn=lambda _n: None
        )
        == "unavailable"
    )


def test_execute_portal_ctrl_v_skips_when_clipboard_changes_before_or_during_start() -> None:
    # 1. Changed before Start -> zero portal calls, zero keys
    portal_pre = _FakePortalClient()
    r_pre = _portal_worker.execute_portal_ctrl_v(
        portal_pre,
        focus_check=lambda: True,
        clipboard_check=lambda: "changed",
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_pre["status"] == "skipped"
    assert r_pre["reason"] == "clipboard_changed"
    assert portal_pre.calls == []
    assert portal_pre.keysyms == []

    # 2. User copies a secret DURING Start -> caught right before Ctrl+V, zero keys sent!
    clip_state = ["match"]
    portal_mid = _FakePortalClient(
        start_token="tok-rotated-after-clip-change",
        on_start=lambda: clip_state.__setitem__(0, "changed"),
    )
    r_mid = _portal_worker.execute_portal_ctrl_v(
        portal_mid,
        focus_check=lambda: True,
        clipboard_check=lambda: clip_state[0],
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_mid["status"] == "skipped"
    assert r_mid["reason"] == "clipboard_changed"
    assert r_mid["new_restore_token"] == "tok-rotated-after-clip-change"
    assert portal_mid.keysyms == []
    assert len(portal_mid.closed_sessions) == 1

    # 3. Clipboard unreadable -> fail-closed clipboard_unverified
    portal_unv = _FakePortalClient()
    r_unv = _portal_worker.execute_portal_ctrl_v(
        portal_unv,
        focus_check=lambda: True,
        clipboard_check=lambda: "unavailable",
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_unv["status"] == "skipped"
    assert r_unv["reason"] == "clipboard_unverified"
    assert portal_unv.calls == []


# ---------------------------------------------------------------------------
# 2. Blocker 2 — Cancellation Throughout Blocked Work & Output Boundary
# ---------------------------------------------------------------------------


def test_run_cancellable_worker_aborts_blocked_subprocess_promptly(tmp_path: Path) -> None:
    sigterm_marker = tmp_path / "got_sigterm.txt"
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        "import pathlib, signal, sys, time\n"
        "def _h(_s, _f):\n"
        f"    pathlib.Path({str(sigterm_marker)!r}).write_text('clean', encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _h)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    cancel_ev = threading.Event()
    timer = threading.Timer(0.08, cancel_ev.set)
    timer.start()
    t0 = time.perf_counter()
    try:
        with pytest.raises(WorkerCancelledError):
            run_cancellable_worker([sys.executable, str(sleeper)], b"", 5.0, cancel_event=cancel_ev)
    finally:
        timer.cancel()
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.8
    assert sigterm_marker.read_text(encoding="utf-8") == "clean"


def test_execute_portal_ctrl_v_output_boundary_cancel_releases_control_l() -> None:
    cancelled = [False]
    portal = _FakePortalClient(
        start_token="tok-cancel-mid",
        on_key_call=lambda idx, _sym, _st: cancelled.__setitem__(0, True) if idx == 1 else None,
    )
    res = _portal_worker.execute_portal_ctrl_v(
        portal,
        focus_check=lambda: True,
        clipboard_check=lambda: "match",
        restore_token="tok-1",
        is_cancelled=lambda: cancelled[0],
        hold_s=0.0,
        settle_s=0.0,
    )
    assert res["status"] == "skipped"
    assert res["reason"] == "cancelled"
    assert res["new_restore_token"] == "tok-cancel-mid"
    # Control_L was pressed, cancellation fired before `v`, Control_L was released in finally!
    assert portal.keysyms == [
        (_portal_worker.KEYSYM_CONTROL_L, 1),
        (_portal_worker.KEYSYM_CONTROL_L, 0),
    ]
    assert len(portal.closed_sessions) == 1


# ---------------------------------------------------------------------------
# 3. Blocker 3 — Caller app_id & Strict PermissionStore Fail-Closed Validation
# ---------------------------------------------------------------------------


def test_caller_app_id_and_permission_store_validation_fail_closed() -> None:
    assert _portal_worker.parse_app_id_from_unit_name("hushfin.service") == ""
    assert _portal_worker.parse_app_id_from_unit_name("vte-spawn-42.scope") == ""
    assert _portal_worker.parse_app_id_from_unit_name("orca_provider_abc_8085_1.scope") == ""
    assert (
        _portal_worker.parse_app_id_from_unit_name("app-gnome-org.gnome.Terminal-12345.scope")
        == "org.gnome.Terminal"
    )
    assert (
        _portal_worker.parse_app_id_from_unit_name("app-org.example.Chat-autostart.service")
        == "org.example.Chat"
    )

    validate = _portal_worker.validate_permission_store_lookup
    assert validate({}, "blob", caller_app_id="") == "revoked"
    assert validate({"": ["yes"]}, "", caller_app_id="") == "revoked"
    assert validate({"": ["yes"]}, b"", caller_app_id="") == "revoked"
    assert validate({"": ["yes"]}, None, caller_app_id="") == "revoked"
    assert validate({"": []}, "blob", caller_app_id="") == "revoked"
    assert validate({"": ["no"]}, "blob", caller_app_id="") == "revoked"
    assert validate({"": ["ask"]}, "blob", caller_app_id="") == "revoked"
    assert (
        validate({"org.gnome.Terminal": ["yes"]}, "blob", caller_app_id="") == "mismatched_app_id"
    )
    assert validate({"": ["yes"]}, "blob", caller_app_id="") == "valid"

    # execute_portal_ctrl_v MUST fail closed without calling CreateSession/Start for ALL non-valid!
    for perm_state, expected_reason, expected_invalidate in (
        ("revoked", "portal_grant_revoked", True),
        ("mismatched_app_id", "portal_app_id_mismatch", False),
        ("unknown", "portal_permission_unverified", False),
    ):
        portal = _FakePortalClient(perm_state=perm_state)
        r = _portal_worker.execute_portal_ctrl_v(
            portal,
            focus_check=lambda: True,
            clipboard_check=lambda: "match",
            restore_token="tok-1",
            hold_s=0.0,
            settle_s=0.0,
        )
        assert r["status"] == "skipped"
        assert r["reason"] == expected_reason
        assert r["invalidate_token"] is expected_invalidate
        assert [name for name, _ in portal.calls] == ["check_restore_token"]
        assert portal.keysyms == []


def test_probe_status_truthfully_reports_revoked_and_mismatched_tokens(tmp_path: Path) -> None:
    store = PortalTokenStore(tmp_path / "remote-desktop-paste.json")
    store.write_token("local-tok-1")

    for perm_state, expected_enrolled in (
        ("valid", True),
        ("revoked", False),
        ("mismatched_app_id", False),
        ("unknown", False),
    ):
        def _runner(
            args: list[str],
            stdin_bytes: bytes,
            timeout: float,
            *,
            _state: str = perm_state,
        ) -> subprocess.CompletedProcess[bytes]:
            del stdin_bytes, timeout
            if len(args) >= 2 and args[1] == "-c":
                return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "portal_available": True,
                        "portal_version": 2,
                        "available_device_types": 7,
                        "keyboard_supported": True,
                        "caller_app_id": "",
                        "permission_store_state": _state,
                    }
                ).encode(),
                stderr=b"",
            )

        backend = RemoteDesktopPortalBackend(
            token_store=store,
            python_binary=sys.executable,
            runner=_runner,
        )
        st = backend.probe_status()
        assert st.has_local_token is True
        assert st.permission_store_state == perm_state
        assert st.enrolled is expected_enrolled


def test_resolve_portal_python_requires_gio_glib_and_atspi() -> None:
    seen_probes: list[str] = []

    def _runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes, timeout
        seen_probes.append(args[2])
        return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")

    resolved = resolve_portal_python(configured_python=sys.executable, runner=_runner)
    assert resolved == sys.executable
    assert len(seen_probes) == 1
    assert "gi.repository.Gio" in seen_probes[0]
    assert "gi.repository.GLib" in seen_probes[0]
    assert "gi.repository.Atspi" in seen_probes[0]


# ---------------------------------------------------------------------------
# 4. Blocker 4 — Async Off-Socket Pinning Keeps ControlSocket / STOP < 50 ms
# ---------------------------------------------------------------------------


def test_slow_atspi_pin_never_blocks_control_socket_stop_or_cancel(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "pin.sock"
    pin_started = threading.Event()
    pin_cancelled = threading.Event()

    class _Audio:
        def __init__(self) -> None:
            self.capture_started = threading.Event()

        def target_nodes(self) -> tuple[str | None, str | None]:
            return ("in", "out")

        def check_health(self) -> AudioHealth:
            return AudioHealth(
                ok=True,
                input_device=AudioDevice(1, "in", "Mic", "source", False, "RUNNING"),
                output_device=AudioDevice(2, "out", "Spk", "sink", False, "RUNNING"),
            )

        def capture_16k(
            self, stop_event: threading.Event, *, max_seconds: float = 120.0
        ) -> bytearray:
            self.capture_started.set()
            stop_event.wait(timeout=max(0.05, float(max_seconds)))
            return bytearray(b"\x01\x02" * 200)

        def play_stream(self, chunks: Any, *, cancel_event: Any = None) -> float:
            del cancel_event
            for _ in chunks:
                pass
            return 0.1

        def flush(self) -> float:
            return 0.2

    class _SlowPinPaster:
        def __init__(self) -> None:
            self.paste_calls = 0

        def pin_focused_target(self, *, cancel_event: threading.Event | None = None) -> PinResult:
            pin_started.set()
            if cancel_event is not None and cancel_event.wait(timeout=1.5):
                pin_cancelled.set()
                return PinResult(pinned=None, reason="cancelled")
            return PinResult(pinned=_orca_pin(), reason="pinned", target_app="orca-ide")

        def paste_pinned_target(
            self,
            target: PinnedPasteTarget,
            text: str,
            *,
            cancel_event: threading.Event | None = None,
        ) -> PasteResult:
            del target, text, cancel_event
            self.paste_calls += 1
            return PasteResult(status="pasted", reason="ok")

    audio = _Audio()
    paster = _SlowPinPaster()
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("Slow pin cancelled",)),
        tts=MockTts(),
        clipboard=DryRunClipboard(),
        paster=paster,
        socket_path=sock_path,
        dictate_auto_paste=True,
        audio_cues=False,
        install_sigusr1=False,
    )
    server = daemon.start_server()
    try:
        r1 = send_control_command(sock_path, "TOGGLE DICTATE", timeout=1.0)
        assert r1.ok is True
        assert audio.capture_started.wait(timeout=1.0) is True

        # Second TOGGLE DICTATE must return immediately (< 100 ms) despite 1.5s slow pin!
        t0 = time.perf_counter()
        r2 = send_control_command(sock_path, "TOGGLE DICTATE", timeout=1.0)
        toggle_ms = (time.perf_counter() - t0) * 1000.0
        assert r2.ok is True
        assert toggle_ms < 100.0, f"TOGGLE DICTATE blocked socket for {toggle_ms:.1f}ms"
        assert pin_started.wait(timeout=1.0) is True

        # STOP over the real control socket while pin is still blocked MUST be < 50 ms!
        t_stop = time.perf_counter()
        r_stop = send_control_command(sock_path, "STOP", timeout=1.0)
        stop_ms = (time.perf_counter() - t_stop) * 1000.0
        assert r_stop.ok is True
        assert stop_ms < 50.0, f"STOP blocked for {stop_ms:.1f}ms during slow pin"
        assert pin_cancelled.wait(timeout=1.0) is True
        assert daemon.wait_for_idle(timeout=2.0) is True
        assert paster.paste_calls == 0
    finally:
        daemon.shutdown()
        server.close()


def test_stale_pin_from_cancelled_turn_never_leaks_into_next_turn() -> None:
    release_stale_pin = threading.Event()
    stale_pin_entered = threading.Event()
    stale_pin_obj = _orca_pin(has_editable_text_iface=True)
    fresh_pin_obj = _orca_pin(has_editable_text_iface=True)

    class _Audio:
        def __init__(self) -> None:
            self.capture_started = threading.Event()

        def target_nodes(self) -> tuple[str | None, str | None]:
            return ("in", "out")

        def check_health(self) -> AudioHealth:
            return AudioHealth(
                ok=True,
                input_device=AudioDevice(1, "in", "Mic", "source", False, "RUNNING"),
                output_device=AudioDevice(2, "out", "Spk", "sink", False, "RUNNING"),
            )

        def capture_16k(
            self, stop_event: threading.Event, *, max_seconds: float = 120.0
        ) -> bytearray:
            self.capture_started.set()
            stop_event.wait(timeout=max(0.05, float(max_seconds)))
            return bytearray(b"\x01\x02" * 200)

        def play_stream(self, chunks: Any, *, cancel_event: Any = None) -> float:
            del cancel_event
            for _ in chunks:
                pass
            return 0.1

        def flush(self) -> float:
            return 0.1

    class _RacePaster:
        def __init__(self) -> None:
            self.pin_num = 0
            self.pasted_pins: list[PinnedPasteTarget] = []

        def pin_focused_target(self, *, cancel_event: threading.Event | None = None) -> PinResult:
            del cancel_event
            self.pin_num += 1
            if self.pin_num == 1:
                stale_pin_entered.set()
                release_stale_pin.wait(timeout=2.0)
                return PinResult(pinned=stale_pin_obj, reason="pinned", target_app="orca-ide")
            return PinResult(pinned=fresh_pin_obj, reason="pinned", target_app="orca-ide")

        def paste_pinned_target(
            self,
            target: PinnedPasteTarget,
            text: str,
            *,
            cancel_event: threading.Event | None = None,
        ) -> PasteResult:
            del text, cancel_event
            self.pasted_pins.append(target)
            return PasteResult(status="pasted", reason="ok", backend="atspi_editable_text")

    audio = _Audio()
    paster = _RacePaster()
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("Turn 1 cancelled", "Turn 2 fresh")),
        tts=MockTts(),
        clipboard=DryRunClipboard(),
        paster=paster,
        dictate_auto_paste=True,
        audio_cues=False,
    )
    # Turn 1: stop dictation -> stale pin blocks; cancel Turn 1 immediately.
    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("dictate").ok is True
    assert stale_pin_entered.wait(timeout=1.0) is True
    assert daemon.handle_cancel().ok is True

    # Start Turn 2 BEFORE releasing stale Turn 1 pin; release stale pin mid-Turn 2.
    audio.capture_started.clear()
    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    release_stale_pin.set()
    time.sleep(0.05)
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True

    assert paster.pasted_pins == [fresh_pin_obj]
    assert stale_pin_obj.consumed is False


def test_portal_backend_cancels_in_flight_real_worker_subprocess(tmp_path: Path) -> None:
    store = PortalTokenStore(tmp_path / "remote-desktop-paste.json")
    store.write_token("tok-cancel-live")
    marker = tmp_path / "cleaned_up.txt"
    fake_worker = tmp_path / "slow_portal_worker.py"
    fake_worker.write_text(
        "import json, pathlib, signal, sys, time\n"
        "sys.stdin.read()\n"
        "def _on_term(_s, _f):\n"
        f"    pathlib.Path({str(marker)!r}).write_text('sigterm_ok', encoding='utf-8')\n"
        "    sys.stdout.write(json.dumps({'ok': False, 'status': 'skipped', "
        "'reason': 'cancelled', 'new_restore_token': 'tok-rotated-on-cancel'}))\n"
        "    sys.stdout.flush()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    backend = RemoteDesktopPortalBackend(
        token_store=store,
        python_binary=sys.executable,
        worker_script=fake_worker,
        start_timeout_s=3.0,
        paste_timeout_s=5.0,
    )
    # Bypass probe since sys.executable in .venv has no gi, pointing directly to fake_worker.
    backend._resolved_python = sys.executable
    backend._python_checked = True

    cancel_ev = threading.Event()
    timer = threading.Timer(0.1, cancel_ev.set)
    timer.start()
    digest, byte_len = _sha256("Cancelled dictation")
    t0 = time.perf_counter()
    try:
        res = backend.paste_ctrl_v(
            _orca_pin(),
            clipboard_sha256=digest,
            clipboard_byte_len=byte_len,
            cancel_event=cancel_ev,
        )
    finally:
        timer.cancel()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert res.status == "skipped"
    assert res.reason == "cancelled"
    assert marker.read_text(encoding="utf-8") == "sigterm_ok"
    # Even on cancel, a cleanly flushed rotated token is preserved safely!
    assert store.read_token() == "tok-rotated-on-cancel"


# ---------------------------------------------------------------------------
# 5. Blocker 5 — Ambiguous Active Windows, Chromium Hydration & Tail-First DFS
# ---------------------------------------------------------------------------


def test_atspi_worker_rejects_multi_active_windows_and_modal_dialogs() -> None:
    class _FakeStateSet:
        def __init__(self, states: set[str]) -> None:
            self._states = states

        def contains(self, st: str) -> bool:
            return st in self._states

        def get_states(self) -> list[Any]:
            return [SimpleNamespace(value_nick=s) for s in self._states]

    class _FakeNode:
        def __init__(
            self,
            name: str,
            role: str,
            states: set[str],
            children: list[Any] | None = None,
            pid: int = 1,
            toolkit: str = "Chromium",
            attrs: dict[str, str] | None = None,
        ) -> None:
            self._name = name
            self._role = role
            self._states = states
            self._children = list(children or [])
            self._pid = pid
            self._toolkit = toolkit
            self._attrs = dict(attrs or {})

        def get_name(self) -> str:
            return self._name

        def get_role_name(self) -> str:
            return self._role

        def get_process_id(self) -> int:
            return self._pid

        def get_toolkit_name(self) -> str:
            return self._toolkit

        def get_state_set(self) -> _FakeStateSet:
            return _FakeStateSet(self._states)

        def get_child_count(self) -> int:
            return len(self._children)

        def get_child_at_index(self, idx: int) -> Any:
            return self._children[idx]

        def get_attributes(self) -> dict[str, str]:
            return self._attrs

        def get_collection_iface(self) -> None:
            return None

    fake_atspi = SimpleNamespace(
        StateType=SimpleNamespace(
            ACTIVE="active",
            SHOWING="showing",
            MODAL="modal",
            FOCUSED="focused",
        )
    )

    # 1. Two simultaneously ACTIVE windows -> ambiguous_active_window
    orca_app = _FakeNode(
        "orca-ide", "application", set(),
        [_FakeNode("Orca", "frame", {"active", "showing"})], pid=100,
    )
    other_app = _FakeNode(
        "polkit", "application", set(),
        [_FakeNode("Auth", "dialog", {"active", "showing", "modal"})], pid=200,
    )
    desktop_two = _FakeNode("desktop", "desktop frame", set(), [orca_app, other_app])
    app, win, idx, reason = _atspi_worker._find_unique_active_window(
        fake_atspi, desktop_two, preferred_pid=100
    )
    assert (app, win, idx, reason) == (None, None, -1, "ambiguous_active_window")

    # 2. Orca ACTIVE + showing GNOME Shell modal dialog (even if not yet ACTIVE) -> ambiguous
    shell_app = _FakeNode(
        "gnome-shell", "application", set(),
        [_FakeNode("Remote Desktop", "dialog", {"showing", "modal"})], pid=300,
    )
    desktop_modal = _FakeNode("desktop", "desktop frame", set(), [orca_app, shell_app])
    _, _, _, reason_modal = _atspi_worker._find_unique_active_window(
        fake_atspi, desktop_modal, preferred_pid=100
    )
    assert reason_modal == "ambiguous_active_window"

    # 3. Single active window with 300 chat history siblings before composer at index 300 -> found!
    history = [_FakeNode(f"msg {i}", "paragraph", {"showing"}) for i in range(300)]
    composer = _FakeNode(
        "Chat composer",
        "entry",
        {"editable", "focused", "multi-line", "sensitive", "showing", "visible"},
        attrs={"class": "tiptap ProseMirror", "xml-roles": "textbox"},
    )
    doc = _FakeNode("Orca", "document web", {"showing"}, [*history, composer])
    frame = _FakeNode("Orca", "frame", {"active", "showing"}, [doc])
    app_long = _FakeNode("orca-ide", "application", set(), [frame], pid=100)
    node, path, _, _ = _atspi_worker._find_focused_in_window(
        fake_atspi, app_long, frame, 0, deadline=time.monotonic() + 1.0
    )
    assert node is composer
    assert path == [0, 0, 300]

    # 4. Lazy Chromium hydration: attempt 1 returns `document web`, attempt 2 exposes entry
    calls = [0]

    class _LazyDoc(_FakeNode):
        def get_child_count(self) -> int:
            calls[0] += 1
            return 0 if calls[0] <= 2 else 1

        def get_child_at_index(self, idx: int) -> Any:
            return composer

    lazy_doc = _LazyDoc("Orca", "document web", {"focused", "showing"}, [])
    lazy_frame = _FakeNode("Orca", "frame", {"active", "showing"}, [lazy_doc])
    lazy_app = _FakeNode("orca-ide", "application", set(), [lazy_frame], pid=100)
    hydrated_node, _, _, _ = _atspi_worker._find_focused_in_window(
        fake_atspi, lazy_app, lazy_frame, 0, deadline=time.monotonic() + 1.0
    )
    assert hydrated_node is composer

    # 5. input_type mismatch caught by targets_match and _snapshots_match
    p1 = _orca_pin().snapshot
    p1_fields = {f: getattr(p1, f) for f in p1.__dataclass_fields__}
    p2 = TargetSnapshot(**{**p1_fields, "input_type": "password"})
    assert targets_match(p1, p2) is False
    cur_pw = {
        **p1.to_pin_dict(),
        "focused_found": True,
        "input_type": "password",
        "states": list(p1.states),
    }
    assert _atspi_worker._snapshots_match(p1.to_pin_dict(), cur_pw) is False


# ---------------------------------------------------------------------------
# 6. Token Store, Backend Rotation/Scrubbing, CLI & Config
# ---------------------------------------------------------------------------


def test_portal_token_store_permissions_and_symlink_safety(tmp_path: Path) -> None:
    token_path = tmp_path / "state" / "hushfin" / "remote-desktop-paste.json"
    store = PortalTokenStore(token_path)
    assert store.read_token() is None

    store.write_token("secret-restore-token-abc", caller_app_id="")
    assert stat.S_IMODE(token_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert store.read_token() == "secret-restore-token-abc"

    token_path.chmod(0o644)
    assert store.read_token() is None
    token_path.chmod(0o600)
    assert store.read_token() == "secret-restore-token-abc"

    assert store.delete_token() is True
    assert store.delete_token() is False

    target = tmp_path / "decoy.json"
    target.write_text('{"restore_token": "evil"}', encoding="utf-8")
    token_path.symlink_to(target)
    assert store.read_token() is None
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.write_token("should-not-follow")
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.delete_token()


def test_portal_backend_scrubs_tokens_and_clipboard_digest_and_preserves_editable_text(
    tmp_path: Path,
) -> None:
    store = PortalTokenStore(tmp_path / "remote-desktop-paste.json")
    secret_tok = "super-secret-portal-token-xyz987"
    rotated_tok = "rotated-portal-token-abc654"
    digest, byte_len = _sha256("Private draft text")
    store.write_token(secret_tok)

    def _runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        # Neither token nor digest may ever appear in argv!
        assert secret_tok not in " ".join(args)
        assert digest not in " ".join(args)
        req = json.loads(stdin_bytes.decode("utf-8"))
        assert req["clipboard_sha256"] == digest
        assert req["clipboard_byte_len"] == byte_len
        assert "text" not in req
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps(
                {
                    "ok": False,
                    "status": "skipped",
                    "reason": "portal_denied",
                    "backend": "wayland_remote_desktop_portal",
                    "invalidate_token": True,
                    "detail": f"denied tok={secret_tok} rot={rotated_tok} dig={digest}",
                }
            ).encode(),
            stderr=b"",
        )

    backend = RemoteDesktopPortalBackend(
        token_store=store,
        python_binary=sys.executable,
        runner=_runner,
    )
    res = backend.paste_ctrl_v(
        _orca_pin(),
        clipboard_sha256=digest,
        clipboard_byte_len=byte_len,
    )
    assert res.status == "skipped"
    assert res.reason == "portal_denied"
    assert store.read_token() is None
    assert secret_tok not in res.detail
    assert digest not in res.detail

    # Non-Orca target refused
    store.write_token(secret_tok)
    r_non = backend.paste_ctrl_v(
        _scratch_chat_pin(),
        clipboard_sha256=digest,
        clipboard_byte_len=byte_len,
    )
    assert r_non.reason == "portal_target_not_orca_chat"


def test_atspi_paster_preserves_editable_text_and_delegates_digest_to_portal(
    tmp_path: Path,
) -> None:
    seen_portal: list[tuple[str, int]] = []

    class _SpyPortal:
        def paste_ctrl_v(
            self,
            target: PinnedPasteTarget,
            *,
            clipboard_sha256: str,
            clipboard_byte_len: int,
            cancel_event: threading.Event | None = None,
        ) -> PasteResult:
            del cancel_event
            seen_portal.append((clipboard_sha256, clipboard_byte_len))
            return PasteResult(
                status="pasted",
                reason="ok",
                backend="wayland_remote_desktop_portal",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )

    atspi_actions: list[str] = []

    def _atspi_runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        atspi_actions.append(json.loads(stdin_bytes.decode("utf-8"))["action"])
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps(
                {
                    "ok": True,
                    "status": "pasted",
                    "reason": "ok",
                    "backend": "atspi_editable_text",
                    "verified": True,
                }
            ).encode(),
            stderr=b"",
        )

    paster = AtspiDictationPaster(
        portal_backend=_SpyPortal(),
        python_binary=sys.executable,
        runner=_atspi_runner,
    )
    r_ed = paster.paste_pinned_target(_orca_pin(has_editable_text_iface=True), "AT-SPI editor")
    assert r_ed.backend == "atspi_editable_text"
    assert seen_portal == []
    assert atspi_actions == ["paste"]

    draft = "Orca native draft äöüß"
    expected_digest, expected_len = _sha256(draft)
    pin = _orca_pin(has_editable_text_iface=False)
    r_p1 = paster.paste_pinned_target(pin, draft)
    assert r_p1.status == "pasted"
    assert r_p1.backend == "wayland_remote_desktop_portal"
    assert seen_portal == [(expected_digest, expected_len)]

    # Duplicate attempt blocked
    r_p2 = paster.paste_pinned_target(pin, draft)
    assert r_p2.reason == "duplicate_paste_prevented"
    assert len(seen_portal) == 1

    # Config & CLI revoke reports gnome_permission_store_modified=False
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[hushfin]\ndictate_auto_paste = true\ndictate_paste_portal = true\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path, env={"XDG_STATE_HOME": str(tmp_path / "state")})
    assert loaded.dictate_paste_portal is True
    assert HushfinConfig().dictate_paste_portal is False
    doc = run_doctor(loaded)
    assert "orca_native_wayland_ready" in doc["dictate_paste"]
    assert "portal_has_local_token" in doc["dictate_paste"]


def test_cli_portal_paste_revoke_explains_local_vs_gnome_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[hushfin]\ndictate_paste_portal = true\n", encoding="utf-8")
    loaded = load_config(cfg_path)
    store = PortalTokenStore(loaded.portal_paste_token_path)
    store.write_token("local-tok")

    rc = cli_main(["--config", str(cfg_path), "portal-paste", "revoke", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["revoked"] is True
    assert out["gnome_permission_store_modified"] is False
    assert "PermissionStore" in out["detail"]
    assert store.read_token() is None


# ---------------------------------------------------------------------------
# 7. Real Isolated Private dbus-run-session Fake Portal E2E (All 5 Blockers!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("dbus-run-session") is None or not Path("/usr/bin/python3").exists(),
    reason="requires dbus-run-session and system /usr/bin/python3 with PyGObject Gio",
)
def test_real_dbus_disposable_fake_portal_e2e_covers_all_blockers(tmp_path: Path) -> None:
    """E2E on isolated private dbus-daemon covering all portal blockers."""
    fake_portal_py = tmp_path / "fake_portal_service.py"
    fake_portal_py.write_text(
        """
import json
import sys
from gi.repository import Gio, GLib

PORTAL_XML = '''
<node>
  <interface name="org.freedesktop.portal.RemoteDesktop">
    <method name="CreateSession">
      <arg type="a{sv}" name="options" direction="in"/>
      <arg type="o" name="handle" direction="out"/>
    </method>
    <method name="SelectDevices">
      <arg type="o" name="session_handle" direction="in"/>
      <arg type="a{sv}" name="options" direction="in"/>
      <arg type="o" name="handle" direction="out"/>
    </method>
    <method name="Start">
      <arg type="o" name="session_handle" direction="in"/>
      <arg type="s" name="parent_window" direction="in"/>
      <arg type="a{sv}" name="options" direction="in"/>
      <arg type="o" name="handle" direction="out"/>
    </method>
    <method name="NotifyKeyboardKeysym">
      <arg type="o" name="session_handle" direction="in"/>
      <arg type="a{sv}" name="options" direction="in"/>
      <arg type="i" name="keysym" direction="in"/>
      <arg type="u" name="state" direction="in"/>
    </method>
    <property name="AvailableDeviceTypes" type="u" access="read"/>
    <property name="version" type="u" access="read"/>
  </interface>
</node>
'''

REQUEST_XML = '''
<node>
  <interface name="org.freedesktop.portal.Request">
    <method name="Close"/>
    <signal name="Response">
      <arg type="u" name="response"/>
      <arg type="a{sv}" name="results"/>
    </signal>
  </interface>
</node>
'''

SESSION_XML = '''
<node>
  <interface name="org.freedesktop.portal.Session">
    <method name="Close"/>
  </interface>
</node>
'''

PERM_XML = '''
<node>
  <interface name="org.freedesktop.impl.portal.PermissionStore">
    <method name="Lookup">
      <arg type="s" name="table" direction="in"/>
      <arg type="s" name="id" direction="in"/>
      <arg type="a{sas}" name="permissions" direction="out"/>
      <arg type="v" name="data" direction="out"/>
    </method>
  </interface>
</node>
'''

CTRL_XML = '''
<node>
  <interface name="org.hushfin.TestFakePortal">
    <method name="Configure">
      <arg type="s" name="json_cfg" direction="in"/>
    </method>
    <method name="GetLog">
      <arg type="s" name="json_log" direction="out"/>
    </method>
  </interface>
</node>
'''

bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
portal_info = Gio.DBusNodeInfo.new_for_xml(PORTAL_XML).interfaces[0]
req_info = Gio.DBusNodeInfo.new_for_xml(REQUEST_XML).interfaces[0]
sess_info = Gio.DBusNodeInfo.new_for_xml(SESSION_XML).interfaces[0]
perm_info = Gio.DBusNodeInfo.new_for_xml(PERM_XML).interfaces[0]
ctrl_info = Gio.DBusNodeInfo.new_for_xml(CTRL_XML).interfaces[0]

state = {
    "perm_entries": {},  # token -> (dict[str, list[str]], str_data)
    "perm_error": False,
    "start_mode": "ok",  # ok | deny | stall | delay_ok
    "start_delay_ms": 0,
    "start_devices": 1,
    "next_token": "tok-dbus-1",
    "fail_key_call": None,
    "events": [],
    "keysyms": [],
    "closed_requests": [],
    "closed_sessions": [],
    "selected_types": [],
    "selected_persist": [],
}

def _sender_tok(sender):
    return sender.lstrip(":").replace(".", "_")

def _reg_request(req_path):
    def _on_req_call(conn, sender, path, iface, method, params, inv):
        if method == "Close":
            state["closed_requests"].append(path)
            inv.return_value(None)
    bus.register_object(req_path, req_info, _on_req_call, None, None)

def _reg_session(sess_path):
    def _on_sess_call(conn, sender, path, iface, method, params, inv):
        if method == "Close":
            state["closed_sessions"].append(path)
            inv.return_value(None)
    bus.register_object(sess_path, sess_info, _on_sess_call, None, None)

def _emit_response(req_path, code, results_dict):
    variant_dict = {}
    for k, v in results_dict.items():
        if isinstance(v, int):
            variant_dict[k] = GLib.Variant("u", v)
        else:
            variant_dict[k] = GLib.Variant("s", str(v))
    bus.emit_signal(
        None,
        req_path,
        "org.freedesktop.portal.Request",
        "Response",
        GLib.Variant("(ua{sv})", (code, variant_dict)),
    )
    return False

def _on_portal_call(conn, sender, path, iface, method, params, inv):
    st = _sender_tok(sender)
    if method == "CreateSession":
        opts = params.unpack()[0]
        req_path = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        sess_path = f"/org/freedesktop/portal/desktop/session/{st}/{opts['session_handle_token']}"
        _reg_request(req_path)
        _reg_session(sess_path)
        state["events"].append("CreateSession")
        inv.return_value(GLib.Variant("(o)", (req_path,)))
        GLib.idle_add(_emit_response, req_path, 0, {"session_handle": sess_path})
    elif method == "SelectDevices":
        sess_path, opts = params.unpack()
        req_path = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        _reg_request(req_path)
        state["selected_types"].append(int(opts.get("types", 0)))
        state["selected_persist"].append(int(opts.get("persist_mode", 0)))
        state["events"].append("SelectDevices")
        inv.return_value(GLib.Variant("(o)", (req_path,)))
        GLib.idle_add(_emit_response, req_path, 0, {})
    elif method == "Start":
        sess_path, parent, opts = params.unpack()
        req_path = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        _reg_request(req_path)
        state["events"].append("Start")
        inv.return_value(GLib.Variant("(o)", (req_path,)))
        mode = state["start_mode"]
        if mode == "ok":
            tok = state["next_token"]
            if tok:
                state["perm_entries"][tok] = ({"": ["yes"]}, "gnome-restore-blob")
            GLib.idle_add(
                _emit_response,
                req_path,
                0,
                {"devices": state["start_devices"], "restore_token": tok},
            )
        elif mode == "delay_ok":
            tok = state["next_token"]
            if tok:
                state["perm_entries"][tok] = ({"": ["yes"]}, "gnome-restore-blob")
            GLib.timeout_add(
                max(50, int(state["start_delay_ms"])),
                _emit_response,
                req_path,
                0,
                {"devices": state["start_devices"], "restore_token": tok},
            )
        elif mode == "deny":
            GLib.idle_add(_emit_response, req_path, 1, {})
        elif mode == "stall":
            pass
    elif method == "NotifyKeyboardKeysym":
        sess_path, opts, sym, kstate = params.unpack()
        state["keysyms"].append([int(sym), int(kstate)])
        if state["fail_key_call"] is not None and len(state["keysyms"]) == state["fail_key_call"]:
            inv.return_dbus_error("org.freedesktop.portal.Error.Failed", "injected key failure")
            return
        inv.return_value(None)

def _on_portal_prop(conn, sender, path, iface, prop):
    if prop == "AvailableDeviceTypes":
        return GLib.Variant("u", 7)
    if prop == "version":
        return GLib.Variant("u", 2)
    return None

def _on_perm_call(conn, sender, path, iface, method, params, inv):
    if method == "Lookup":
        if state["perm_error"]:
            inv.return_dbus_error("org.freedesktop.DBus.Error.Failed", "store unavailable")
            return
        table, item_id = params.unpack()
        entry = state["perm_entries"].get(item_id) if table == "remote-desktop" else None
        if entry is None:
            inv.return_dbus_error("org.freedesktop.portal.Error.NotFound", "No entry")
            return
        perms, blob = entry
        inv.return_value(GLib.Variant("(a{sas}v)", (perms, GLib.Variant("s", blob))))

def _on_ctrl_call(conn, sender, path, iface, method, params, inv):
    if method == "Configure":
        cfg = json.loads(params.unpack()[0])
        for key in (
            "start_mode",
            "start_delay_ms",
            "start_devices",
            "next_token",
            "fail_key_call",
            "perm_error",
        ):
            if key in cfg:
                state[key] = cfg[key]
        if "set_perm" in cfg:
            tok, perms, blob = cfg["set_perm"]
            state["perm_entries"][tok] = (perms, blob)
        if cfg.get("clear_perms"):
            state["perm_entries"].clear()
        if cfg.get("reset_log"):
            state["events"].clear()
            state["keysyms"].clear()
            state["closed_requests"].clear()
            state["closed_sessions"].clear()
            state["selected_types"].clear()
            state["selected_persist"].clear()
        inv.return_value(None)
    elif method == "GetLog":
        out = {
            "events": list(state["events"]),
            "keysyms": list(state["keysyms"]),
            "closed_requests": list(state["closed_requests"]),
            "closed_sessions": list(state["closed_sessions"]),
            "selected_types": list(state["selected_types"]),
            "selected_persist": list(state["selected_persist"]),
        }
        inv.return_value(GLib.Variant("(s)", (json.dumps(out),)))

bus.register_object(
    "/org/freedesktop/portal/desktop", portal_info, _on_portal_call, _on_portal_prop, None
)
bus.register_object(
    "/org/freedesktop/impl/portal/PermissionStore", perm_info, _on_perm_call, None, None
)
bus.register_object("/org/hushfin/TestFakePortal", ctrl_info, _on_ctrl_call, None, None)

_none = Gio.BusNameOwnerFlags.NONE
Gio.bus_own_name_on_connection(bus, "org.freedesktop.portal.Desktop", _none, None, None)
Gio.bus_own_name_on_connection(
    bus, "org.freedesktop.impl.portal.PermissionStore", _none, None, None
)
Gio.bus_own_name_on_connection(bus, "org.hushfin.TestFakePortal", _none, None, None)

sys.stdout.write("READY\\n")
sys.stdout.flush()
GLib.MainLoop().run()
""".lstrip(),
        encoding="utf-8",
    )

    driver_py = tmp_path / "run_driver.py"
    worker_path = Path(_portal_worker.__file__).resolve()
    paste_path = Path(__file__).resolve().parents[1] / "src" / "hushfin" / "clipboard" / "paste.py"
    driver_py.write_text(
        f"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from gi.repository import Gio, GLib

spec = importlib.util.spec_from_file_location("pw", {str(worker_path)!r})
pw = importlib.util.module_from_spec(spec)
sys.modules["pw"] = pw
spec.loader.exec_module(pw)

svc = subprocess.Popen(
    ["/usr/bin/python3", {str(fake_portal_py)!r}],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)
try:
    line = svc.stdout.readline().strip()
    assert line == "READY", f"fake portal did not start: {{line!r}}"
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

    def cfg(**kw):
        bus.call_sync(
            "org.hushfin.TestFakePortal",
            "/org/hushfin/TestFakePortal",
            "org.hushfin.TestFakePortal",
            "Configure",
            GLib.Variant("(s)", (json.dumps(kw),)),
            None,
            Gio.DBusCallFlags.NONE,
            1000,
            None,
        )

    def get_log():
        rep = bus.call_sync(
            "org.hushfin.TestFakePortal",
            "/org/hushfin/TestFakePortal",
            "org.hushfin.TestFakePortal",
            "GetLog",
            None,
            GLib.VariantType("(s)"),
            Gio.DBusCallFlags.NONE,
            1000,
            None,
        )
        return json.loads(rep.unpack()[0])

    client = pw.GioPortalClient(Gio, GLib, caller_app_id="")
    caps = client.probe_capabilities()
    assert caps["portal_available"] is True and caps["keyboard_supported"] is True

    # 1. Explicit keyboard-only enrollment
    enr = pw.execute_portal_enroll(client, timeout_s=5.0)
    assert enr["ok"] is True and enr["restore_token"] == "tok-dbus-1"
    log1 = get_log()
    assert log1["selected_types"] == [1] and log1["selected_persist"] == [2]
    assert log1["keysyms"] == [] and len(log1["closed_sessions"]) == 1

    # 2. Normal Ctrl+V paste with token rotation + clipboard match
    cfg(reset_log=True, next_token="tok-dbus-2", start_mode="ok")
    p_ok = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        clipboard_check=lambda: "match",
        restore_token="tok-dbus-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_ok["ok"] is True and p_ok["new_restore_token"] == "tok-dbus-2"
    assert get_log()["keysyms"] == [
        [pw.KEYSYM_CONTROL_L, 1],
        [pw.KEYSYM_V, 1],
        [pw.KEYSYM_V, 0],
        [pw.KEYSYM_CONTROL_L, 0],
    ]

    # 3. Blocker 3: Empty perms / mismatched app_id / PermissionStore error -> ZERO Start calls!
    cfg(reset_log=True, set_perm=["tok-empty", {{}}, "blob"])
    r_empty = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=lambda: "match",
        restore_token="tok-empty", hold_s=0.0, settle_s=0.0,
    )
    assert r_empty["reason"] == "portal_grant_revoked" and get_log()["events"] == []

    cfg(reset_log=True, set_perm=["tok-other", {{"org.other.App": ["yes"]}}, "blob"])
    r_mis = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=lambda: "match",
        restore_token="tok-other", hold_s=0.0, settle_s=0.0,
    )
    assert r_mis["reason"] == "portal_app_id_mismatch" and get_log()["events"] == []

    cfg(reset_log=True, perm_error=True)
    r_unk = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=lambda: "match",
        restore_token="tok-dbus-2", hold_s=0.0, settle_s=0.0,
    )
    assert r_unk["reason"] == "portal_permission_unverified" and get_log()["events"] == []
    cfg(perm_error=False)

    # 4. Blocker 1: Clipboard changes DURING Start -> ZERO keys sent!
    cfg(reset_log=True, next_token="tok-dbus-3", start_mode="ok")
    clip_calls = [0]
    def _clip_changes_after_start():
        clip_calls[0] += 1
        return "match" if clip_calls[0] == 1 else "changed"
    r_clip = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=_clip_changes_after_start,
        restore_token="tok-dbus-2", hold_s=0.0, settle_s=0.0,
    )
    assert r_clip["reason"] == "clipboard_changed" and get_log()["keysyms"] == []

    # 5. Blocker 2: Real SIGTERM cancel during delayed Start -> Request.Close + ZERO keys!
    cfg(reset_log=True, next_token="tok-dbus-4", start_mode="delay_ok", start_delay_ms=400)
    child_code = (
        "import importlib.util, signal, sys, json\\n"
        "from gi.repository import Gio, GLib\\n"
        f"spec = importlib.util.spec_from_file_location('pw', {str(worker_path)!r})\\n"
        "pw = importlib.util.module_from_spec(spec)\\n"
        "sys.modules['pw'] = pw\\n"
        "spec.loader.exec_module(pw)\\n"
        "signal.signal(signal.SIGTERM, pw._handle_sigterm)\\n"
        "c = pw.GioPortalClient(Gio, GLib, caller_app_id='')\\n"
        "res = pw.execute_portal_ctrl_v(\\n"
        "    c, focus_check=lambda: True, clipboard_check=lambda: 'match',\\n"
        "    restore_token='tok-dbus-3', start_timeout_s=2.0, hold_s=0.0, settle_s=0.0,\\n"
        ")\\n"
        "sys.stdout.write(json.dumps(res))\\n"
    )
    child = subprocess.Popen(
        ["/usr/bin/python3", "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.12)
    child.terminate()
    out_c, err_c = child.communicate(timeout=2.0)
    parsed_c = json.loads(out_c)
    assert parsed_c["reason"] == "cancelled", parsed_c
    log_c = get_log()
    assert log_c["keysyms"] == []
    assert len(log_c["closed_requests"]) == 1
    assert len(log_c["closed_sessions"]) == 1

    # 6. Stalled Start timeout -> Request.Close() + ZERO GLib source_remove warnings!
    cfg(reset_log=True, start_mode="stall")
    p_stall = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        clipboard_check=lambda: "match",
        restore_token="tok-dbus-3",
        start_timeout_s=0.15,
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_stall["reason"] == "portal_reauthorization_required"
    log_s = get_log()
    assert len(log_s["closed_requests"]) == 1 and len(log_s["closed_sessions"]) == 1

    # 7. Exact keyboard-only devices check rejects devices=3 (keyboard+pointer)
    cfg(reset_log=True, start_mode="ok", start_devices=3, next_token="tok-dbus-5")
    p_dev = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=lambda: "match",
        restore_token="tok-dbus-3", hold_s=0.0, settle_s=0.0,
    )
    assert p_dev["reason"] == "portal_keyboard_denied" and get_log()["keysyms"] == []

    # 8. Failed NotifyKeyboardKeysym on `v` press -> releases Control_L and never retries!
    cfg(reset_log=True, start_mode="ok", start_devices=1, next_token="tok-dbus-6", fail_key_call=2)
    p_err = pw.execute_portal_ctrl_v(
        client, focus_check=lambda: True, clipboard_check=lambda: "match",
        restore_token="tok-dbus-5", hold_s=0.0, settle_s=0.0,
    )
    assert p_err["status"] == "failed" and p_err["reason"] == "portal_input_error"
    assert get_log()["keysyms"] == [
        [pw.KEYSYM_CONTROL_L, 1],
        [pw.KEYSYM_V, 1],
        [pw.KEYSYM_CONTROL_L, 0],
    ]
    print("PRIVATE_DBUS_PORTAL_ALL_BLOCKERS_OK")
finally:
    svc.terminate()
    try:
        svc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        svc.kill()
""".lstrip(),
        encoding="utf-8",
    )

    del paste_path
    env = dict(os.environ)
    env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    proc = subprocess.run(
        ["dbus-run-session", "--", "/usr/bin/python3", str(driver_py)],
        capture_output=True,
        text=True,
        env=env,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PRIVATE_DBUS_PORTAL_ALL_BLOCKERS_OK" in proc.stdout
    assert "was not found when attempting to remove it" not in proc.stderr
