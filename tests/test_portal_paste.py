"""Tests for GNOME Wayland RemoteDesktop v2 keyboard-only Ctrl+V paste and clipboard ownership."""

from __future__ import annotations

import json
import os
import shutil
import signal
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
from hushfin.clipboard.wayland import (
    PLAIN_UTF8_MIME_TYPE,
    ClipboardCopyResult,
    ClipboardError,
    ClipboardOwnershipHandle,
    DryRunClipboard,
    WaylandClipboard,
)
from hushfin.config import HushfinConfig, load_config
from hushfin.control.socket import send_control_command
from hushfin.daemon import HushfinDaemon
from hushfin.interfaces import AudioDevice, AudioHealth
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts

# ---------------------------------------------------------------------------
# Helpers & Doubles
# ---------------------------------------------------------------------------


def _make_pipe_ownership() -> tuple[ClipboardOwnershipHandle, int]:
    """Create a real pipe-backed ownership handle returning `(handle, write_fd)`."""
    r_fd, w_fd = os.pipe()
    return ClipboardOwnershipHandle.from_pipe_fd(r_fd), w_fd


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
# 1. Non-Focus-Stealing Selection Ownership & Explicit Plain UTF-8 `wl-copy`
# ---------------------------------------------------------------------------


def test_wayland_clipboard_tracked_ownership_lifecycle_timeout_takeover_and_detach(
    tmp_path: Path,
) -> None:
    # 1. Forking fake wl-copy: verifies explicit `--type text/plain;charset=utf-8`,
    #    exact readiness on parent exit, live ownership, loss detection, and safe detach.
    child_pid_file = tmp_path / "daemon.pid"
    seen_args_file = tmp_path / "args.json"
    seen_stdin_file = tmp_path / "stdin.bin"
    fake_wl_copy = tmp_path / "fake-wl-copy"
    fake_wl_copy.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, subprocess, sys\n"
        f"pathlib.Path({str(seen_args_file)!r}).write_text(json.dumps(sys.argv[1:]), 'utf-8')\n"
        f"pathlib.Path({str(seen_stdin_file)!r}).write_bytes(sys.stdin.buffer.read())\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
        "    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        ")\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), 'utf-8')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_wl_copy.chmod(0o755)

    clip = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        track_ownership=True,
        wl_copy_binary=str(fake_wl_copy),
        timeout=3.0,
    )
    markup = "#!/bin/bash\n<html><b>literal € 🚀</b></html>"
    res = clip.copy_text(markup)
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert res.mime_type == PLAIN_UTF8_MIME_TYPE
        assert json.loads(seen_args_file.read_text(encoding="utf-8")) == [
            "--type",
            PLAIN_UTF8_MIME_TYPE,
        ]
        assert seen_stdin_file.read_bytes() == markup.encode("utf-8")
        assert res.ownership is not None
        assert res.ownership.is_owned() is True
        fd = res.ownership.ownership_fd()
        assert fd is not None
        assert _portal_worker.check_ownership_fd(fd) == "owned"

        # Detach stops monitoring & closes FD WITHOUT killing the wl-copy daemon (manual Ctrl+V!)
        res.ownership.detach()
        assert res.ownership.is_owned() is False
        os.kill(child_pid, 0)  # still alive!
    finally:
        if res.ownership is not None:
            res.ownership.detach()
        try:
            os.kill(child_pid, signal.SIGTERM)
        except OSError:
            pass

    # 2. Ownership loss when the wl-copy daemon exits (simulating Mutter wl_data_source.cancelled)
    res2 = clip.copy_text("will lose ownership")
    child_pid2 = int(child_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert res2.ownership is not None and res2.ownership.is_owned() is True
        fd2 = res2.ownership.ownership_fd()
        assert fd2 is not None and _portal_worker.check_ownership_fd(fd2) == "owned"
        os.kill(child_pid2, signal.SIGTERM)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and res2.ownership.is_owned():
            time.sleep(0.02)
        assert res2.ownership.is_owned() is False
        assert _portal_worker.check_ownership_fd(fd2) == "lost"
    finally:
        if res2.ownership is not None:
            res2.ownership.detach()
        try:
            os.kill(child_pid2, signal.SIGTERM)
        except OSError:
            pass

    # 3. Instant takeover (clipboard manager grabs selection immediately -> no alive child)
    instant_exit_copy = tmp_path / "fake-wl-copy-instant"
    instant_exit_copy.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.buffer.read()\nsys.exit(0)\n",
        encoding="utf-8",
    )
    instant_exit_copy.chmod(0o755)
    clip_instant = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        track_ownership=True,
        wl_copy_binary=str(instant_exit_copy),
        timeout=2.0,
    )
    res_inst = clip_instant.copy_text("copied but instantly taken over")
    assert res_inst.copied_text == "copied but instantly taken over"
    assert res_inst.ownership is not None
    assert res_inst.ownership.is_owned() is False

    # 4. Bounded readiness timeout -> raises ClipboardError cleanly
    hanging_copy = tmp_path / "fake-wl-copy-hang"
    hanging_copy.write_text(
        f"#!{sys.executable}\nimport sys, time\nsys.stdin.buffer.read()\ntime.sleep(10)\n",
        encoding="utf-8",
    )
    hanging_copy.chmod(0o755)
    clip_hang = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        track_ownership=True,
        wl_copy_binary=str(hanging_copy),
        timeout=0.25,
    )
    t0 = time.perf_counter()
    with pytest.raises(ClipboardError, match="timed out"):
        clip_hang.copy_text("hangs")
    assert time.perf_counter() - t0 < 1.5


def test_portal_worker_has_no_wl_paste_and_enforces_ownership_and_final_focus_gates() -> None:
    # Ensure wl-paste and subprocess execution are completely removed from the portal worker.
    assert not hasattr(_portal_worker, "verify_wayland_clipboard_digest")
    assert not hasattr(_portal_worker, "subprocess")

    # 1. Ownership lost BEFORE Start -> zero portal calls, zero keys
    portal_pre = _FakePortalClient()
    r_pre = _portal_worker.execute_portal_ctrl_v(
        portal_pre,
        focus_check=lambda: "matched",
        ownership_check=lambda: "lost",
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_pre["status"] == "skipped"
    assert r_pre["reason"] == "clipboard_ownership_lost"
    assert portal_pre.calls == []
    assert portal_pre.keysyms == []

    # 2. Transient `target_unavailable` immediately after wl-copy settles to `matched`
    focus_seq = iter(["target_unavailable", "matched", "matched"])
    trace: list[str] = []

    def _trace_focus() -> str:
        val = next(focus_seq)
        trace.append(f"focus:{val}")
        return val

    def _trace_own() -> str:
        trace.append("own:owned")
        return "owned"

    portal_settle = _FakePortalClient(
        start_token="tok-rot-settle",
        on_start=lambda: trace.append("start"),
        on_key_call=lambda idx, _s, _st: trace.append(f"key:{idx}"),
    )
    r_settle = _portal_worker.execute_portal_ctrl_v(
        portal_settle,
        focus_check=_trace_focus,
        ownership_check=_trace_own,
        restore_token="tok-1",
        post_copy_focus_settle_s=0.2,
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_settle["ok"] is True and r_settle["status"] == "pasted"
    # Verify exact final gate ordering after Start: own -> focus -> own -> key:1!
    start_idx = trace.index("start")
    assert trace[start_idx + 1 : start_idx + 5] == [
        "own:owned",
        "focus:matched",
        "own:owned",
        "key:1",
    ]

    # 3. Ownership lost DURING Start (e.g. rich HTML or same-text copy) -> ZERO keys sent!
    own_state = ["owned"]
    portal_mid = _FakePortalClient(
        start_token="tok-rot-own-lost",
        on_start=lambda: own_state.__setitem__(0, "lost"),
    )
    r_mid = _portal_worker.execute_portal_ctrl_v(
        portal_mid,
        focus_check=lambda: "matched",
        ownership_check=lambda: own_state[0],
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_mid["status"] == "skipped"
    assert r_mid["reason"] == "clipboard_ownership_lost"
    assert r_mid["new_restore_token"] == "tok-rot-own-lost"
    assert portal_mid.keysyms == []
    assert len(portal_mid.closed_sessions) == 1

    # 4. Ownership lost RIGHT AFTER final focus_check() -> ZERO keys sent!
    own_calls = [0]

    def _lose_after_final_focus() -> str:
        own_calls[0] += 1
        return "owned" if own_calls[0] <= 2 else "lost"

    portal_late = _FakePortalClient(start_token="tok-rot-late")
    r_late = _portal_worker.execute_portal_ctrl_v(
        portal_late,
        focus_check=lambda: "matched",
        ownership_check=_lose_after_final_focus,
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_late["status"] == "skipped"
    assert r_late["reason"] == "clipboard_ownership_lost"
    assert portal_late.keysyms == []


# ---------------------------------------------------------------------------
# 2. Cancellation, PermissionStore, Off-Socket Pin & AT-SPI Ambiguity Regressions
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
    assert time.perf_counter() - t0 < 0.8
    assert sigterm_marker.read_text(encoding="utf-8") == "clean"


def test_execute_portal_ctrl_v_output_boundary_cancel_releases_control_l() -> None:
    cancelled = [False]
    portal = _FakePortalClient(
        start_token="tok-cancel-mid",
        on_key_call=lambda idx, _sym, _st: cancelled.__setitem__(0, True) if idx == 1 else None,
    )
    res = _portal_worker.execute_portal_ctrl_v(
        portal,
        focus_check=lambda: "matched",
        ownership_check=lambda: "owned",
        restore_token="tok-1",
        is_cancelled=lambda: cancelled[0],
        hold_s=0.0,
        settle_s=0.0,
    )
    assert res["status"] == "skipped"
    assert res["reason"] == "cancelled"
    assert res["new_restore_token"] == "tok-cancel-mid"
    assert portal.keysyms == [
        (_portal_worker.KEYSYM_CONTROL_L, 1),
        (_portal_worker.KEYSYM_CONTROL_L, 0),
    ]
    assert len(portal.closed_sessions) == 1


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

    for perm_state, expected_reason, expected_invalidate in (
        ("revoked", "portal_grant_revoked", True),
        ("mismatched_app_id", "portal_app_id_mismatch", False),
        ("unknown", "portal_permission_unverified", False),
    ):
        portal = _FakePortalClient(perm_state=perm_state)
        r = _portal_worker.execute_portal_ctrl_v(
            portal,
            focus_check=lambda: "matched",
            ownership_check=lambda: "owned",
            restore_token="tok-1",
            hold_s=0.0,
            settle_s=0.0,
        )
        assert r["status"] == "skipped"
        assert r["reason"] == expected_reason
        assert r["invalidate_token"] is expected_invalidate
        assert [name for name, _ in portal.calls] == ["check_restore_token"]
        assert portal.keysyms == []


def test_probe_status_and_resolve_portal_python(tmp_path: Path) -> None:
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

    seen_probes: list[str] = []

    def _probe_runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes, timeout
        seen_probes.append(args[2])
        return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")

    assert resolve_portal_python(configured_python=sys.executable, runner=_probe_runner) == (
        sys.executable
    )
    assert "gi.repository.Gio" in seen_probes[0]
    assert "gi.repository.GLib" in seen_probes[0]
    assert "gi.repository.Atspi" in seen_probes[0]


def test_slow_atspi_pin_off_socket_and_daemon_detaches_ownership_on_skip(
    short_sock_dir: Path,
) -> None:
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
            clipboard_ownership: ClipboardOwnershipHandle | None = None,
            cancel_event: threading.Event | None = None,
        ) -> PasteResult:
            del target, text, clipboard_ownership, cancel_event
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
        assert send_control_command(sock_path, "TOGGLE DICTATE", timeout=1.0).ok is True
        assert audio.capture_started.wait(timeout=1.0) is True

        t0 = time.perf_counter()
        assert send_control_command(sock_path, "TOGGLE DICTATE", timeout=1.0).ok is True
        assert (time.perf_counter() - t0) * 1000.0 < 100.0
        assert pin_started.wait(timeout=1.0) is True

        t_stop = time.perf_counter()
        assert send_control_command(sock_path, "STOP", timeout=1.0).ok is True
        assert (time.perf_counter() - t_stop) * 1000.0 < 50.0
        assert pin_cancelled.wait(timeout=1.0) is True
        assert daemon.wait_for_idle(timeout=2.0) is True
        assert paster.paste_calls == 0
    finally:
        daemon.shutdown()
        server.close()

    # Also verify daemon ALWAYS detaches ClipboardOwnershipHandle in finally even on skipped paste!
    handle, w_fd = _make_pipe_ownership()
    try:
        class _OwnedClipboard:
            def copy_text(self, text: str) -> ClipboardCopyResult:
                return ClipboardCopyResult(
                    copied_text=text,
                    redacted=False,
                    match_count=0,
                    char_count=len(text),
                    ownership=handle,
                )

        class _SkipPaster:
            def pin_focused_target(
                self, *, cancel_event: threading.Event | None = None
            ) -> PinResult:
                del cancel_event
                return PinResult(pinned=None, reason="target_unavailable")

            def paste_pinned_target(
                self,
                target: PinnedPasteTarget,
                text: str,
                *,
                clipboard_ownership: ClipboardOwnershipHandle | None = None,
                cancel_event: threading.Event | None = None,
            ) -> PasteResult:
                del target, text, clipboard_ownership, cancel_event
                raise AssertionError("must not paste when pin failed")

        audio2 = _Audio()
        daemon2 = HushfinDaemon(
            audio=audio2,
            stt=MockStt(("Kept for manual Ctrl+V",)),
            tts=MockTts(),
            clipboard=_OwnedClipboard(),
            paster=_SkipPaster(),
            dictate_auto_paste=True,
            audio_cues=False,
        )
        assert daemon2.handle_toggle("dictate").ok is True
        assert audio2.capture_started.wait(timeout=1.0) is True
        assert daemon2.handle_toggle("dictate").ok is True
        assert daemon2.wait_for_idle(timeout=2.0) is True
        # Handle must have been detached cleanly (no FD leak!)
        assert handle.is_owned() is False
        assert handle.ownership_fd() is None
    finally:
        os.close(w_fd)


def test_atspi_worker_multi_active_windows_hydration_and_input_type() -> None:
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

    orca_app = _FakeNode(
        "orca-ide", "application", set(),
        [_FakeNode("Orca", "frame", {"active", "showing"})], pid=100,
    )
    other_app = _FakeNode(
        "polkit", "application", set(),
        [_FakeNode("Auth", "dialog", {"active", "showing", "modal"})], pid=200,
    )
    desktop_two = _FakeNode("desktop", "desktop frame", set(), [orca_app, other_app])
    assert _atspi_worker._find_unique_active_window(
        fake_atspi, desktop_two, preferred_pid=100
    ) == (None, None, -1, "ambiguous_active_window")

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
    assert node is composer and path == [0, 0, 300]

    p1 = _orca_pin().snapshot
    p1_fields = {f: getattr(p1, f) for f in p1.__dataclass_fields__}
    p2 = TargetSnapshot(**{**p1_fields, "input_type": "password"})
    assert targets_match(p1, p2) is False


def test_portal_token_store_and_backend_ownership_and_cancel(tmp_path: Path) -> None:
    token_path = tmp_path / "state" / "hushfin" / "remote-desktop-paste.json"
    store = PortalTokenStore(token_path)
    store.write_token("secret-restore-token-abc", caller_app_id="")
    assert stat.S_IMODE(token_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert store.read_token() == "secret-restore-token-abc"

    token_path.chmod(0o644)
    assert store.read_token() is None
    token_path.chmod(0o600)

    # Missing or lost ownership fails closed before invoking worker!
    backend = RemoteDesktopPortalBackend(token_store=store, python_binary=sys.executable)
    r_none = backend.paste_ctrl_v(_orca_pin(), ownership=None)
    assert r_none.status == "skipped" and r_none.reason == "clipboard_ownership_unverified"
    r_lost = backend.paste_ctrl_v(_orca_pin(), ownership=ClipboardOwnershipHandle.lost())
    assert r_lost.status == "skipped" and r_lost.reason == "clipboard_ownership_lost"

    # Real subprocess cancellation via cancel_event with inherited ownership_fd
    handle, w_fd = _make_pipe_ownership()
    marker = tmp_path / "cleaned_up.txt"
    fake_worker = tmp_path / "slow_portal_worker.py"
    fake_worker.write_text(
        "import json, pathlib, select, signal, sys, time\n"
        "req = json.loads(sys.stdin.read())\n"
        "fd = req['ownership_fd']\n"
        "assert select.select([fd], [], [], 0.0)[0] == []\n"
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
    backend_live = RemoteDesktopPortalBackend(
        token_store=store,
        python_binary=sys.executable,
        worker_script=fake_worker,
        start_timeout_s=3.0,
        paste_timeout_s=5.0,
    )
    backend_live._resolved_python = sys.executable
    backend_live._python_checked = True
    cancel_ev = threading.Event()
    timer = threading.Timer(0.1, cancel_ev.set)
    timer.start()
    try:
        res_c = backend_live.paste_ctrl_v(_orca_pin(), ownership=handle, cancel_event=cancel_ev)
        assert res_c.status == "skipped" and res_c.reason == "cancelled"
        assert marker.read_text(encoding="utf-8") == "sigterm_ok"
        assert store.read_token() == "tok-rotated-on-cancel"
    finally:
        timer.cancel()
        handle.detach()
        os.close(w_fd)

    # Symlink rejection on token store
    assert store.delete_token() is True
    decoy = tmp_path / "decoy.json"
    decoy.write_text('{"restore_token": "evil"}', encoding="utf-8")
    token_path.symlink_to(decoy)
    assert store.read_token() is None
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.write_token("x")
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.delete_token()


def test_atspi_paster_delegates_ownership_and_cli_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen_handles: list[ClipboardOwnershipHandle | None] = []

    class _SpyPortal:
        def paste_ctrl_v(
            self,
            target: PinnedPasteTarget,
            *,
            ownership: ClipboardOwnershipHandle | None = None,
            cancel_event: threading.Event | None = None,
        ) -> PasteResult:
            del cancel_event
            seen_handles.append(ownership)
            return PasteResult(
                status="pasted",
                reason="ok",
                backend="wayland_remote_desktop_portal",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )

    paster = AtspiDictationPaster(portal_backend=_SpyPortal(), python_binary=sys.executable)
    handle, w_fd = _make_pipe_ownership()
    try:
        pin = _orca_pin(has_editable_text_iface=False)
        r1 = paster.paste_pinned_target(pin, "draft", clipboard_ownership=handle)
        assert r1.status == "pasted" and seen_handles == [handle]
        r2 = paster.paste_pinned_target(pin, "draft", clipboard_ownership=handle)
        assert r2.reason == "duplicate_paste_prevented"
    finally:
        handle.detach()
        os.close(w_fd)

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[hushfin]\ndictate_auto_paste = true\ndictate_paste_portal = true\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.dictate_paste_portal is True and HushfinConfig().dictate_paste_portal is False
    doc = run_doctor(loaded)
    assert "orca_native_wayland_ready" in doc["dictate_paste"]
    PortalTokenStore(loaded.portal_paste_token_path).write_token("local-tok")
    assert cli_main(["--config", str(cfg_path), "portal-paste", "revoke", "--json"]) == 0
    rev = json.loads(capsys.readouterr().out)
    assert rev["revoked"] is True and rev["gnome_permission_store_modified"] is False


# ---------------------------------------------------------------------------
# 3. Isolated Private `dbus-run-session` Fake Portal E2E (Real Pipe Ownership FD!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("dbus-run-session") is None or not Path("/usr/bin/python3").exists(),
    reason="requires dbus-run-session and system /usr/bin/python3 with PyGObject Gio",
)
def test_real_dbus_disposable_fake_portal_e2e_with_pipe_ownership(tmp_path: Path) -> None:
    """E2E on isolated private dbus-daemon testing real pipe ownership FD and portal gates."""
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
    <method name="Configure"><arg type="s" name="json_cfg" direction="in"/></method>
    <method name="GetLog"><arg type="s" name="json_log" direction="out"/></method>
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
    "perm_entries": {},
    "perm_error": False,
    "start_mode": "ok",
    "start_delay_ms": 0,
    "start_devices": 1,
    "next_token": "tok-dbus-1",
    "fail_key_call": None,
    "events": [],
    "keysyms": [],
    "closed_requests": [],
    "closed_sessions": [],
}

def _st(sender):
    return sender.lstrip(":").replace(".", "_")

def _reg_req(p):
    bus.register_object(
        p, req_info,
        lambda c, s, path, i, m, par, inv: (
            state["closed_requests"].append(path), inv.return_value(None)
        ) if m == "Close" else None,
        None, None,
    )

def _reg_sess(p):
    bus.register_object(
        p, sess_info,
        lambda c, s, path, i, m, par, inv: (
            state["closed_sessions"].append(path), inv.return_value(None)
        ) if m == "Close" else None,
        None, None,
    )

def _emit(req_path, code, res):
    vd = {
        k: (GLib.Variant("u", v) if isinstance(v, int) else GLib.Variant("s", str(v)))
        for k, v in res.items()
    }
    bus.emit_signal(
        None,
        req_path,
        "org.freedesktop.portal.Request",
        "Response",
        GLib.Variant("(ua{sv})", (code, vd)),
    )
    return False

def _on_portal(c, sender, path, iface, method, params, inv):
    st = _st(sender)
    if method == "CreateSession":
        opts = params.unpack()[0]
        rp = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        sp = f"/org/freedesktop/portal/desktop/session/{st}/{opts['session_handle_token']}"
        _reg_req(rp); _reg_sess(sp)
        state["events"].append("CreateSession")
        inv.return_value(GLib.Variant("(o)", (rp,)))
        GLib.idle_add(_emit, rp, 0, {"session_handle": sp})
    elif method == "SelectDevices":
        sp, opts = params.unpack()
        rp = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        _reg_req(rp)
        state["events"].append("SelectDevices")
        inv.return_value(GLib.Variant("(o)", (rp,)))
        GLib.idle_add(_emit, rp, 0, {})
    elif method == "Start":
        sp, parent, opts = params.unpack()
        rp = f"/org/freedesktop/portal/desktop/request/{st}/{opts['handle_token']}"
        _reg_req(rp)
        state["events"].append("Start")
        inv.return_value(GLib.Variant("(o)", (rp,)))
        mode = state["start_mode"]
        if mode in ("ok", "delay_ok"):
            tok = state["next_token"]
            if tok:
                state["perm_entries"][tok] = ({"": ["yes"]}, "gnome-blob")
            payload = {"devices": state["start_devices"], "restore_token": tok}
            if mode == "ok":
                GLib.idle_add(_emit, rp, 0, payload)
            else:
                delay = max(50, int(state["start_delay_ms"]))
                GLib.timeout_add(delay, _emit, rp, 0, payload)
        elif mode == "deny":
            GLib.idle_add(_emit, rp, 1, {})
    elif method == "NotifyKeyboardKeysym":
        sp, opts, sym, kst = params.unpack()
        state["keysyms"].append([int(sym), int(kst)])
        if state["fail_key_call"] is not None and len(state["keysyms"]) == state["fail_key_call"]:
            inv.return_dbus_error("org.freedesktop.portal.Error.Failed", "injected key failure")
            return
        inv.return_value(None)

def _on_prop(c, s, p, i, prop):
    if prop == "AvailableDeviceTypes":
        return GLib.Variant("u", 7)
    if prop == "version":
        return GLib.Variant("u", 2)
    return None

def _on_perm(c, s, p, i, m, params, inv):
    if state["perm_error"]:
        inv.return_dbus_error("org.freedesktop.DBus.Error.Failed", "unavailable")
        return
    table, item_id = params.unpack()
    entry = state["perm_entries"].get(item_id) if table == "remote-desktop" else None
    if entry is None:
        inv.return_dbus_error("org.freedesktop.portal.Error.NotFound", "No entry")
        return
    inv.return_value(GLib.Variant("(a{sas}v)", (entry[0], GLib.Variant("s", entry[1]))))

def _on_ctrl(c, s, p, i, m, params, inv):
    if m == "Configure":
        cfg = json.loads(params.unpack()[0])
        for k in (
            "start_mode",
            "start_delay_ms",
            "start_devices",
            "next_token",
            "fail_key_call",
            "perm_error",
        ):
            if k in cfg:
                state[k] = cfg[k]
        if cfg.get("reset_log"):
            for k in ("events", "keysyms", "closed_requests", "closed_sessions"):
                state[k].clear()
        inv.return_value(None)
    elif m == "GetLog":
        inv.return_value(GLib.Variant("(s)", (json.dumps({
            k: list(state[k]) for k in ("events", "keysyms", "closed_requests", "closed_sessions")
        }),)))

bus.register_object("/org/freedesktop/portal/desktop", portal_info, _on_portal, _on_prop, None)
bus.register_object("/org/freedesktop/impl/portal/PermissionStore", perm_info, _on_perm, None, None)
bus.register_object("/org/hushfin/TestFakePortal", ctrl_info, _on_ctrl, None, None)
_n = Gio.BusNameOwnerFlags.NONE
Gio.bus_own_name_on_connection(bus, "org.freedesktop.portal.Desktop", _n, None, None)
Gio.bus_own_name_on_connection(bus, "org.freedesktop.impl.portal.PermissionStore", _n, None, None)
Gio.bus_own_name_on_connection(bus, "org.hushfin.TestFakePortal", _n, None, None)
sys.stdout.write("READY\\n"); sys.stdout.flush()
GLib.MainLoop().run()
""".lstrip(),
        encoding="utf-8",
    )

    driver_py = tmp_path / "run_driver.py"
    worker_path = Path(_portal_worker.__file__).resolve()
    driver_py.write_text(
        f"""
import importlib.util, json, os, subprocess, sys, threading, time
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
    assert svc.stdout.readline().strip() == "READY"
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
    enr = pw.execute_portal_enroll(client, timeout_s=5.0)
    assert enr["ok"] is True and enr["restore_token"] == "tok-dbus-1"

    # 1. Live pipe ownership FD open -> pastes Ctrl+V once!
    r_fd, w_fd = os.pipe()
    try:
        cfg(reset_log=True, next_token="tok-dbus-2", start_mode="ok")
        p_ok = pw.execute_portal_ctrl_v(
            client, focus_check=lambda: "matched",
            ownership_check=lambda: pw.check_ownership_fd(r_fd),
            restore_token="tok-dbus-1", hold_s=0.0, settle_s=0.0,
        )
        assert p_ok["ok"] is True and p_ok["new_restore_token"] == "tok-dbus-2"
        assert get_log()["keysyms"] == [
            [pw.KEYSYM_CONTROL_L, 1],
            [pw.KEYSYM_V, 1],
            [pw.KEYSYM_V, 0],
            [pw.KEYSYM_CONTROL_L, 0],
        ]
    finally:
        os.close(r_fd); os.close(w_fd)

    # 2. Pipe ownership FD closes DURING delayed Start -> ZERO keys!
    r_fd2, w_fd2 = os.pipe()
    t_close = threading.Timer(0.08, lambda: os.close(w_fd2))
    t_close.start()
    try:
        cfg(reset_log=True, next_token="tok-dbus-3", start_mode="delay_ok", start_delay_ms=220)
        p_lost = pw.execute_portal_ctrl_v(
            client, focus_check=lambda: "matched",
            ownership_check=lambda: pw.check_ownership_fd(r_fd2),
            restore_token="tok-dbus-2", hold_s=0.0, settle_s=0.0,
        )
        assert p_lost["status"] == "skipped" and p_lost["reason"] == "clipboard_ownership_lost"
        assert get_log()["keysyms"] == []
    finally:
        t_close.cancel()
        os.close(r_fd2)

    # 3. Stalled Start -> Request.Close + zero GLib warnings!
    r_fd3, w_fd3 = os.pipe()
    try:
        cfg(reset_log=True, start_mode="stall")
        p_stall = pw.execute_portal_ctrl_v(
            client, focus_check=lambda: "matched",
            ownership_check=lambda: pw.check_ownership_fd(r_fd3),
            restore_token="tok-dbus-3", start_timeout_s=0.15, hold_s=0.0, settle_s=0.0,
        )
        assert p_stall["reason"] == "portal_reauthorization_required"
        log_s = get_log()
        assert len(log_s["closed_requests"]) == 1 and len(log_s["closed_sessions"]) == 1
    finally:
        os.close(r_fd3); os.close(w_fd3)

    print("PRIVATE_DBUS_OWNERSHIP_E2E_OK")
finally:
    svc.terminate()
    try: svc.wait(timeout=2.0)
    except subprocess.TimeoutExpired: svc.kill()
""".lstrip(),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    proc = subprocess.run(
        ["dbus-run-session", "--", "/usr/bin/python3", str(driver_py)],
        capture_output=True, text=True, env=env, timeout=15.0, check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "PRIVATE_DBUS_OWNERSHIP_E2E_OK" in proc.stdout
    assert "was not found when attempting to remove it" not in proc.stderr


# ---------------------------------------------------------------------------
# 4. Isolated Headless GNOME 46 Mutter Live Verification (Zero Production Touch!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("gnome-shell") is None
    or shutil.which("dbus-run-session") is None
    or shutil.which("wl-copy") is None
    or shutil.which("wl-paste") is None
    or not Path("/usr/bin/python3").exists(),
    reason="requires headless gnome-shell, dbus-run-session, wl-clipboard, and system python3",
)
def test_real_headless_gnome_mutter_wayland_clipboard_ownership_and_markup(tmp_path: Path) -> None:
    """Verify real WaylandClipboard(track_ownership=True) against isolated headless GNOME Mutter."""
    run_dir = tmp_path / "mutter"
    run_dir.mkdir(mode=0o700)
    (run_dir / "home").mkdir()

    src_root = Path(__file__).resolve().parents[1] / "src"
    driver = run_dir / "mutter_driver.py"
    driver.write_text(
        f"""
import os, subprocess, sys, tempfile, time
from pathlib import Path
from gi.repository import Gio, GLib

sys.path.insert(0, {str(src_root)!r})
from hushfin.clipboard.wayland import WaylandClipboard, PLAIN_UTF8_MIME_TYPE
from hushfin.security.redaction import HushfinRedactor

run_dir = Path({str(run_dir)!r})
gs = subprocess.Popen(
    [
        "gnome-shell", "--headless", "--virtual-monitor", "800x600",
        "--no-x11", "--wayland-display", "hf-pytest-wl",
    ],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
try:
    sock = run_dir / "hf-pytest-wl"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not sock.exists():
        if gs.poll() is not None:
            raise RuntimeError("headless gnome-shell exited early")
        time.sleep(0.1)
    assert sock.exists()

    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    sess = None
    for _ in range(40):
        try:
            sess = bus.call_sync(
                "org.gnome.Mutter.RemoteDesktop", "/org/gnome/Mutter/RemoteDesktop",
                "org.gnome.Mutter.RemoteDesktop", "CreateSession",
                None, GLib.VariantType("(o)"), Gio.DBusCallFlags.NONE, 1000, None,
            ).unpack()[0]
            break
        except Exception:
            time.sleep(0.1)
    assert sess
    bus.call_sync(
        "org.gnome.Mutter.RemoteDesktop",
        sess,
        "org.gnome.Mutter.RemoteDesktop.Session",
        "Start",
        None,
        None,
        Gio.DBusCallFlags.NONE,
        1000,
        None,
    )
    # Attach a virtual keyboard and dismiss headless GNOME Shell's startup Overview.
    for st in (True, False):
        bus.call_sync(
            "org.gnome.Mutter.RemoteDesktop",
            sess,
            "org.gnome.Mutter.RemoteDesktop.Session",
            "NotifyKeyboardKeysym",
            GLib.Variant("(ub)", (0xff1b, st)),
            None,
            Gio.DBusCallFlags.NONE,
            1000,
            None,
        )
    for _ in range(30):
        try:
            ov = bus.call_sync(
                "org.gnome.Shell",
                "/org/gnome/Shell",
                "org.freedesktop.DBus.Properties",
                "Get",
                GLib.Variant("(ss)", ("org.gnome.Shell", "OverviewActive")),
                GLib.VariantType("(v)"),
                Gio.DBusCallFlags.NONE,
                500,
                None,
            ).unpack()[0]
            if ov:
                bus.call_sync(
                    "org.gnome.Shell",
                    "/org/gnome/Shell",
                    "org.freedesktop.DBus.Properties",
                    "Set",
                    GLib.Variant(
                        "(ssv)", ("org.gnome.Shell", "OverviewActive", GLib.Variant("b", False))
                    ),
                    None,
                    Gio.DBusCallFlags.NONE,
                    500,
                    None,
                )
                time.sleep(0.3)
                break
        except Exception:
            pass
        time.sleep(0.1)

    os.environ["WAYLAND_DISPLAY"] = "hf-pytest-wl"
    clip = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        track_ownership=True,
        timeout=4.0,
    )

    # 1. Literal script/markup text offers ONLY plain UTF-8 MIME types and establishes ownership.
    res1 = clip.copy_text("#!/bin/bash\\necho '<html>hi</html>'")
    try:
        assert res1.ownership is not None and res1.ownership.is_owned() is True
        p_types = subprocess.run(
            ["wl-paste", "--list-types"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=True,
        )
        types = set(p_types.stdout.splitlines())
        assert PLAIN_UTF8_MIME_TYPE in types
        assert types <= {{PLAIN_UTF8_MIME_TYPE, "text/plain", "UTF8_STRING", "STRING", "TEXT"}}
        # Rich HTML takeover cancels our ownership immediately!
        with tempfile.TemporaryFile() as ef:
            subprocess.run(
                ["wl-copy", "--type", "text/html"],
                input=b"<b>hi</b>",
                stdout=subprocess.DEVNULL,
                stderr=ef,
                timeout=3.0,
                check=True,
            )
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and res1.ownership.is_owned():
            time.sleep(0.02)
        assert res1.ownership.is_owned() is False
    finally:
        if res1.ownership is not None:
            res1.ownership.detach()

    # 2. Identical plain-text takeover ALSO cancels our ownership!
    res2 = clip.copy_text("<?xml version='1.0'?><a/>")
    try:
        assert res2.ownership is not None and res2.ownership.is_owned() is True
        with tempfile.TemporaryFile() as ef:
            subprocess.run(
                ["wl-copy", "--type", PLAIN_UTF8_MIME_TYPE],
                input=b"<?xml version='1.0'?><a/>",
                stdout=subprocess.DEVNULL,
                stderr=ef,
                timeout=3.0,
                check=True,
            )
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and res2.ownership.is_owned():
            time.sleep(0.02)
        assert res2.ownership.is_owned() is False
    finally:
        if res2.ownership is not None:
            res2.ownership.detach()

    # 3. Detach preserves manual Ctrl+V fallback!
    res3 = clip.copy_text("<html>manual fallback preserved</html>")
    assert res3.ownership is not None and res3.ownership.is_owned() is True
    res3.ownership.detach()
    assert res3.ownership.is_owned() is False
    manual = subprocess.run(
        ["wl-paste", "--no-newline", "--type", PLAIN_UTF8_MIME_TYPE],
        capture_output=True,
        timeout=3.0,
        check=True,
    )
    assert manual.stdout == b"<html>manual fallback preserved</html>"
    print("REAL_HEADLESS_MUTTER_CLIPBOARD_OK")
finally:
    gs.terminate()
    try: gs.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        gs.kill(); gs.wait(timeout=2.0)
""".lstrip(),
        encoding="utf-8",
    )

    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(run_dir / "home"),
        "XDG_RUNTIME_DIR": str(run_dir),
        "XDG_CONFIG_HOME": str(run_dir / "cfg"),
        "XDG_CACHE_HOME": str(run_dir / "cache"),
        "XDG_DATA_HOME": str(run_dir / "data"),
    }
    proc = subprocess.run(
        ["dbus-run-session", "--", "/usr/bin/python3", str(driver)],
        env=env, capture_output=True, text=True, timeout=25.0, check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr[-1200:]}\nstdout={proc.stdout}"
    assert "REAL_HEADLESS_MUTTER_CLIPBOARD_OK" in proc.stdout
