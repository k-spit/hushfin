"""Tests for GNOME Wayland RemoteDesktop v2 keyboard-only Ctrl+V paste integration."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from hushfin.cli import main as cli_main
from hushfin.cli import run_doctor
from hushfin.clipboard import _portal_worker
from hushfin.clipboard.paste import (
    AtspiDictationPaster,
    PinnedPasteTarget,
    TargetSnapshot,
)
from hushfin.clipboard.portal import (
    PortalTokenStore,
    PortalTokenStoreError,
    RemoteDesktopPortalBackend,
)
from hushfin.clipboard.wayland import DryRunClipboard
from hushfin.config import HushfinConfig, load_config
from hushfin.daemon import HushfinDaemon
from hushfin.interfaces import AudioDevice, AudioHealth
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts

# ---------------------------------------------------------------------------
# Helpers & Fake Portal Double
# ---------------------------------------------------------------------------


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
        self.calls: list[tuple[str, Any]] = []
        self.keysyms: list[tuple[int, int]] = []
        self.closed_sessions: list[str] = []

    def probe_capabilities(self) -> dict[str, Any]:
        return {
            "portal_available": self.version >= 2,
            "portal_version": self.version,
            "available_device_types": self.available_devices,
            "keyboard_supported": bool(self.version >= 2 and (self.available_devices & 1)),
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
        if self.fail_on_key_call is not None and call_idx == self.fail_on_key_call:
            raise RuntimeError(f"injected keysym failure on call {call_idx}")

    def close_session(self, session_handle: str) -> None:
        self.closed_sessions.append(session_handle)


# ---------------------------------------------------------------------------
# 1. Private Token Store Security (0700/0600, O_NOFOLLOW, Symlink Rejection)
# ---------------------------------------------------------------------------


def test_portal_token_store_permissions_and_symlink_safety(tmp_path: Path) -> None:
    token_path = tmp_path / "state" / "hushfin" / "remote-desktop-paste.json"
    store = PortalTokenStore(token_path)
    assert store.read_token() is None

    store.write_token("secret-restore-token-abc")
    assert stat.S_IMODE(token_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert store.read_token() == "secret-restore-token-abc"

    # Broad permissions (group/world readable) MUST fail closed on read.
    token_path.chmod(0o644)
    assert store.read_token() is None
    token_path.chmod(0o600)
    assert store.read_token() == "secret-restore-token-abc"

    # Delete removes token cleanly.
    assert store.delete_token() is True
    assert store.delete_token() is False
    assert store.read_token() is None

    # Symlink at token path MUST be rejected on read, write, and delete.
    target = tmp_path / "decoy.json"
    target.write_text('{"restore_token": "evil"}', encoding="utf-8")
    token_path.symlink_to(target)
    assert store.read_token() is None
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.write_token("should-not-follow")
    with pytest.raises(PortalTokenStoreError, match="symlink"):
        store.delete_token()


# ---------------------------------------------------------------------------
# 2. Portal Worker Protocol: Enroll, Focus Races, Denial, Revocation, Modifier Cleanup
# ---------------------------------------------------------------------------


def test_execute_portal_enroll_success_denial_and_missing_token() -> None:
    # Success
    portal_ok = _FakePortalClient(start_devices=1, start_token="tok-enrolled-1")
    r_ok = _portal_worker.execute_portal_enroll(portal_ok, timeout_s=10.0)
    assert r_ok["ok"] is True
    assert r_ok["enrolled"] is True
    assert r_ok["restore_token"] == "tok-enrolled-1"
    assert portal_ok.keysyms == []  # enroll NEVER sends keys!
    assert len(portal_ok.closed_sessions) == 1

    # Denied by user (response=1)
    portal_deny = _FakePortalClient(start_response=1, start_token="")
    r_deny = _portal_worker.execute_portal_enroll(portal_deny, timeout_s=10.0)
    assert r_deny["ok"] is False
    assert r_deny["reason"] == "portal_denied"
    assert r_deny["invalidate_token"] is True
    assert len(portal_deny.closed_sessions) == 1

    # Approved without restore_token (cannot do unattended non-interactive restore)
    portal_notok = _FakePortalClient(start_response=0, start_devices=1, start_token="")
    r_notok = _portal_worker.execute_portal_enroll(portal_notok, timeout_s=10.0)
    assert r_notok["ok"] is False
    assert r_notok["reason"] == "portal_no_restore_token"


def test_execute_portal_ctrl_v_normal_focus_race_revocation_and_modifier_cleanup() -> None:
    # 1. Normal path: Ctrl+V sent ONCE, never Enter, session closed, token rotated
    portal_ok = _FakePortalClient(start_token="tok-new-2")
    checks = 0

    def _still_focused() -> bool:
        nonlocal checks
        checks += 1
        return True

    r_ok = _portal_worker.execute_portal_ctrl_v(
        portal_ok,
        focus_check=_still_focused,
        restore_token="tok-old-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_ok["ok"] is True
    assert r_ok["status"] == "pasted"
    assert r_ok["backend"] == "wayland_remote_desktop_portal"
    assert r_ok["new_restore_token"] == "tok-new-2"
    assert checks == 2  # verified BEFORE Start AND immediately AFTER Start!
    assert portal_ok.keysyms == [
        (_portal_worker.KEYSYM_CONTROL_L, 1),
        (_portal_worker.KEYSYM_V, 1),
        (_portal_worker.KEYSYM_V, 0),
        (_portal_worker.KEYSYM_CONTROL_L, 0),
    ]
    assert len(portal_ok.closed_sessions) == 1

    # 2. Focus race BEFORE Start -> never touches portal!
    portal_pre = _FakePortalClient()
    r_pre = _portal_worker.execute_portal_ctrl_v(
        portal_pre,
        focus_check=lambda: False,
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_pre["status"] == "skipped"
    assert r_pre["reason"] == "focus_changed"
    assert portal_pre.calls == []
    assert portal_pre.keysyms == []

    # 3. Focus race DURING Start (grant-during-focus-change) -> ZERO keys sent!
    focused_flag = [True]
    portal_race = _FakePortalClient(
        start_token="tok-rotated-race",
        on_start=lambda: focused_flag.__setitem__(0, False),
    )
    r_race = _portal_worker.execute_portal_ctrl_v(
        portal_race,
        focus_check=lambda: focused_flag[0],
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_race["status"] == "skipped"
    assert r_race["reason"] == "focus_changed"
    assert r_race["new_restore_token"] == "tok-rotated-race"
    assert portal_race.keysyms == []
    assert len(portal_race.closed_sessions) == 1

    # 4. Revoked token caught in PermissionStore BEFORE Start (zero GNOME dialog!)
    portal_rev = _FakePortalClient(perm_state="revoked")
    r_rev = _portal_worker.execute_portal_ctrl_v(
        portal_rev,
        focus_check=lambda: True,
        restore_token="tok-revoked",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_rev["status"] == "skipped"
    assert r_rev["reason"] == "portal_grant_revoked"
    assert r_rev["invalidate_token"] is True
    assert all(name != "start_session" for name, _ in portal_rev.calls)
    assert portal_rev.keysyms == []

    # 5. Non-interactive Start timeout -> reauthorization required + invalidate_token
    portal_to = _FakePortalClient(start_timed_out=True)
    r_to = _portal_worker.execute_portal_ctrl_v(
        portal_to,
        focus_check=lambda: True,
        restore_token="tok-stale",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_to["status"] == "skipped"
    assert r_to["reason"] == "portal_reauthorization_required"
    assert r_to["invalidate_token"] is True
    assert portal_to.keysyms == []
    assert len(portal_to.closed_sessions) == 1

    # 6. Failed keyboard event on `v` press -> Control_L MUST still be released, NO retry!
    portal_fail_v = _FakePortalClient(fail_on_key_call=2)
    r_fv = _portal_worker.execute_portal_ctrl_v(
        portal_fail_v,
        focus_check=lambda: True,
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_fv["status"] == "failed"
    assert r_fv["reason"] == "portal_input_error"
    assert portal_fail_v.keysyms == [
        (_portal_worker.KEYSYM_CONTROL_L, 1),
        (_portal_worker.KEYSYM_V, 1),  # failed here
        (_portal_worker.KEYSYM_CONTROL_L, 0),  # released in finally!
    ]
    assert len(portal_fail_v.closed_sessions) == 1

    # 7. Failed keyboard event on `v` release -> both `v` and `Control_L` released in finally!
    portal_fail_rel = _FakePortalClient(fail_on_key_call=3)
    r_fr = _portal_worker.execute_portal_ctrl_v(
        portal_fail_rel,
        focus_check=lambda: True,
        restore_token="tok-1",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert r_fr["status"] == "failed"
    assert r_fr["reason"] == "portal_input_error"
    assert portal_fail_rel.keysyms[-2:] == [
        (_portal_worker.KEYSYM_V, 0),
        (_portal_worker.KEYSYM_CONTROL_L, 0),
    ]


# ---------------------------------------------------------------------------
# 3. Backend + AtspiDictationPaster + Daemon Integration & Token Scrubbing
# ---------------------------------------------------------------------------


def test_portal_backend_no_grant_rotation_denial_and_zero_token_leak(tmp_path: Path) -> None:
    token_path = tmp_path / "state" / "remote-desktop-paste.json"
    store = PortalTokenStore(token_path)
    worker_calls: list[dict[str, Any]] = []
    secret_tok = "super-secret-portal-token-xyz987"
    rotated_tok = "rotated-portal-token-abc654"

    def _runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        req = json.loads(stdin_bytes.decode("utf-8"))
        worker_calls.append(req)
        assert "text" not in req  # transcript NEVER sent to portal worker!
        if req["action"] == "paste_ctrl_v":
            if req["restore_token"] == secret_tok:
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=json.dumps(
                        {
                            "ok": True,
                            "status": "pasted",
                            "reason": "ok",
                            "backend": "wayland_remote_desktop_portal",
                            "verified": False,
                            "new_restore_token": rotated_tok,
                        }
                    ).encode(),
                    stderr=b"",
                )
            # Second call simulates denial + token invalidation with accidental token in detail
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
                        "detail": f"denied for {rotated_tok}",
                    }
                ).encode(),
                stderr=b"",
            )
        raise AssertionError(req)

    backend = RemoteDesktopPortalBackend(
        token_store=store,
        python_binary=sys.executable,
        runner=_runner,
    )

    # 1. No enrolled token -> skips immediately without invoking worker (no surprise dialog!)
    r_no_tok = backend.paste_ctrl_v(_orca_pin())
    assert r_no_tok.status == "skipped"
    assert r_no_tok.reason == "portal_enrollment_required"
    assert worker_calls == []

    # 2. Non-Orca target -> refused without invoking worker!
    store.write_token(secret_tok)
    r_non_orca = backend.paste_ctrl_v(_scratch_chat_pin())
    assert r_non_orca.status == "skipped"
    assert r_non_orca.reason == "portal_target_not_orca_chat"
    assert worker_calls == []

    # 3. Cancelled before paste -> refused without invoking worker!
    cancel_ev = threading.Event()
    cancel_ev.set()
    r_cancel = backend.paste_ctrl_v(_orca_pin(), cancel_event=cancel_ev)
    assert r_cancel.status == "skipped"
    assert r_cancel.reason == "cancelled"
    assert worker_calls == []

    # 4. Enrolled Orca composer -> pastes once and rotates token atomically!
    r_ok = backend.paste_ctrl_v(_orca_pin())
    assert r_ok.status == "pasted"
    assert r_ok.backend == "wayland_remote_desktop_portal"
    assert store.read_token() == rotated_tok
    assert secret_tok not in json.dumps(r_ok.to_status_dict())
    assert rotated_tok not in json.dumps(r_ok.to_status_dict())

    # 5. Denial -> clears local token and scrubs token from detail!
    r_deny = backend.paste_ctrl_v(_orca_pin())
    assert r_deny.status == "skipped"
    assert r_deny.reason == "portal_denied"
    assert store.read_token() is None
    assert rotated_tok not in r_deny.detail
    assert "[REDACTED:PORTAL_TOKEN]" in r_deny.detail


def test_atspi_paster_preserves_editable_text_first_and_delegates_orca_portal_with_dup_guard(
    tmp_path: Path,
) -> None:
    portal_calls: list[PinnedPasteTarget] = []

    class _SpyPortal:
        def paste_ctrl_v(
            self,
            target: PinnedPasteTarget,
            *,
            cancel_event: threading.Event | None = None,
        ) -> Any:
            del cancel_event
            portal_calls.append(target)
            from hushfin.clipboard.paste import PasteResult

            return PasteResult(
                status="pasted",
                reason="ok",
                backend="wayland_remote_desktop_portal",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )

    atspi_calls: list[str] = []

    def _atspi_runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        req = json.loads(stdin_bytes.decode("utf-8"))
        atspi_calls.append(req["action"])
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

    # 1. EditableText supported -> uses AT-SPI EditableText, NEVER calls portal!
    pin_ed = _orca_pin(has_editable_text_iface=True)
    r_ed = paster.paste_pinned_target(pin_ed, "Hello editor")
    assert r_ed.status == "pasted"
    assert r_ed.backend == "atspi_editable_text"
    assert portal_calls == []
    assert atspi_calls == ["paste"]

    # 2. Orca composer without EditableText -> delegates ONCE to portal, blocks duplicate!
    pin_orca = _orca_pin(has_editable_text_iface=False)
    r1 = paster.paste_pinned_target(pin_orca, "Hello Orca")
    assert r1.status == "pasted"
    assert r1.backend == "wayland_remote_desktop_portal"
    assert len(portal_calls) == 1

    r2 = paster.paste_pinned_target(pin_orca, "Hello Orca")
    assert r2.status == "skipped"
    assert r2.reason == "duplicate_paste_prevented"
    assert len(portal_calls) == 1

    # 3. Daemon status & audit never leak token or transcript
    class _Audio:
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
            stop_event.wait(timeout=min(0.05, max_seconds))
            return bytearray(b"\x01\x02" * 200)

        def play_stream(self, chunks: Any, *, cancel_event: Any = None) -> float:
            del cancel_event
            for _ in chunks:
                pass
            return 0.1

        def flush(self) -> float:
            return 0.1

    audit = AuditLogger(tmp_path / "audit")
    clip = DryRunClipboard(redactor=HushfinRedactor(force_fallback=True))

    class _PinOnlyPaster:
        def pin_focused_target(self) -> Any:
            from hushfin.clipboard.paste import PinResult

            p = _orca_pin(has_editable_text_iface=False)
            return PinResult(
                pinned=p,
                reason="pinned",
                target_app="orca-ide",
                target_role="entry",
                target_kind="orca_chat_composer",
                supports_editable_text=False,
            )

        def paste_pinned_target(
            self, target: PinnedPasteTarget, text: str, *, cancel_event: Any = None
        ) -> Any:
            return paster.paste_pinned_target(target, text, cancel_event=cancel_event)

    daemon = HushfinDaemon(
        audio=_Audio(),
        stt=MockStt(("Private portal dictation draft",)),
        tts=MockTts(),
        audit_logger=audit,
        clipboard=clip,
        paster=_PinOnlyPaster(),
        dictate_auto_paste=True,
        dictate_paste_portal=True,
        audio_cues=False,
    )
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert clip.last_text == "Private portal dictation draft"
    assert len(portal_calls) == 2
    st = daemon.status_dict()
    assert st["dictate_paste_portal"] is True
    assert st["last_dictate_paste"]["backend"] == "wayland_remote_desktop_portal"
    assert "Private portal dictation draft" not in json.dumps(st)
    assert "Private portal dictation draft" not in audit.log_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Config, CLI `portal-paste`, and `doctor`
# ---------------------------------------------------------------------------


def test_config_and_cli_portal_paste_revoke_and_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert HushfinConfig().dictate_paste_portal is False

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[hushfin]\ndictate_auto_paste = true\ndictate_paste_portal = true\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_path, env={"XDG_STATE_HOME": str(tmp_path / "state")})
    assert loaded.dictate_auto_paste is True
    assert loaded.dictate_paste_portal is True
    assert loaded.portal_paste_token_path == (
        tmp_path / "state" / "hushfin" / "remote-desktop-paste.json"
    )

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('[hushfin]\ndictate_paste_portal = "yes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dictate_paste_portal"):
        load_config(bad_cfg)

    # CLI `portal-paste revoke` on isolated XDG_STATE_HOME works without touching real desktop
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    store = PortalTokenStore(loaded.portal_paste_token_path)
    store.write_token("local-test-token")
    rc = cli_main(["--config", str(cfg_path), "portal-paste", "revoke", "--json"])
    assert rc == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert rev_out["ok"] is True
    assert rev_out["revoked"] is True
    assert store.read_token() is None

    # Doctor reports read-only portal fields cleanly
    doc = run_doctor(loaded)
    assert "dictate_paste" in doc
    assert doc["dictate_paste"]["dictate_paste_portal"] is True
    assert isinstance(doc["dictate_paste"]["portal_available"], bool)
    assert isinstance(doc["dictate_paste"]["portal_keyboard_supported"], bool)
    assert doc["dictate_paste"]["portal_enrolled"] is False


# ---------------------------------------------------------------------------
# 5. Real Private D-Bus Disposable Fake Portal E2E Verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("dbus-run-session") is None or not Path("/usr/bin/python3").exists(),
    reason="requires dbus-run-session and system /usr/bin/python3 with PyGObject Gio",
)
def test_real_dbus_disposable_fake_portal_e2e_without_touching_desktop_bus(
    tmp_path: Path,
) -> None:
    """Run real GioPortalClient over an isolated private dbus-daemon against a fake portal."""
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
    "valid_tokens": set(),
    "start_mode": "ok",  # ok | deny | stall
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
                state["valid_tokens"].add(tok)
            GLib.idle_add(_emit_response, req_path, 0, {"devices": 1, "restore_token": tok})
        elif mode == "deny":
            GLib.idle_add(_emit_response, req_path, 1, {})
        elif mode == "stall":
            pass  # intentionally never emit Response to test timeout + Request.Close()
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
        table, item_id = params.unpack()
        if table == "remote-desktop" and item_id in state["valid_tokens"]:
            inv.return_value(GLib.Variant("(a{sas}v)", ({}, GLib.Variant("s", "ok"))))
        else:
            inv.return_dbus_error("org.freedesktop.portal.Error.NotFound", "No entry")

def _on_ctrl_call(conn, sender, path, iface, method, params, inv):
    if method == "Configure":
        cfg = json.loads(params.unpack()[0])
        if "start_mode" in cfg:
            state["start_mode"] = cfg["start_mode"]
        if "next_token" in cfg:
            state["next_token"] = cfg["next_token"]
        if "fail_key_call" in cfg:
            state["fail_key_call"] = cfg["fail_key_call"]
        if cfg.get("clear_valid_tokens"):
            state["valid_tokens"].clear()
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
    driver_py.write_text(
        f"""
import importlib.util
import json
import subprocess
import sys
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

    client = pw.GioPortalClient(Gio, GLib)
    caps = client.probe_capabilities()
    assert caps["portal_available"] is True
    assert caps["portal_version"] == 2
    assert caps["keyboard_supported"] is True

    # 1. Explicit enrollment -> keyboard-only (types=1, persist_mode=2), zero keys
    enr = pw.execute_portal_enroll(client, timeout_s=5.0)
    assert enr["ok"] is True and enr["enrolled"] is True
    tok1 = enr["restore_token"]
    assert tok1 == "tok-dbus-1"
    log1 = get_log()
    assert log1["selected_types"] == [1]
    assert log1["selected_persist"] == [2]
    assert log1["keysyms"] == []
    assert len(log1["closed_sessions"]) == 1

    # 2. Normal Ctrl+V paste with token rotation over real D-Bus
    cfg(reset_log=True, next_token="tok-dbus-2", start_mode="ok", fail_key_call=None)
    p_ok = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        restore_token=tok1,
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_ok["ok"] is True and p_ok["status"] == "pasted"
    assert p_ok["new_restore_token"] == "tok-dbus-2"
    log2 = get_log()
    assert log2["keysyms"] == [
        [pw.KEYSYM_CONTROL_L, 1],
        [pw.KEYSYM_V, 1],
        [pw.KEYSYM_V, 0],
        [pw.KEYSYM_CONTROL_L, 0],
    ]
    assert len(log2["closed_sessions"]) == 1

    # 3. Focus change during Start -> zero keys sent!
    cfg(reset_log=True, next_token="tok-dbus-3", start_mode="ok")
    calls_n = [0]
    def _race_focus():
        calls_n[0] += 1
        return calls_n[0] == 1
    p_race = pw.execute_portal_ctrl_v(
        client,
        focus_check=_race_focus,
        restore_token="tok-dbus-2",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_race["status"] == "skipped" and p_race["reason"] == "focus_changed"
    assert get_log()["keysyms"] == []

    # 4. Revoked grant in PermissionStore -> caught before Start!
    cfg(reset_log=True, clear_valid_tokens=True)
    p_rev = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        restore_token="tok-dbus-3",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_rev["status"] == "skipped" and p_rev["reason"] == "portal_grant_revoked"
    assert get_log()["events"] == []

    # 5. Stalled Start dialog -> non-interactive timeout + Request.Close() called!
    cfg(reset_log=True, start_mode="ok", next_token="tok-dbus-4")
    assert pw.execute_portal_enroll(client, timeout_s=5.0)["ok"] is True
    cfg(reset_log=True, start_mode="stall")
    p_stall = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        restore_token="tok-dbus-4",
        start_timeout_s=0.2,
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_stall["status"] == "skipped"
    assert p_stall["reason"] == "portal_reauthorization_required"
    log_stall = get_log()
    assert len(log_stall["closed_requests"]) == 1
    assert len(log_stall["closed_sessions"]) == 1
    assert log_stall["keysyms"] == []

    # 6. Denied Start (response=1)
    cfg(reset_log=True, start_mode="deny")
    p_deny = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        restore_token="tok-dbus-4",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_deny["status"] == "skipped" and p_deny["reason"] == "portal_denied"
    assert get_log()["keysyms"] == []

    # 7. Failed NotifyKeyboardKeysym on `v` press -> releases Control_L and never retries!
    cfg(reset_log=True, start_mode="ok", next_token="tok-dbus-5", fail_key_call=2)
    p_err = pw.execute_portal_ctrl_v(
        client,
        focus_check=lambda: True,
        restore_token="tok-dbus-4",
        hold_s=0.0,
        settle_s=0.0,
    )
    assert p_err["status"] == "failed" and p_err["reason"] == "portal_input_error"
    assert get_log()["keysyms"] == [
        [pw.KEYSYM_CONTROL_L, 1],
        [pw.KEYSYM_V, 1],
        [pw.KEYSYM_CONTROL_L, 0],
    ]
    print("PRIVATE_DBUS_PORTAL_E2E_OK")
finally:
    svc.terminate()
    try:
        svc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        svc.kill()
""".lstrip(),
        encoding="utf-8",
    )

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
    assert "PRIVATE_DBUS_PORTAL_E2E_OK" in proc.stdout
