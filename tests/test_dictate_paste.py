"""Tests for focus-pinned Numpad Minus dictation paste (`dictate_auto_paste`)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hushfin.cli import run_doctor
from hushfin.clipboard import _atspi_worker
from hushfin.clipboard.paste import (
    AtspiDictationPaster,
    PasteResult,
    PinnedPasteTarget,
    PinResult,
    TargetSnapshot,
    classify_paste_target,
    targets_match,
)
from hushfin.clipboard.wayland import ClipboardCopyResult, ClipboardError, DryRunClipboard
from hushfin.config import HushfinConfig, load_config
from hushfin.daemon import DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import (
    AudioDevice,
    AudioHealth,
    DaemonState,
    LanguageCode,
    PcmChunk,
    Transcript,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts

# ---------------------------------------------------------------------------
# Helpers & Test Doubles
# ---------------------------------------------------------------------------


def _orca_composer_snapshot(
    *,
    has_editable_text_iface: bool = True,
    window_active: bool = True,
    app_pid: int = 66219,
    node_path: tuple[int, ...] = (0, 0, 0, 6, 0, 1, 24),
    title_hash: str = "orca_win_hash",
    name_hash: str = "orca_name_hash",
    states: tuple[str, ...] = (
        "editable",
        "focusable",
        "focused",
        "multi-line",
        "sensitive",
        "showing",
        "visible",
    ),
) -> TargetSnapshot:
    return TargetSnapshot(
        app_name="orca-ide",
        app_pid=app_pid,
        toolkit="Chromium",
        window_index=0,
        window_active=window_active,
        title_hash=title_hash,
        focused_found=True,
        node_path=node_path,
        role="entry",
        states=states,
        interfaces=(
            ("Accessible", "Action", "EditableText", "Text")
            if has_editable_text_iface
            else ("Accessible", "Action", "Text")
        ),
        tag="div",
        xml_roles="textbox",
        css_class_tokens=("tiptap", "prosemirror", "prosemirror-focused"),
        normalized_class_tokens=("tiptap", "prosemirror"),
        element_id="",
        input_type="",
        ancestor_roles=("frame", "panel", "document web"),
        ancestor_class_tokens=("rootview", "clientview"),
        name_hash=name_hash,
        name_hints={"chat_label": True, "chat_window": True},
        has_editable_text_iface=has_editable_text_iface,
    )


def _worker_snapshot_dict(snap: TargetSnapshot) -> dict[str, Any]:
    return {
        "app_name": snap.app_name,
        "app_pid": snap.app_pid,
        "toolkit": snap.toolkit,
        "window_index": snap.window_index,
        "window_active": snap.window_active,
        "title_hash": snap.title_hash,
        "focused_found": snap.focused_found,
        "node_path": list(snap.node_path),
        "role": snap.role,
        "states": list(snap.states),
        "interfaces": list(snap.interfaces),
        "tag": snap.tag,
        "xml_roles": snap.xml_roles,
        "css_class_tokens": list(snap.css_class_tokens),
        "normalized_class_tokens": list(snap.normalized_class_tokens),
        "element_id": snap.element_id,
        "input_type": snap.input_type,
        "ancestor_roles": list(snap.ancestor_roles),
        "ancestor_class_tokens": list(snap.ancestor_class_tokens),
        "name_hash": snap.name_hash,
        "name_hints": dict(snap.name_hints),
        "has_editable_text_iface": snap.has_editable_text_iface,
    }


class _ControlledAudio:
    def __init__(self) -> None:
        self.capture_started = threading.Event()
        self.captured_buffers: list[bytearray] = []

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("test-in", "test-out")

    def check_health(self) -> AudioHealth:
        return AudioHealth(
            ok=True,
            input_device=AudioDevice(1, "test-in", "Mic", "source", False, "RUNNING"),
            output_device=AudioDevice(2, "test-out", "Spk", "sink", False, "RUNNING"),
        )

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 120.0,
    ) -> bytearray:
        self.capture_started.set()
        stop_event.wait(timeout=max(0.02, float(max_seconds)))
        buf = bytearray(b"\x01\x02" * 400)
        self.captured_buffers.append(buf)
        return buf

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        for chunk in chunks:
            if cancel_event is not None and cancel_event.is_set():
                break
            _ = len(chunk.data)
        return 0.1

    def flush(self) -> float:
        return 0.1


class _GatedStt:
    """STT provider that blocks on a threading.Event so tests can switch focus or cancel mid-STT."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    @property
    def name(self) -> str:
        return "gated-stt"

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        del pcm_s16le, sample_rate
        self.calls += 1
        self.entered.set()
        self.release.wait(timeout=3.0)
        return Transcript(
            text=self._text,
            language=language if language != "auto" else "en",
            latency_ms=1.0,
            provider=self.name,
            model="test",
        )


class _FakePaster:
    """In-memory DictationPaster simulating focus state, focus changes, and errors."""

    def __init__(
        self,
        *,
        initial_target: TargetSnapshot | None = None,
        events: list[str] | None = None,
        raise_on_pin: Exception | None = None,
        raise_on_paste: Exception | None = None,
    ) -> None:
        self.current_target: TargetSnapshot | None = initial_target
        self.events: list[str] = events if events is not None else []
        self.raise_on_pin = raise_on_pin
        self.raise_on_paste = raise_on_paste
        self.pin_calls = 0
        self.paste_calls: list[tuple[PinnedPasteTarget, str]] = []
        self.pasted_texts: list[str] = []

    def pin_focused_target(self) -> PinResult:
        self.pin_calls += 1
        self.events.append("pin")
        if self.raise_on_pin is not None:
            raise self.raise_on_pin
        snap = self.current_target
        verdict = classify_paste_target(snap)
        if not verdict.eligible or snap is None:
            return PinResult(
                pinned=None,
                reason=verdict.reason,
                target_app=snap.app_name if snap is not None else "",
                target_role=snap.role if snap is not None else "",
                supports_editable_text=snap.has_editable_text_iface if snap is not None else False,
            )
        return PinResult(
            pinned=PinnedPasteTarget(
                snap, target_kind=verdict.target_kind, priority=verdict.priority
            ),
            reason="pinned",
            target_app=snap.app_name,
            target_role=snap.role,
            target_kind=verdict.target_kind,
            supports_editable_text=snap.has_editable_text_iface,
        )

    def paste_pinned_target(
        self,
        target: PinnedPasteTarget,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> PasteResult:
        self.paste_calls.append((target, text))
        self.events.append("paste")
        if self.raise_on_paste is not None:
            raise self.raise_on_paste
        if cancel_event is not None and cancel_event.is_set():
            return PasteResult(
                status="skipped",
                reason="cancelled",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )
        if not target.consume():
            return PasteResult(
                status="skipped",
                reason="duplicate_paste_prevented",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )
        if not targets_match(target.snapshot, self.current_target):
            return PasteResult(
                status="skipped",
                reason="focus_changed",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )
        if not target.snapshot.has_editable_text_iface:
            return PasteResult(
                status="skipped",
                reason="backend_unavailable_editable_text_unsupported",
                backend="none",
                target_app=target.snapshot.app_name,
                target_role=target.snapshot.role,
                target_kind=target.target_kind,
            )
        self.pasted_texts.append(text)
        return PasteResult(
            status="pasted",
            reason="ok",
            backend="atspi_editable_text",
            target_app=target.snapshot.app_name,
            target_role=target.snapshot.role,
            target_kind=target.target_kind,
            verified=True,
        )


class _RecordingClipboard(DryRunClipboard):
    def __init__(
        self,
        events: list[str],
        *,
        redactor: HushfinRedactor | None = None,
        fail_with: ClipboardError | None = None,
    ) -> None:
        super().__init__(redactor=redactor, redact_dictation=True)
        self._events = events
        self._fail_with = fail_with

    def copy_text(self, text: str) -> ClipboardCopyResult:
        self._events.append("copy")
        if self._fail_with is not None:
            raise self._fail_with
        return super().copy_text(text)


# ---------------------------------------------------------------------------
# 1. Target Classification & Focus Matching Safety Policy
# ---------------------------------------------------------------------------


def test_classify_prioritizes_orca_chat_composer_and_allows_scratch_chat() -> None:
    orca = _orca_composer_snapshot(has_editable_text_iface=False)
    verdict = classify_paste_target(orca)
    assert verdict.eligible is True
    assert verdict.target_kind == "orca_chat_composer"
    assert verdict.priority == 1

    scratch_chat = TargetSnapshot(
        app_name="hushfin-scratch-chat",
        app_pid=9999,
        toolkit="gtk",
        window_index=0,
        window_active=True,
        title_hash="scratch_hash",
        focused_found=True,
        node_path=(0, 0, 1),
        role="text",
        states=(
            "editable",
            "focusable",
            "focused",
            "multi-line",
            "sensitive",
            "showing",
            "visible",
        ),
        interfaces=("Accessible", "EditableText", "Text"),
        name_hints={"chat_label": True, "chat_window": True},
        has_editable_text_iface=True,
    )
    scratch_verdict = classify_paste_target(scratch_chat)
    assert scratch_verdict.eligible is True
    assert scratch_verdict.target_kind == "chat_composer"
    assert scratch_verdict.priority == 2


def test_classify_blocks_terminals_passwords_editors_and_non_chat_controls() -> None:
    # 1. Missing / inactive window
    assert classify_paste_target(None).reason == "target_unavailable"
    assert (
        classify_paste_target(_orca_composer_snapshot(window_active=False)).reason
        == "window_not_active"
    )

    # 2. Standalone terminal app
    gnome_term = TargetSnapshot(
        app_name="gnome-terminal-server",
        app_pid=6874,
        window_active=True,
        focused_found=True,
        role="terminal",
        states=("editable", "focused", "sensitive", "showing", "visible"),
    )
    assert classify_paste_target(gnome_term).reason == "blocked_terminal_control"

    # 3. Embedded xterm pane inside orca-ide
    orca_xterm = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        window_active=True,
        focused_found=True,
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
        tag="textarea",
        css_class_tokens=("xterm-helper-textarea",),
        normalized_class_tokens=("xterm-helper-textarea",),
        name_hints={"terminal_label": True},
    )
    assert classify_paste_target(orca_xterm).reason == "blocked_terminal_control"

    # 4. Password manager app & password field
    keepass = TargetSnapshot(
        app_name="KeePassXC",
        app_pid=41887,
        window_active=True,
        focused_found=True,
        role="entry",
        states=("editable", "focused", "sensitive", "showing", "visible"),
    )
    assert classify_paste_target(keepass).reason == "blocked_password_app"

    pw_field = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        window_active=True,
        focused_found=True,
        role="password text",
        states=("editable", "focused", "protected", "sensitive", "showing", "visible"),
        input_type="password",
    )
    assert classify_paste_target(pw_field).reason == "blocked_password_control"

    # 5. Code editor inside orca-ide (Monaco)
    monaco = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        window_active=True,
        focused_found=True,
        role="entry",
        states=("editable", "focused", "multi-line", "sensitive", "showing", "visible"),
        css_class_tokens=("inputarea", "monaco-mouse-cursor-text"),
        ancestor_class_tokens=("monaco-editor",),
    )
    assert classify_paste_target(monaco).reason == "blocked_non_chat_control"

    # 6. Search bar inside orca-ide
    search = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        window_active=True,
        focused_found=True,
        role="entry",
        states=("editable", "focused", "single-line", "sensitive", "showing", "visible"),
        xml_roles="searchbox",
        input_type="search",
        name_hints={"search_label": True},
    )
    assert classify_paste_target(search).reason == "blocked_non_chat_control"

    # 7. Generic non-chat editor (gnome-text-editor)
    generic_editor = TargetSnapshot(
        app_name="gnome-text-editor",
        app_pid=234532,
        window_active=True,
        focused_found=True,
        role="text",
        states=("editable", "focused", "multi-line", "sensitive", "showing", "visible"),
        has_editable_text_iface=True,
    )
    assert classify_paste_target(generic_editor).reason == "blocked_non_chat_control"

    # 8. Non-editable button
    button = TargetSnapshot(
        app_name="orca-ide",
        app_pid=66219,
        window_active=True,
        focused_found=True,
        role="push button",
        states=("focusable", "focused", "sensitive", "showing", "visible"),
    )
    assert classify_paste_target(button).reason == "target_not_editable"


def test_targets_match_detects_any_focus_or_target_change() -> None:
    pinned = _orca_composer_snapshot()
    assert targets_match(pinned, _orca_composer_snapshot()) is True
    assert targets_match(pinned, _orca_composer_snapshot(app_pid=99999)) is False
    assert targets_match(pinned, _orca_composer_snapshot(node_path=(0, 0, 99))) is False
    assert targets_match(pinned, _orca_composer_snapshot(title_hash="other_tab")) is False
    assert targets_match(pinned, _orca_composer_snapshot(name_hash="other_draft")) is False
    assert targets_match(pinned, _orca_composer_snapshot(window_active=False)) is False
    assert targets_match(pinned, None) is False


# ---------------------------------------------------------------------------
# 2. AtspiDictationPaster Subprocess Protocol, Errors, & Duplicate Guard
# ---------------------------------------------------------------------------


def test_atspi_paster_normal_paste_stdin_only_and_duplicate_prevention() -> None:
    snap = _orca_composer_snapshot(has_editable_text_iface=True)
    calls: list[tuple[list[str], bytes]] = []
    unicode_multiline = "Hallo München! äöüß € 🚀\nZeile 2: ok\nZeile 3"

    def _runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        calls.append((args, stdin_bytes))
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        req = json.loads(stdin_bytes.decode("utf-8"))
        if req["action"] == "inspect":
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=json.dumps({"ok": True, "snapshot": _worker_snapshot_dict(snap)}).encode(),
                stderr=b"",
            )
        if req["action"] == "paste":
            assert req["text"] == unicode_multiline
            assert unicode_multiline not in " ".join(args)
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
                        "replaced_selection": True,
                        "char_count": len(unicode_multiline),
                    }
                ).encode(),
                stderr=b"",
            )
        raise AssertionError(req)

    paster = AtspiDictationPaster(
        python_binary=sys.executable,
        runner=_runner,
    )
    pin = paster.pin_focused_target()
    assert pin.pinned is not None
    assert pin.target_kind == "orca_chat_composer"

    res1 = paster.paste_pinned_target(pin.pinned, unicode_multiline)
    assert res1.status == "pasted"
    assert res1.verified is True
    assert res1.replaced_selection is True
    assert res1.backend == "atspi_editable_text"

    # Second attempt on same pinned target MUST be blocked without invoking worker again.
    call_count_before = len(calls)
    res2 = paster.paste_pinned_target(pin.pinned, unicode_multiline)
    assert res2.status == "skipped"
    assert res2.reason == "duplicate_paste_prevented"
    assert len(calls) == call_count_before


def test_atspi_paster_no_editable_text_never_transmits_transcript_and_detects_focus() -> None:
    # Mirrors live orca-ide ProseMirror on Wayland (has_editable_text_iface=False).
    snap = _orca_composer_snapshot(has_editable_text_iface=False)
    current = snap
    sent_payloads: list[dict[str, Any]] = []
    secret_draft = "TOP_SECRET_DRAFT_TEXT_NEVER_SEND_TO_WORKER"

    def _runner(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        req = json.loads(stdin_bytes.decode("utf-8"))
        sent_payloads.append(req)
        assert req["action"] == "inspect"
        assert secret_draft not in stdin_bytes.decode("utf-8")
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=json.dumps({"ok": True, "snapshot": _worker_snapshot_dict(current)}).encode(),
            stderr=b"",
        )

    paster = AtspiDictationPaster(python_binary=sys.executable, runner=_runner)

    # 1. Focus unchanged -> reports backend_unavailable_editable_text_unsupported cleanly.
    pin1 = paster.pin_focused_target()
    assert pin1.pinned is not None
    r1 = paster.paste_pinned_target(pin1.pinned, secret_draft)
    assert r1.status == "skipped"
    assert r1.reason == "backend_unavailable_editable_text_unsupported"
    assert secret_draft not in r1.detail

    # 2. Focus changed -> reports focus_changed.
    pin2 = paster.pin_focused_target()
    assert pin2.pinned is not None
    current = _orca_composer_snapshot(has_editable_text_iface=False, title_hash="different_window")
    r2 = paster.paste_pinned_target(pin2.pinned, secret_draft)
    assert r2.status == "skipped"
    assert r2.reason == "focus_changed"
    assert all("text" not in p for p in sent_payloads)


def test_atspi_paster_handles_process_errors_timeouts_and_missing_runtime() -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    redactor = HushfinRedactor(force_fallback=True)
    snap = _orca_composer_snapshot(has_editable_text_iface=True)

    # Missing AT-SPI Python runtime
    paster_missing = AtspiDictationPaster(
        redactor=redactor,
        python_binary="/nonexistent/python-atspi",
    )
    pin_missing = paster_missing.pin_focused_target()
    assert pin_missing.pinned is None
    assert pin_missing.reason == "backend_unavailable"

    # Subprocess non-zero exit with secret in stderr -> redacted, failed
    def _fail_stderr(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes, timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        return subprocess.CompletedProcess(
            args, 1, stdout=b"", stderr=f"atspi crash token={secret}".encode()
        )

    paster_err = AtspiDictationPaster(
        redactor=redactor, python_binary=sys.executable, runner=_fail_stderr
    )
    pin_err = paster_err.pin_focused_target()
    assert pin_err.pinned is None
    assert pin_err.reason == "process_error"
    assert secret not in pin_err.detail
    assert "[REDACTED:" in pin_err.detail

    # Timeout during paste
    def _timeout_on_paste(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        req = json.loads(stdin_bytes.decode("utf-8"))
        if req["action"] == "inspect":
            return subprocess.CompletedProcess(
                args,
                0,
                stdout=json.dumps({"ok": True, "snapshot": _worker_snapshot_dict(snap)}).encode(),
                stderr=b"",
            )
        raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)

    paster_to = AtspiDictationPaster(
        redactor=redactor, python_binary=sys.executable, runner=_timeout_on_paste
    )
    pin_ok = paster_to.pin_focused_target()
    assert pin_ok.pinned is not None
    res_to = paster_to.paste_pinned_target(pin_ok.pinned, "hello")
    assert res_to.status == "failed"
    assert res_to.reason == "timeout"

    # Invalid JSON on stdout
    def _bad_json(
        args: list[str], stdin_bytes: bytes, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes, timeout
        if len(args) >= 2 and args[1] == "-c":
            return subprocess.CompletedProcess(args, 0, stdout=b"ok", stderr=b"")
        return subprocess.CompletedProcess(args, 0, stdout=b"<<<not json>>>", stderr=b"")

    paster_json = AtspiDictationPaster(
        redactor=redactor, python_binary=sys.executable, runner=_bad_json
    )
    assert paster_json.pin_focused_target().reason == "process_error"


# ---------------------------------------------------------------------------
# 3. Worker EditableText Cursor/Selection & Unicode/Multiline Semantics
# ---------------------------------------------------------------------------


def test_atspi_worker_editable_text_caret_selection_unicode_and_rollback_safety() -> None:
    class _FakeBuffer:
        def __init__(self, text: str, caret: int, sel: tuple[int, int] | None = None) -> None:
            self.text = text
            self.caret = caret
            self.sel = sel
            self.fail_insert = False

    class _FakeNode:
        def __init__(self, buf: _FakeBuffer) -> None:
            self.buf = buf

        def get_state_set(self) -> Any:
            return SimpleNamespace(contains=lambda st: st == "EDITABLE")

        def get_editable_text_iface(self) -> _FakeBuffer:
            return self.buf

        def get_text_iface(self) -> _FakeBuffer:
            return self.buf

    class _FakeAtspi:
        StateType = SimpleNamespace(EDITABLE="EDITABLE")

        class Text:
            @staticmethod
            def get_character_count(buf: _FakeBuffer) -> int:
                return len(buf.text)

            @staticmethod
            def get_n_selections(buf: _FakeBuffer) -> int:
                return 1 if buf.sel is not None else 0

            @staticmethod
            def get_selection(buf: _FakeBuffer, idx: int) -> Any:
                assert idx == 0 and buf.sel is not None
                return SimpleNamespace(start_offset=buf.sel[0], end_offset=buf.sel[1])

            @staticmethod
            def get_caret_offset(buf: _FakeBuffer) -> int:
                return buf.caret

            @staticmethod
            def set_caret_offset(buf: _FakeBuffer, pos: int) -> bool:
                buf.caret = pos
                return True

            @staticmethod
            def get_text(buf: _FakeBuffer, start: int, end: int) -> str:
                return buf.text[start:end]

        class EditableText:
            @staticmethod
            def insert_text(buf: _FakeBuffer, pos: int, value: str, byte_len: int) -> bool:
                assert byte_len == len(value.encode("utf-8"))
                if buf.fail_insert:
                    return False
                buf.text = buf.text[:pos] + value + buf.text[pos:]
                buf.caret = pos + len(value)
                return True

            @staticmethod
            def delete_text(buf: _FakeBuffer, start: int, end: int) -> bool:
                buf.text = buf.text[:start] + buf.text[end:]
                buf.sel = None
                return True

    # 1. Insert Unicode + multiline at mid-text caret
    payload = "Grüße € 🚀\nZeile 2"
    buf_caret = _FakeBuffer("Hello world", caret=6)
    r_caret = _atspi_worker._insert_editable_text(_FakeAtspi, _FakeNode(buf_caret), payload)
    assert r_caret["ok"] is True
    assert r_caret["status"] == "pasted"
    assert r_caret["verified"] is True
    assert r_caret["replaced_selection"] is False
    assert buf_caret.text == f"Hello {payload}world"
    assert buf_caret.caret == 6 + len(payload)

    # 2. Replace active selection preserving surrounding text and moving caret to end of paste
    buf_sel = _FakeBuffer("Keep [replace me] end", caret=17, sel=(5, 17))
    r_sel = _atspi_worker._insert_editable_text(_FakeAtspi, _FakeNode(buf_sel), payload)
    assert r_sel["ok"] is True
    assert r_sel["replaced_selection"] is True
    assert buf_sel.text == f"Keep {payload} end"
    assert buf_sel.caret == 5 + len(payload)

    # 3. Failed insert leaves selected text intact (no data loss!)
    buf_fail = _FakeBuffer("Keep [selected] end", caret=15, sel=(5, 15))
    buf_fail.fail_insert = True
    r_fail = _atspi_worker._insert_editable_text(_FakeAtspi, _FakeNode(buf_fail), "new")
    assert r_fail["ok"] is False
    assert r_fail["status"] == "failed"
    assert buf_fail.text == "Keep [selected] end"


# ---------------------------------------------------------------------------
# 4. HushfinDaemon End-to-End Integration (Normal, Focus Change, Cancel, Existing)
# ---------------------------------------------------------------------------


def test_daemon_dictate_auto_paste_normal_flow_redacts_and_never_logs_transcript(
    tmp_path: Path,
) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    utterance = f"Hallo München 🚀\nDeploy with token {secret}"
    events: list[str] = []
    redactor = HushfinRedactor(force_fallback=True)
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)
    audio = _ControlledAudio()
    clipboard = _RecordingClipboard(events, redactor=redactor)
    paster = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True),
        events=events,
    )

    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt((utterance,)),
        tts=MockTts(),
        redactor=redactor,
        audit_logger=audit,
        clipboard=clipboard,
        paster=paster,
        dictate_auto_paste=True,
        audit_dictation_text=False,
        audio_cues=True,
    )

    assert daemon.handle_toggle("dictate").state == DaemonState.LISTENING_DICTATE.value
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("dictate").state == DaemonState.PROCESSING.value
    assert daemon.wait_for_idle(timeout=2.0) is True

    # Both pin (at dictation finish) and Wayland clipboard copy strictly precede a single paste!
    assert len(events) == 3
    assert set(events[:2]) == {"pin", "copy"}
    assert events[2] == "paste"
    assert len(paster.pasted_texts) == 1
    assert clipboard.last_text is not None
    assert paster.pasted_texts[0] == clipboard.last_text
    assert secret not in paster.pasted_texts[0]
    assert "[REDACTED:" in paster.pasted_texts[0]
    assert "Hallo München 🚀\n" in paster.pasted_texts[0]
    assert not paster.pasted_texts[0].endswith("\n")

    # STATUS reports paste metadata without transcript text
    st = daemon.status_dict()
    assert st["dictate_auto_paste"] is True
    assert st["last_dictate_paste"]["status"] == "pasted"
    assert st["last_dictate_paste"]["reason"] == "ok"
    assert st["last_dictate_paste"]["target_app"] == "orca-ide"
    assert "Hallo München" not in json.dumps(st)
    assert secret not in json.dumps(st)

    # Audit log contains paste status metadata and ZERO transcript text
    raw_audit = audit.log_path.read_text(encoding="utf-8")
    assert "Hallo München" not in raw_audit
    assert secret not in raw_audit
    record = json.loads(raw_audit.splitlines()[0])
    assert record["event_type"] == "daemon_dictate"
    assert record["payload"]["copied"] is True
    assert record["payload"]["paste_status"] == "pasted"
    assert record["payload"]["paste_reason"] == "ok"
    assert record["payload"]["paste_verified"] is True
    assert "text" not in record["payload"]


def test_daemon_dictate_auto_paste_skips_when_focus_changes_during_stt(tmp_path: Path) -> None:
    events: list[str] = []
    audio = _ControlledAudio()
    stt = _GatedStt("Dictated text kept in clipboard")
    clipboard = _RecordingClipboard(events)
    paster = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True),
        events=events,
    )
    audit = AuditLogger(tmp_path / "audit")

    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=MockTts(),
        audit_logger=audit,
        clipboard=clipboard,
        paster=paster,
        dictate_auto_paste=True,
        audio_cues=False,
    )

    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    # Stop dictation -> triggers stop-time pin off the control socket thread!
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_dictate_pin(timeout=1.0) is True
    assert paster.pin_calls == 1
    assert stt.entered.wait(timeout=1.0) is True

    # User switches focus to a terminal while STT is still running!
    paster.current_target = TargetSnapshot(
        app_name="gnome-terminal-server",
        app_pid=6874,
        window_active=True,
        focused_found=True,
        role="terminal",
        states=("editable", "focused", "sensitive", "showing", "visible"),
    )
    stt.release.set()
    assert daemon.wait_for_idle(timeout=2.0) is True

    # Clipboard succeeded; paste was skipped cleanly due to focus_changed!
    assert clipboard.last_text == "Dictated text kept in clipboard"
    assert paster.pasted_texts == []
    st = daemon.status_dict()
    assert st["last_dictate_paste"]["status"] == "skipped"
    assert st["last_dictate_paste"]["reason"] == "focus_changed"
    assert "Dictated text" not in audit.log_path.read_text(encoding="utf-8")


def test_daemon_dictate_auto_paste_skips_on_clipboard_error_empty_cancel_and_blocked_target(
    tmp_path: Path,
) -> None:
    # 1. Clipboard failure -> NEVER pastes
    events_err: list[str] = []
    audio_err = _ControlledAudio()
    paster_err = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True),
        events=events_err,
    )
    daemon_err = HushfinDaemon(
        audio=audio_err,
        stt=MockStt(("Will fail copy",)),
        tts=MockTts(),
        clipboard=_RecordingClipboard(events_err, fail_with=ClipboardError("wl-copy failed")),
        paster=paster_err,
        dictate_auto_paste=True,
        audio_cues=True,
    )
    assert daemon_err.handle_toggle("dictate").ok is True
    assert audio_err.capture_started.wait(timeout=1.0) is True
    assert daemon_err.handle_toggle("dictate").ok is True
    assert daemon_err.wait_for_idle(timeout=2.0) is True
    assert paster_err.paste_calls == []
    assert daemon_err.status_dict()["last_dictate_paste"]["reason"] == "clipboard_failed"
    assert "error" in list(daemon_err.cue_player.played_cues)

    # 2. Empty transcript -> no copy, no paste
    events_empty: list[str] = []
    audio_empty = _ControlledAudio()
    paster_empty = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True),
        events=events_empty,
    )
    clip_empty = _RecordingClipboard(events_empty)
    daemon_empty = HushfinDaemon(
        audio=audio_empty,
        stt=MockStt(("   \n  ",)),
        tts=MockTts(),
        clipboard=clip_empty,
        paster=paster_empty,
        dictate_auto_paste=True,
        audio_cues=False,
    )
    assert daemon_empty.handle_toggle("dictate").ok is True
    assert audio_empty.capture_started.wait(timeout=1.0) is True
    assert daemon_empty.handle_toggle("dictate").ok is True
    assert daemon_empty.wait_for_idle(timeout=2.0) is True
    assert clip_empty.history == []
    assert paster_empty.paste_calls == []
    assert daemon_empty.status_dict()["last_dictate_paste"]["reason"] == "empty_text"

    # 3. Cancel during STT -> no copy, no paste
    audio_cancel = _ControlledAudio()
    stt_cancel = _GatedStt("Cancelled mid STT")
    clip_cancel = DryRunClipboard()
    paster_cancel = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True)
    )
    daemon_cancel = HushfinDaemon(
        audio=audio_cancel,
        stt=stt_cancel,
        tts=MockTts(),
        clipboard=clip_cancel,
        paster=paster_cancel,
        dictate_auto_paste=True,
        audio_cues=False,
    )
    assert daemon_cancel.handle_toggle("dictate").ok is True
    assert audio_cancel.capture_started.wait(timeout=1.0) is True
    assert daemon_cancel.handle_toggle("dictate").ok is True
    assert stt_cancel.entered.wait(timeout=1.0) is True
    assert daemon_cancel.handle_cancel().ok is True
    stt_cancel.release.set()
    assert daemon_cancel.wait_for_idle(timeout=2.0) is True
    assert clip_cancel.history == []
    assert paster_cancel.paste_calls == []

    # 4. Target unavailable at dictation finish -> clipboard succeeds, paste skipped
    audio_term = _ControlledAudio()
    clip_term = DryRunClipboard()
    paster_term = _FakePaster(initial_target=None)
    daemon_term = HushfinDaemon(
        audio=audio_term,
        stt=MockStt(("Still copied to clipboard",)),
        tts=MockTts(),
        clipboard=clip_term,
        paster=paster_term,
        dictate_auto_paste=True,
        audio_cues=False,
    )
    assert daemon_term.handle_toggle("dictate").ok is True
    assert audio_term.capture_started.wait(timeout=1.0) is True
    assert daemon_term.handle_toggle("dictate").ok is True
    assert daemon_term.wait_for_idle(timeout=2.0) is True
    assert clip_term.last_text == "Still copied to clipboard"
    assert paster_term.paste_calls == []
    assert daemon_term.status_dict()["last_dictate_paste"]["reason"] == "target_unavailable"

    # 5. Unexpected paster exception -> fail-closed status="failed", clipboard intact
    audio_boom = _ControlledAudio()
    clip_boom = DryRunClipboard()
    paster_boom = _FakePaster(
        initial_target=_orca_composer_snapshot(has_editable_text_iface=True),
        raise_on_paste=RuntimeError("boom"),
    )
    daemon_boom = HushfinDaemon(
        audio=audio_boom,
        stt=MockStt(("Safe in clipboard",)),
        tts=MockTts(),
        audit_logger=AuditLogger(tmp_path / "audit_boom"),
        clipboard=clip_boom,
        paster=paster_boom,
        dictate_auto_paste=True,
        audio_cues=False,
    )
    assert daemon_boom.handle_toggle("dictate").ok is True
    assert audio_boom.capture_started.wait(timeout=1.0) is True
    assert daemon_boom.handle_toggle("dictate").ok is True
    assert daemon_boom.wait_for_idle(timeout=2.0) is True
    assert clip_boom.last_text == "Safe in clipboard"
    assert daemon_boom.status_dict()["last_dictate_paste"]["status"] == "failed"
    assert daemon_boom.status_dict()["last_dictate_paste"]["reason"] == "process_error"


def test_daemon_existing_clipboard_only_and_nexus_flows_stay_intact() -> None:
    audio = _ControlledAudio()
    clipboard = DryRunClipboard()
    paster = _FakePaster(initial_target=_orca_composer_snapshot(has_editable_text_iface=True))
    tts = MockTts(chunks_per_utterance=2)

    # Default `dictate_auto_paste=False`: paster must NEVER be invoked.
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("Clipboard only text", "What is NEXUS waiting on?")),
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        clipboard=clipboard,
        paster=paster,
        dictate_auto_paste=False,
        audio_cues=True,
    )

    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert clipboard.last_text == "Clipboard only text"
    assert paster.pin_calls == 0
    assert paster.paste_calls == []
    assert daemon.status_dict()["dictate_auto_paste"] is False
    assert daemon.status_dict()["last_dictate_paste"] is None

    # Numpad * NEXUS voice flow remains completely untouched.
    audio.capture_started.clear()
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert len(tts.utterances) == 1
    assert "NEXUS has no items waiting on you." in tts.utterances[0]
    assert paster.pin_calls == 0
    cues = list(daemon.cue_player.played_cues)
    assert "dictate_start" in cues
    assert "nexus_start" in cues
    assert cues.count("send_done") == 2


def test_daemon_auto_stop_max_capture_seconds_pins_and_pastes() -> None:
    audio = _ControlledAudio()
    clipboard = DryRunClipboard()
    paster = _FakePaster(initial_target=_orca_composer_snapshot(has_editable_text_iface=True))

    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("Auto-stopped dictation",)),
        tts=MockTts(),
        clipboard=clipboard,
        paster=paster,
        dictate_auto_paste=True,
        max_capture_seconds=0.06,
        audio_cues=True,
    )

    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert clipboard.last_text == "Auto-stopped dictation"
    assert paster.pin_calls == 1
    assert paster.pasted_texts == ["Auto-stopped dictation"]
    assert daemon.status_dict()["last_dictate_paste"]["status"] == "pasted"


# ---------------------------------------------------------------------------
# 5. Config Validation & Doctor Reporting
# ---------------------------------------------------------------------------


def test_config_dictate_auto_paste_defaults_false_and_validates(tmp_path: Path) -> None:
    assert HushfinConfig().dictate_auto_paste is False

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[hushfin]\ndictate_auto_paste = true\n", encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.dictate_auto_paste is True

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text('[hushfin]\ndictate_auto_paste = "yes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dictate_auto_paste"):
        load_config(bad_path)

    report = run_doctor(loaded)
    assert "dictate_paste" in report
    assert report["dictate_paste"]["dictate_auto_paste"] is True
    assert isinstance(report["dictate_paste"]["atspi_available"], bool)
    assert report["dictate_paste"]["supported_backend"] in ("atspi_editable_text", "none")
