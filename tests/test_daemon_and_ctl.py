"""Tests for Milestone 2 warm daemon, extended control socket, cues, config, and doctor."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from hushfin.audio.cues import (
    CUE_SAMPLE_RATE,
    VALID_CUES,
    CueName,
    CuePlayer,
    cue_chunks,
    cue_duration_ms,
    synthesize_cue_pcm,
)
from hushfin.cli import build_parser, run_doctor
from hushfin.clipboard.wayland import DryRunClipboard
from hushfin.config import HushfinConfig, load_config
from hushfin.control.socket import (
    ControlSocketServer,
    send_control_command,
)
from hushfin.ctl import main as ctl_main
from hushfin.daemon import DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import (
    AudioDevice,
    AudioHealth,
    ControlResponse,
    DaemonState,
    LanguageCode,
    PcmChunk,
    Transcript,
)
from hushfin.orca.bridge import BridgeReply, OrcaBridgeCancelledError, OrcaVoiceBridge
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["XDG_STATE_HOME"] = str(tmp_path / "state")
    env["XDG_RUNTIME_DIR"] = str(tmp_path / "run")
    return env


class _ControlledAudioIO:
    """Thread-safe test AudioIO with controllable mute, capture blocking, and playback delay."""

    def __init__(
        self,
        *,
        mic_muted: bool = False,
        health_ok: bool = True,
        play_delay_s: float = 0.0,
        capture_payload: bytes = b"\x11\x22" * 800,
    ) -> None:
        self.mic_muted = mic_muted
        self.health_ok = health_ok
        self.play_delay_s = play_delay_s
        self.capture_payload = capture_payload
        self.captured_buffers: list[bytearray] = []
        self.flush_calls = 0
        self.capture_started = threading.Event()
        self.tts_play_started = threading.Event()
        self._lock = threading.Lock()
        self._flush_event = threading.Event()
        self._flush_seq = 0

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("test-input", "test-output")

    def check_health(self) -> AudioHealth:
        in_dev = AudioDevice(
            index=1,
            name="test-input",
            description="Test Headset Mic",
            kind="source",
            mute=self.mic_muted,
            state="RUNNING",
        )
        out_dev = AudioDevice(
            index=2,
            name="test-output",
            description="Test Headset Output",
            kind="sink",
            mute=False,
            state="RUNNING",
        )
        return AudioHealth(
            ok=self.health_ok,
            input_device=in_dev if self.health_ok else None,
            output_device=out_dev if self.health_ok else None,
            errors=() if self.health_ok else ("No test PipeWire node",),
        )

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 120.0,
    ) -> bytearray:
        with self._lock:
            start_seq = self._flush_seq
        self.capture_started.set()
        deadline = time.monotonic() + max(0.02, float(max_seconds))
        while not stop_event.is_set():
            with self._lock:
                if self._flush_seq != start_seq:
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            stop_event.wait(timeout=min(0.01, remaining))
        buf = bytearray(self.capture_payload)
        self.captured_buffers.append(buf)
        return buf

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._flush_event.clear()
            start_seq = self._flush_seq
        is_tts = False
        for idx, chunk in enumerate(chunks):
            if idx == 0 and chunk.text_segment not in VALID_CUES:
                is_tts = True
                self.tts_play_started.set()
            with self._lock:
                flushed = self._flush_event.is_set() or self._flush_seq != start_seq
            if flushed or (cancel_event is not None and cancel_event.is_set()):
                break
            if is_tts and self.play_delay_s > 0.0:
                if cancel_event is not None:
                    if cancel_event.wait(self.play_delay_s):
                        break
                elif self._flush_event.wait(self.play_delay_s):
                    break
        return (time.perf_counter() - t0) * 1000.0

    def flush(self) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self.flush_calls += 1
            self._flush_seq += 1
            self._flush_event.set()
        return (time.perf_counter() - t0) * 1000.0


class _PreloadSpyStt:
    def __init__(self, text: str = "What is NEXUS waiting on?") -> None:
        self._text = text
        self.preload_calls: list[LanguageCode] = []
        self.transcribe_calls = 0

    @property
    def name(self) -> str:
        return "preload-spy-stt"

    def preload(self, *, language: LanguageCode = "en") -> str:
        self.preload_calls.append(language)
        return "spy-model"

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        del pcm_s16le, sample_rate
        self.transcribe_calls += 1
        return Transcript(
            text=self._text,
            language=language,
            latency_ms=1.0,
            provider=self.name,
            model="spy-model",
        )


class _PreloadSpyTts(MockTts):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.preload_calls = 0

    def preload(self) -> None:
        self.preload_calls += 1


class _BlockingBridge(OrcaVoiceBridge):
    """Fake bridge whose send_prompt blocks until cancel_event or release_event."""

    def __init__(
        self,
        *,
        reply_text: str = "NEXUS says everything looks green.",
        emit_prompt_sent: bool = True,
    ) -> None:
        super().__init__(enabled=True)
        self._reply_text = reply_text
        self._emit_prompt_sent = emit_prompt_sent
        self.entered = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.prompts: list[str] = []

    def cancel_active_wait(self) -> None:
        self.cancelled.set()
        self.release.set()

    def send_prompt(
        self,
        prompt_text: str,
        *,
        language: LanguageCode = "en",
        cancel_event: threading.Event | None = None,
        on_prompt_sent: Callable[[], None] | None = None,
    ) -> BridgeReply:
        del language
        self.prompts.append(prompt_text)
        if self._emit_prompt_sent and on_prompt_sent is not None:
            on_prompt_sent()
        self.entered.set()
        while not self.release.is_set():
            if cancel_event is not None and cancel_event.is_set():
                self.cancelled.set()
                raise OrcaBridgeCancelledError("cancelled during wait")
            time.sleep(0.01)
        if (cancel_event is not None and cancel_event.is_set()) or self.cancelled.is_set():
            raise OrcaBridgeCancelledError("cancelled during wait")
        return BridgeReply(
            run_id="run_test_123",
            raw_reply=self._reply_text,
            spoken_text=self._reply_text,
            latency_ms=5.0,
            redacted=False,
        )


# ---------------------------------------------------------------------------
# 1. Extended SO_PEERCRED Control Socket & hushfin-ctl CLI
# ---------------------------------------------------------------------------


def test_socket_protocol_toggle_and_cancel_roundtrips(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "ext" / "c.sock"
    toggle_modes: list[str] = []
    cancel_calls = 0

    def _on_toggle(mode: str) -> ControlResponse:
        toggle_modes.append(mode)
        state = "LISTENING_NEXUS" if mode == "nexus" else "LISTENING_DICTATE"
        return ControlResponse(
            ok=True,
            command=f"TOGGLE {mode.upper()}",
            state=state,
            detail=f"listening ({mode})",
        )

    def _on_cancel() -> ControlResponse:
        nonlocal cancel_calls
        cancel_calls += 1
        return ControlResponse(
            ok=True,
            command="CANCEL",
            state="IDLE",
            detail="cancelled",
            flush_latency_ms=1.75,
        )

    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 2.0,
        on_status=lambda: {"state": "IDLE"},
        on_toggle=_on_toggle,
        on_cancel=_on_cancel,
        install_sigusr1=False,
    ):
        r1 = send_control_command(sock_path, "TOGGLE")
        assert r1.ok is True
        assert r1.command == "TOGGLE NEXUS"
        assert r1.state == "LISTENING_NEXUS"

        r2 = send_control_command(sock_path, "TOGGLE NEXUS")
        assert r2.ok is True
        assert r2.command == "TOGGLE NEXUS"

        r3 = send_control_command(sock_path, "TOGGLE DICTATE")
        assert r3.ok is True
        assert r3.command == "TOGGLE DICTATE"
        assert r3.state == "LISTENING_DICTATE"

        r4 = send_control_command(sock_path, "CANCEL")
        assert r4.ok is True
        assert r4.command == "CANCEL"
        assert r4.state == "IDLE"
        assert r4.flush_latency_ms == pytest.approx(1.75)

        r_bad = send_control_command(sock_path, "TOGGLE INVALID")
        assert r_bad.ok is False

        assert toggle_modes == ["nexus", "nexus", "dictate"]
        assert cancel_calls == 1


def test_socket_toggle_and_cancel_reject_unauthorized_peer_uid(short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "uid" / "c.sock"
    toggle_called = False
    cancel_called = False

    def _on_toggle(mode: str) -> ControlResponse:
        nonlocal toggle_called
        del mode
        toggle_called = True
        return ControlResponse(ok=True, command="TOGGLE NEXUS", state="LISTENING_NEXUS")

    def _on_cancel() -> float:
        nonlocal cancel_called
        cancel_called = True
        return 0.0

    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 0.0,
        on_toggle=_on_toggle,
        on_cancel=_on_cancel,
        allowed_uid=os.getuid(),
        peer_uid_getter=lambda _conn: os.getuid() + 1234,
        install_sigusr1=False,
    ):
        resp_toggle = send_control_command(sock_path, "TOGGLE NEXUS")
        assert resp_toggle.ok is False
        assert "unauthorized peer uid" in resp_toggle.detail

        resp_cancel = send_control_command(sock_path, "CANCEL")
        assert resp_cancel.ok is False
        assert "unauthorized peer uid" in resp_cancel.detail

        assert toggle_called is False
        assert cancel_called is False


def test_hushfin_ctl_toggle_cancel_and_argument_validation(
    short_sock_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sock_path = short_sock_dir / "ctl" / "c.sock"
    seen_modes: list[str] = []

    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 1.5,
        on_status=lambda: {"state": "IDLE"},
        on_toggle=lambda mode: (
            seen_modes.append(mode)
            or ControlResponse(
                ok=True,
                command=f"TOGGLE {mode.upper()}",
                state=f"LISTENING_{mode.upper()}",
                detail=f"listening ({mode})",
            )
        ),
        on_cancel=lambda: ControlResponse(
            ok=True,
            command="CANCEL",
            state="IDLE",
            detail="cancelled",
            flush_latency_ms=1.1,
        ),
        install_sigusr1=False,
    ):
        # Default toggle -> TOGGLE NEXUS
        assert ctl_main(["toggle", "--socket", str(sock_path), "--json"]) == 0
        d1 = json.loads(capsys.readouterr().out)
        assert d1["ok"] is True
        assert d1["command"] == "TOGGLE NEXUS"

        # Explicit dictate -> TOGGLE DICTATE
        assert ctl_main(["toggle", "dictate", "--socket", str(sock_path), "--json"]) == 0
        d2 = json.loads(capsys.readouterr().out)
        assert d2["ok"] is True
        assert d2["command"] == "TOGGLE DICTATE"

        # Cancel -> CANCEL
        assert ctl_main(["cancel", "--socket", str(sock_path), "--json"]) == 0
        d3 = json.loads(capsys.readouterr().out)
        assert d3["ok"] is True
        assert d3["command"] == "CANCEL"

        # Invalid toggle mode exits 2 via argparse
        with pytest.raises(SystemExit) as exc_bad_mode:
            ctl_main(["toggle", "unknown", "--socket", str(sock_path)])
        assert exc_bad_mode.value.code == 2

        # Extra positional arg to cancel/ping exits 2
        with pytest.raises(SystemExit) as exc_extra:
            ctl_main(["cancel", "nexus", "--socket", str(sock_path)])
        assert exc_extra.value.code == 2

    assert seen_modes == ["nexus", "dictate"]


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib 24 kHz Audio Cues
# ---------------------------------------------------------------------------


def test_audio_cues_synthesis_durations_and_fail_safe_player() -> None:
    cue_names: tuple[CueName, ...] = (
        "nexus_start",
        "dictate_start",
        "send_done",
        "cancel",
        "mic_muted",
        "error",
    )
    rendered: dict[CueName, bytes] = {}
    for cue in cue_names:
        pcm = synthesize_cue_pcm(cue)
        dur = cue_duration_ms(cue)
        assert 60.0 <= dur <= 180.0, f"{cue} duration {dur:.1f} ms out of 60..180 ms range"
        assert len(pcm) > 0 and len(pcm) % 2 == 0
        chunks = list(cue_chunks(cue))
        assert chunks
        assert all(c.sample_rate == CUE_SAMPLE_RATE and c.channels == 1 for c in chunks)
        rendered[cue] = pcm

    # nexus_start and dictate_start must be distinct chimes.
    assert rendered["nexus_start"] != rendered["dictate_start"]
    assert rendered["mic_muted"] != rendered["error"]

    # Disabled CuePlayer never plays or crashes.
    disabled = CuePlayer(None, enabled=False)
    assert disabled.play("nexus_start", blocking=True) is False
    assert list(disabled.played_cues) == []

    # CuePlayer swallows audio playback errors cleanly.
    class _BrokenAudio(_ControlledAudioIO):
        def play_stream(
            self,
            chunks: Iterator[PcmChunk],
            *,
            cancel_event: threading.Event | None = None,
        ) -> float:
            del chunks, cancel_event
            raise OSError("no audio device")

    resilient = CuePlayer(_BrokenAudio(), enabled=True)
    assert resilient.play("error", blocking=True) is False
    assert list(resilient.played_cues) == ["error"]


# ---------------------------------------------------------------------------
# 3. HushfinDaemon State Machine & Guards
# ---------------------------------------------------------------------------


def test_daemon_muted_mic_fail_fast_guard() -> None:
    audio = _ControlledAudioIO(mic_muted=True)
    stt = MockStt(("Should never transcribe",))
    tts = MockTts()
    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=True,
    )

    resp = daemon.handle_toggle("nexus")
    daemon.cue_player.wait_idle(timeout=0.5)

    assert resp.ok is False
    assert resp.state == DaemonState.IDLE.value
    assert resp.detail == "Microphone is muted"
    assert daemon.state is DaemonState.IDLE
    assert list(daemon.cue_player.played_cues) == ["mic_muted"]
    assert stt.calls == 0
    assert audio.captured_buffers == []


def test_daemon_nexus_status_and_dictate_redaction_and_pcm_zeroing(tmp_path: Path) -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    audio = _ControlledAudioIO()
    stt = MockStt(("What is NEXUS waiting on?", f"Use token {secret} for deploy"))
    tts = MockTts(chunks_per_utterance=2)
    redactor = HushfinRedactor(force_fallback=True)
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)
    clipboard = DryRunClipboard(redactor=redactor, redact_dictation=True)

    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        redactor=redactor,
        audit_logger=audit,
        orca_read=DryRunOrcaReadAdapter(),
        clipboard=clipboard,
        keep_audio=False,
        audio_cues=True,
        language="en",
    )

    # NEXUS status turn
    r1 = daemon.handle_toggle("nexus")
    assert r1.ok is True
    assert r1.state == DaemonState.LISTENING_NEXUS.value
    assert audio.capture_started.wait(timeout=1.0) is True

    r2 = daemon.handle_toggle("nexus")
    assert r2.ok is True
    assert r2.state == DaemonState.PROCESSING.value
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert len(tts.utterances) == 1
    assert "NEXUS has no items waiting on you." in tts.utterances[0]
    assert len(audio.captured_buffers) == 1
    assert len(audio.captured_buffers[0]) == 0  # zeroed & cleared

    # DICTATE turn with secret redaction
    audio.capture_started.clear()
    r3 = daemon.handle_toggle("dictate")
    assert r3.ok is True
    assert r3.state == DaemonState.LISTENING_DICTATE.value
    assert audio.capture_started.wait(timeout=1.0) is True

    r4 = daemon.handle_toggle("dictate")
    assert r4.ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert clipboard.last_text is not None
    assert secret not in clipboard.last_text
    assert "[REDACTED:" in clipboard.last_text
    assert len(audio.captured_buffers) == 2
    assert len(audio.captured_buffers[1]) == 0  # zeroed & cleared

    cues = list(daemon.cue_player.played_cues)
    assert "nexus_start" in cues
    assert "dictate_start" in cues
    assert cues.count("send_done") == 2


def test_daemon_cancel_during_listening_zeros_pcm_and_skips_stt_and_clipboard() -> None:
    audio = _ControlledAudioIO()
    stt = MockStt(("Never transcribe this",))
    tts = MockTts()
    clipboard = DryRunClipboard()

    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        clipboard=clipboard,
        keep_audio=False,
        audio_cues=True,
    )

    assert daemon.handle_toggle("dictate").state == DaemonState.LISTENING_DICTATE.value
    assert audio.capture_started.wait(timeout=1.0) is True

    cancel_resp = daemon.handle_cancel()
    assert cancel_resp.ok is True
    assert cancel_resp.state == DaemonState.IDLE.value
    assert cancel_resp.detail == "cancelled"
    assert daemon.wait_for_idle(timeout=2.0) is True

    assert stt.calls == 0
    assert clipboard.history == []
    assert tts.utterances == []
    assert len(audio.captured_buffers) == 1
    assert len(audio.captured_buffers[0]) == 0  # PCM zeroed on cancel
    assert "cancel" in list(daemon.cue_player.played_cues)


def test_daemon_max_capture_seconds_auto_stops_cleanly() -> None:
    audio = _ControlledAudioIO()
    stt = MockStt(("Bounded capture transcript",))
    tts = MockTts()
    clipboard = DryRunClipboard()

    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        clipboard=clipboard,
        max_capture_seconds=0.08,
        audio_cues=True,
    )

    resp = daemon.handle_toggle("dictate")
    assert resp.ok is True
    assert resp.state == DaemonState.LISTENING_DICTATE.value

    # Without a second TOGGLE, capture should auto-stop at max_capture_seconds and copy text.
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert clipboard.last_text == "Bounded capture transcript"
    assert "send_done" in list(daemon.cue_player.played_cues)


def test_daemon_barge_in_during_speaking_and_processing_bridge_wait() -> None:
    # 1. Barge-in during SPEAKING
    audio_speak = _ControlledAudioIO(play_delay_s=0.25)
    tts_slow = MockTts(chunks_per_utterance=10, chunk_delay_ms=30.0)
    daemon_speak = HushfinDaemon(
        audio=audio_speak,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=tts_slow,
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=False,
    )
    assert daemon_speak.handle_toggle("nexus").ok is True
    assert audio_speak.capture_started.wait(timeout=1.0) is True
    assert daemon_speak.handle_toggle("nexus").ok is True
    assert audio_speak.tts_play_started.wait(timeout=1.0) is True
    assert daemon_speak.state is DaemonState.SPEAKING

    barge = daemon_speak.handle_toggle("nexus")
    assert barge.ok is True
    assert barge.state == DaemonState.IDLE.value
    assert barge.detail == "interrupted"
    assert barge.flush_latency_ms is not None and barge.flush_latency_ms < 50.0
    assert daemon_speak.wait_for_idle(timeout=1.0) is True
    assert audio_speak.flush_calls >= 1

    # 2. Barge-in / STOP during PROCESSING (active OrcaVoiceBridge wait)
    audio_proc = _ControlledAudioIO()
    bridge = _BlockingBridge()
    tts_proc = MockTts()
    daemon_proc = HushfinDaemon(
        audio=audio_proc,
        stt=MockStt(("Please summarize today's commits",)),
        tts=tts_proc,
        orca_read=DryRunOrcaReadAdapter(),
        orca_bridge=bridge,
        orca_prompt_bridge=True,
        audio_cues=False,
    )
    assert daemon_proc.handle_toggle("nexus").ok is True
    assert audio_proc.capture_started.wait(timeout=1.0) is True
    assert daemon_proc.handle_toggle("nexus").ok is True
    assert bridge.entered.wait(timeout=1.0) is True
    assert daemon_proc.state is DaemonState.PROCESSING

    flush_ms = daemon_proc.handle_stop()
    assert flush_ms < 50.0
    assert daemon_proc.state is DaemonState.IDLE
    assert bridge.cancelled.wait(timeout=0.5) is True
    assert daemon_proc.wait_for_idle(timeout=1.0) is True
    assert tts_proc.utterances == []


def test_daemon_bridge_disabled_localized_notice_and_preload_flag() -> None:
    audio = _ControlledAudioIO()
    stt = _PreloadSpyStt(text="Erkläre mir diesen Fehler")
    tts = _PreloadSpyTts(chunks_per_utterance=1)

    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        orca_prompt_bridge=False,
        language="de",
        preload=True,
        dry_run=False,
        audio_cues=False,
    )
    assert daemon.preload_models() is True
    assert daemon.preloaded is True
    assert stt.preload_calls == ["de"]
    assert tts.preload_calls == 1

    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert len(tts.utterances) == 1
    assert "orca_prompt_bridge = false" in tts.utterances[0]
    assert "deaktiviert" in tts.utterances[0]

    # Dry-run skips preload cleanly even when preload=True
    stt_dry = _PreloadSpyStt()
    tts_dry = _PreloadSpyTts()
    daemon_dry = HushfinDaemon(
        audio=_ControlledAudioIO(),
        stt=stt_dry,
        tts=tts_dry,
        preload=True,
        dry_run=True,
    )
    assert daemon_dry.preload_models() is False
    assert stt_dry.preload_calls == []
    assert tts_dry.preload_calls == 0


def test_daemon_concurrent_toggles_and_cancels_no_deadlock() -> None:
    audio = _ControlledAudioIO()
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=MockTts(chunks_per_utterance=2),
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=False,
    )

    errors: list[Exception] = []

    def _hammer(worker_id: int) -> None:
        try:
            for i in range(10):
                if (worker_id + i) % 3 == 0:
                    daemon.handle_cancel()
                elif (worker_id + i) % 2 == 0:
                    daemon.handle_toggle("nexus")
                else:
                    daemon.handle_toggle("dictate")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_hammer, args=(idx,), daemon=True) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
        assert not t.is_alive()

    daemon.handle_cancel()
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert errors == []
    assert daemon.state is DaemonState.IDLE


# ---------------------------------------------------------------------------
# 4. E2E Subprocess: `hushfin daemon --dry-run` over real Unix socket
# ---------------------------------------------------------------------------


def test_cli_daemon_dry_run_e2e_real_unix_socket(tmp_path: Path, short_sock_dir: Path) -> None:
    sock_path = short_sock_dir / "d" / "c.sock"
    env = _isolated_env(tmp_path)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "hushfin",
            "daemon",
            "--dry-run",
            "--lang",
            "en",
            "--socket",
            str(sock_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        # Wait for daemon socket to come online.
        deadline = time.monotonic() + 5.0
        ping_ok = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if sock_path.exists():
                try:
                    resp = send_control_command(sock_path, "PING", timeout=0.5)
                    if resp.ok and resp.detail == "pong":
                        ping_ok = True
                        break
                except Exception:
                    pass
            time.sleep(0.05)
        assert ping_ok is True, f"daemon failed to start (rc={proc.poll()})"

        # Toggle NEXUS start -> Toggle NEXUS stop -> wait for IDLE & verify STATUS
        t1 = send_control_command(sock_path, "TOGGLE NEXUS", timeout=1.0)
        assert t1.ok is True
        assert t1.state == "LISTENING_NEXUS"

        t2 = send_control_command(sock_path, "TOGGLE NEXUS", timeout=1.0)
        assert t2.ok is True
        assert t2.state == "PROCESSING"

        idle_deadline = time.monotonic() + 3.0
        turns = 0
        while time.monotonic() < idle_deadline:
            st = send_control_command(sock_path, "STATUS", timeout=1.0)
            turns = int(st.extra.get("turns_completed", 0))
            if st.state == "IDLE" and turns >= 1:
                break
            time.sleep(0.03)
        assert turns >= 1

        # Toggle DICTATE then CANCEL
        t3 = send_control_command(sock_path, "TOGGLE DICTATE", timeout=1.0)
        assert t3.ok is True
        assert t3.state == "LISTENING_DICTATE"

        c1 = send_control_command(sock_path, "CANCEL", timeout=1.0)
        assert c1.ok is True
        assert c1.state == "IDLE"
        assert c1.detail == "cancelled"

        # Clean shutdown via SIGTERM
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=3.0)
        assert rc == 0
        assert not sock_path.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. Config Validation, Doctor Schema, Daemon Parser, & Systemd Template
# ---------------------------------------------------------------------------


def test_config_m2_fields_defaults_overrides_and_validation(tmp_path: Path) -> None:
    cfg_home = tmp_path / "cfg"
    env = {
        "XDG_CONFIG_HOME": str(cfg_home),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }

    defaults = load_config(env=env)
    assert defaults.default_language == "auto"
    assert defaults.orca_prompt_bridge is False
    assert defaults.orca_reply_timeout_s == pytest.approx(90.0)
    assert defaults.orca_bridge_worktree is None
    assert defaults.max_capture_seconds == pytest.approx(120.0)
    assert defaults.audio_cues is True
    assert defaults.redact_dictation is True
    assert defaults.audit_dictation_text is False
    assert defaults.desktop_notifications is False

    toml_path = cfg_home / "hushfin" / "config.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(
        'default_language = "de"\n'
        "orca_prompt_bridge = true\n"
        "orca_reply_timeout_s = 45.5\n"
        'orca_bridge_worktree = "  path:/work/tree  "\n'
        "max_capture_seconds = 60\n"
        "audio_cues = false\n"
        "redact_dictation = false\n"
        "audit_dictation_text = true\n"
        "desktop_notifications = true\n",
        encoding="utf-8",
    )
    loaded = load_config(env=env)
    assert loaded.default_language == "de"
    assert loaded.orca_prompt_bridge is True
    assert loaded.orca_reply_timeout_s == pytest.approx(45.5)
    assert loaded.orca_bridge_worktree == "path:/work/tree"
    assert loaded.max_capture_seconds == pytest.approx(60.0)
    assert loaded.audio_cues is False
    assert loaded.redact_dictation is False
    assert loaded.audit_dictation_text is True
    assert loaded.desktop_notifications is True

    invalid_cases = [
        'default_language = "fr"\n',
        'orca_prompt_bridge = "yes"\n',
        "orca_reply_timeout_s = 0.5\n",
        "orca_reply_timeout_s = 601.0\n",
        "orca_reply_timeout_s = nan\n",
        "orca_reply_timeout_s = inf\n",
        "orca_reply_timeout_s = true\n",
        'orca_bridge_worktree = ""\n',
        'orca_bridge_worktree = "   "\n',
        "orca_bridge_worktree = 7\n",
        "orca_bridge_worktree = true\n",
        "max_capture_seconds = 4.9\n",
        "max_capture_seconds = 601.0\n",
        "max_capture_seconds = nan\n",
        "max_capture_seconds = false\n",
        'audio_cues = "true"\n',
        "redact_dictation = 1\n",
        'audit_dictation_text = "true"\n',
        "audit_dictation_text = 1\n",
        "desktop_notifications = 0\n",
    ]
    for bad_toml in invalid_cases:
        toml_path.write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(env=env)

    # Direct dataclass construction also enforces bounds & finiteness.
    with pytest.raises(ValueError, match="orca_reply_timeout_s"):
        HushfinConfig(orca_reply_timeout_s=float("nan"))
    with pytest.raises(ValueError, match="orca_bridge_worktree"):
        HushfinConfig(orca_bridge_worktree="  ")
    with pytest.raises(ValueError, match="orca_bridge_worktree"):
        HushfinConfig(orca_bridge_worktree=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_capture_seconds"):
        HushfinConfig(max_capture_seconds=2.0)
    with pytest.raises(ValueError, match="audit_dictation_text"):
        HushfinConfig(audit_dictation_text="yes")  # type: ignore[arg-type]


def test_doctor_json_includes_clipboard_daemon_and_prompt_bridge(
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    sock_path = short_sock_dir / "doc" / "c.sock"
    cfg_stopped = HushfinConfig(
        audit_dir=tmp_path / "audit",
        control_socket_path=sock_path,
        orca_prompt_bridge=False,
    )

    rep_stopped = run_doctor(cfg_stopped)
    assert "clipboard" in rep_stopped
    assert isinstance(rep_stopped["clipboard"]["wl_copy_available"], bool)
    assert isinstance(rep_stopped["clipboard"]["notify_send_available"], bool)
    assert rep_stopped["daemon"]["socket_reachable"] is False
    assert rep_stopped["daemon"]["daemon_state"] is None
    assert rep_stopped["orca"]["prompt_bridge_enabled"] is False

    # With a live control socket server, doctor reports socket_reachable=True and daemon_state.
    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 0.0,
        on_status=lambda: {"state": "IDLE"},
        install_sigusr1=False,
    ):
        cfg_running = HushfinConfig(
            audit_dir=tmp_path / "audit",
            control_socket_path=sock_path,
            orca_prompt_bridge=True,
        )
        rep_running = run_doctor(cfg_running)
        assert rep_running["daemon"]["socket_reachable"] is True
        assert rep_running["daemon"]["daemon_state"] == "IDLE"
        assert rep_running["orca"]["prompt_bridge_enabled"] is True


def test_cli_daemon_parser_flags_and_systemd_service_template(tmp_path: Path) -> None:
    parser = build_parser()
    model_file = tmp_path / "voice.onnx"
    sock_file = tmp_path / "daemon.sock"
    args = parser.parse_args(
        [
            "daemon",
            "--lang",
            "de",
            "--dry-run",
            "--no-preload",
            "--socket",
            str(sock_file),
            "--stt-model",
            "canary:180m-flash",
            "--tts-provider",
            "kartoffel",
            "--tts-voice",
            "m10",
            "--tts-model",
            str(model_file),
        ]
    )
    assert args.subcommand == "daemon"
    assert args.lang == "de"
    assert args.dry_run is True
    assert args.no_preload is True
    assert args.socket == sock_file
    assert args.stt_model == "canary:180m-flash"
    assert args.tts_provider == "kartoffel"
    assert args.tts_voice == "m10"
    assert args.tts_model == model_file

    service_file = Path(__file__).resolve().parents[1] / "contrib" / "systemd" / "hushfin.service"
    assert service_file.is_file()
    content = service_file.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines()]
    assert "PartOf=graphical-session.target" in lines
    assert "After=graphical-session.target pipewire.service pipewire-pulse.service" in lines
    assert "WantedBy=graphical-session.target" in lines
    assert "TimeoutStartSec=120" in lines
    assert "Environment=HF_HUB_OFFLINE=1" in lines
    assert "ExecStart=%h/.local/bin/hushfin daemon" in lines
    assert ("/" + "home/") not in content


def test_daemon_dictate_audit_text_privacy_default_and_opt_in(tmp_path: Path) -> None:
    # Regression for NB-5: dictation text is omitted from audit logs unless opted in.
    secret = "ghp_" + "E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2"
    private_phrase = "Private journal entry about dentist appointment"
    redactor = HushfinRedactor(force_fallback=True)

    # 1. Default (`audit_dictation_text=False`): log metadata only, no text field.
    audio_default = _ControlledAudioIO()
    audit_default = AuditLogger(tmp_path / "audit_default", redactor=redactor)
    clipboard_default = DryRunClipboard(redactor=redactor, redact_dictation=True)
    daemon_default = HushfinDaemon(
        audio=audio_default,
        stt=MockStt((f"{private_phrase} {secret}",)),
        tts=MockTts(),
        redactor=redactor,
        audit_logger=audit_default,
        clipboard=clipboard_default,
        audio_cues=False,
    )
    assert daemon_default.handle_toggle("dictate").ok is True
    assert audio_default.capture_started.wait(timeout=1.0) is True
    assert daemon_default.handle_toggle("dictate").ok is True
    assert daemon_default.wait_for_idle(timeout=2.0) is True

    default_raw = audit_default.log_path.read_text(encoding="utf-8")
    assert private_phrase not in default_raw
    assert secret not in default_raw
    default_events = [json.loads(line) for line in default_raw.splitlines() if line.strip()]
    assert len(default_events) == 1
    assert default_events[0]["event_type"] == "daemon_dictate"
    assert set(default_events[0]["payload"].keys()) == {
        "copied",
        "redacted",
        "char_count",
        "notified",
    }
    assert default_events[0]["payload"]["copied"] is True
    assert default_events[0]["payload"]["redacted"] is True
    assert default_events[0]["payload"]["char_count"] > 0
    assert default_events[0]["payload"]["notified"] is False

    # 2. Opt-in (`audit_dictation_text=True`): log redacted text in addition to metadata.
    audio_opt_in = _ControlledAudioIO()
    audit_opt_in = AuditLogger(tmp_path / "audit_opt_in", redactor=redactor)
    clipboard_opt_in = DryRunClipboard(redactor=redactor, redact_dictation=True)
    daemon_opt_in = HushfinDaemon(
        audio=audio_opt_in,
        stt=MockStt((f"{private_phrase} {secret}",)),
        tts=MockTts(),
        redactor=redactor,
        audit_logger=audit_opt_in,
        clipboard=clipboard_opt_in,
        audit_dictation_text=True,
        audio_cues=False,
    )
    assert daemon_opt_in.handle_toggle("dictate").ok is True
    assert audio_opt_in.capture_started.wait(timeout=1.0) is True
    assert daemon_opt_in.handle_toggle("dictate").ok is True
    assert daemon_opt_in.wait_for_idle(timeout=2.0) is True

    opt_in_raw = audit_opt_in.log_path.read_text(encoding="utf-8")
    assert secret not in opt_in_raw
    opt_in_events = [json.loads(line) for line in opt_in_raw.splitlines() if line.strip()]
    assert len(opt_in_events) == 1
    assert opt_in_events[0]["event_type"] == "daemon_dictate"
    payload = opt_in_events[0]["payload"]
    assert set(payload.keys()) == {
        "copied",
        "redacted",
        "char_count",
        "notified",
        "text",
    }
    assert private_phrase in payload["text"]
    assert "[REDACTED:" in payload["text"]
    assert secret not in payload["text"]
