"""Tests for TurnManager PTT FSM, <50ms barge-in, Orca domain isolation, and config."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from hushfin.config import load_config
from hushfin.interfaces import (
    AudioHealth,
    LanguageCode,
    OrcaStatusSnapshot,
    PcmChunk,
    Transcript,
    TurnState,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.turn.manager import TurnManager, TurnResult, run_interactive_listen
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts


class _SpyAudioIO:
    def __init__(self, *, play_delay_s: float = 0.0, capture_timeout_s: float = 0.05) -> None:
        self.play_delay_s = play_delay_s
        self.capture_timeout_s = capture_timeout_s
        self.flush_calls = 0
        self.captured_buffers: list[bytearray] = []
        self._flush_event = threading.Event()
        self.playing_started = threading.Event()
        self.capture_started = threading.Event()
        self.capture_stopped_by_event = False

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("mock-in", "mock-out")

    def check_health(self) -> AudioHealth:
        return AudioHealth(ok=True, input_device=None, output_device=None)

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 30.0,
    ) -> bytearray:
        self.capture_started.set()
        self.capture_stopped_by_event = stop_event.wait(
            timeout=min(self.capture_timeout_s, max_seconds)
        )
        buf = bytearray(b"\x11\x22" * 400)
        self.captured_buffers.append(buf)
        return buf

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        t0 = time.perf_counter()
        self._flush_event.clear()
        self.playing_started.set()
        for _chunk in chunks:
            if self._flush_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                break
            if self.play_delay_s > 0.0:
                if self._flush_event.wait(self.play_delay_s):
                    break
        return (time.perf_counter() - t0) * 1000.0

    def flush(self) -> float:
        t0 = time.perf_counter()
        self.flush_calls += 1
        self._flush_event.set()
        return (time.perf_counter() - t0) * 1000.0


class _SpyOrcaReadOnly:
    def __init__(self) -> None:
        self.status_calls = 0
        self.cancel_or_write_calls = 0
        self.last_language: LanguageCode = "en"

    def fetch_status_snapshot(self, *, language: LanguageCode = "en") -> OrcaStatusSnapshot:
        self.status_calls += 1
        self.last_language = language
        summary = (
            "NEXUS hat 1 Element, das auf deine Rückmeldung wartet."
            if language == "de"
            else "NEXUS has 1 waiting item."
        )
        return OrcaStatusSnapshot(
            ok=True,
            bot_name="NEXUS",
            home_chat_present=True,
            open_item_count=1,
            waiting_item_count=1,
            in_progress_item_count=0,
            speech_summary=summary,
        )

    def stop_worker(self) -> None:  # pragma: no cover - must never be called
        self.cancel_or_write_calls += 1


def test_ptt_turn_lifecycle_and_keep_audio_false_zeroing(tmp_path: Path) -> None:
    audio = _SpyAudioIO()
    stt = MockStt(("What is NEXUS waiting on?",))
    tts = MockTts(chunks_per_utterance=2)
    orca = _SpyOrcaReadOnly()
    audit = AuditLogger(tmp_path / "audit", redactor=HushfinRedactor())

    manager = TurnManager(
        audio=audio,
        stt=stt,
        tts=tts,
        audit_logger=audit,
        orca_read=orca,
        keep_audio=False,
    )
    assert manager.state is TurnState.IDLE

    stop_ev = threading.Event()
    stop_ev.set()
    result = manager.run_ptt_turn(stop_capture_event=stop_ev)

    assert manager.state is TurnState.IDLE
    assert result.spoken is True
    assert result.interrupted is False
    assert result.response_text == "NEXUS has 1 waiting item."
    assert orca.status_calls == 1
    assert len(audio.captured_buffers) == 1
    # keep_audio=False must zero and clear the captured bytearray before returning.
    assert len(audio.captured_buffers[0]) == 0
    assert (tmp_path / "audit" / "events.jsonl").exists()


def test_emergency_stop_during_listening_stops_external_event_and_never_speaks() -> None:
    # B-3: emergency_stop() during LISTENING must signal external event and never speak.
    audio = _SpyAudioIO(capture_timeout_s=5.0)
    stt = MockStt(("Hello after stop",))
    tts = MockTts(chunks_per_utterance=4)
    orca = _SpyOrcaReadOnly()

    manager = TurnManager(audio=audio, stt=stt, tts=tts, orca_read=orca)
    external_stop = threading.Event()
    results: list[TurnResult] = []

    def _run() -> None:
        results.append(
            manager.run_ptt_turn(
                stop_capture_event=external_stop,
                max_capture_seconds=5.0,
                speak_response=True,
            )
        )

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    assert audio.capture_started.wait(timeout=1.0) is True
    assert manager.state is TurnState.LISTENING

    flush_ms = manager.emergency_stop()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert flush_ms < 50.0
    assert external_stop.is_set() is True
    assert audio.capture_stopped_by_event is True
    assert manager.state is TurnState.IDLE
    assert len(results) == 1
    assert results[0].spoken is False
    assert results[0].interrupted is True
    assert tts.utterances == []
    assert stt.calls == 0
    assert orca.status_calls == 0


def test_emergency_stop_during_thinking_prevents_speaking() -> None:
    # B-3: emergency_stop() during THINKING must skip speak() cleanly.
    audio = _SpyAudioIO()
    tts = MockTts(chunks_per_utterance=2)
    manager = TurnManager(audio=audio, stt=MockStt(("Trigger stop",)), tts=tts)

    def _aborting_builder(_text: str) -> str:
        manager.emergency_stop()
        return "This response must never be spoken"

    stop_ev = threading.Event()
    stop_ev.set()
    res = manager.run_ptt_turn(
        stop_capture_event=stop_ev,
        response_builder=_aborting_builder,
        speak_response=True,
    )
    assert res.spoken is False
    assert res.interrupted is True
    assert tts.utterances == []
    assert manager.state is TurnState.IDLE


def test_emergency_stop_during_stt_thinking_emits_ptt_turn_audit_event(tmp_path: Path) -> None:
    # R-4: An abort arriving during STT (THINKING before response_builder) must emit a
    # `ptt_turn` audit record consistently with capture-abort and post-response-abort paths.
    audio = _SpyAudioIO()
    tts = MockTts(chunks_per_utterance=2)
    audit = AuditLogger(tmp_path / "audit", redactor=HushfinRedactor(force_fallback=True))
    manager_ref: list[TurnManager] = []

    class _AbortingStt:
        @property
        def name(self) -> str:
            return "aborting-stt"

        def transcribe(
            self,
            pcm_s16le: bytes | bytearray | memoryview,
            *,
            sample_rate: int = 16000,
            language: LanguageCode = "en",
        ) -> Transcript:
            del pcm_s16le, sample_rate
            manager_ref[0].emergency_stop()
            return Transcript(
                text="Transcript interrupted in thinking",
                language=language,
                latency_ms=1.5,
                provider=self.name,
                model="test-model",
            )

    manager = TurnManager(audio=audio, stt=_AbortingStt(), tts=tts, audit_logger=audit)
    manager_ref.append(manager)

    builder_called = False

    def _never_builder(_text: str) -> str:
        nonlocal builder_called
        builder_called = True
        return "unreachable"

    stop_ev = threading.Event()
    stop_ev.set()
    res = manager.run_ptt_turn(
        stop_capture_event=stop_ev,
        response_builder=_never_builder,
        speak_response=True,
    )
    assert res.spoken is False
    assert res.interrupted is True
    assert res.response_text == ""
    assert builder_called is False
    assert tts.utterances == []
    assert manager.state is TurnState.IDLE

    lines = [
        json.loads(line)
        for line in audit.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    event_types = [entry["event_type"] for entry in lines]
    assert "emergency_stop" in event_types
    ptt_events = [entry for entry in lines if entry["event_type"] == "ptt_turn"]
    assert len(ptt_events) == 1
    payload = ptt_events[0]["payload"]
    assert payload["spoken"] is False
    assert payload["interrupted"] is True
    assert payload["response"] == ""
    assert payload["transcript"] == "Transcript interrupted in thinking"
    assert payload["stt_provider"] == "aborting-stt"
    assert payload["stt_model"] == "test-model"


def test_interactive_listen_waiter_exits_cleanly_without_stealing_next_line() -> None:
    # N-5: When capture finishes early, select-based waiter must not steal the next input line.
    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
    out_stream = io.StringIO()
    try:
        audio = _SpyAudioIO(capture_timeout_s=0.04)
        manager = TurnManager(audio=audio, stt=MockStt(("First turn",)), tts=MockTts())

        # Write Enter to start turn 1; turn 1 times out after 40ms BEFORE 'q\n' is written.
        os.write(w_fd, b"\n")

        def _send_quit_later() -> None:
            time.sleep(0.18)
            os.write(w_fd, b"q\n")

        sender = threading.Thread(target=_send_quit_later, daemon=True)
        sender.start()

        results = run_interactive_listen(
            manager,
            dry_run=False,
            once=False,
            input_stream=in_stream,
            output_stream=out_stream,
        )
        sender.join(timeout=1.0)
        assert len(results) == 1
        assert "[heard] First turn" in out_stream.getvalue()
    finally:
        in_stream.close()
        os.close(w_fd)


def test_barge_in_under_50ms_and_never_touches_orca_workers() -> None:
    audio = _SpyAudioIO(play_delay_s=0.25)
    stt = MockStt(("Hello Hushfin",))
    tts = MockTts(chunks_per_utterance=20, chunk_delay_ms=40.0)
    orca = _SpyOrcaReadOnly()

    manager = TurnManager(audio=audio, stt=stt, tts=tts, orca_read=orca)

    outcome: list[tuple[bool, float]] = []

    def _speak() -> None:
        outcome.append(manager.speak("This is a long response that will be interrupted."))

    speaker = threading.Thread(target=_speak, daemon=True)
    speaker.start()
    assert audio.playing_started.wait(timeout=1.0) is True
    assert manager.state is TurnState.SPEAKING

    flush_ms = manager.barge_in()
    speaker.join(timeout=1.0)

    assert flush_ms < 50.0
    assert manager.state is TurnState.IDLE
    assert audio.flush_calls == 1
    assert outcome == [(False, outcome[0][1])]
    # Barge-in must NEVER interact with Orca workers or even query Orca.
    assert orca.status_calls == 0
    assert orca.cancel_or_write_calls == 0


def test_emergency_stop_is_strictly_local() -> None:
    audio = _SpyAudioIO()
    orca = _SpyOrcaReadOnly()
    manager = TurnManager(audio=audio, stt=MockStt(), tts=MockTts(), orca_read=orca)

    flush_ms = manager.emergency_stop()
    assert flush_ms < 50.0
    assert manager.state is TurnState.IDLE
    assert audio.flush_calls == 1
    assert orca.status_calls == 0
    assert orca.cancel_or_write_calls == 0


def test_config_xdg_and_toml_loading(tmp_path: Path) -> None:
    cfg_home = tmp_path / "cfg"
    state_home = tmp_path / "state"
    run_home = tmp_path / "run"
    env = {
        "XDG_CONFIG_HOME": str(cfg_home),
        "XDG_STATE_HOME": str(state_home),
        "XDG_RUNTIME_DIR": str(run_home),
    }

    default_cfg = load_config(env=env)
    assert default_cfg.keep_audio is False
    assert default_cfg.input_node_pattern == "Logitech_H570e"
    assert default_cfg.tts_provider == "auto"
    assert default_cfg.tts_model_path is None
    assert default_cfg.tts_voice == "m10"
    assert default_cfg.kartoffel_model_dir is None
    assert default_cfg.audit_dir == state_home / "hushfin" / "audit"
    assert default_cfg.control_socket_path == run_home / "hushfin" / "control.sock"

    toml_path = cfg_home / "hushfin" / "config.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(
        'keep_audio = false\n'
        'language = "de"\n'
        'exclude_projects = ["internal-alpha", "secret-beta"]\n'
        'input_node_pattern = "Headset_In"\n'
        'output_node_pattern = "Headset_Out"\n'
        'tts_provider = "kartoffel"\n'
        'tts_voice = "f04"\n'
        'tts_model_path = "~/models/voice.onnx"\n'
        'kartoffel_model_dir = "~/models/kartoffel"\n',
        encoding="utf-8",
    )

    loaded = load_config(env=env)
    assert loaded.language == "de"
    assert loaded.exclude_projects == ("internal-alpha", "secret-beta")
    assert loaded.input_node_pattern == "Headset_In"
    assert loaded.output_node_pattern == "Headset_Out"
    assert loaded.tts_provider == "kartoffel"
    assert loaded.tts_voice == "f04"
    assert loaded.tts_model_path == Path("~/models/voice.onnx").expanduser()
    assert loaded.kartoffel_model_dir == Path("~/models/kartoffel").expanduser()

    toml_path.write_text('tts_provider = "unknown-engine"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tts_provider"):
        load_config(env=env)


def test_turn_manager_german_triggers_responses_and_status_shortcut() -> None:
    audio = _SpyAudioIO()
    orca = _SpyOrcaReadOnly()
    stt = MockStt(
        (
            "Was wartet gerade auf mich?",
            "Welche Aufgabe gibt es?",
            "Wie viele Worker arbeiten gerade?",
            "",
            "Bitte notiere das",
        )
    )
    tts = MockTts(chunks_per_utterance=1)
    manager = TurnManager(audio=audio, stt=stt, tts=tts, orca_read=orca, language="de")

    stop_ev = threading.Event()
    stop_ev.set()

    for expected_calls in (1, 2, 3):
        res_status = manager.run_ptt_turn(stop_capture_event=stop_ev, language="de")
        assert orca.status_calls == expected_calls
        assert orca.last_language == "de"
        assert res_status.response_text == "NEXUS hat 1 Element, das auf deine Rückmeldung wartet."

    res_empty = manager.run_ptt_turn(stop_capture_event=stop_ev, language="de")
    assert res_empty.response_text == "Keine Sprache erkannt."

    res_echo = manager.run_ptt_turn(stop_capture_event=stop_ev, language="de")
    assert res_echo.response_text == "Verstanden: Bitte notiere das"

    # Interactive 's' shortcut passes language="de" to orca_read.
    out_stream = io.StringIO()
    run_interactive_listen(
        manager,
        dry_run=False,
        once=True,
        language="de",
        orca_read=orca,
        input_stream=io.StringIO("s\n"),
        output_stream=out_stream,
    )
    assert orca.status_calls == 4
    assert orca.last_language == "de"
    assert "NEXUS hat 1 Element, das auf deine Rückmeldung wartet." in out_stream.getvalue()
