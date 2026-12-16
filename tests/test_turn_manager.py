"""Tests for TurnManager PTT FSM, <50ms barge-in, Orca domain isolation, and config."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

from hushfin.config import load_config
from hushfin.interfaces import AudioHealth, OrcaStatusSnapshot, PcmChunk, TurnState
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.turn.manager import TurnManager
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts


class _SpyAudioIO:
    def __init__(self, *, play_delay_s: float = 0.0) -> None:
        self.play_delay_s = play_delay_s
        self.flush_calls = 0
        self.captured_buffers: list[bytearray] = []
        self._flush_event = threading.Event()
        self.playing_started = threading.Event()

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
        stop_event.wait(timeout=min(0.05, max_seconds))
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

    def fetch_status_snapshot(self) -> OrcaStatusSnapshot:
        self.status_calls += 1
        return OrcaStatusSnapshot(
            ok=True,
            bot_name="NEXUS",
            home_chat_present=True,
            open_item_count=1,
            waiting_item_count=1,
            in_progress_item_count=0,
            speech_summary="NEXUS has 1 waiting item.",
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
    assert default_cfg.audit_dir == state_home / "hushfin" / "audit"
    assert default_cfg.control_socket_path == run_home / "hushfin" / "control.sock"

    toml_path = cfg_home / "hushfin" / "config.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(
        'keep_audio = false\n'
        'language = "de"\n'
        'exclude_projects = ["internal-alpha", "secret-beta"]\n'
        'input_node_pattern = "Headset_In"\n'
        'output_node_pattern = "Headset_Out"\n',
        encoding="utf-8",
    )

    loaded = load_config(env=env)
    assert loaded.language == "de"
    assert loaded.exclude_projects == ("internal-alpha", "secret-beta")
    assert loaded.input_node_pattern == "Headset_In"
    assert loaded.output_node_pattern == "Headset_Out"
