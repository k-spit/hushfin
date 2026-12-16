"""Daemon integration tests for opt-in background-audio ducking (mocked pactl, no real audio)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from hushfin.audio.ducking import DUCK_STATE_FILENAME, StreamDucker, read_journal
from hushfin.cli import run_doctor
from hushfin.config import HushfinConfig, load_config
from hushfin.control.socket import ControlSocketInUseError, send_control_command
from hushfin.daemon import DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import DaemonState, LanguageCode, Transcript
from hushfin.orca.bridge import BridgeReply, OrcaBridgeCancelledError, OrcaBridgeError
from hushfin.security.audit import AuditLogger
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts
from test_daemon_and_ctl import _BlockingBridge, _ControlledAudioIO
from test_ducking import FakePactl, FakeStream

PROMPT = "Please summarize today's commits"


class EventLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[str] = []

    def add(self, name: str) -> None:
        with self._lock:
            self.events.append(name)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self.events)


class FakeDucker(StreamDucker):
    """StreamDucker double recording begin/restore ordering (never touches pactl)."""

    def __init__(self, tmp_path: Path, log: EventLog, *, fail: bool = False) -> None:
        super().__init__(
            level_percent=15,
            journal_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
            start_thread=False,
        )
        self.log = log
        self.fail = fail
        self.begun = threading.Event()
        self.restores = 0
        self._fake_active = False
        self.recovered = 0

    @property
    def active(self) -> bool:
        return self._fake_active

    def begin(self) -> bool:
        self.log.add("duck")
        if self.fail:
            token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
            raise RuntimeError(f"pactl exploded with token {token}")
        self._fake_active = True
        self.begun.set()
        return True

    def restore(self) -> bool:
        self.restores += 1
        if self._fake_active:
            self.log.add("restore")
        self._fake_active = False
        return True

    def recover_orphans(self) -> int:
        self.recovered += 1
        return 0


class SpyStt(MockStt):
    def __init__(self, log: EventLog, text: str = "What is NEXUS waiting on?") -> None:
        super().__init__((text,))
        self._log = log

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        self._log.add("stt")
        return super().transcribe(pcm_s16le, sample_rate=sample_rate, language=language)


class SpyAudio(_ControlledAudioIO):
    def __init__(self, log: EventLog, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._log = log

    def play_stream(self, chunks: Any, *, cancel_event: threading.Event | None = None) -> float:
        self._log.add("play_start")
        try:
            return super().play_stream(chunks, cancel_event=cancel_event)
        finally:
            self._log.add("play_end")


def _daemon(
    tmp_path: Path,
    *,
    ducker: StreamDucker | None,
    audio: _ControlledAudioIO | None = None,
    stt: MockStt | None = None,
    tts: MockTts | None = None,
    bridge: Any = None,
    duck: bool = True,
    **kwargs: Any,
) -> HushfinDaemon:
    return HushfinDaemon(
        audio=audio if audio is not None else _ControlledAudioIO(),
        stt=stt if stt is not None else MockStt(("What is NEXUS waiting on?",)),
        tts=tts if tts is not None else MockTts(),
        orca_read=DryRunOrcaReadAdapter(),
        orca_bridge=bridge,
        orca_prompt_bridge=bridge is not None,
        audio_cues=False,
        duck_other_apps=duck,
        ducker=ducker,
        duck_state_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
        **kwargs,
    )


def _wait(predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


# ---------------------------------------------------------------------------
# Default-off behaviour is unchanged
# ---------------------------------------------------------------------------


def test_ducking_is_off_by_default_and_never_touches_pactl(tmp_path: Path) -> None:
    audio = _ControlledAudioIO()
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=MockTts(),
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=False,
        duck_state_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
    )
    status = daemon.status_dict()
    assert status["duck_other_apps"] is False
    assert status["ducking_active"] is False
    assert daemon.ducking_enabled is False

    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert daemon.status_dict()["ducking_active"] is False
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    daemon.shutdown()
    assert not (tmp_path / "hushfin").exists()


def test_muted_microphone_rejection_never_ducks(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = _ControlledAudioIO(mic_muted=True)
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio)
    resp = daemon.handle_toggle("nexus")
    assert resp.ok is False and resp.detail == "Microphone is muted"
    assert log.snapshot() == []
    daemon.shutdown()


# ---------------------------------------------------------------------------
# DICTATE: restore as soon as capture stops
# ---------------------------------------------------------------------------


def test_dictate_ducks_during_capture_and_restores_when_capture_stops(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, stt=SpyStt(log, "hello world"))

    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert ducker.begun.wait(timeout=1.0)
    status = daemon.status_dict()
    assert status["ducking_active"] is True and status["duck_other_apps"] is True
    assert daemon.state is DaemonState.LISTENING_DICTATE

    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    # Restored when capture ended, i.e. strictly BEFORE transcription starts.
    assert log.snapshot() == ["duck", "restore", "stt"]
    assert daemon.status_dict()["ducking_active"] is False
    daemon.shutdown()


def test_dictate_restores_on_auto_stop_at_max_capture_seconds(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    daemon = _daemon(
        tmp_path,
        ducker=ducker,
        stt=SpyStt(log, "auto stopped"),
        max_capture_seconds=0.05,
    )
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "restore", "stt"]
    daemon.shutdown()


def test_dictate_restores_on_cancel_and_on_capture_error(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, stt=SpyStt(log))
    assert daemon.handle_toggle("dictate").ok is True
    assert ducker.begun.wait(timeout=1.0)
    assert daemon.handle_cancel().ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "restore"]
    assert ducker.active is False

    # Capture error: restore still happens (finally path) and the turn ends in IDLE.
    log2 = EventLog()
    ducker2 = FakeDucker(tmp_path, log2)
    audio2 = _ControlledAudioIO()

    def _boom(*_a: Any, **_k: Any) -> bytearray:
        raise RuntimeError("pw-record died")

    audio2.capture_16k = _boom  # type: ignore[method-assign]
    daemon2 = _daemon(tmp_path, ducker=ducker2, audio=audio2, stt=SpyStt(log2))
    assert daemon2.handle_toggle("dictate").ok is True
    assert daemon2.wait_for_idle(timeout=3.0) is True
    assert log2.snapshot() == ["duck", "restore"]
    assert "pw-record died" in str(daemon2.status_dict()["last_error"])
    daemon.shutdown()
    daemon2.shutdown()


# ---------------------------------------------------------------------------
# NEXUS: ducked through PROCESSING and SPEAKING, restored when the turn ends
# ---------------------------------------------------------------------------


def test_nexus_stays_ducked_through_processing_and_speaking_then_restores(
    tmp_path: Path,
) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = SpyAudio(log, play_delay_s=0.3)
    daemon = _daemon(
        tmp_path,
        ducker=ducker,
        audio=audio,
        stt=SpyStt(log),
        tts=MockTts(chunks_per_utterance=4, chunk_delay_ms=20.0),
    )
    assert daemon.handle_toggle("nexus").ok is True
    assert ducker.begun.wait(timeout=1.0)
    assert daemon.handle_toggle("nexus").ok is True  # stop listening -> PROCESSING
    assert audio.tts_play_started.wait(timeout=2.0)
    assert daemon.state is DaemonState.SPEAKING
    assert ducker.active is True, "must stay ducked while the reply is spoken"
    assert daemon.status_dict()["ducking_active"] is True

    assert daemon.wait_for_idle(timeout=5.0) is True
    events = log.snapshot()
    assert events[0] == "duck" and events[-1] == "restore"
    assert events.index("stt") < events.index("play_start") < events.index("play_end")
    assert events.index("play_end") < events.index("restore")
    assert events.count("restore") == 1
    daemon.shutdown()


def test_nexus_keeps_ducking_during_bridge_wait_and_restores_on_bridge_error(
    tmp_path: Path,
) -> None:
    class _ErrorBridge(_BlockingBridge):
        def send_prompt(self, prompt_text: str, **kwargs: Any) -> BridgeReply:
            self.entered.set()
            while not self.release.is_set():
                time.sleep(0.005)
            raise OrcaBridgeError("bridge exploded")

    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge = _ErrorBridge()
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, bridge=bridge, stt=SpyStt(log, PROMPT))
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert daemon.handle_toggle("nexus").ok is True
    assert bridge.entered.wait(timeout=2.0)
    assert daemon.state is DaemonState.PROCESSING
    assert ducker.active is True  # still ducked while waiting for NEXUS

    bridge.release.set()
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "stt", "restore"]
    assert "bridge exploded" in str(daemon.status_dict()["last_error"])
    daemon.shutdown()


def test_nexus_restores_on_cancel_stop_and_barge_in_at_every_phase(tmp_path: Path) -> None:
    # LISTENING + cancel
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    daemon = _daemon(tmp_path, ducker=ducker, stt=SpyStt(log))
    daemon.handle_toggle("nexus")
    assert ducker.begun.wait(timeout=1.0)
    daemon.handle_cancel()
    assert ducker.active is False
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "restore"]
    daemon.shutdown()

    # PROCESSING (bridge wait) + STOP
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge = _BlockingBridge()
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, bridge=bridge, stt=SpyStt(log, PROMPT))
    daemon.handle_toggle("nexus")
    assert audio.capture_started.wait(timeout=1.0)
    daemon.handle_toggle("nexus")
    assert bridge.entered.wait(timeout=2.0)
    assert ducker.active is True
    daemon.handle_stop()
    assert ducker.active is False
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "stt", "restore"]
    daemon.shutdown()

    # SPEAKING + barge-in (third toggle)
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = SpyAudio(log, play_delay_s=0.5)
    daemon = _daemon(
        tmp_path,
        ducker=ducker,
        audio=audio,
        stt=SpyStt(log),
        tts=MockTts(chunks_per_utterance=10, chunk_delay_ms=30.0),
    )
    daemon.handle_toggle("nexus")
    assert ducker.begun.wait(timeout=1.0)
    daemon.handle_toggle("nexus")
    assert audio.tts_play_started.wait(timeout=2.0)
    assert ducker.active is True
    barge = daemon.handle_toggle("nexus")
    assert barge.detail == "interrupted"
    assert ducker.active is False
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot().count("restore") == 1
    daemon.shutdown()


def test_shutdown_restores_ducking_and_sigterm_path_uses_shutdown(
    tmp_path: Path, short_sock_dir: Path
) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = _ControlledAudioIO()
    daemon = _daemon(
        tmp_path,
        ducker=ducker,
        audio=audio,
        socket_path=short_sock_dir / "d" / "c.sock",
        install_sigusr1=False,
        preload=False,
    )
    stop = threading.Event()
    result: list[int] = []
    server = threading.Thread(target=lambda: result.append(daemon.serve_forever(stop_event=stop)))
    server.start()
    try:
        assert _wait(lambda: daemon._server is not None)
        assert ducker.recovered == 1, "orphan recovery runs before serving"
        assert daemon.handle_toggle("nexus").ok is True
        assert ducker.begun.wait(timeout=1.0)
        assert ducker.active is True
    finally:
        stop.set()  # what the SIGTERM/SIGINT handler does
        server.join(timeout=5.0)
    assert result == [0]
    assert ducker.active is False
    assert log.snapshot() == ["duck", "restore"]

    # Direct shutdown() while LISTENING also restores.
    log2 = EventLog()
    ducker2 = FakeDucker(tmp_path, log2)
    audio2 = _ControlledAudioIO()
    daemon2 = _daemon(tmp_path, ducker=ducker2, audio=audio2)
    daemon2.handle_toggle("dictate")
    assert ducker2.begun.wait(timeout=1.0)
    daemon2.shutdown()
    assert ducker2.active is False
    assert log2.snapshot() == ["duck", "restore"]


# ---------------------------------------------------------------------------
# Generation counter: stale workers never restore or duck for a newer turn
# ---------------------------------------------------------------------------


def test_stale_generation_cannot_restore_or_duck_for_a_newer_turn(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    daemon = _daemon(tmp_path, ducker=ducker)

    with daemon._lock:
        daemon._turn_generation = 7
    daemon._begin_ducking(7)
    assert ducker.active is True and daemon._duck_owner_gen == 7

    daemon._restore_ducking(6)  # stale worker of an older turn
    assert ducker.active is True, "stale generation must not restore a newer turn's ducking"
    assert daemon._duck_owner_gen == 7

    daemon._begin_ducking(6)  # stale worker tries to duck: superseded turn is ignored
    assert log.snapshot() == ["duck"]

    daemon._restore_ducking(7)
    assert ducker.active is False and daemon._duck_owner_gen is None

    # Superseded generation never ducks at all.
    with daemon._lock:
        daemon._turn_generation = 9
    daemon._begin_ducking(8)
    assert ducker.active is False
    daemon.shutdown()


def test_stale_worker_finishing_late_does_not_restore_the_next_turn(tmp_path: Path) -> None:
    class _LingeringBridge(_BlockingBridge):
        """After cancel the old worker lingers (finishing late) before it unwinds."""

        def __init__(self) -> None:
            super().__init__()
            self.linger = threading.Event()
            self.calls = 0

        def send_prompt(self, prompt_text: str, **kwargs: Any) -> BridgeReply:
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                cancel_event = kwargs.get("cancel_event")
                while cancel_event is not None and not cancel_event.is_set():
                    time.sleep(0.005)
                self.linger.wait(timeout=5.0)
                raise OrcaBridgeCancelledError("cancelled")
            return BridgeReply("run", "ok", "ok", 1.0, False)

    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge = _LingeringBridge()
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, bridge=bridge, stt=SpyStt(log, PROMPT))

    daemon.handle_toggle("nexus")
    assert audio.capture_started.wait(timeout=1.0)
    daemon.handle_toggle("nexus")
    assert bridge.entered.wait(timeout=2.0)
    daemon.handle_stop()  # turn 1 aborted (restored once); its worker lingers

    audio.capture_started.clear()
    assert daemon.handle_toggle("dictate").ok is True  # turn 2
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: ducker.active)
    bridge.linger.set()  # stale worker of turn 1 unwinds NOW
    time.sleep(0.15)
    assert ducker.active is True, "stale worker must not restore turn 2's ducking"
    assert daemon.state is DaemonState.LISTENING_DICTATE

    daemon.handle_toggle("dictate")
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert ducker.active is False
    assert log.snapshot().count("duck") == 2 and log.snapshot().count("restore") == 2
    daemon.shutdown()


# ---------------------------------------------------------------------------
# Fail open
# ---------------------------------------------------------------------------


def test_ducker_failure_never_blocks_recording_and_is_redacted(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log, fail=True)
    audit = AuditLogger(tmp_path / "audit")
    audio = _ControlledAudioIO()
    daemon = _daemon(
        tmp_path, ducker=ducker, audio=audio, stt=SpyStt(log), audit_logger=audit
    )
    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0), "recording must start even if ducking fails"
    err = str(daemon.status_dict()["last_error"])
    assert err.startswith("ducking:") and "ghp_" not in err
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert "stt" in log.snapshot()
    audit_text = audit.log_path.read_text(encoding="utf-8")
    assert "daemon_ducking_error" in audit_text and "ghp_" + "A1b2" not in audit_text
    daemon.shutdown()


# ---------------------------------------------------------------------------
# Real StreamDucker + mocked pactl end to end, and orphan recovery at daemon start
# ---------------------------------------------------------------------------


def _real_ducker(tmp_path: Path, pactl: FakePactl, **kwargs: Any) -> StreamDucker:
    return StreamDucker(
        level_percent=15,
        journal_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
        pactl_binary="/usr/bin/pactl",
        runner=pactl,
        own_pids_provider=lambda: {4242},
        poll_interval_s=0.01,
        **kwargs,
    )


def test_end_to_end_dictate_round_trip_with_real_ducker_and_mock_pactl(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768]),
            FakeStream(11, [65536, 65536], binary="pw-play", pid=4242, app_name="pw-play"),
        ]
    )
    ducker = _real_ducker(tmp_path, pactl)
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio)
    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
    assert pactl.streams[11].volumes == [65536, 65536]  # Hushfin's own audio is excluded
    # A new browser tab starts playing mid-capture.
    pactl.streams[12] = FakeStream(12, [65536, 65536], binary="chromium", pid=555, client="97")
    assert _wait(lambda: pactl.streams[12].volumes == [9830, 9830])

    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[12].volumes == [65536, 65536]
    assert pactl.streams[11].volumes == [65536, 65536]
    assert not (tmp_path / "hushfin" / DUCK_STATE_FILENAME).exists()
    daemon.shutdown()


def test_orphan_recovery_runs_at_start_even_when_option_is_now_off(
    tmp_path: Path, short_sock_dir: Path
) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    crashed = _real_ducker(tmp_path, pactl)
    crashed.begin()
    crashed._start_thread = False
    crashed.poll_once()
    assert pactl.streams[10].volumes == [9830, 9830]
    journal = tmp_path / "hushfin" / DUCK_STATE_FILENAME
    assert journal.exists()
    crashed._stop_event.set()  # simulate the crashed process: never restores

    audit = AuditLogger(tmp_path / "audit")
    daemon = HushfinDaemon(
        audio=_ControlledAudioIO(),
        stt=MockStt(("x",)),
        tts=MockTts(),
        audio_cues=False,
        duck_other_apps=False,  # option turned off after the crash
        duck_state_path=journal,
        socket_path=short_sock_dir / "o" / "c.sock",
        install_sigusr1=False,
        preload=False,
        audit_logger=audit,
    )
    daemon._duck_state_path = journal
    # The daemon builds a one-off ducker for recovery that talks to the real `pactl` binary, so
    # inject the mock through the module-level builder.
    daemon._build_ducker = lambda: _real_ducker(tmp_path, pactl)  # type: ignore[method-assign]
    stop = threading.Event()
    stop.set()
    assert daemon.serve_forever(stop_event=stop) == 0
    assert pactl.streams[10].volumes == [65536, 65536]
    assert not journal.exists()
    assert "daemon_ducking_orphan_recovery" in audit.log_path.read_text(encoding="utf-8")


def test_no_pactl_calls_at_start_when_off_and_no_journal(
    tmp_path: Path, short_sock_dir: Path
) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    daemon = HushfinDaemon(
        audio=_ControlledAudioIO(),
        stt=MockStt(("x",)),
        tts=MockTts(),
        audio_cues=False,
        duck_state_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
        socket_path=short_sock_dir / "n" / "c.sock",
        install_sigusr1=False,
        preload=False,
    )
    daemon._build_ducker = lambda: _real_ducker(tmp_path, pactl)  # type: ignore[method-assign]
    stop = threading.Event()
    stop.set()
    assert daemon.serve_forever(stop_event=stop) == 0
    assert pactl.calls == []


# ---------------------------------------------------------------------------
# Config, doctor and status
# ---------------------------------------------------------------------------


def test_config_duck_fields_defaults_overrides_and_validation(tmp_path: Path) -> None:
    cfg_home = tmp_path / "config"
    env = {
        "XDG_CONFIG_HOME": str(cfg_home),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    defaults = load_config(env=env)
    assert defaults.duck_other_apps is False
    assert defaults.duck_level_percent == 15

    toml_path = cfg_home / "hushfin" / "config.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    for text, level in (
        ("duck_other_apps = true\n", 15),
        ("duck_other_apps = true\nduck_level_percent = 0\n", 0),
        ("duck_other_apps = true\nduck_level_percent = 90\n", 90),
        ("duck_level_percent = 40\n", 40),
    ):
        toml_path.write_text(text, encoding="utf-8")
        loaded = load_config(env=env)
        assert loaded.duck_level_percent == level
        assert loaded.duck_other_apps is ("duck_other_apps = true" in text)

    invalid_cases = [
        "duck_other_apps = 1\n",
        "duck_other_apps = 0\n",
        'duck_other_apps = "true"\n',
        "duck_level_percent = true\n",
        "duck_level_percent = false\n",
        "duck_level_percent = 15.0\n",
        "duck_level_percent = -1\n",
        "duck_level_percent = 91\n",
        "duck_level_percent = 100\n",
        'duck_level_percent = "15"\n',
    ]
    for bad in invalid_cases:
        toml_path.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="duck_"):
            load_config(env=env)

    with pytest.raises(ValueError, match="duck_level_percent"):
        HushfinConfig(duck_level_percent=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duck_level_percent"):
        HushfinConfig(duck_level_percent=91)
    with pytest.raises(ValueError, match="duck_other_apps"):
        HushfinConfig(duck_other_apps=1)  # type: ignore[arg-type]
    assert HushfinConfig(duck_level_percent=0).duck_level_percent == 0


def test_daemon_rejects_invalid_duck_arguments(tmp_path: Path) -> None:
    for bad in (-1, 91, True, 15.5):
        with pytest.raises(ValueError, match="duck_level_percent"):
            HushfinDaemon(
                audio=_ControlledAudioIO(),
                stt=MockStt(("x",)),
                tts=MockTts(),
                duck_level_percent=bad,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="duck_other_apps"):
        HushfinDaemon(
            audio=_ControlledAudioIO(),
            stt=MockStt(("x",)),
            tts=MockTts(),
            duck_other_apps=1,  # type: ignore[arg-type]
        )


def test_doctor_reports_ducking_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_sock_dir: Path
) -> None:
    import hushfin.cli as cli_mod

    cfg = HushfinConfig(
        audit_dir=tmp_path / "audit",
        control_socket_path=short_sock_dir / "doc" / "c.sock",
        duck_other_apps=True,
        duck_level_percent=25,
    )
    monkeypatch.setattr(cli_mod, "pactl_available", lambda *a, **k: True)
    report = run_doctor(cfg)
    assert report["ducking"] == {
        "duck_other_apps": True,
        "duck_level_percent": 25,
        "pactl_available": True,
    }
    monkeypatch.setattr(cli_mod, "pactl_available", lambda *a, **k: False)
    assert run_doctor(cfg)["ducking"]["pactl_available"] is False
    json.dumps(report)  # JSON-safe


def test_cli_daemon_passes_duck_config_and_disables_it_in_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_sock_dir: Path
) -> None:
    import hushfin.cli as cli_mod

    captured: list[dict[str, Any]] = []

    class _SpyDaemon:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

        def serve_forever(self) -> int:
            return 0

    monkeypatch.setattr(cli_mod, "HushfinDaemon", _SpyDaemon)
    cfg = HushfinConfig(
        audit_dir=tmp_path / "audit",
        control_socket_path=short_sock_dir / "cli" / "c.sock",
        duck_other_apps=True,
        duck_level_percent=22,
    )
    rc = cli_mod._cmd_daemon(
        cfg,
        dry_run=True,
        no_preload=True,
        lang=None,
        stt_model="auto",
        tts_model=None,
        tts_provider=None,
        tts_voice=None,
        socket_override=None,
    )
    assert rc == 0
    assert captured[-1]["duck_level_percent"] == 22
    assert captured[-1]["duck_other_apps"] is False  # dry-run never touches real audio streams

    # Non-dry-run wiring: real PipeWire/STT/clipboard objects are replaced by cheap stand-ins.
    monkeypatch.setattr(cli_mod, "PipeWireAudioIO", lambda **_k: object())
    monkeypatch.setattr(cli_mod, "OnnxAsrStt", lambda **_k: MockStt(("x",)))
    monkeypatch.setattr(cli_mod, "_build_tts_provider", lambda *_a, **_k: MockTts())
    monkeypatch.setattr(cli_mod, "OrcaCliReadAdapter", lambda **_k: object())
    monkeypatch.setattr(cli_mod, "WaylandClipboard", lambda **_k: object())
    rc = cli_mod._cmd_daemon(
        cfg,
        dry_run=False,
        no_preload=True,
        lang=None,
        stt_model="auto",
        tts_model=None,
        tts_provider=None,
        tts_voice=None,
        socket_override=None,
    )
    assert rc == 0
    assert captured[-1]["duck_other_apps"] is True
    assert captured[-1]["duck_level_percent"] == 22


def test_daemon_status_extra_reports_ducking_active(tmp_path: Path) -> None:
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio)
    resp = daemon.handle_toggle("dictate")
    assert ducker.begun.wait(timeout=1.0)
    assert daemon.status_dict()["ducking_active"] is True
    assert resp.extra["duck_other_apps"] is True
    daemon.handle_cancel()
    assert daemon.status_dict()["ducking_active"] is False
    assert isinstance(daemon.status_dict()["ducking_active"], bool)
    daemon.shutdown()


def test_dry_run_serve_forever_skips_orphan_recovery_and_preserves_journal_and_streams(
    tmp_path: Path, short_sock_dir: Path
) -> None:
    """Blocker 2: --dry-run serve_forever must never run orphan recovery or touch audio."""
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    crashed = _real_ducker(tmp_path, pactl, start_thread=False)
    crashed.begin()
    crashed.poll_once()
    assert pactl.streams[10].volumes == [9830, 4915]
    journal = tmp_path / "hushfin" / DUCK_STATE_FILENAME
    assert journal.exists()
    journal_bytes = journal.read_bytes()
    calls_before = len(pactl.calls)

    for duck_flag in (False, True):
        build_calls = 0

        def _spy_build_ducker() -> StreamDucker:
            nonlocal build_calls
            build_calls += 1
            return _real_ducker(tmp_path, pactl, start_thread=False)

        audit = AuditLogger(tmp_path / f"audit_dry_{int(duck_flag)}")
        daemon = HushfinDaemon(
            audio=_ControlledAudioIO(),
            stt=MockStt(("What is NEXUS waiting on?",)),
            tts=MockTts(),
            orca_read=DryRunOrcaReadAdapter(),
            audio_cues=False,
            duck_other_apps=duck_flag,
            duck_state_path=journal,
            socket_path=short_sock_dir / f"dry_{int(duck_flag)}" / "c.sock",
            install_sigusr1=False,
            preload=False,
            dry_run=True,
            audit_logger=audit,
        )
        daemon._build_ducker = _spy_build_ducker  # type: ignore[method-assign]

        stop = threading.Event()
        result: list[int] = []

        def _serve(
            d: HushfinDaemon = daemon,
            ev: threading.Event = stop,
            out: list[int] = result,
        ) -> None:
            out.append(d.serve_forever(stop_event=ev))

        t = threading.Thread(target=_serve)
        t.start()
        try:
            assert _wait(lambda d=daemon: d._server is not None)
            assert daemon.handle_toggle("dictate").ok is True
            assert daemon.handle_cancel().ok is True
        finally:
            stop.set()
            t.join(timeout=5.0)

        assert result == [0]
        assert build_calls == 0
        assert len(pactl.calls) == calls_before
        assert pactl.streams[10].volumes == [9830, 4915]
        assert journal.exists()
        assert journal.read_bytes() == journal_bytes
        if audit.log_path.exists():
            audit_text = audit.log_path.read_text(encoding="utf-8")
            assert "daemon_ducking_orphan_recovery" not in audit_text


def test_rejected_second_instance_cannot_touch_running_daemons_journal_and_regular_startup_recovers(
    tmp_path: Path, short_sock_dir: Path
) -> None:
    """A rejected second daemon must not recover/delete the running daemon's active journal."""
    sock_path = short_sock_dir / "dup" / "c.sock"
    journal = tmp_path / "hushfin" / DUCK_STATE_FILENAME
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])

    audio1 = _ControlledAudioIO()
    ducker1 = _real_ducker(tmp_path, pactl)
    daemon1 = HushfinDaemon(
        audio=audio1,
        stt=MockStt(("hello world",)),
        tts=MockTts(),
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=False,
        duck_other_apps=True,
        ducker=ducker1,
        duck_state_path=journal,
        socket_path=sock_path,
        install_sigusr1=False,
        preload=False,
    )

    stop1 = threading.Event()
    res1: list[int] = []
    t1 = threading.Thread(target=lambda: res1.append(daemon1.serve_forever(stop_event=stop1)))
    t1.start()
    try:
        assert _wait(lambda: daemon1._server is not None)
        assert daemon1.handle_toggle("dictate").ok is True
        assert audio1.capture_started.wait(timeout=1.0)
        assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
        assert journal.exists()
        journal_snapshot = journal.read_bytes()

        # Second instance (both with duck_other_apps=False and True) on the same socket path
        # must fail with ControlSocketInUseError without invoking pactl or touching the journal.
        for duck_flag in (False, True):
            pactl_second = FakePactl([FakeStream(10, [9830, 4915], serial="900")])
            ducker_second = (
                _real_ducker(tmp_path, pactl_second, start_thread=False) if duck_flag else None
            )
            daemon2 = HushfinDaemon(
                audio=_ControlledAudioIO(),
                stt=MockStt(("x",)),
                tts=MockTts(),
                audio_cues=False,
                duck_other_apps=duck_flag,
                ducker=ducker_second,
                duck_state_path=journal,
                socket_path=sock_path,
                install_sigusr1=False,
                preload=False,
            )
            daemon2._build_ducker = lambda p=pactl_second: _real_ducker(  # type: ignore[method-assign,misc]
                tmp_path, p, start_thread=False
            )
            with pytest.raises(ControlSocketInUseError):
                daemon2.serve_forever(stop_event=threading.Event())
            # Even calling shutdown() after rejection must never touch daemon 1's journal.
            daemon2.shutdown()
            assert pactl_second.calls == []
            assert journal.exists()
            assert journal.read_bytes() == journal_snapshot
            assert pactl.streams[10].volumes == [9830, 4915]
            assert send_control_command(sock_path, "PING").ok is True

        # Daemon 1 finishes cleanly and restores the exact original volume.
        assert daemon1.handle_toggle("dictate").ok is True
        assert daemon1.wait_for_idle(timeout=3.0) is True
        assert pactl.streams[10].volumes == [65536, 32768]
        assert not journal.exists()
    finally:
        stop1.set()
        t1.join(timeout=5.0)
    assert res1 == [0]

    # Verify regular startup still recovers a genuine crash-leftover journal once no daemon holds
    # the control socket.
    crashed = _real_ducker(tmp_path, pactl, start_thread=False)
    crashed.begin()
    crashed.poll_once()
    assert pactl.streams[10].volumes == [9830, 4915]
    assert journal.exists()

    daemon3 = HushfinDaemon(
        audio=_ControlledAudioIO(),
        stt=MockStt(("x",)),
        tts=MockTts(),
        audio_cues=False,
        duck_other_apps=False,
        duck_state_path=journal,
        socket_path=sock_path,
        install_sigusr1=False,
        preload=False,
    )
    daemon3._build_ducker = lambda: _real_ducker(tmp_path, pactl, start_thread=False)  # type: ignore[method-assign]
    stop3 = threading.Event()
    stop3.set()
    assert daemon3.serve_forever(stop_event=stop3) == 0
    assert pactl.streams[10].volumes == [65536, 32768]
    assert not journal.exists()


def test_daemon_capture_continues_while_orphan_recovery_retries_then_recovers_ducks_and_restores(
    tmp_path: Path,
) -> None:
    """Incomplete orphan recovery retries in the background without interrupting daemon capture."""
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    crashed = _real_ducker(tmp_path, pactl, start_thread=False)
    crashed.begin()
    crashed.poll_once()
    journal = tmp_path / "hushfin" / DUCK_STATE_FILENAME
    assert pactl.streams[10].volumes == [9830, 4915]
    assert journal.exists()

    pactl.list_error = "pulse temporarily unavailable"
    ducker = _real_ducker(tmp_path, pactl)
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, stt=MockStt(("hello world",)))

    # Startup recovery fails open and preserves the journal.
    daemon._recover_ducking_orphans()
    assert journal.exists()
    assert pactl.streams[10].volumes == [9830, 4915]

    # Toggle capture starts cleanly while pactl is still down and poller keeps retrying.
    assert daemon.handle_toggle("dictate").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert daemon.state is DaemonState.LISTENING_DICTATE
    assert _wait(lambda: len(pactl.calls) >= 6, timeout=3.0)
    assert ducker.active is True
    assert daemon.state is DaemonState.LISTENING_DICTATE
    assert pactl.streams[10].volumes == [9830, 4915]
    mid_journal = read_journal(journal)
    assert mid_journal is not None and mid_journal[0].original == (65536, 32768)

    # pactl recovers mid-capture: poller restores exact original first, then ducks cleanly.
    sets_before = len(pactl.set_calls())
    pactl.list_error = None
    assert _wait(
        lambda: [c[2:] for c in pactl.set_calls()[sets_before:]][:2]
        == [["10", "65536", "32768"], ["10", "9830", "4915"]],
        timeout=3.0,
    )

    # Stopping capture restores the exact original volume and clears the journal.
    assert daemon.handle_toggle("dictate").ok is True
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert not journal.exists()
    daemon.shutdown()
