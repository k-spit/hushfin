"""Daemon integration tests for opt-in background-audio ducking (mocked pactl, no real audio)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from hushfin.audio.ducking import DUCK_STATE_FILENAME, StreamDucker, read_journal
from hushfin.cli import run_doctor
from hushfin.config import HushfinConfig, load_config
from hushfin.control.socket import ControlSocketInUseError, send_control_command
from hushfin.daemon import DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import DaemonState, LanguageCode, PcmChunk, Transcript
from hushfin.orca.bridge import (
    BridgeReply,
    OrcaBridgeCancelledError,
    OrcaBridgeError,
    OrcaBridgeTimeoutError,
)
from hushfin.security.audit import AuditLogger
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts
from test_clipboard_and_bridge import FakeOrcaTerminals, _BridgeHarness, _err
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
# NEXUS: ducked during capture (until prompt accepted) and audible reply only
# ---------------------------------------------------------------------------


def test_nexus_ducks_capture_and_audible_reply_only(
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
    assert ducker.active is True, "must be ducked while the reply is spoken"
    assert daemon.status_dict()["ducking_active"] is True

    assert daemon.wait_for_idle(timeout=5.0) is True
    assert log.snapshot() == [
        "duck",
        "stt",
        "restore",
        "duck",
        "play_start",
        "play_end",
        "restore",
    ]
    assert daemon.status_dict()["ducking_active"] is False
    daemon.shutdown()


def test_nexus_keeps_ducking_during_send_and_restores_on_send_error(
    tmp_path: Path,
) -> None:
    class _SendErrorBridge(_BlockingBridge):
        """Fails before Orca accepts the prompt (never invokes `on_prompt_sent`)."""

        def send_prompt(self, prompt_text: str, **kwargs: Any) -> BridgeReply:
            del prompt_text, kwargs
            self.entered.set()
            while not self.release.is_set():
                time.sleep(0.005)
            raise OrcaBridgeError("bridge exploded")

    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge = _SendErrorBridge()
    audio = _ControlledAudioIO()
    daemon = _daemon(tmp_path, ducker=ducker, audio=audio, bridge=bridge, stt=SpyStt(log, PROMPT))
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert daemon.handle_toggle("nexus").ok is True
    assert bridge.entered.wait(timeout=2.0)
    assert daemon.state is DaemonState.PROCESSING
    assert ducker.active is True  # still ducked until Orca accepts the prompt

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

    # PROCESSING (pre-send, before Orca accepted prompt) + STOP -> releases capture ducking
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge_presend = _BlockingBridge(emit_prompt_sent=False)
    audio = _ControlledAudioIO()
    daemon = _daemon(
        tmp_path, ducker=ducker, audio=audio, bridge=bridge_presend, stt=SpyStt(log, PROMPT)
    )
    daemon.handle_toggle("nexus")
    assert audio.capture_started.wait(timeout=1.0)
    daemon.handle_toggle("nexus")
    assert bridge_presend.entered.wait(timeout=2.0)
    assert ducker.active is True
    daemon.handle_stop()
    assert ducker.active is False
    assert daemon.wait_for_idle(timeout=3.0) is True
    assert log.snapshot() == ["duck", "stt", "restore"]
    daemon.shutdown()

    # PROCESSING (post-send, waiting for reply) -> already restored; STOP stays restored
    log = EventLog()
    ducker = FakeDucker(tmp_path, log)
    bridge_postsend = _BlockingBridge(emit_prompt_sent=True)
    audio = _ControlledAudioIO()
    daemon = _daemon(
        tmp_path, ducker=ducker, audio=audio, bridge=bridge_postsend, stt=SpyStt(log, PROMPT)
    )
    daemon.handle_toggle("nexus")
    assert audio.capture_started.wait(timeout=1.0)
    daemon.handle_toggle("nexus")
    assert bridge_postsend.entered.wait(timeout=2.0)
    assert ducker.active is False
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
    assert log.snapshot().count("duck") == 2
    assert log.snapshot().count("restore") == 2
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


# ---------------------------------------------------------------------------
# Two-phase NEXUS ducking: capture -> prompt-sent restore -> wait/TTS prep ->
# fresh snapshot + audible reply duck -> restore
# ---------------------------------------------------------------------------


class _ControlledTts(MockTts):
    """TTS double with controllable preparation gate, empty-chunk prefix, and errors."""

    def __init__(
        self,
        *,
        prep_started: threading.Event | None = None,
        prep_release: threading.Event | None = None,
        leading_empty_chunks: int = 0,
        chunks_per_utterance: int = 3,
        fail_before_first: Exception | None = None,
        fail_after_first: Exception | None = None,
        yield_nothing: bool = False,
    ) -> None:
        super().__init__(chunks_per_utterance=chunks_per_utterance)
        self.prep_started = prep_started or threading.Event()
        self.prep_release = prep_release
        self.leading_empty_chunks = leading_empty_chunks
        self.fail_before_first = fail_before_first
        self.fail_after_first = fail_after_first
        self.yield_nothing = yield_nothing

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        self.utterances.append(text)
        self.prep_started.set()
        if self.prep_release is not None:
            while not self.prep_release.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    return
                self.prep_release.wait(timeout=0.01)
        if cancel_event is not None and cancel_event.is_set():
            return
        if self.fail_before_first is not None:
            raise self.fail_before_first
        for _ in range(self.leading_empty_chunks):
            yield PcmChunk(data=b"", sample_rate=self._sample_rate, channels=1, sample_width=2)
        if self.yield_nothing:
            return
        for idx in range(self._chunks_per_utterance):
            if cancel_event is not None and cancel_event.is_set():
                return
            if idx == 1 and self.fail_after_first is not None:
                raise self.fail_after_first
            yield PcmChunk(
                data=bytes(self._chunk_bytes),
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
                text_segment=text if idx == 0 else "",
            )


class _VolumeCheckingAudio(_ControlledAudioIO):
    """Records stream volumes observed at the exact moment audible TTS enters `play_stream`."""

    def __init__(self, pactl: FakePactl, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pactl = pactl
        self.volumes_at_play_start: list[dict[int, list[int]]] = []
        self.play_calls = 0

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        self.play_calls += 1
        with self._pactl.lock:
            snap = {idx: list(s.volumes) for idx, s in self._pactl.streams.items()}
        self.volumes_at_play_start.append(snap)
        return super().play_stream(chunks, cancel_event=cancel_event)


def test_nexus_two_phase_boundaries_delayed_reply_tts_prep_and_user_volume_change(
    tmp_path: Path,
) -> None:
    """Real OrcaVoiceBridge + real StreamDucker: verify both boundaries and user baseline."""
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768], serial="900"),
            FakeStream(11, [65536, 65536], binary="pw-play", pid=4242, app_name="pw-play"),
        ]
    )
    ducker = _real_ducker(tmp_path, pactl)
    journal = tmp_path / "hushfin" / DUCK_STATE_FILENAME

    # Real OrcaVoiceBridge with gated `send` and gated `check --wait` (delayed reply).
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    send_entered = threading.Event()
    send_release = threading.Event()
    wait_entered = threading.Event()
    wait_release = threading.Event()

    def _gated_send(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        del cmd
        send_entered.set()
        send_release.wait(timeout=5.0)
        return None

    orig_popen = h._popen

    def _gated_popen(cmd: list[str]) -> subprocess.Popen[str]:
        wait_entered.set()
        wait_release.wait(timeout=5.0)
        return orig_popen(cmd)

    h.send_hook = _gated_send
    h.bridge._popen_factory = _gated_popen

    tts_prep_started = threading.Event()
    tts_prep_release = threading.Event()
    tts = _ControlledTts(
        prep_started=tts_prep_started,
        prep_release=tts_prep_release,
        leading_empty_chunks=2,
    )
    audio = _VolumeCheckingAudio(pactl, play_delay_s=0.05)
    daemon = _daemon(
        tmp_path,
        ducker=ducker,
        audio=audio,
        bridge=h.bridge,
        stt=MockStt((PROMPT,)),
        tts=tts,
    )

    # Phase 1: Capture starts -> foreign stream 10 is ducked, own pw-play stream 11 untouched.
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
    assert pactl.streams[11].volumes == [65536, 65536]

    # Stop listening -> stays ducked while `orchestration send` is still in flight.
    assert daemon.handle_toggle("nexus").ok is True
    assert send_entered.wait(timeout=2.0)
    assert ducker.active is True
    assert pactl.streams[10].volumes == [9830, 4915]

    # Orca accepts prompt -> capture ducking restores IMMEDIATELY before reply arrives!
    send_release.set()
    assert wait_entered.wait(timeout=2.0)
    assert _wait(lambda: not ducker.active and pactl.streams[10].volumes == [65536, 32768])
    assert not journal.exists()
    assert daemon.state is DaemonState.PROCESSING
    assert daemon.status_dict()["ducking_active"] is False

    # While waiting for the delayed reply, the user changes stream 10's volume and opens stream 12.
    pactl.streams[10].volumes = [40000, 20000]
    pactl.streams[12] = FakeStream(
        12, [50000, 50000], binary="spotify", pid=777, client="98", serial="902"
    )

    # Reply arrives -> TTS preparation runs while playback stays completely UNDUCKED.
    wait_release.set()
    assert tts_prep_started.wait(timeout=2.0)
    assert ducker.active is False
    assert daemon.state is DaemonState.PROCESSING
    assert pactl.streams[10].volumes == [40000, 20000]
    assert pactl.streams[12].volumes == [50000, 50000]
    assert audio.play_calls == 0

    # Release TTS prep -> fresh snapshot + duck applied BEFORE first audible PCM reaches playback!
    tts_prep_release.set()
    assert audio.tts_play_started.wait(timeout=2.0)
    assert daemon.wait_for_idle(timeout=5.0) is True

    # At the exact moment play_stream entered, streams were ALREADY ducked from the new baseline!
    assert audio.play_calls == 1
    assert audio.volumes_at_play_start[0][10] == [6000, 3000]
    assert audio.volumes_at_play_start[0][12] == [7500, 7500]
    assert audio.volumes_at_play_start[0][11] == [65536, 65536]  # self audio excluded

    # After TTS finishes: restored to the user's between-phase volumes (NOT original 65536/32768)!
    assert pactl.streams[10].volumes == [40000, 20000]
    assert pactl.streams[12].volumes == [50000, 50000]
    assert pactl.streams[11].volumes == [65536, 65536]
    assert ducker.active is False
    assert not journal.exists()

    # Only sink-inputs were ever touched (master/sink/source/mute untouched).
    for call in pactl.calls:
        assert call[1:] in (
            ["--format=json", "list", "sink-inputs"],
            ["--format=json", "list", "clients"],
        ) or (call[1] == "set-sink-input-volume")
    daemon.shutdown()


def test_nexus_attenuation_applied_before_first_audio_and_bounded_when_pactl_slow(
    tmp_path: Path,
) -> None:
    # 1. Slow-ish pactl (~50ms): daemon waits so attenuation is applied BEFORE play_stream starts.
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    pactl.on_set = lambda _idx, _vals: time.sleep(0.05)
    ducker = _real_ducker(tmp_path / "normal", pactl)
    audio = _VolumeCheckingAudio(pactl)
    daemon = _daemon(
        tmp_path / "normal",
        ducker=ducker,
        audio=audio,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=MockTts(chunks_per_utterance=2),
        duck_apply_timeout_s=0.5,
    )
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=5.0) is True
    assert audio.play_calls == 1
    assert audio.volumes_at_play_start[0][10] == [9830, 4915]
    assert pactl.streams[10].volumes == [65536, 32768]
    daemon.shutdown()

    # 2. Wedged pactl during Phase 2: TTS output is NOT delayed beyond duck_apply_timeout_s.
    wedge_phase2 = threading.Event()
    unblock = threading.Event()

    def _wedged_on_phase2(
        args: list[str], env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del env, timeout
        if wedge_phase2.is_set():
            unblock.wait(timeout=2.0)
        return subprocess.CompletedProcess(args, 0, stdout=b"[]", stderr=b"")

    slow_ducker = StreamDucker(
        level_percent=15,
        journal_path=tmp_path / "wedged" / "hushfin" / DUCK_STATE_FILENAME,
        pactl_binary="/usr/bin/pactl",
        runner=_wedged_on_phase2,
        own_pids_provider=lambda: {4242},
        poll_interval_s=0.05,
        start_thread=True,
    )
    prep_started = threading.Event()
    prep_release = threading.Event()
    tts_slow = _ControlledTts(prep_started=prep_started, prep_release=prep_release)
    audio_slow = _ControlledAudioIO()
    daemon_slow = _daemon(
        tmp_path / "wedged",
        ducker=slow_ducker,
        audio=audio_slow,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=tts_slow,
        duck_apply_timeout_s=0.08,
    )
    assert daemon_slow.handle_toggle("nexus").ok is True
    assert audio_slow.capture_started.wait(timeout=1.0)
    assert daemon_slow.handle_toggle("nexus").ok is True
    assert prep_started.wait(timeout=2.0)
    # Phase 1 restored cleanly; now wedge pactl right before Phase 2 audible TTS starts.
    wedge_phase2.set()
    t0 = time.monotonic()
    prep_release.set()
    assert audio_slow.tts_play_started.wait(timeout=1.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35, f"wedged pactl delayed TTS playback by {elapsed:.2f}s"
    unblock.set()
    assert daemon_slow.wait_for_idle(timeout=3.0) is True
    daemon_slow.shutdown()


@pytest.mark.parametrize(
    ("label", "err_code", "err_msg"),
    [
        ("stale_run", "RUN_CLOSED", "run closed"),
        ("terminal_gone", "terminal_not_found", "terminal handle closed"),
    ],
)
def test_nexus_send_retry_keeps_ducking_until_resend_succeeds_then_restores(
    tmp_path: Path,
    label: str,
    err_code: str,
    err_msg: str,
) -> None:
    """Stale-run and terminal-gone resends restore ONLY after the retry succeeds."""
    sub = tmp_path / label
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker = _real_ducker(sub, pactl)
    h = _BridgeHarness(sub, FakeOrcaTerminals())
    # Prime cached terminal + run so stale-run / terminal-gone resend path triggers.
    h.bridge.send_prompt("Prime")

    first_send_done = threading.Event()
    resend_entered = threading.Event()
    resend_release = threading.Event()
    wait_entered = threading.Event()
    wait_release = threading.Event()
    attempts = 0
    volumes_on_resend: list[list[int]] = []

    def _send_hook(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            first_send_done.set()
            return _err(cmd, err_code, err_msg)
        volumes_on_resend.append(list(pactl.streams[10].volumes))
        resend_entered.set()
        resend_release.wait(timeout=5.0)
        return None

    orig_popen = h._popen

    def _wait_popen(cmd: list[str]) -> subprocess.Popen[str]:
        wait_entered.set()
        wait_release.wait(timeout=5.0)
        return orig_popen(cmd)

    h.send_hook = _send_hook
    h.bridge._popen_factory = _wait_popen

    audio = _VolumeCheckingAudio(pactl)
    daemon = _daemon(sub, ducker=ducker, audio=audio, bridge=h.bridge, stt=MockStt((PROMPT,)))
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
    assert daemon.handle_toggle("nexus").ok is True

    # During the failed first attempt and while resend is executing, stream STAYS ducked!
    assert first_send_done.wait(timeout=2.0)
    assert resend_entered.wait(timeout=2.0)
    assert volumes_on_resend == [[9830, 4915]]
    assert ducker.active is True

    # Resend succeeds -> restored immediately before reply wait!
    resend_release.set()
    assert wait_entered.wait(timeout=2.0)
    assert _wait(lambda: not ducker.active and pactl.streams[10].volumes == [65536, 32768])

    # Reply arrives -> re-ducks before audio, restores after audio.
    wait_release.set()
    assert daemon.wait_for_idle(timeout=5.0) is True
    assert audio.play_calls == 1
    assert audio.volumes_at_play_start[0][10] == [9830, 4915]
    assert pactl.streams[10].volumes == [65536, 32768]
    daemon.shutdown()


def test_nexus_failed_send_cancelled_send_and_reply_timeout_never_leak_or_reduck(
    tmp_path: Path,
) -> None:
    # 1. Failed send (non-retryable error): promptly releases capture ducking, never re-ducks.
    pactl_err = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker_err = _real_ducker(tmp_path / "fail", pactl_err)
    h_err = _BridgeHarness(tmp_path / "fail", FakeOrcaTerminals())
    h_err.send_hook = lambda cmd: _err(cmd, "INTERNAL_ERROR", "send rejected")
    audio_err = _VolumeCheckingAudio(pactl_err)
    daemon_err = _daemon(
        tmp_path / "fail",
        ducker=ducker_err,
        audio=audio_err,
        bridge=h_err.bridge,
        stt=MockStt((PROMPT,)),
    )
    assert daemon_err.handle_toggle("nexus").ok is True
    assert audio_err.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl_err.streams[10].volumes == [9830, 4915])
    assert daemon_err.handle_toggle("nexus").ok is True
    assert daemon_err.wait_for_idle(timeout=3.0) is True
    assert pactl_err.streams[10].volumes == [65536, 32768]
    assert ducker_err.active is False
    assert audio_err.play_calls == 0
    assert "INTERNAL_ERROR" in str(daemon_err.status_dict()["last_error"])
    daemon_err.shutdown()

    # 2. Cancelled send (while send subprocess is in flight): promptly releases capture ducking.
    pactl_can = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker_can = _real_ducker(tmp_path / "cancel", pactl_can)
    h_can = _BridgeHarness(tmp_path / "cancel", FakeOrcaTerminals())
    send_in_flight = threading.Event()
    send_unblock = threading.Event()

    def _slow_send(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        del cmd
        send_in_flight.set()
        send_unblock.wait(timeout=5.0)
        return None

    h_can.send_hook = _slow_send
    audio_can = _VolumeCheckingAudio(pactl_can)
    daemon_can = _daemon(
        tmp_path / "cancel",
        ducker=ducker_can,
        audio=audio_can,
        bridge=h_can.bridge,
        stt=MockStt((PROMPT,)),
    )
    assert daemon_can.handle_toggle("nexus").ok is True
    assert audio_can.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl_can.streams[10].volumes == [9830, 4915])
    assert daemon_can.handle_toggle("nexus").ok is True
    assert send_in_flight.wait(timeout=2.0)
    assert pactl_can.streams[10].volumes == [9830, 4915]

    assert daemon_can.handle_cancel().ok is True
    assert pactl_can.streams[10].volumes == [65536, 32768]
    assert ducker_can.active is False
    send_unblock.set()
    assert daemon_can.wait_for_idle(timeout=3.0) is True
    assert pactl_can.streams[10].volumes == [65536, 32768]
    assert audio_can.play_calls == 0
    daemon_can.shutdown()

    # 3. Reply timeout after accepted send: restored at send acceptance and NEVER re-ducks!
    class _TimeoutAfterSentBridge(_BlockingBridge):
        def send_prompt(self, prompt_text: str, **kwargs: Any) -> BridgeReply:
            del prompt_text
            cb = kwargs.get("on_prompt_sent")
            if callable(cb):
                cb()
            self.entered.set()
            self.release.wait(timeout=5.0)
            raise OrcaBridgeTimeoutError("No reply message received from NEXUS within 1.0s.")

    log_to = EventLog()
    ducker_to = FakeDucker(tmp_path / "timeout", log_to)
    bridge_to = _TimeoutAfterSentBridge()
    audio_to = _ControlledAudioIO()
    daemon_to = _daemon(
        tmp_path / "timeout",
        ducker=ducker_to,
        audio=audio_to,
        bridge=bridge_to,
        stt=SpyStt(log_to, PROMPT),
    )
    assert daemon_to.handle_toggle("nexus").ok is True
    assert audio_to.capture_started.wait(timeout=1.0)
    assert daemon_to.handle_toggle("nexus").ok is True
    assert bridge_to.entered.wait(timeout=2.0)
    assert ducker_to.active is False

    bridge_to.release.set()
    assert daemon_to.wait_for_idle(timeout=3.0) is True
    assert log_to.snapshot() == ["duck", "stt", "restore"]
    assert ducker_to.active is False
    assert "No reply message" in str(daemon_to.status_dict()["last_error"])
    daemon_to.shutdown()


def test_nexus_tts_prep_cancel_error_empty_and_midstream_error(tmp_path: Path) -> None:
    # 1. Cancel during TTS preparation: already unducked, never re-ducks or plays audio.
    log1 = EventLog()
    ducker1 = FakeDucker(tmp_path / "prep_cancel", log1)
    prep_started = threading.Event()
    prep_release = threading.Event()
    tts1 = _ControlledTts(prep_started=prep_started, prep_release=prep_release)
    audio1 = SpyAudio(log1)
    daemon1 = _daemon(
        tmp_path / "prep_cancel", ducker=ducker1, audio=audio1, stt=SpyStt(log1), tts=tts1
    )
    daemon1.handle_toggle("nexus")
    assert ducker1.begun.wait(timeout=1.0)
    daemon1.handle_toggle("nexus")
    assert prep_started.wait(timeout=2.0)
    assert ducker1.active is False
    daemon1.handle_cancel()
    prep_release.set()
    assert daemon1.wait_for_idle(timeout=3.0) is True
    assert log1.snapshot() == ["duck", "stt", "restore"]
    assert ducker1.active is False
    daemon1.shutdown()

    # 2. Error during TTS preparation: never re-ducks, records redacted error.
    log2 = EventLog()
    ducker2 = FakeDucker(tmp_path / "prep_err", log2)
    tts2 = _ControlledTts(fail_before_first=RuntimeError("tts init exploded"))
    audio2 = SpyAudio(log2)
    daemon2 = _daemon(
        tmp_path / "prep_err", ducker=ducker2, audio=audio2, stt=SpyStt(log2), tts=tts2
    )
    daemon2.handle_toggle("nexus")
    assert ducker2.begun.wait(timeout=1.0)
    daemon2.handle_toggle("nexus")
    assert daemon2.wait_for_idle(timeout=3.0) is True
    assert log2.snapshot() == ["duck", "stt", "restore"]
    assert "tts init exploded" in str(daemon2.status_dict()["last_error"])
    daemon2.shutdown()

    # 3. TTS produces zero audible samples (only empty chunks): never re-ducks or plays.
    log3 = EventLog()
    ducker3 = FakeDucker(tmp_path / "empty_tts", log3)
    tts3 = _ControlledTts(leading_empty_chunks=2, yield_nothing=True)
    audio3 = SpyAudio(log3)
    daemon3 = _daemon(
        tmp_path / "empty_tts", ducker=ducker3, audio=audio3, stt=SpyStt(log3), tts=tts3
    )
    daemon3.handle_toggle("nexus")
    assert ducker3.begun.wait(timeout=1.0)
    daemon3.handle_toggle("nexus")
    assert daemon3.wait_for_idle(timeout=3.0) is True
    assert log3.snapshot() == ["duck", "stt", "restore"]
    assert ducker3.active is False
    daemon3.shutdown()

    # 4. Mid-stream TTS error (after chunk 1): reply ducking was applied and is promptly restored!
    log4 = EventLog()
    ducker4 = FakeDucker(tmp_path / "mid_err", log4)
    tts4 = _ControlledTts(fail_after_first=RuntimeError("sentence 2 synthesis failed"))
    audio4 = SpyAudio(log4)
    daemon4 = _daemon(
        tmp_path / "mid_err", ducker=ducker4, audio=audio4, stt=SpyStt(log4), tts=tts4
    )
    daemon4.handle_toggle("nexus")
    assert ducker4.begun.wait(timeout=1.0)
    daemon4.handle_toggle("nexus")
    assert daemon4.wait_for_idle(timeout=3.0) is True
    assert log4.snapshot() == [
        "duck",
        "stt",
        "restore",
        "duck",
        "play_start",
        "play_end",
        "restore",
    ]
    assert ducker4.active is False
    assert "sentence 2 synthesis failed" in str(daemon4.status_dict()["last_error"])
    daemon4.shutdown()


def test_barging_into_later_turn_gates_stale_callbacks_delayed_replies_and_tts(
    tmp_path: Path,
) -> None:
    """Turn 1's stale `on_prompt_sent`, delayed reply, and late TTS never touch Turn 2's audio."""
    # Scenario A: Turn 1 cancelled before send completes; Turn 2 starts; Turn 1's stale
    # `on_prompt_sent` AND delayed reply arrive while Turn 2 is actively capturing!
    class _StaleCallbackAndReplyBridge(_BlockingBridge):
        def __init__(self) -> None:
            super().__init__(emit_prompt_sent=False)
            self.release_turn1 = threading.Event()
            self.turn1_unwound = threading.Event()
            self.calls = 0

        def send_prompt(self, prompt_text: str, **kwargs: Any) -> BridgeReply:
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                self.release_turn1.wait(timeout=5.0)
                # Stale callback fires AFTER Turn 1 was cancelled and Turn 2 began!
                cb = kwargs.get("on_prompt_sent")
                if callable(cb):
                    cb()
                self.turn1_unwound.set()
                return BridgeReply("run_stale", "stale reply", "stale reply", 1.0, False)
            cb = kwargs.get("on_prompt_sent")
            if callable(cb):
                cb()
            return BridgeReply("run_fresh", "fresh reply", "fresh reply", 1.0, False)

    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker = _real_ducker(tmp_path / "barge_a", pactl)
    bridge = _StaleCallbackAndReplyBridge()
    audio = _VolumeCheckingAudio(pactl)
    tts = MockTts(chunks_per_utterance=2)
    daemon = _daemon(
        tmp_path / "barge_a",
        ducker=ducker,
        audio=audio,
        bridge=bridge,
        stt=MockStt((PROMPT, PROMPT)),
        tts=tts,
    )

    # Turn 1 starts, captures, enters bridge send, then is cancelled.
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])
    assert daemon.handle_toggle("nexus").ok is True
    assert bridge.entered.wait(timeout=2.0)
    assert daemon.handle_cancel().ok is True
    assert pactl.streams[10].volumes == [65536, 32768]

    # Turn 2 starts immediately and ducks stream 10 for capture.
    audio.capture_started.clear()
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl.streams[10].volumes == [9830, 4915])

    # Release Turn 1's stale callback and delayed reply while Turn 2 is listening!
    bridge.release_turn1.set()
    assert bridge.turn1_unwound.wait(timeout=2.0)
    time.sleep(0.08)

    # Turn 2's capture ducking and state MUST be completely undisturbed, and stale reply unplayed!
    assert daemon.state is DaemonState.LISTENING_NEXUS
    assert ducker.active is True
    assert pactl.streams[10].volumes == [9830, 4915]
    assert tts.utterances == []
    assert audio.play_calls == 0

    # Turn 2 completes normally, speaks ONLY the fresh reply, and restores cleanly.
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=5.0) is True
    assert tts.utterances == ["fresh reply"]
    assert audio.play_calls == 1
    assert pactl.streams[10].volumes == [65536, 32768]
    daemon.shutdown()

    # Scenario B: Turn 1 barged-in during SPEAKING -> Turn 2 starts immediately -> Turn 1's late
    # playback exit cannot restore Turn 2's capture ducking.
    pactl_b = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker_b = _real_ducker(tmp_path / "barge_b", pactl_b)
    audio_b = _VolumeCheckingAudio(pactl_b, play_delay_s=0.4)
    daemon_b = _daemon(
        tmp_path / "barge_b",
        ducker=ducker_b,
        audio=audio_b,
        stt=MockStt(("What is NEXUS waiting on?", "hello dictate")),
        tts=MockTts(chunks_per_utterance=6, chunk_delay_ms=20.0),
    )
    assert daemon_b.handle_toggle("nexus").ok is True
    assert audio_b.capture_started.wait(timeout=1.0)
    assert daemon_b.handle_toggle("nexus").ok is True
    assert audio_b.tts_play_started.wait(timeout=2.0)
    assert _wait(lambda: pactl_b.streams[10].volumes == [9830, 4915])

    # Barge in during SPEAKING -> immediately restores and returns to IDLE.
    assert daemon_b.handle_toggle("nexus").detail == "interrupted"
    assert pactl_b.streams[10].volumes == [65536, 32768]

    # Rapidly start Turn 2 (DICTATE) right after barge-in.
    audio_b.capture_started.clear()
    assert daemon_b.handle_toggle("dictate").ok is True
    assert audio_b.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl_b.streams[10].volumes == [9830, 4915])
    time.sleep(0.1)
    assert daemon_b.state is DaemonState.LISTENING_DICTATE
    assert ducker_b.active is True
    assert pactl_b.streams[10].volumes == [9830, 4915]

    assert daemon_b.handle_toggle("dictate").ok is True
    assert daemon_b.wait_for_idle(timeout=3.0) is True
    assert pactl_b.streams[10].volumes == [65536, 32768]
    daemon_b.shutdown()

    # Scenario C: Turn 1 cancelled during slow TTS prep -> Turn 2 starts immediately -> Turn 1's
    # late first PCM chunk cannot re-duck or play over Turn 2.
    class _IgnoringCancelPrepTts(MockTts):
        def __init__(self) -> None:
            super().__init__(chunks_per_utterance=2)
            self.turn1_prep_started = threading.Event()
            self.turn1_prep_release = threading.Event()
            self.calls = 0

        def synthesize_stream(
            self,
            text: str,
            *,
            cancel_event: threading.Event | None = None,
        ) -> Iterator[PcmChunk]:
            self.calls += 1
            if self.calls == 1:
                self.turn1_prep_started.set()
                self.turn1_prep_release.wait(timeout=5.0)
                # Deliberately ignore cancel_event and yield a late chunk for Turn 1.
                yield PcmChunk(
                    data=bytes(self._chunk_bytes),
                    sample_rate=self._sample_rate,
                    channels=1,
                    sample_width=2,
                    text_segment=text,
                )
                return
            yield from super().synthesize_stream(text, cancel_event=cancel_event)

    pactl_prep = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    ducker_prep = _real_ducker(tmp_path / "barge_prep", pactl_prep)
    tts_prep = _IgnoringCancelPrepTts()
    audio_prep = _VolumeCheckingAudio(pactl_prep)
    daemon_prep = _daemon(
        tmp_path / "barge_prep",
        ducker=ducker_prep,
        audio=audio_prep,
        stt=MockStt(("What is NEXUS waiting on?", "dictate turn 2")),
        tts=tts_prep,
    )
    assert daemon_prep.handle_toggle("nexus").ok is True
    assert audio_prep.capture_started.wait(timeout=1.0)
    assert daemon_prep.handle_toggle("nexus").ok is True
    assert tts_prep.turn1_prep_started.wait(timeout=2.0)
    assert ducker_prep.active is False
    assert daemon_prep.handle_cancel().ok is True

    audio_prep.capture_started.clear()
    assert daemon_prep.handle_toggle("dictate").ok is True
    assert audio_prep.capture_started.wait(timeout=1.0)
    assert _wait(lambda: pactl_prep.streams[10].volumes == [9830, 4915])

    tts_prep.turn1_prep_release.set()
    time.sleep(0.08)
    assert daemon_prep.state is DaemonState.LISTENING_DICTATE
    assert ducker_prep.active is True
    assert pactl_prep.streams[10].volumes == [9830, 4915]
    assert audio_prep.play_calls == 0

    assert daemon_prep.handle_toggle("dictate").ok is True
    assert daemon_prep.wait_for_idle(timeout=3.0) is True
    assert pactl_prep.streams[10].volumes == [65536, 32768]
    daemon_prep.shutdown()

    # Scenario D: Rapid back-to-back NEXUS turns preserve independent snapshots & baselines.
    pactl_c = FakePactl([FakeStream(10, [60000, 60000], serial="900")])
    ducker_c = _real_ducker(tmp_path / "rapid", pactl_c)
    audio_c = _VolumeCheckingAudio(pactl_c)
    daemon_c = _daemon(
        tmp_path / "rapid",
        ducker=ducker_c,
        audio=audio_c,
        stt=MockStt(("What is NEXUS waiting on?", "What is NEXUS waiting on?")),
        tts=MockTts(chunks_per_utterance=2),
    )
    for expected_base in ([60000, 60000], [30000, 30000]):
        pactl_c.streams[10].volumes = list(expected_base)
        audio_c.capture_started.clear()
        assert daemon_c.handle_toggle("nexus").ok is True
        assert audio_c.capture_started.wait(timeout=1.0)
        assert daemon_c.handle_toggle("nexus").ok is True
        assert daemon_c.wait_for_idle(timeout=5.0) is True
        assert pactl_c.streams[10].volumes == expected_base
        assert ducker_c.active is False
    assert audio_c.play_calls == 2
    assert audio_c.volumes_at_play_start[0][10] == [9000, 9000]
    assert audio_c.volumes_at_play_start[1][10] == [4500, 4500]
    daemon_c.shutdown()


def test_nexus_two_phase_missing_pactl_remains_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "no_pactl"))
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    audit = AuditLogger(tmp_path / "audit")
    audio = _ControlledAudioIO()
    tts = MockTts(chunks_per_utterance=2)
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt((PROMPT,)),
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        orca_bridge=h.bridge,
        orca_prompt_bridge=True,
        audio_cues=False,
        duck_other_apps=True,
        duck_state_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
        audit_logger=audit,
    )
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0)
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=5.0) is True
    assert tts.utterances == ["All good."]
    assert daemon.status_dict()["turns_completed"] == 1
    assert "pactl" in str(daemon.status_dict()["last_error"])
    assert not (tmp_path / "hushfin" / DUCK_STATE_FILENAME).exists()
    daemon.shutdown()
