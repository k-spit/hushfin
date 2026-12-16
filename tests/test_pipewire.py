"""Tests for PipeWire discovery, fail-closed node targeting, flush latency, and PCM zeroing."""

from __future__ import annotations

import json
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from hushfin.audio import pipewire as pw_mod
from hushfin.audio.pipewire import (
    PLAYBACK_MEDIA_ROLE,
    AmbiguousTargetNodeError,
    PipeWireAudioIO,
    PipeWireDiscovery,
    PipeWireError,
    TargetNodeNotFoundError,
    zero_bytearray,
)
from hushfin.interfaces import PcmChunk
from hushfin.turn.manager import TurnManager
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import MockTts

_SAMPLE_SOURCES = [
    {
        "index": 51,
        "name": "alsa_output.usb-Studio_Interface-00.analog-stereo.monitor",
        "description": "Monitor of Studio Interface",
        "mute": False,
        "state": "RUNNING",
        "properties": {"device.class": "monitor"},
    },
    {
        "index": 52,
        "name": "alsa_input.usb-Studio_Interface-00.analog-stereo",
        "description": "Studio Interface Mic",
        "mute": False,
        "state": "SUSPENDED",
        "properties": {"device.class": "sound"},
    },
    {
        "index": 53,
        "name": (
            "alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00"
            ".analog-stereo.monitor"
        ),
        "description": "Monitor of Logitech H570e Stereo",
        "mute": False,
        "state": "SUSPENDED",
        "properties": {"device.class": "monitor"},
    },
    {
        "index": 54,
        "name": "alsa_input.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "description": "Logitech H570e Stereo",
        "mute": True,
        "state": "RUNNING",
        "properties": {"device.class": "sound"},
    },
]

_SAMPLE_SINKS = [
    {
        "index": 51,
        "name": "alsa_output.usb-Studio_Interface-00.analog-stereo",
        "description": "Studio Interface Output",
        "mute": False,
        "state": "RUNNING",
    },
    {
        "index": 53,
        "name": "alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "description": "Logitech H570e Stereo",
        "mute": False,
        "state": "SUSPENDED",
    },
]


def _make_pactl_runner(
    sources: list[dict[str, Any]],
    sinks: list[dict[str, Any]],
    recorded_envs: list[dict[str, str]],
) -> Any:
    def _runner(
        args: list[str],
        env: dict[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        del timeout
        recorded_envs.append(env)
        if args[-1] == "sources":
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(sources), stderr="")
        if args[-1] == "sinks":
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(sinks), stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="unknown subcommand")

    return _runner


def test_discovery_uses_lc_all_c_excludes_monitors_and_warns_on_mute() -> None:
    envs: list[dict[str, str]] = []
    # Also include a source whose name lacks `.monitor` but has device.class == "monitor" (NB-1).
    sources_with_prop_monitor = [
        *_SAMPLE_SOURCES,
        {
            "index": 99,
            "name": "virtual_loopback_Logitech_H570e",
            "description": "Virtual Loopback Monitor",
            "mute": False,
            "state": "IDLE",
            "properties": {"device.class": "monitor"},
        },
    ]
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(sources_with_prop_monitor, _SAMPLE_SINKS, envs),
    )

    non_monitor_sources = discovery.list_sources(include_monitors=False)
    assert all(not src.name.endswith(".monitor") for src in non_monitor_sources)
    assert all(src.name != "virtual_loopback_Logitech_H570e" for src in non_monitor_sources)
    assert len(non_monitor_sources) == 2
    assert all(env.get("LC_ALL") == "C" for env in envs)

    health = discovery.check_health()
    assert health.ok is True
    assert health.input_device is not None
    assert health.input_device.name.endswith("Logitech_H570e_Stereo_00000000-00.analog-stereo")
    assert health.input_device.mute is True
    assert health.output_device is not None
    assert health.output_device.name.startswith("alsa_output.usb-Logitech_Inc_Logitech_H570e")
    assert any("MUTED" in w for w in health.warnings)
    assert health.errors == ()


def test_ambiguous_pattern_and_pactl_timeout_fail_closed() -> None:
    # NB-1: Ambiguous pattern matching multiple USB devices MUST fail closed.
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="usb",
        output_pattern="usb",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    with pytest.raises(AmbiguousTargetNodeError):
        discovery.find_input_device()
    with pytest.raises(AmbiguousTargetNodeError):
        discovery.find_output_device()

    health = discovery.check_health()
    assert health.ok is False
    assert len(health.errors) == 2

    # pactl timeout / OSError must be wrapped as PipeWireError so check_health never crashes.
    def _timeout_runner(
        args: list[str],
        _env: dict[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(args, timeout)

    timeout_disc = PipeWireDiscovery(
        pactl_binary="/usr/bin/pactl",
        runner=_timeout_runner,
    )
    with pytest.raises(PipeWireError):
        timeout_disc.list_sinks()
    timeout_health = timeout_disc.check_health()
    assert timeout_health.ok is False
    assert len(timeout_health.errors) == 2


def test_fail_closed_when_target_node_missing_never_falls_back() -> None:
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="NonExistent_Headset",
        output_pattern="NonExistent_Headset",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    popen_called = False

    def _forbid_popen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Popen must never be invoked when target node is missing.")

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_record_binary="/usr/bin/pw-record",
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_forbid_popen,
    )

    with pytest.raises(TargetNodeNotFoundError):
        audio.capture_16k(threading.Event(), max_seconds=0.1)

    with pytest.raises(TargetNodeNotFoundError):
        audio.play_stream(iter([PcmChunk(data=b"\x00\x00" * 160)]))

    assert popen_called is False


@pytest.mark.parametrize("bad_name", ["--format=u8", "0", "auto", "bad name", "bad\x00node"])
def test_invalid_target_node_names_rejected_before_popen(bad_name: str) -> None:
    # NB-3: Reject leading-dash, "0", "auto", whitespace, and NUL target node names.
    envs: list[dict[str, str]] = []
    bad_sources = [
        {"index": 1, "name": bad_name, "description": "BadTarget", "mute": False, "state": "IDLE"}
    ]
    bad_sinks = [
        {"index": 2, "name": bad_name, "description": "BadTarget", "mute": False, "state": "IDLE"}
    ]
    discovery = PipeWireDiscovery(
        input_pattern="BadTarget",
        output_pattern="BadTarget",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(bad_sources, bad_sinks, envs),
    )
    popen_called = False

    def _forbid_popen(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("Popen must not run for invalid target node name.")

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_record_binary="/usr/bin/pw-record",
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_forbid_popen,
    )

    with pytest.raises(PipeWireError):
        audio.capture_16k(threading.Event(), max_seconds=0.1)
    with pytest.raises(PipeWireError):
        audio.play_stream(iter([PcmChunk(data=b"\x00\x00" * 160)]))
    assert popen_called is False


def test_subprocess_args_bind_explicit_target_nodes() -> None:
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    recorded_cmds: list[list[str]] = []
    recorded_stderrs: list[Any] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        recorded_cmds.append(cmd)
        recorded_stderrs.append(kwargs.get("stderr"))
        if "pw-record" in cmd[0]:
            return subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\x01\\x02' * 64)"],
                stdout=kwargs.get("stdout"),
                stderr=kwargs.get("stderr"),
            )
        return subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
            stdin=kwargs.get("stdin"),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_record_binary="/usr/bin/pw-record",
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_fake_popen,
    )

    pcm = audio.capture_16k(threading.Event(), max_seconds=0.5)
    assert len(pcm) == 128
    assert recorded_cmds[0] == [
        "/usr/bin/pw-record",
        "--target=alsa_input.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "--rate",
        "16000",
        "--channels",
        "1",
        "--format",
        "s16",
        "-",
    ]

    audio.play_stream(iter([PcmChunk(data=b"\x00\x00" * 160, sample_rate=24000, channels=1)]))
    assert recorded_cmds[1] == [
        "/usr/bin/pw-play",
        "--target=alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "--media-role",
        PLAYBACK_MEDIA_ROLE,
        "--rate",
        "24000",
        "--channels",
        "1",
        "--format",
        "s16",
        "-",
    ]
    # NB-2: stderr redirected to DEVNULL so no pipe FD leak or buffer deadlock can occur.
    assert recorded_stderrs == [subprocess.DEVNULL, subprocess.DEVNULL]


def test_play_stream_assigns_non_music_media_role_across_rate_changes() -> None:
    """`pw-play` uses dedicated non-Music/non-Notification role so WirePlumber never ducks it."""
    assert PLAYBACK_MEDIA_ROLE == "Assistant"
    assert PLAYBACK_MEDIA_ROLE.lower() not in {"music", "notification"}

    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    recorded_cmds: list[list[str]] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        recorded_cmds.append(cmd)
        return subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
            stdin=kwargs.get("stdin"),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_fake_popen,
    )
    chunks = iter(
        [
            PcmChunk(data=b"\x00\x00" * 120, sample_rate=22050, channels=1),
            PcmChunk(data=b"\x00\x00" * 160, sample_rate=24000, channels=2),
        ]
    )
    elapsed_ms = audio.play_stream(chunks)
    assert elapsed_ms >= 0.0
    assert recorded_cmds == [
        [
            "/usr/bin/pw-play",
            "--target=alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
            "--media-role",
            "Assistant",
            "--rate",
            "22050",
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ],
        [
            "/usr/bin/pw-play",
            "--target=alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
            "--media-role",
            "Assistant",
            "--rate",
            "24000",
            "--channels",
            "2",
            "--format",
            "s16",
            "-",
        ],
    ]


def test_play_stream_terminates_process_when_iterator_raises_mid_stream() -> None:
    # NB-2: Iterator exception mid-stream must immediately terminate spawned pw-play process.
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    spawned: list[subprocess.Popen[bytes]] = []

    def _long_sink_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        del cmd
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=kwargs.get("stdin"),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )
        spawned.append(proc)
        return proc

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_long_sink_popen,
        flush_grace_ms=15.0,
    )

    def _failing_chunks() -> Any:
        yield PcmChunk(data=b"\x01\x00" * 160, sample_rate=24000, channels=1)
        raise RuntimeError("tts synthesis failure")

    with pytest.raises(RuntimeError, match="tts synthesis failure"):
        audio.play_stream(_failing_chunks())

    assert len(spawned) == 1
    assert spawned[0].poll() is not None


def test_flush_terminates_active_capture_process() -> None:
    # B-3: PipeWireAudioIO.flush() must also terminate any active pw-record capture process.
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    spawned: list[subprocess.Popen[bytes]] = []
    started = threading.Event()

    def _long_capture_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        del cmd
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )
        spawned.append(proc)
        started.set()
        return proc

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_record_binary="/usr/bin/pw-record",
        popen_factory=_long_capture_popen,
        flush_grace_ms=15.0,
    )

    stop_ev = threading.Event()
    capturer = threading.Thread(
        target=lambda: audio.capture_16k(stop_ev, max_seconds=10.0),
        daemon=True,
    )
    capturer.start()
    assert started.wait(timeout=1.0) is True
    time.sleep(0.03)

    flush_ms = audio.flush()
    capturer.join(timeout=1.0)

    assert not capturer.is_alive()
    assert len(spawned) == 1
    assert spawned[0].poll() is not None
    assert flush_ms < 100.0


def _open_fd_count() -> int:
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        return len(list(fd_dir.iterdir()))
    return -1


def test_capture_and_flush_concurrent_stress_and_deterministic_window_no_ebadf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # R-2: Concurrent capture_16k() + flush() / TurnManager.emergency_stop() must never raise
    # EBADF / OSError or leak pipe FDs, under both >= 50-iteration stress and deterministic
    # interleaving in the select.select -> os.readv window.
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )
    sleep_bin = shutil.which("sleep")
    child_cmd = (
        [sleep_bin, "10"] if sleep_bin else [sys.executable, "-c", "import time; time.sleep(10)"]
    )

    fd_before = _open_fd_count()

    # Part 1: 60-iteration concurrent stress loop with real child processes and flush().
    stress_errors: list[BaseException] = []
    for _ in range(60):
        started = threading.Event()

        def _spawn_sleep(
            cmd: list[str],
            *,
            _started: threading.Event = started,
            **kwargs: Any,
        ) -> subprocess.Popen[bytes]:
            del cmd
            proc = subprocess.Popen(
                child_cmd,
                stdout=kwargs.get("stdout"),
                stderr=kwargs.get("stderr"),
            )
            _started.set()
            return proc

        audio = PipeWireAudioIO(
            discovery=discovery,
            pw_record_binary="/usr/bin/pw-record",
            popen_factory=_spawn_sleep,
            flush_grace_ms=10.0,
        )
        stop_ev = threading.Event()

        def _run_capture(
            _audio: PipeWireAudioIO = audio,
            _stop: threading.Event = stop_ev,
        ) -> None:
            try:
                _audio.capture_16k(_stop, max_seconds=5.0)
            except BaseException as exc:  # pragma: no cover - asserted empty below
                stress_errors.append(exc)

        t = threading.Thread(target=_run_capture, daemon=True)
        t.start()
        assert started.wait(timeout=1.0) is True
        audio.flush()
        t.join(timeout=2.0)
        assert not t.is_alive()

    assert stress_errors == []

    # Part 2: Deterministic interleaving inside the select.select -> os.readv window via
    # TurnManager.emergency_stop() (100% reproducer for the old EBADF race).
    stream_cmd = [
        sys.executable,
        "-c",
        "import sys, time\n"
        "sys.stdout.buffer.write(b'\\x01\\x02' * 32)\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(10)\n",
    ]
    det_spawned: list[subprocess.Popen[bytes]] = []

    def _spawn_stream(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        del cmd
        proc = subprocess.Popen(
            stream_cmd,
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )
        det_spawned.append(proc)
        return proc

    audio_det = PipeWireAudioIO(
        discovery=discovery,
        pw_record_binary="/usr/bin/pw-record",
        popen_factory=_spawn_stream,
        flush_grace_ms=15.0,
    )
    tts = MockTts(chunks_per_utterance=2)
    manager = TurnManager(audio=audio_det, stt=MockStt(("never",)), tts=tts)

    real_select = select.select
    triggered = False

    def _interleaving_select(
        rlist: Any,
        wlist: Any,
        xlist: Any,
        timeout: float | None = None,
    ) -> tuple[list[Any], list[Any], list[Any]]:
        nonlocal triggered
        res = real_select(rlist, wlist, xlist, timeout)
        if res[0] and not triggered:
            triggered = True
            # Fire emergency_stop() right after select.select() returns readable and BEFORE
            # os.readv(fd, ...) executes on the capture thread.
            stopper = threading.Thread(target=manager.emergency_stop, daemon=True)
            stopper.start()
            stopper.join(timeout=1.0)
        return res

    monkeypatch.setattr(pw_mod.select, "select", _interleaving_select)

    result = manager.run_ptt_turn(max_capture_seconds=5.0, speak_response=True)
    assert triggered is True
    assert result.spoken is False
    assert result.interrupted is True
    assert tts.utterances == []
    assert len(det_spawned) == 1
    assert det_spawned[0].poll() is not None
    assert det_spawned[0].stdout is not None and det_spawned[0].stdout.closed

    fd_after = _open_fd_count()
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after == fd_before, f"FD leak detected: before={fd_before}, after={fd_after}"


def test_flush_latency_under_50ms_on_live_subprocess() -> None:
    envs: list[dict[str, str]] = []
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )

    def _dummy_sink_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        del cmd
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys, time\n"
                "while sys.stdin.buffer.read(1024):\n"
                "    time.sleep(0.01)\n",
            ],
            stdin=kwargs.get("stdin"),
            stdout=kwargs.get("stdout"),
            stderr=kwargs.get("stderr"),
        )

    audio = PipeWireAudioIO(
        discovery=discovery,
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_dummy_sink_popen,
        flush_grace_ms=15.0,
    )

    cancel_ev = threading.Event()

    def _infinite_chunks() -> Any:
        while not cancel_ev.is_set():
            yield PcmChunk(data=b"\x01\x00" * 480, sample_rate=24000, channels=1)
            time.sleep(0.01)

    player = threading.Thread(
        target=lambda: audio.play_stream(_infinite_chunks(), cancel_event=cancel_ev),
        daemon=True,
    )
    player.start()
    time.sleep(0.08)

    cancel_ev.set()
    flush_ms = audio.flush()
    player.join(timeout=1.0)

    assert not player.is_alive()
    assert flush_ms < 50.0


def test_keep_audio_false_zeros_pcm_bytearray() -> None:
    buf = bytearray(b"\x55\xaa" * 512)
    zero_bytearray(buf)
    assert len(buf) == 0

    audio = PipeWireAudioIO(keep_audio=False)
    buf2 = bytearray(b"\x12\x34" * 64)
    audio.release_buffer(buf2)
    assert len(buf2) == 0

    audio_keep = PipeWireAudioIO(keep_audio=True)
    buf3 = bytearray(b"\x12\x34" * 64)
    audio_keep.release_buffer(buf3)
    assert len(buf3) == 128
