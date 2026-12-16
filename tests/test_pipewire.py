"""Tests for PipeWire discovery, fail-closed node targeting, flush latency, and PCM zeroing."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from hushfin.audio.pipewire import (
    PipeWireAudioIO,
    PipeWireDiscovery,
    TargetNodeNotFoundError,
    zero_bytearray,
)
from hushfin.interfaces import PcmChunk

_SAMPLE_SOURCES = [
    {
        "index": 51,
        "name": "alsa_output.usb-Studio_Interface-00.analog-stereo.monitor",
        "description": "Monitor of Studio Interface",
        "mute": False,
        "state": "RUNNING",
    },
    {
        "index": 52,
        "name": "alsa_input.usb-Studio_Interface-00.analog-stereo",
        "description": "Studio Interface Mic",
        "mute": False,
        "state": "SUSPENDED",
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
    },
    {
        "index": 54,
        "name": "alsa_input.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "description": "Logitech H570e Stereo",
        "mute": True,
        "state": "RUNNING",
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
    discovery = PipeWireDiscovery(
        input_pattern="Logitech_H570e",
        output_pattern="Logitech_H570e",
        pactl_binary="/usr/bin/pactl",
        runner=_make_pactl_runner(_SAMPLE_SOURCES, _SAMPLE_SINKS, envs),
    )

    non_monitor_sources = discovery.list_sources(include_monitors=False)
    assert all(not src.name.endswith(".monitor") for src in non_monitor_sources)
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


def test_subprocess_args_bind_explicit_target_nodes() -> None:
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
        "--target",
        "alsa_input.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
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
        "--target",
        "alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo_00000000-00.analog-stereo",
        "--rate",
        "24000",
        "--channels",
        "1",
        "--format",
        "s16",
        "-",
    ]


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
