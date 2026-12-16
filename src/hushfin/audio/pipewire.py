"""Non-mutating PipeWire discovery and fail-closed target-node audio I/O."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Literal

from hushfin.interfaces import AudioDevice, AudioHealth, PcmChunk


class PipeWireError(RuntimeError):
    """Base error for PipeWire discovery or audio streaming failures."""


class TargetNodeNotFoundError(PipeWireError):
    """Raised when an explicit PipeWire input/output target node cannot be resolved."""


def zero_bytearray(buffer: bytearray) -> None:
    """Overwrite a mutable audio buffer with zeros in place before releasing it."""
    if len(buffer) > 0:
        buffer[:] = bytes(len(buffer))
    buffer.clear()


CommandRunner = Callable[[list[str], dict[str, str], float], subprocess.CompletedProcess[str]]
ProcessFactory = Callable[..., subprocess.Popen[bytes]]


def _default_run_command(
    args: list[str],
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def _pipewire_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    return env


def _parse_devices(
    raw_json: str,
    kind: Literal["source", "sink"],
) -> list[AudioDevice]:
    try:
        parsed: Any = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise PipeWireError(f"Failed to parse pactl JSON for {kind}s: {exc}") from exc
    if not isinstance(parsed, list):
        raise PipeWireError(f"Unexpected pactl JSON shape for {kind}s: expected list.")

    devices: list[AudioDevice] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        index_raw = entry.get("index", -1)
        index = int(index_raw) if isinstance(index_raw, int) else -1
        description = str(entry.get("description", name))
        mute = bool(entry.get("mute", False))
        state = str(entry.get("state", "UNKNOWN"))
        devices.append(
            AudioDevice(
                index=index,
                name=name,
                description=description,
                kind=kind,
                mute=mute,
                state=state,
            )
        )
    return devices


def _matches_pattern(device: AudioDevice, pattern: str) -> bool:
    needle = pattern.strip().lower()
    if not needle:
        return False
    return needle in device.name.lower() or needle in device.description.lower()


class PipeWireDiscovery:
    """Read-only PipeWire device discovery using `pactl --format=json` with `LC_ALL=C`."""

    def __init__(
        self,
        *,
        input_pattern: str = "Logitech_H570e",
        output_pattern: str = "Logitech_H570e",
        pactl_binary: str | None = None,
        runner: CommandRunner | None = None,
        timeout: float = 5.0,
    ) -> None:
        self._input_pattern = input_pattern
        self._output_pattern = output_pattern
        self._pactl_binary = pactl_binary
        self._runner = runner if runner is not None else _default_run_command
        self._timeout = timeout

    def _resolve_pactl(self) -> str:
        if self._pactl_binary:
            return self._pactl_binary
        found = shutil.which("pactl")
        if not found:
            raise PipeWireError("`pactl` binary not found in PATH.")
        return found

    def _list_kind(self, kind: Literal["source", "sink"]) -> list[AudioDevice]:
        pactl = self._resolve_pactl()
        plural = "sources" if kind == "source" else "sinks"
        cmd = [pactl, "--format=json", "list", plural]
        proc = self._runner(cmd, _pipewire_env(), self._timeout)
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise PipeWireError(f"pactl list {plural} failed (rc={proc.returncode}): {stderr}")
        return _parse_devices(proc.stdout, kind)

    def list_sources(self, *, include_monitors: bool = False) -> list[AudioDevice]:
        """List PipeWire audio sources, excluding `.monitor` loopback sources by default."""
        sources = self._list_kind("source")
        if include_monitors:
            return sources
        return [dev for dev in sources if not dev.name.endswith(".monitor")]

    def list_sinks(self) -> list[AudioDevice]:
        """List PipeWire audio output sinks."""
        return self._list_kind("sink")

    def find_input_device(self) -> AudioDevice | None:
        """Find the first non-monitor source matching `input_pattern`."""
        for dev in self.list_sources(include_monitors=False):
            if _matches_pattern(dev, self._input_pattern):
                return dev
        return None

    def find_output_device(self) -> AudioDevice | None:
        """Find the first sink matching `output_pattern`."""
        for dev in self.list_sinks():
            if _matches_pattern(dev, self._output_pattern):
                return dev
        return None

    def check_health(self) -> AudioHealth:
        """Inspect target input/output nodes without altering any PipeWire state."""
        warnings: list[str] = []
        errors: list[str] = []
        input_dev: AudioDevice | None = None
        output_dev: AudioDevice | None = None

        try:
            input_dev = self.find_input_device()
            if input_dev is None:
                errors.append(
                    f"No non-monitor PipeWire input source matched pattern {self._input_pattern!r}."
                )
            elif input_dev.mute:
                warnings.append(
                    f"Matched input source '{input_dev.name}' (index {input_dev.index}) is "
                    "currently MUTED. Unmute it manually before live voice capture."
                )
        except PipeWireError as exc:
            errors.append(str(exc))

        try:
            output_dev = self.find_output_device()
            if output_dev is None:
                errors.append(
                    f"No PipeWire output sink matched pattern {self._output_pattern!r}."
                )
            elif output_dev.mute:
                warnings.append(
                    f"Matched output sink '{output_dev.name}' (index {output_dev.index}) is "
                    "currently MUTED."
                )
        except PipeWireError as exc:
            errors.append(str(exc))

        return AudioHealth(
            ok=(input_dev is not None and output_dev is not None and not errors),
            input_device=input_dev,
            output_device=output_dev,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )


class PipeWireAudioIO:
    """Fail-closed PipeWire `pw-record` and `pw-play` I/O bound to explicit target nodes."""

    def __init__(
        self,
        *,
        discovery: PipeWireDiscovery | None = None,
        input_pattern: str = "Logitech_H570e",
        output_pattern: str = "Logitech_H570e",
        keep_audio: bool = False,
        pw_record_binary: str | None = None,
        pw_play_binary: str | None = None,
        popen_factory: ProcessFactory | None = None,
        flush_grace_ms: float = 15.0,
    ) -> None:
        self._discovery = (
            discovery
            if discovery is not None
            else PipeWireDiscovery(
                input_pattern=input_pattern,
                output_pattern=output_pattern,
            )
        )
        self._keep_audio = keep_audio
        self._pw_record_binary = pw_record_binary
        self._pw_play_binary = pw_play_binary
        self._popen: ProcessFactory = (
            popen_factory if popen_factory is not None else subprocess.Popen
        )
        self._flush_grace_s = max(0.005, flush_grace_ms / 1000.0)
        self._lock = threading.Lock()
        self._active_play_proc: subprocess.Popen[bytes] | None = None
        self._flush_event = threading.Event()

    @property
    def keep_audio(self) -> bool:
        return self._keep_audio

    def _resolve_binary(self, configured: str | None, name: str) -> str:
        if configured:
            return configured
        found = shutil.which(name)
        if not found:
            raise PipeWireError(f"`{name}` binary not found in PATH.")
        return found

    def target_nodes(self) -> tuple[str | None, str | None]:
        """Return resolved (input_node_name, output_node_name) without modifying PipeWire."""
        health = self._discovery.check_health()
        in_name = health.input_device.name if health.input_device else None
        out_name = health.output_device.name if health.output_device else None
        return in_name, out_name

    def check_health(self) -> AudioHealth:
        """Return non-mutating PipeWire discovery health."""
        return self._discovery.check_health()

    def _require_input_node(self) -> AudioDevice:
        device = self._discovery.find_input_device()
        if device is None:
            raise TargetNodeNotFoundError(
                "Refusing to capture audio: target PipeWire input node was not found "
                "(fail-closed; never falling back to system default source)."
            )
        return device

    def _require_output_node(self) -> AudioDevice:
        device = self._discovery.find_output_device()
        if device is None:
            raise TargetNodeNotFoundError(
                "Refusing to play audio: target PipeWire output node was not found "
                "(fail-closed; never falling back to system default sink)."
            )
        return device

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 30.0,
    ) -> bytearray:
        """Capture 16 kHz mono s16le PCM from the matched input node until stop_event."""
        input_dev = self._require_input_node()
        pw_record = self._resolve_binary(self._pw_record_binary, "pw-record")
        cmd = [
            pw_record,
            "--target",
            input_dev.name,
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ]
        proc = self._popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_pipewire_env(),
        )
        pcm = bytearray()
        deadline = time.monotonic() + max(0.05, max_seconds)
        try:
            stdout = proc.stdout
            if stdout is None:
                raise PipeWireError("pw-record did not expose stdout pipe.")
            fd = stdout.fileno()
            while not stop_event.is_set() and time.monotonic() < deadline:
                ready, _, _ = select.select([fd], [], [], 0.02)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                pcm.extend(chunk)
        except Exception:
            if not self._keep_audio:
                zero_bytearray(pcm)
            raise
        finally:
            self._terminate_process(proc)
        return pcm

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        """Play mono s16le PCM chunks to the matched output node, aborting on cancel or flush."""
        output_dev = self._require_output_node()
        pw_play = self._resolve_binary(self._pw_play_binary, "pw-play")
        start_time = time.perf_counter()

        self._flush_event.clear()
        proc: subprocess.Popen[bytes] | None = None
        current_rate: int | None = None

        try:
            for chunk in chunks:
                if self._flush_event.is_set() or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    break
                if not chunk.data:
                    continue
                if proc is None or current_rate != chunk.sample_rate:
                    if proc is not None:
                        self._close_and_wait_normal(proc)
                    current_rate = chunk.sample_rate
                    cmd = [
                        pw_play,
                        "--target",
                        output_dev.name,
                        "--rate",
                        str(current_rate),
                        "--channels",
                        str(chunk.channels),
                        "--format",
                        "s16",
                        "-",
                    ]
                    proc = self._popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        env=_pipewire_env(),
                    )
                    with self._lock:
                        self._active_play_proc = proc

                if proc.stdin is None:
                    raise PipeWireError("pw-play did not expose stdin pipe.")

                # Write in small ~20 ms slices so barge-in aborts promptly mid-chunk.
                slice_bytes = max(320, int(current_rate * chunk.channels * 2 * 0.02))
                view = memoryview(chunk.data)
                offset = 0
                while offset < len(view):
                    if self._flush_event.is_set() or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        break
                    end = min(offset + slice_bytes, len(view))
                    try:
                        proc.stdin.write(view[offset:end])
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        break
                    offset = end

            if proc is not None:
                if self._flush_event.is_set() or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    self._terminate_process(proc)
                else:
                    self._close_and_wait_normal(proc)
        finally:
            with self._lock:
                if self._active_play_proc is proc:
                    self._active_play_proc = None

        return (time.perf_counter() - start_time) * 1000.0

    def flush(self) -> float:
        """Immediately halt active `pw-play` playback and return elapsed latency in ms."""
        t0 = time.perf_counter()
        self._flush_event.set()
        with self._lock:
            proc = self._active_play_proc
            self._active_play_proc = None
        if proc is not None:
            self._terminate_process(proc)
        return (time.perf_counter() - t0) * 1000.0

    def release_buffer(self, buffer: bytearray) -> None:
        """Zero out captured PCM buffers in memory when `keep_audio` is False."""
        if not self._keep_audio:
            zero_bytearray(buffer)

    def _close_and_wait_normal(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._terminate_process(proc)

    def _terminate_process(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=self._flush_grace_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
