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

# Tag Hushfin's own `pw-play` playback with a dedicated non-Music media role so WirePlumber's
# `restore-stream` rule for `media.role:Music` never initializes Hushfin's spoken reply/cues at a
# ducked background music player's volume (nor inherits lowered desktop `Notification` volumes).
PLAYBACK_MEDIA_ROLE = "Assistant"


class PipeWireError(RuntimeError):
    """Base error for PipeWire discovery or audio streaming failures."""


class TargetNodeNotFoundError(PipeWireError):
    """Raised when an explicit PipeWire input/output target node cannot be resolved."""


class AmbiguousTargetNodeError(PipeWireError):
    """Raised when a PipeWire node pattern matches multiple input or output devices."""


def zero_bytearray(buffer: bytearray) -> None:
    """Overwrite a mutable audio buffer with zeros in place before releasing it."""
    if len(buffer) > 0:
        buffer[:] = bytes(len(buffer))
    buffer.clear()


def _validate_target_node_name(name: str) -> str:
    """Validate a PipeWire target node name before passing it to `pw-record` / `pw-play`."""
    if not name:
        raise PipeWireError("Refusing empty PipeWire target node name.")
    if name in ("0", "auto"):
        raise PipeWireError(
            f"Refusing ambiguous PipeWire target node name {name!r} "
            "(would fall back to unlinked or default routing)."
        )
    if name.startswith("-"):
        raise PipeWireError(
            f"Refusing PipeWire target node name {name!r}: must not start with '-'."
        )
    if any(ch == "\x00" or ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise PipeWireError(
            f"Refusing PipeWire target node name {name!r}: contains control or whitespace chars."
        )
    return name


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


def _is_monitor_entry(entry: dict[str, Any], name: str) -> bool:
    if name.endswith(".monitor"):
        return True
    props = entry.get("properties")
    if isinstance(props, dict):
        dev_class = str(props.get("device.class", "")).strip().lower()
        if dev_class == "monitor":
            return True
    return False


def _parse_devices(
    raw_json: str,
    kind: Literal["source", "sink"],
    *,
    include_monitors: bool = True,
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
        if kind == "source" and not include_monitors and _is_monitor_entry(entry, name):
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

    def _list_kind(
        self,
        kind: Literal["source", "sink"],
        *,
        include_monitors: bool = True,
    ) -> list[AudioDevice]:
        pactl = self._resolve_pactl()
        plural = "sources" if kind == "source" else "sinks"
        cmd = [pactl, "--format=json", "list", plural]
        try:
            proc = self._runner(cmd, _pipewire_env(), self._timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise PipeWireError(f"pactl list {plural} failed: {exc}") from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise PipeWireError(f"pactl list {plural} failed (rc={proc.returncode}): {stderr}")
        return _parse_devices(proc.stdout, kind, include_monitors=include_monitors)

    def list_sources(self, *, include_monitors: bool = False) -> list[AudioDevice]:
        """List PipeWire audio sources, excluding monitor loopback sources by default."""
        return self._list_kind("source", include_monitors=include_monitors)

    def list_sinks(self) -> list[AudioDevice]:
        """List PipeWire audio output sinks."""
        return self._list_kind("sink")

    def find_input_device(self) -> AudioDevice | None:
        """Find the unique non-monitor source matching `input_pattern`; fail closed if ambiguous."""
        matches = [
            dev
            for dev in self.list_sources(include_monitors=False)
            if _matches_pattern(dev, self._input_pattern)
        ]
        if len(matches) > 1:
            names = ", ".join(d.name for d in matches)
            raise AmbiguousTargetNodeError(
                f"PipeWire input pattern {self._input_pattern!r} matched {len(matches)} sources "
                f"({names}); specify a more specific `input_node_pattern`."
            )
        return matches[0] if matches else None

    def find_output_device(self) -> AudioDevice | None:
        """Find the unique sink matching `output_pattern`; fail closed if ambiguous."""
        matches = [dev for dev in self.list_sinks() if _matches_pattern(dev, self._output_pattern)]
        if len(matches) > 1:
            names = ", ".join(d.name for d in matches)
            raise AmbiguousTargetNodeError(
                f"PipeWire output pattern {self._output_pattern!r} matched {len(matches)} sinks "
                f"({names}); specify a more specific `output_node_pattern`."
            )
        return matches[0] if matches else None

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
        self._active_capture_proc: subprocess.Popen[bytes] | None = None
        self._flush_event = threading.Event()
        self._flush_seq: int = 0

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
        _validate_target_node_name(device.name)
        return device

    def _require_output_node(self) -> AudioDevice:
        device = self._discovery.find_output_device()
        if device is None:
            raise TargetNodeNotFoundError(
                "Refusing to play audio: target PipeWire output node was not found "
                "(fail-closed; never falling back to system default sink)."
            )
        _validate_target_node_name(device.name)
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
        if stop_event.is_set():
            return bytearray()

        with self._lock:
            start_flush_seq = self._flush_seq

        cmd = [
            pw_record,
            f"--target={input_dev.name}",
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
            stderr=subprocess.DEVNULL,
            env=_pipewire_env(),
        )
        with self._lock:
            aborted_early = self._flush_seq != start_flush_seq or stop_event.is_set()
            if not aborted_early:
                self._active_capture_proc = proc

        if aborted_early:
            self._terminate_process(proc)
            return bytearray()

        pcm = bytearray()
        read_buf = bytearray(4096)
        deadline = time.monotonic() + max(0.05, max_seconds)
        try:
            stdout = proc.stdout
            if stdout is None:
                raise PipeWireError("pw-record did not expose stdout pipe.")
            fd = stdout.fileno()
            while (
                not stop_event.is_set()
                and self._flush_seq == start_flush_seq
                and time.monotonic() < deadline
            ):
                ready, _, _ = select.select([fd], [], [], 0.02)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                if stop_event.is_set() or self._flush_seq != start_flush_seq:
                    break
                nbytes = os.readv(fd, [read_buf])
                if nbytes <= 0:
                    break
                with memoryview(read_buf) as view:
                    pcm.extend(view[:nbytes])
        except Exception:
            if not self._keep_audio:
                zero_bytearray(pcm)
            raise
        finally:
            with self._lock:
                if self._active_capture_proc is proc:
                    self._active_capture_proc = None
            self._terminate_process(proc)
            if not self._keep_audio:
                zero_bytearray(read_buf)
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

        with self._lock:
            self._flush_event.clear()
            start_flush_seq = self._flush_seq

        proc: subprocess.Popen[bytes] | None = None
        current_rate: int | None = None
        completed_normally = False

        def _is_cancelled() -> bool:
            return (
                self._flush_event.is_set()
                or self._flush_seq != start_flush_seq
                or (cancel_event is not None and cancel_event.is_set())
            )

        try:
            for chunk in chunks:
                if _is_cancelled():
                    break
                if not chunk.data:
                    continue
                if proc is None or current_rate != chunk.sample_rate:
                    if proc is not None:
                        with self._lock:
                            if self._active_play_proc is proc:
                                self._active_play_proc = None
                        self._close_and_wait_normal(proc)
                        proc = None
                    current_rate = chunk.sample_rate
                    cmd = [
                        pw_play,
                        f"--target={output_dev.name}",
                        "--media-role",
                        PLAYBACK_MEDIA_ROLE,
                        "--rate",
                        str(current_rate),
                        "--channels",
                        str(chunk.channels),
                        "--format",
                        "s16",
                        "-",
                    ]
                    spawned = self._popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=_pipewire_env(),
                    )
                    with self._lock:
                        if _is_cancelled():
                            aborted_early = True
                        else:
                            self._active_play_proc = spawned
                            aborted_early = False
                    if aborted_early:
                        self._terminate_process(spawned)
                        break
                    proc = spawned

                if proc.stdin is None:
                    raise PipeWireError("pw-play did not expose stdin pipe.")

                # Write in small ~20 ms slices so barge-in aborts promptly mid-chunk.
                slice_bytes = max(320, int(current_rate * chunk.channels * 2 * 0.02))
                view = memoryview(chunk.data)
                offset = 0
                while offset < len(view):
                    if _is_cancelled():
                        break
                    end = min(offset + slice_bytes, len(view))
                    try:
                        proc.stdin.write(view[offset:end])
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError, RuntimeError):
                        break
                    offset = end

            if proc is not None:
                if _is_cancelled():
                    self._terminate_process(proc)
                else:
                    self._close_and_wait_normal(proc)
            completed_normally = True
        finally:
            with self._lock:
                if proc is not None and self._active_play_proc is proc:
                    self._active_play_proc = None
            if proc is not None and not completed_normally:
                self._terminate_process(proc)

        return (time.perf_counter() - start_time) * 1000.0

    def flush(self) -> float:
        """Immediately halt active `pw-play` and `pw-record` processes and return latency in ms."""
        t0 = time.perf_counter()
        with self._lock:
            self._flush_seq += 1
            self._flush_event.set()
            play_proc = self._active_play_proc
            self._active_play_proc = None
            cap_proc = self._active_capture_proc
            self._active_capture_proc = None
        if play_proc is not None:
            self._terminate_process(play_proc, close_pipes=False)
        if cap_proc is not None:
            self._terminate_process(cap_proc, close_pipes=False)
        return (time.perf_counter() - t0) * 1000.0

    def release_buffer(self, buffer: bytearray) -> None:
        """Zero out captured PCM buffers in memory when `keep_audio` is False."""
        if not self._keep_audio:
            zero_bytearray(buffer)

    def _close_and_wait_normal(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except (OSError, ValueError, RuntimeError):
                    pass
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._terminate_process(proc)
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError, RuntimeError):
                        pass

    def _terminate_process(
        self,
        proc: subprocess.Popen[bytes],
        *,
        close_pipes: bool = True,
    ) -> None:
        # Terminate/kill the subprocess BEFORE closing pipes so concurrent stdin writes
        # on another thread cannot raise ValueError/RuntimeError before SIGTERM is sent.
        # Cross-thread callers (such as `flush()`) pass `close_pipes=False` so parent pipe
        # FD closure stays exclusively in the owning thread's `finally:` block.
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
        if close_pipes:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError, RuntimeError):
                        pass
