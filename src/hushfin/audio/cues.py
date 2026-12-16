"""Pure-stdlib 24 kHz mono s16le PCM audio cues for Hushfin daemon state feedback."""

from __future__ import annotations

import math
import struct
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from hushfin.audio.pipewire import PipeWireError
from hushfin.interfaces import AudioIO, PcmChunk

CUE_SAMPLE_RATE = 24000

CueName = Literal[
    "nexus_start",
    "dictate_start",
    "send_done",
    "cancel",
    "mic_muted",
    "error",
]

VALID_CUES: frozenset[str] = frozenset(
    {
        "nexus_start",
        "dictate_start",
        "send_done",
        "cancel",
        "mic_muted",
        "error",
    }
)


@dataclass(frozen=True, slots=True)
class _ToneSegment:
    """Single tone or silence segment in a synthesized audio cue."""

    frequency_hz: float
    duration_ms: float
    amplitude: float = 0.14
    fade_ms: float = 8.0


# Distinct, crisp, non-intrusive 60–180 ms cues at 24 kHz mono s16le.
_CUE_RECIPES: dict[CueName, tuple[_ToneSegment, ...]] = {
    # Gentle rising two-note chime (C5 -> E5, 130 ms)
    "nexus_start": (
        _ToneSegment(frequency_hz=523.25, duration_ms=60.0, amplitude=0.14, fade_ms=8.0),
        _ToneSegment(frequency_hz=0.0, duration_ms=10.0, amplitude=0.0, fade_ms=0.0),
        _ToneSegment(frequency_hz=659.25, duration_ms=60.0, amplitude=0.14, fade_ms=8.0),
    ),
    # Higher crisp two-note chime (G5 -> C6, 110 ms), clearly distinct from nexus_start
    "dictate_start": (
        _ToneSegment(frequency_hz=783.99, duration_ms=50.0, amplitude=0.14, fade_ms=6.0),
        _ToneSegment(frequency_hz=0.0, duration_ms=10.0, amplitude=0.0, fade_ms=0.0),
        _ToneSegment(frequency_hz=1046.50, duration_ms=50.0, amplitude=0.14, fade_ms=6.0),
    ),
    # Short confirming pulse (740 Hz, 80 ms)
    "send_done": (
        _ToneSegment(frequency_hz=740.0, duration_ms=80.0, amplitude=0.13, fade_ms=10.0),
    ),
    # Short descending low tone (440 Hz -> 293.66 Hz, 130 ms)
    "cancel": (
        _ToneSegment(frequency_hz=440.0, duration_ms=55.0, amplitude=0.14, fade_ms=8.0),
        _ToneSegment(frequency_hz=0.0, duration_ms=10.0, amplitude=0.0, fade_ms=0.0),
        _ToneSegment(frequency_hz=293.66, duration_ms=65.0, amplitude=0.14, fade_ms=10.0),
    ),
    # Distinct short double-beep warning for muted microphone (350 Hz x 2, 145 ms)
    "mic_muted": (
        _ToneSegment(frequency_hz=350.0, duration_ms=55.0, amplitude=0.16, fade_ms=6.0),
        _ToneSegment(frequency_hz=0.0, duration_ms=35.0, amplitude=0.0, fade_ms=0.0),
        _ToneSegment(frequency_hz=350.0, duration_ms=55.0, amplitude=0.16, fade_ms=6.0),
    ),
    # Distinct short double-beep warning for errors (260 Hz x 2, 155 ms)
    "error": (
        _ToneSegment(frequency_hz=260.0, duration_ms=60.0, amplitude=0.16, fade_ms=6.0),
        _ToneSegment(frequency_hz=0.0, duration_ms=35.0, amplitude=0.0, fade_ms=0.0),
        _ToneSegment(frequency_hz=260.0, duration_ms=60.0, amplitude=0.16, fade_ms=6.0),
    ),
}


def _render_segment(segment: _ToneSegment, sample_rate: int) -> bytes:
    sample_count = max(1, int(round(sample_rate * (segment.duration_ms / 1000.0))))
    if segment.frequency_hz <= 0.0 or segment.amplitude <= 0.0:
        return bytes(sample_count * 2)

    peak = int(32767 * max(0.0, min(0.5, segment.amplitude)))
    fade_samples = min(
        sample_count // 2,
        max(1, int(round(sample_rate * (segment.fade_ms / 1000.0)))),
    )
    two_pi_f = 2.0 * math.pi * segment.frequency_hz
    samples: list[int] = []
    for idx in range(sample_count):
        env = 1.0
        if idx < fade_samples:
            env = 0.5 * (1.0 - math.cos(math.pi * idx / fade_samples))
        elif idx >= sample_count - fade_samples:
            rem = sample_count - 1 - idx
            env = 0.5 * (1.0 - math.cos(math.pi * rem / fade_samples))
        val = int(round(peak * env * math.sin(two_pi_f * (idx / sample_rate))))
        samples.append(max(-32768, min(32767, val)))
    return struct.pack(f"<{len(samples)}h", *samples)


@lru_cache(maxsize=16)
def synthesize_cue_pcm(cue: CueName, *, sample_rate: int = CUE_SAMPLE_RATE) -> bytes:
    """Synthesize a cached 24 kHz mono s16le PCM cue in pure Python."""
    if cue not in _CUE_RECIPES:
        raise ValueError(f"Unknown audio cue {cue!r}; expected one of {sorted(VALID_CUES)}.")
    rate = max(8000, int(sample_rate))
    return b"".join(_render_segment(seg, rate) for seg in _CUE_RECIPES[cue])


def cue_duration_ms(cue: CueName, *, sample_rate: int = CUE_SAMPLE_RATE) -> float:
    """Return the exact duration of a synthesized cue in milliseconds."""
    pcm = synthesize_cue_pcm(cue, sample_rate=sample_rate)
    samples = len(pcm) // 2
    return (samples / max(8000, int(sample_rate))) * 1000.0


def cue_chunks(
    cue: CueName,
    *,
    sample_rate: int = CUE_SAMPLE_RATE,
    chunk_ms: float = 20.0,
) -> Iterator[PcmChunk]:
    """Yield s16le mono PCM chunks for the named cue."""
    pcm = synthesize_cue_pcm(cue, sample_rate=sample_rate)
    rate = max(8000, int(sample_rate))
    chunk_samples = max(1, int(rate * (max(5.0, float(chunk_ms)) / 1000.0)))
    chunk_bytes = chunk_samples * 2
    for offset in range(0, len(pcm), chunk_bytes):
        yield PcmChunk(
            data=pcm[offset : offset + chunk_bytes],
            sample_rate=rate,
            channels=1,
            sample_width=2,
            text_segment=cue if offset == 0 else "",
        )


class CuePlayer:
    """Non-blocking, fail-safe audio cue player backed by an `AudioIO` instance."""

    def __init__(
        self,
        audio: AudioIO | None,
        *,
        enabled: bool = True,
        sample_rate: int = CUE_SAMPLE_RATE,
    ) -> None:
        self._audio = audio
        self._enabled = bool(enabled)
        self._sample_rate = max(8000, int(sample_rate))
        self._lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._active_thread: threading.Thread | None = None
        self.played_cues: deque[CueName] = deque(maxlen=256)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def cancel(self) -> None:
        """Cancel any currently playing cue promptly."""
        with self._lock:
            if self._active_cancel is not None:
                self._active_cancel.set()

    def wait_idle(self, timeout: float = 0.25) -> None:
        """Wait briefly for any in-flight non-blocking cue thread to finish."""
        with self._lock:
            thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, timeout))

    def _play_sync(self, cue: CueName, cancel_event: threading.Event) -> bool:
        audio = self._audio
        if audio is None or cancel_event.is_set():
            return False
        with self._play_lock:
            if cancel_event.is_set():
                return False
            try:
                audio.play_stream(
                    cue_chunks(cue, sample_rate=self._sample_rate),
                    cancel_event=cancel_event,
                )
            except (PipeWireError, OSError, RuntimeError, ValueError):
                return False
            return True

    def play(
        self,
        cue: CueName,
        *,
        blocking: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Play a named cue if enabled; never raises if audio playback is unavailable."""
        if cue not in _CUE_RECIPES:
            raise ValueError(f"Unknown audio cue {cue!r}; expected one of {sorted(VALID_CUES)}.")
        if not self._enabled or self._audio is None:
            return False

        # Ensure cue PCM is synthesized and validated upfront.
        synthesize_cue_pcm(cue, sample_rate=self._sample_rate)

        local_cancel = cancel_event if cancel_event is not None else threading.Event()
        with self._lock:
            self.played_cues.append(cue)
            prev_cancel = self._active_cancel
            self._active_cancel = local_cancel
        if prev_cancel is not None and prev_cancel is not local_cancel:
            prev_cancel.set()

        if blocking:
            return self._play_sync(cue, local_cancel)

        def _worker() -> None:
            try:
                self._play_sync(cue, local_cancel)
            finally:
                with self._lock:
                    if self._active_cancel is local_cancel:
                        self._active_cancel = None

        thread = threading.Thread(target=_worker, name=f"hushfin-cue-{cue}", daemon=True)
        with self._lock:
            self._active_thread = thread
        thread.start()
        return True
