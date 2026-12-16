"""Text-to-Speech providers: `LocalOnnxTts` (piper-tts), `SynthToneTts`, and `MockTts`."""

from __future__ import annotations

import importlib
import importlib.util
import math
import re
import struct
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from hushfin.interfaces import PcmChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def is_local_tts_available() -> bool:
    """Return True if optional `[local-tts]` (`piper_tts` or `piper`) is importable."""
    return (
        importlib.util.find_spec("piper_tts") is not None
        or importlib.util.find_spec("piper") is not None
    )


def split_sentences(text: str) -> list[str]:
    """Split text into concise sentence segments for low-TTFA streaming synthesis."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts if parts else [cleaned]


class LocalOnnxTts:
    """CPU ONNX Text-to-Speech wrapper around `piper-tts` with sentence-level streaming."""

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        config_path: Path | str | None = None,
        sample_rate: int = 22050,
    ) -> None:
        self._model_path = Path(model_path).expanduser() if model_path is not None else None
        self._config_path = Path(config_path).expanduser() if config_path is not None else None
        self._sample_rate = sample_rate
        self._voice: Any | None = None

    @property
    def name(self) -> str:
        return "piper-onnx"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _import_piper(self) -> Any:
        for mod_name in ("piper_tts", "piper"):
            try:
                return importlib.import_module(mod_name)
            except ImportError:
                continue
        raise ImportError(
            "Local ONNX TTS requires the optional `[local-tts]` dependencies "
            "(`piper-tts`, `onnxruntime`, `numpy`). Install with: "
            "pip install 'hushfin[local-tts]'"
        )

    def _ensure_loaded(self) -> Any:
        piper_mod = self._import_piper()
        if self._voice is None:
            if self._model_path is None:
                raise ValueError(
                    "LocalOnnxTts requires an ONNX voice `model_path` "
                    "(e.g. en_US-lessac-medium.onnx)."
                )
            if not self._model_path.exists():
                raise FileNotFoundError(f"Piper ONNX voice model not found: {self._model_path}")
            self._voice = piper_mod.PiperVoice.load(
                self._model_path,
                config_path=self._config_path,
                use_cuda=False,
            )
            cfg = getattr(self._voice, "config", None)
            sr = getattr(cfg, "sample_rate", None)
            if isinstance(sr, int) and sr > 0:
                self._sample_rate = sr
        return self._voice

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        """Yield sentence-chunked s16le PCM audio, aborting promptly when `cancel_event` is set."""
        sentences = split_sentences(text)
        if not sentences:
            return
        voice = self._ensure_loaded()
        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            try:
                audio_iter = voice.synthesize(sentence)
            except TypeError:
                # Graceful compatibility fallback for older piper-tts 1.2.x stream API.
                stream_raw = getattr(voice, "synthesize_stream_raw", None)
                if stream_raw is None:
                    raise
                for raw_bytes in stream_raw(sentence):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    yield PcmChunk(
                        data=bytes(raw_bytes),
                        sample_rate=self._sample_rate,
                        channels=1,
                        sample_width=2,
                        text_segment=sentence,
                    )
                continue

            for audio_chunk in audio_iter:
                if cancel_event is not None and cancel_event.is_set():
                    return
                pcm_bytes = bytes(audio_chunk.audio_int16_bytes)
                chunk_rate = int(getattr(audio_chunk, "sample_rate", self._sample_rate))
                chunk_channels = int(getattr(audio_chunk, "sample_channels", 1))
                yield PcmChunk(
                    data=pcm_bytes,
                    sample_rate=chunk_rate,
                    channels=chunk_channels,
                    sample_width=2,
                    text_segment=sentence,
                )


class SynthToneTts:
    """Zero-dependency pure-Python 24 kHz s16le mono chime/tone synthesizer.

    Ideal for deterministic PipeWire playback verification and `< 50 ms` barge-in benchmarks
    without downloading large neural TTS weights.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        frequency_hz: float = 440.0,
        amplitude: float = 0.08,
        duration_ms: float = 400.0,
        chunk_ms: float = 20.0,
    ) -> None:
        self._sample_rate = max(8000, int(sample_rate))
        self._frequency_hz = max(80.0, float(frequency_hz))
        self._amplitude = max(0.0, min(0.5, float(amplitude)))
        self._duration_ms = max(20.0, float(duration_ms))
        self._chunk_ms = max(5.0, float(chunk_ms))

    @property
    def name(self) -> str:
        return "synth-tone"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        """Yield smooth sine-tone s16le mono PCM frames at 24 kHz with cooperative cancellation."""
        if not text.strip():
            return

        total_samples = max(1, int(self._sample_rate * (self._duration_ms / 1000.0)))
        chunk_samples = max(1, int(self._sample_rate * (self._chunk_ms / 1000.0)))
        fade_samples = min(total_samples // 10, max(1, int(self._sample_rate * 0.015)))
        peak = int(32767 * self._amplitude)
        two_pi_f = 2.0 * math.pi * self._frequency_hz

        sample_idx = 0
        while sample_idx < total_samples:
            if cancel_event is not None and cancel_event.is_set():
                return
            end_idx = min(sample_idx + chunk_samples, total_samples)
            frame_values: list[int] = []
            for i in range(sample_idx, end_idx):
                env = 1.0
                if i < fade_samples:
                    env = i / fade_samples
                elif i >= total_samples - fade_samples:
                    env = (total_samples - 1 - i) / fade_samples
                val = int(peak * env * math.sin(two_pi_f * (i / self._sample_rate)))
                frame_values.append(max(-32768, min(32767, val)))

            pcm_bytes = struct.pack(f"<{len(frame_values)}h", *frame_values)
            yield PcmChunk(
                data=pcm_bytes,
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
                text_segment=text if sample_idx == 0 else "",
            )
            sample_idx = end_idx


class MockTts:
    """Deterministic offline TTS provider for unit tests and dry-run pipelines."""

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        chunks_per_utterance: int = 4,
        chunk_bytes: int = 960,
        chunk_delay_ms: float = 0.0,
    ) -> None:
        self._sample_rate = sample_rate
        self._chunks_per_utterance = max(1, chunks_per_utterance)
        self._chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        self._chunk_delay_s = max(0.0, chunk_delay_ms / 1000.0)
        self.utterances: list[str] = []

    @property
    def name(self) -> str:
        return "mock-tts"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        self.utterances.append(text)
        for idx in range(self._chunks_per_utterance):
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._chunk_delay_s > 0.0 and cancel_event is not None:
                if cancel_event.wait(self._chunk_delay_s):
                    return
            yield PcmChunk(
                data=bytes(self._chunk_bytes),
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
                text_segment=text if idx == 0 else "",
            )
