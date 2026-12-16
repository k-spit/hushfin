"""Speech-to-Text providers: lazy CPU `onnx-asr` wrapper and deterministic `MockStt`."""

from __future__ import annotations

import importlib
import importlib.util
import time
from collections.abc import Sequence
from typing import Any

from hushfin.interfaces import LanguageCode, Transcript

# Friendly Hushfin aliases mapped to upstream `onnx-asr` model IDs.
# Note: `canary:180m-flash` currently maps to `nemo-canary-1b-v2` (~1B params),
# which is the upstream EN/DE Canary model exposed by `onnx-asr`.
STT_MODEL_ALIASES: dict[str, str] = {
    "parakeet:v3": "nemo-parakeet-tdt-0.6b-v3",
    "canary:180m-flash": "nemo-canary-1b-v2",
}


def is_local_stt_available() -> bool:
    """Return True if optional `[local-stt]` packages are importable."""
    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("onnx_asr", "onnxruntime", "huggingface_hub", "numpy")
    )


def resolve_stt_model_name(model: str, language: LanguageCode = "en") -> str:
    """Map friendly Hushfin model aliases to upstream `onnx-asr` model identifiers."""
    if model in STT_MODEL_ALIASES:
        return STT_MODEL_ALIASES[model]
    if model == "auto":
        return STT_MODEL_ALIASES["canary:180m-flash" if language == "de" else "parakeet:v3"]
    return model


class OnnxAsrStt:
    """CPU-only ONNX ASR provider wrapping `onnx-asr` with lazy initialization.

    Supports `parakeet:v3` (`nemo-parakeet-tdt-0.6b-v3`, English) and
    `canary:180m-flash` (currently aliased to `nemo-canary-1b-v2`, EN/DE)
    strictly on CPU without touching GPU VRAM.
    """

    def __init__(
        self,
        *,
        model: str = "parakeet:v3",
        quantization: str | None = None,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        self._requested_model = model
        self._resolved_model = resolve_stt_model_name(model)
        self._quantization = quantization
        self._providers = tuple(providers)
        self._adapters: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "onnx-asr"

    @property
    def model(self) -> str:
        return self._requested_model

    @property
    def resolved_model(self) -> str:
        return self._resolved_model

    def preload(self, *, language: LanguageCode = "en") -> str:
        """Eagerly load the ONNX ASR model into CPU memory and return the resolved model ID."""
        _adapter, _np, model_id = self._ensure_loaded(language)
        return model_id

    def _ensure_loaded(self, language: LanguageCode) -> tuple[Any, Any, str]:
        try:
            onnx_asr = importlib.import_module("onnx_asr")
            numpy = importlib.import_module("numpy")
        except ImportError as exc:
            raise ImportError(
                "Local ONNX STT requires the optional `[local-stt]` dependencies "
                "(`onnx-asr`, `onnxruntime`, `huggingface-hub`, `numpy`). Install with: "
                "pip install 'hushfin[local-stt]'"
            ) from exc

        model_id = resolve_stt_model_name(self._requested_model, language)
        self._resolved_model = model_id
        adapter = self._adapters.get(model_id)
        if adapter is None:
            load_kwargs: dict[str, Any] = {"providers": list(self._providers)}
            if self._quantization:
                load_kwargs["quantization"] = self._quantization
            adapter = onnx_asr.load_model(model_id, **load_kwargs)
            self._adapters[model_id] = adapter
        return adapter, numpy, model_id

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        """Transcribe raw mono s16le PCM bytes on CPU via `onnx-asr`."""
        t0 = time.perf_counter()
        adapter, np, model_id = self._ensure_loaded(language)

        # Align odd-length PCM buffers down to an even 16-bit sample boundary.
        aligned_len = len(pcm_s16le) & ~1
        if aligned_len < 2:
            return Transcript(
                text="",
                language=language,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=self.name,
                model=model_id,
            )

        with memoryview(pcm_s16le) as full_view:
            samples_i16 = np.frombuffer(full_view[:aligned_len], dtype=np.int16)
            waveform = samples_i16.astype(np.float32)
            waveform /= 32768.0
            del samples_i16

        try:
            kwargs: dict[str, Any] = {"sample_rate": sample_rate}
            if language in ("en", "de"):
                kwargs["language"] = language

            result = adapter.recognize(waveform, **kwargs)
        finally:
            waveform.fill(0.0)

        if isinstance(result, str):
            text = result.strip()
        elif isinstance(result, list):
            text = " ".join(str(item).strip() for item in result if str(item).strip())
        else:
            text = str(result).strip()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Transcript(
            text=text,
            language=language,
            latency_ms=elapsed_ms,
            provider=self.name,
            model=model_id,
        )


class MockStt:
    """Deterministic Speech-to-Text provider for offline tests and `--dry-run` verification."""

    def __init__(
        self,
        transcripts: Sequence[str] = ("What is NEXUS waiting on?",),
        *,
        simulated_latency_ms: float = 0.0,
    ) -> None:
        self._transcripts = list(transcripts) if transcripts else [""]
        self._simulated_latency_s = max(0.0, simulated_latency_ms / 1000.0)
        self._index = 0
        self.calls: int = 0

    @property
    def name(self) -> str:
        return "mock-stt"

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        del pcm_s16le, sample_rate
        t0 = time.perf_counter()
        if self._simulated_latency_s > 0.0:
            time.sleep(self._simulated_latency_s)
        text = self._transcripts[self._index % len(self._transcripts)]
        self._index += 1
        self.calls += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Transcript(
            text=text,
            language=language,
            latency_ms=elapsed_ms,
            provider=self.name,
            model="mock-v1",
        )
