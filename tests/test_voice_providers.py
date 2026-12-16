"""Tests for SynthToneTts, OnnxAsrStt, LocalOnnxTts, MockStt, and MockTts."""

from __future__ import annotations

import importlib
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from hushfin.voice.stt import MockStt, OnnxAsrStt, resolve_stt_model_name
from hushfin.voice.tts import LocalOnnxTts, MockTts, SynthToneTts, split_sentences


def test_synth_tone_tts_generates_24khz_pcm_and_honors_cancel_event() -> None:
    tts = SynthToneTts(
        sample_rate=24000,
        frequency_hz=440.0,
        amplitude=0.05,
        duration_ms=200.0,
        chunk_ms=20.0,
    )
    chunks = list(tts.synthesize_stream("Hello Hushfin"))
    assert len(chunks) == 10
    assert all(c.sample_rate == 24000 and c.channels == 1 and c.sample_width == 2 for c in chunks)
    # 20ms at 24kHz * 2 bytes = 960 bytes per chunk.
    assert chunks[0].data and len(chunks[0].data) == 960

    cancel_ev = threading.Event()
    received = 0
    for _chunk in tts.synthesize_stream("Cancel mid-stream", cancel_event=cancel_ev):
        received += 1
        if received == 2:
            cancel_ev.set()
    assert received == 2


def test_onnx_asr_model_aliases_and_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert resolve_stt_model_name("parakeet:v3") == "nemo-parakeet-tdt-0.6b-v3"
    assert resolve_stt_model_name("canary:180m-flash") == "nemo-canary-1b-v2"
    assert resolve_stt_model_name("auto", "de") == "nemo-canary-1b-v2"
    assert resolve_stt_model_name("auto", "en") == "nemo-parakeet-tdt-0.6b-v3"

    # Construction must stay lazy and never import onnx_asr eagerly.
    stt = OnnxAsrStt(model="parakeet:v3")
    assert stt.name == "onnx-asr"
    assert stt.resolved_model == "nemo-parakeet-tdt-0.6b-v3"

    real_import = importlib.import_module

    def _missing_onnx(name: str, package: str | None = None) -> Any:
        if name == "onnx_asr":
            raise ImportError("No module named 'onnx_asr'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_onnx)
    with pytest.raises(ImportError, match=r"hushfin\[local-stt\]"):
        stt.transcribe(b"\x00\x00" * 160)


def test_local_onnx_tts_missing_dependency_and_streaming_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert split_sentences("First sentence. Second sentence! Third?") == [
        "First sentence.",
        "Second sentence!",
        "Third?",
    ]

    tts_missing = LocalOnnxTts(model_path=tmp_path / "voice.onnx")
    real_import = importlib.import_module

    def _missing_piper(name: str, package: str | None = None) -> Any:
        if name in ("piper_tts", "piper"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_piper)
    with pytest.raises(ImportError, match=r"hushfin\[local-tts\]"):
        list(tts_missing.synthesize_stream("Hello world."))

    # Now mock piper_tts with a fake PiperVoice to verify sentence streaming + cancellation.
    fake_model = tmp_path / "voice.onnx"
    fake_model.write_bytes(b"fake-onnx")

    class _FakeAudioChunk:
        def __init__(self, payload: bytes) -> None:
            self.audio_int16_bytes = payload
            self.sample_rate = 22050
            self.sample_channels = 1

    class _FakeVoice:
        config = types.SimpleNamespace(sample_rate=22050)

        @classmethod
        def load(cls, *_args: Any, **_kwargs: Any) -> _FakeVoice:
            return cls()

        def synthesize(self, text: str) -> list[_FakeAudioChunk]:
            return [_FakeAudioChunk(b"\x01\x00" * max(4, len(text)))]

    fake_piper_mod = types.SimpleNamespace(PiperVoice=_FakeVoice)

    def _mock_piper(name: str, package: str | None = None) -> Any:
        if name == "piper_tts":
            return fake_piper_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_piper)
    tts = LocalOnnxTts(model_path=fake_model)
    cancel_ev = threading.Event()
    out_chunks = []
    for chunk in tts.synthesize_stream("One. Two. Three.", cancel_event=cancel_ev):
        out_chunks.append(chunk)
        cancel_ev.set()
    assert len(out_chunks) == 1
    assert out_chunks[0].text_segment == "One."
    assert out_chunks[0].sample_rate == 22050


def test_mock_stt_and_mock_tts() -> None:
    stt = MockStt(("First prompt", "Second prompt"))
    t1 = stt.transcribe(b"\x00\x00" * 32, language="en")
    t2 = stt.transcribe(b"\x00\x00" * 32, language="de")
    assert t1.text == "First prompt"
    assert t2.text == "Second prompt"
    assert t2.language == "de"
    assert stt.calls == 2

    tts = MockTts(chunks_per_utterance=3)
    chunks = list(tts.synthesize_stream("hello"))
    assert len(chunks) == 3
    assert tts.utterances == ["hello"]
