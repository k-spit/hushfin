"""Tests for SynthToneTts, OnnxAsrStt, LocalOnnxTts, MockStt, and MockTts."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import struct
import sys
import threading
import types
import warnings
from pathlib import Path
from typing import Any

import pytest

from hushfin.interfaces import TtsProvider
from hushfin.voice import KartoffelTinyVocaTts as ExportedKartoffelTts
from hushfin.voice import is_kartoffel_tts_available as exported_is_kartoffel_available
from hushfin.voice.stt import (
    MockStt,
    OnnxAsrStt,
    is_local_stt_available,
    resolve_stt_model_name,
)
from hushfin.voice.tts import (
    DEFAULT_KARTOFFEL_VOICE,
    KARTOFFEL_ALLOW_PATTERNS,
    KARTOFFEL_REPO_ID,
    KARTOFFEL_REVISION,
    KartoffelTinyVocaTts,
    LocalOnnxTts,
    MockTts,
    SynthToneTts,
    is_kartoffel_tts_available,
    split_sentences,
)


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

    # NB-5: is_local_stt_available checks onnx_asr, onnxruntime, huggingface_hub, and numpy.
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    assert is_local_stt_available() is True

    for missing_mod in ("onnx_asr", "onnxruntime", "huggingface_hub", "numpy"):
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, _m=missing_mod: None if name == _m else object(),
        )
        assert is_local_stt_available() is False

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


def test_onnx_asr_odd_byte_alignment_waveform_zeroing_and_auto_model_switching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NB-8: Odd-length PCM truncates cleanly, waveform is zeroed, and `auto` switches models.
    loaded_models: list[str] = []
    seen_waveforms: list[Any] = []

    allocated_float_arrays: list[Any] = []

    class _FakeArray:
        def __init__(self, values: list[float]) -> None:
            self.values = values

        def astype(self, _dtype: Any) -> _FakeArray:
            arr = _FakeArray([float(v) for v in self.values])
            allocated_float_arrays.append(arr)
            return arr

        def __itruediv__(self, divisor: float) -> _FakeArray:
            self.values = [v / divisor for v in self.values]
            return self

        def __truediv__(self, divisor: float) -> _FakeArray:
            raise AssertionError("Expected in-place /= scaling to avoid unzeroed transient copy")

        def fill(self, val: float) -> None:
            self.values = [val for _ in self.values]

    class _FakeNumpy:
        int16 = "int16"
        float32 = "float32"

        @staticmethod
        def frombuffer(buf: Any, dtype: Any) -> _FakeArray:
            del dtype
            raw = bytes(buf)
            if len(raw) % 2 != 0:
                raise ValueError("buffer size must be a multiple of element size")
            samples = [
                int.from_bytes(raw[i : i + 2], "little", signed=True)
                for i in range(0, len(raw), 2)
            ]
            return _FakeArray([float(s) for s in samples])

    class _FakeAdapter:
        def __init__(self, model_id: str) -> None:
            self.model_id = model_id

        def recognize(self, waveform: Any, **_kwargs: Any) -> str:
            seen_waveforms.append(waveform)
            return f"recognized:{self.model_id}:{len(waveform.values)}"

    def _load_model(model_id: str, **_kwargs: Any) -> _FakeAdapter:
        loaded_models.append(model_id)
        return _FakeAdapter(model_id)

    fake_onnx_asr = types.SimpleNamespace(load_model=_load_model)
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "onnx_asr":
            return fake_onnx_asr
        if name == "numpy":
            return _FakeNumpy
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)

    stt = OnnxAsrStt(model="auto")
    # Odd-length 5-byte buffer -> aligned to 4 bytes (2 samples).
    pcm_odd = bytearray(b"\x10\x00\x20\x00\xff")
    t_en = stt.transcribe(pcm_odd, language="en")
    assert t_en.model == "nemo-parakeet-tdt-0.6b-v3"
    assert t_en.text == "recognized:nemo-parakeet-tdt-0.6b-v3:2"

    # Switching to German must load and use the Canary model instead of reusing English adapter.
    t_de = stt.transcribe(b"\x01\x00\x02\x00\x03", language="de")
    assert t_de.model == "nemo-canary-1b-v2"
    assert t_de.text == "recognized:nemo-canary-1b-v2:2"

    # Calling English again reuses cached adapter (no third load_model call).
    t_en_2 = stt.transcribe(b"\x01\x00", language="en")
    assert t_en_2.model == "nemo-parakeet-tdt-0.6b-v3"
    assert loaded_models == ["nemo-parakeet-tdt-0.6b-v3", "nemo-canary-1b-v2"]

    # All float32 waveforms (including the original astype allocation) must be wiped with 0.0.
    assert len(seen_waveforms) == 3
    assert allocated_float_arrays == seen_waveforms
    for wf in seen_waveforms:
        assert all(v == 0.0 for v in wf.values)

    # Single trailing byte (< 2) returns empty transcript cleanly.
    t_empty = stt.transcribe(b"\x01", language="en")
    assert t_empty.text == ""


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

    # Compatibility fallback for piper-tts 1.2.x `synthesize_stream_raw`.
    class _LegacyVoice:
        config = types.SimpleNamespace(sample_rate=22050)

        @classmethod
        def load(cls, *_args: Any, **_kwargs: Any) -> _LegacyVoice:
            return cls()

        def synthesize(self, text: str, wav_file: Any) -> None:
            del text, wav_file

        def synthesize_stream_raw(self, text: str) -> list[bytes]:
            return [b"\x02\x00" * max(2, len(text))]

    fake_legacy_mod = types.SimpleNamespace(PiperVoice=_LegacyVoice)
    def _mock_legacy(name: str, package: str | None = None) -> Any:
        if name == "piper_tts":
            return fake_legacy_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_legacy)
    legacy_tts = LocalOnnxTts(model_path=fake_model)
    legacy_chunks = list(legacy_tts.synthesize_stream("Legacy fallback."))
    assert len(legacy_chunks) == 1
    assert legacy_chunks[0].sample_rate == 22050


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


def _write_fake_kartoffel_snapshot(
    snapshot_dir: Path,
    *,
    via_blob_symlink: bool = False,
    import_delay_s: float = 0.0,
    custom_wav_expr: str | None = None,
) -> Path:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    src_dir = snapshot_dir / "src" / "tiny_voca"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "__init__.py").write_text("", encoding="utf-8")
    (src_dir / "marker.py").write_text("VALUE = 'from-snapshot-src'\n", encoding="utf-8")

    delay_line = f"import time; time.sleep({import_delay_s!r})" if import_delay_s > 0.0 else ""
    wav_expr = (
        custom_wav_expr
        if custom_wav_expr is not None
        else "[-0.5 + (i / 1200.0) for i in range(1200)]"
    )
    script_body = f"""
from pathlib import Path
import sys

_HERE = Path(__file__).parent
_SRC = _HERE / "src"
assert _SRC.is_dir(), f"Expected symlink-relative src dir at {{_SRC}}"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tiny_voca.marker import VALUE as _MARKER_VALUE
{delay_line}


class NothingToPronounce(ValueError):
    pass


class _FakeWav:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]

    def fill(self, value: float) -> None:
        self.values = [value for _ in self.values]


class KartoffelTinyVoca:
    sample_rate = 24000
    last_from_pretrained_kwargs = None
    last_waveforms = []

    def __init__(self) -> None:
        self.voices = ["m10", "f01", "f02"]
        self.marker = _MARKER_VALUE

    @classmethod
    def from_pretrained(cls, repo_or_dir: str, device: str = "cpu", frontend: str | None = None):
        cls.last_from_pretrained_kwargs = {{
            "repo_or_dir": repo_or_dir,
            "device": device,
            "frontend": frontend,
        }}
        return cls()

    def synthesize(self, text: str, voice: str = "m10", seed: int = 1234):
        if text.strip() in ("...", "!!!", "?"):
            raise NothingToPronounce("nothing to pronounce")
        # 50 ms at 24 kHz = 1200 samples -> 3 chunks of 20 ms (480, 480, 240 samples).
        wav = _FakeWav({wav_expr})
        self.__class__.last_waveforms.append(wav)
        return wav
"""
    script_path = snapshot_dir / "kartoffel_tinyvoca.py"
    if via_blob_symlink:
        blobs_dir = snapshot_dir.parent.parent / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        blob_file = blobs_dir / "deadbeef"
        blob_file.write_text(script_body, encoding="utf-8")
        rel_target = os.path.relpath(blob_file, snapshot_dir)
        script_path.symlink_to(rel_target)
    else:
        script_path.write_text(script_body, encoding="utf-8")
    return snapshot_dir


def test_kartoffel_tts_availability_and_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ExportedKartoffelTts is KartoffelTinyVocaTts
    assert exported_is_kartoffel_available is is_kartoffel_tts_available

    real_find_spec = importlib.util.find_spec

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    assert is_kartoffel_tts_available() is True

    def _missing_safetensors(name: str, package: str | None = None) -> Any:
        if name == "safetensors":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _missing_safetensors)
    assert is_kartoffel_tts_available() is False

    real_import = importlib.import_module

    def _missing_torch(name: str, package: str | None = None) -> Any:
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_torch)
    tts = KartoffelTinyVocaTts()
    assert isinstance(tts, TtsProvider)
    assert tts.name == "kartoffel-tinyvoca"
    assert tts.sample_rate == 24000
    with pytest.raises(
        ImportError,
        match=(
            r"uv pip install --extra-index-url "
            r"https://download\.pytorch\.org/whl/cpu 'hushfin\[kartoffel-tts\]'"
        ),
    ):
        list(tts.synthesize_stream("Hallo Welt."))


def test_kartoffel_tts_streaming_cancel_nothing_to_pronounce_and_symlink_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot_dir = _write_fake_kartoffel_snapshot(
        tmp_path / "hub" / "snapshots" / KARTOFFEL_REVISION,
        via_blob_symlink=True,
    )

    download_calls: list[dict[str, Any]] = []
    allocated_arrays: list[Any] = []

    class _FakeNpArray:
        def __init__(self, values: list[float]) -> None:
            self.values = values
            allocated_arrays.append(self)

        def __imul__(self, factor: float) -> _FakeNpArray:
            self.values = [v * factor for v in self.values]
            return self

        def astype(self, _dtype: Any) -> _FakeNpArray:
            return _FakeNpArray([float(int(v)) for v in self.values])

        def tobytes(self) -> bytes:
            out = bytearray()
            for v in self.values:
                clamped = max(-32768, min(32767, int(v)))
                out.extend(clamped.to_bytes(2, "little", signed=True))
            return bytes(out)

        def fill(self, value: float) -> None:
            self.values = [value for _ in self.values]

    class _FakeNumpy:
        float32 = "float32"

        @staticmethod
        def asarray(obj: Any, dtype: Any = None) -> _FakeNpArray:
            del dtype
            vals = list(obj.values) if hasattr(obj, "values") else list(obj)
            return _FakeNpArray([float(v) for v in vals])

        @staticmethod
        def nan_to_num(
            arr: _FakeNpArray,
            *,
            nan: float = 0.0,
            posinf: float = 1.0,
            neginf: float = -1.0,
        ) -> _FakeNpArray:
            cleaned = [
                nan
                if math.isnan(v)
                else (posinf if math.isinf(v) and v > 0 else (neginf if math.isinf(v) else v))
                for v in arr.values
            ]
            return _FakeNpArray(cleaned)

        @staticmethod
        def clip(arr: _FakeNpArray, lo: float, hi: float) -> _FakeNpArray:
            return _FakeNpArray([max(lo, min(hi, v)) for v in arr.values])

    def _fake_snapshot_download(
        *,
        repo_id: str,
        revision: str | None = None,
        allow_patterns: list[str] | None = None,
    ) -> str:
        download_calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "allow_patterns": allow_patterns,
            }
        )
        return str(snapshot_dir)

    fake_hf_hub = types.SimpleNamespace(snapshot_download=_fake_snapshot_download)
    fake_torch = types.SimpleNamespace()
    fake_safetensors = types.SimpleNamespace()
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "huggingface_hub":
            return fake_hf_hub
        if name == "torch":
            return fake_torch
        if name == "safetensors":
            return fake_safetensors
        if name == "numpy":
            return _FakeNumpy
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)

    orig_sys_path_0 = sys.path[0]
    tts = KartoffelTinyVocaTts()
    assert tts.voices == ("m10", "f01", "f02")
    assert sys.path[0] == orig_sys_path_0
    assert str(snapshot_dir / "src") not in sys.path
    assert len(download_calls) == 1
    assert download_calls[0]["repo_id"] == KARTOFFEL_REPO_ID
    assert download_calls[0]["revision"] == KARTOFFEL_REVISION
    assert download_calls[0]["allow_patterns"] == list(KARTOFFEL_ALLOW_PATTERNS)

    # Verify NothingToPronounce is skipped cleanly while valid sentences stream 20 ms chunks.
    chunks = list(tts.synthesize_stream("Hallo Welt. ... Alles klar!"))
    # Two spoken sentences, each 1200 samples (2400 bytes) -> 3 chunks (960, 960, 480) each = 6.
    assert len(chunks) == 6
    assert all(c.sample_rate == 24000 and c.channels == 1 and c.sample_width == 2 for c in chunks)
    assert [len(c.data) for c in chunks] == [960, 960, 480, 960, 960, 480]
    assert chunks[0].text_segment == "Hallo Welt."
    assert chunks[1].text_segment == ""
    assert chunks[3].text_segment == "Alles klar!"
    assert chunks[4].text_segment == ""

    # Confirm returned model waveforms and temporary numpy arrays were zeroed in finally.
    model = tts._model
    assert model is not None
    assert model.__class__.last_from_pretrained_kwargs == {
        "repo_or_dir": str(snapshot_dir),
        "device": "cpu",
        "frontend": "own",
    }
    assert len(model.__class__.last_waveforms) == 2
    for wav in model.__class__.last_waveforms:
        assert all(v == 0.0 for v in wav.values)
    assert allocated_arrays
    for arr in allocated_arrays:
        assert all(v == 0.0 for v in arr.values)

    # Cooperative cancel_event stops mid-sentence cleanly.
    cancel_ev = threading.Event()
    received = []
    for chunk in tts.synthesize_stream("Erster Satz. Zweiter Satz.", cancel_event=cancel_ev):
        received.append(chunk)
        if len(received) == 2:
            cancel_ev.set()
    assert len(received) == 2

    # Invalid voice fails with clear ValueError listing available voices.
    bad_tts = KartoffelTinyVocaTts(voice="invalid_voice_99", model_dir=snapshot_dir)
    with pytest.raises(ValueError, match=r"Invalid Kartoffel voice 'invalid_voice_99'.*m10"):
        list(bad_tts.synthesize_stream("Hallo."))
    assert DEFAULT_KARTOFFEL_VOICE == "m10"


def _patch_fake_kartoffel_deps(
    monkeypatch: pytest.MonkeyPatch,
    *,
    numpy_mod: Any,
) -> None:
    fake_hf_hub = types.SimpleNamespace(snapshot_download=lambda **_kwargs: "")
    fake_torch = types.SimpleNamespace()
    fake_safetensors = types.SimpleNamespace()
    real_import = importlib.import_module

    def _mock_import(name: str, package: str | None = None) -> Any:
        if name == "huggingface_hub":
            return fake_hf_hub
        if name == "torch":
            return fake_torch
        if name == "safetensors":
            return fake_safetensors
        if name == "numpy":
            return numpy_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _mock_import)


def test_kartoffel_tts_symlink_containment_rejects_escapes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # B-1: Reject absolute, relative, and symlinked-blobs escaping symlinks before execution.
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True)
    executed_flag = outside_dir / "executed.flag"
    evil_script = outside_dir / "evil_payload.py"
    evil_script.write_text(
        f"from pathlib import Path\nPath({str(executed_flag)!r}).write_text('pwned')\n",
        encoding="utf-8",
    )

    _patch_fake_kartoffel_deps(monkeypatch, numpy_mod=types.SimpleNamespace())

    # 1. Absolute symlink outside snapshot directory.
    model_abs = tmp_path / "model_abs"
    model_abs.mkdir()
    (model_abs / "kartoffel_tinyvoca.py").symlink_to(evil_script)
    with pytest.raises(ValueError, match="escapes snapshot directory"):
        KartoffelTinyVocaTts(model_dir=model_abs)._ensure_loaded()
    assert not executed_flag.exists()

    # 2. Relative symlink outside snapshot directory.
    model_rel = tmp_path / "nested" / "model_rel"
    model_rel.mkdir(parents=True)
    (model_rel / "kartoffel_tinyvoca.py").symlink_to("../../outside/evil_payload.py")
    with pytest.raises(ValueError, match="escapes snapshot directory"):
        KartoffelTinyVocaTts(model_dir=model_rel)._ensure_loaded()
    assert not executed_flag.exists()

    # 3. Spoofed Hugging Face layout where sibling `blobs` itself is a symlink to outside.
    spoof_hub = tmp_path / "spoof_hub"
    spoof_snap = spoof_hub / "snapshots" / "rev1"
    spoof_snap.mkdir(parents=True)
    (spoof_hub / "blobs").symlink_to(outside_dir)
    (spoof_snap / "kartoffel_tinyvoca.py").symlink_to("../../blobs/evil_payload.py")
    with pytest.raises(ValueError, match="escapes snapshot directory"):
        KartoffelTinyVocaTts(model_dir=spoof_snap)._ensure_loaded()
    assert not executed_flag.exists()


def test_kartoffel_tts_concurrent_load_race_and_sys_path_restoration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # NB-1 & NB-6: Concurrent multi-instance loads serialize cleanly and restore sys.path[0].
    snapshot_dir = _write_fake_kartoffel_snapshot(
        tmp_path / "race_hub" / "snapshots" / "rev_race",
        via_blob_symlink=True,
        import_delay_s=0.12,
    )
    _patch_fake_kartoffel_deps(monkeypatch, numpy_mod=types.SimpleNamespace())

    orig_sys_path = list(sys.path)
    results: list[tuple[str, ...]] = []
    errors: list[BaseException] = []
    started = threading.Event()

    def _worker(stagger_s: float) -> None:
        if stagger_s > 0.0:
            started.wait(timeout=1.0)
            threading.Event().wait(stagger_s)
        else:
            started.set()
        try:
            tts = KartoffelTinyVocaTts(model_dir=snapshot_dir)
            results.append(tts.voices)
        except BaseException as exc:  # pragma: no cover - regression guard
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(0.0,))
    t2 = threading.Thread(target=_worker, args=(0.02,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert results == [("m10", "f01", "f02"), ("m10", "f01", "f02")]
    assert sys.path == orig_sys_path
    assert str(snapshot_dir / "src") not in sys.path


def test_kartoffel_tts_nan_and_inf_sanitization_without_runtime_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # NB-2: NaN/Inf samples are sanitized to finite clamped PCM with zero RuntimeWarning.
    snapshot_dir = _write_fake_kartoffel_snapshot(
        tmp_path / "nan_snapshot",
        custom_wav_expr='[0.0, float("nan"), float("inf"), float("-inf"), 0.5, -0.5, 2.0, -2.0]',
    )

    try:
        import numpy as numpy_mod  # type: ignore[import-not-found]
    except ImportError:
        class _FallbackArray:
            def __init__(self, values: list[float]) -> None:
                self.values = values

            def __imul__(self, factor: float) -> _FallbackArray:
                self.values = [v * factor for v in self.values]
                return self

            def astype(self, _dtype: Any) -> _FallbackArray:
                out: list[float] = []
                for v in self.values:
                    if math.isnan(v) or math.isinf(v):
                        warnings.warn(
                            "invalid value encountered in cast",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        out.append(0.0)
                    else:
                        out.append(float(int(v)))
                return _FallbackArray(out)

            def tobytes(self) -> bytes:
                return struct.pack(f"<{len(self.values)}h", *(int(v) for v in self.values))

            def fill(self, value: float) -> None:
                self.values = [value for _ in self.values]

        class _FallbackNumpy:
            float32 = "float32"

            @staticmethod
            def asarray(obj: Any, dtype: Any = None) -> _FallbackArray:
                del dtype
                vals = list(obj.values) if hasattr(obj, "values") else list(obj)
                return _FallbackArray([float(v) for v in vals])

            @staticmethod
            def nan_to_num(
                arr: _FallbackArray,
                *,
                nan: float = 0.0,
                posinf: float = 1.0,
                neginf: float = -1.0,
            ) -> _FallbackArray:
                cleaned = [
                    nan
                    if math.isnan(v)
                    else (posinf if math.isinf(v) and v > 0 else (neginf if math.isinf(v) else v))
                    for v in arr.values
                ]
                return _FallbackArray(cleaned)

            @staticmethod
            def clip(arr: _FallbackArray, lo: float, hi: float) -> _FallbackArray:
                return _FallbackArray([max(lo, min(hi, v)) for v in arr.values])

        numpy_mod = _FallbackNumpy

    _patch_fake_kartoffel_deps(monkeypatch, numpy_mod=numpy_mod)

    tts = KartoffelTinyVocaTts(model_dir=snapshot_dir)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chunks = list(tts.synthesize_stream("Test."))

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    pcm = b"".join(chunk.data for chunk in chunks)
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    assert samples == (0, 0, 32767, -32767, 16383, -16383, 32767, -32767)


def test_pre_set_cancel_event_skips_model_load_for_kartoffel_and_piper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # NB-4: Pre-set cancel_event returns 0 chunks immediately without loading models.
    cancel_ev = threading.Event()
    cancel_ev.set()

    kartoffel_loaded = False
    kartoffel = KartoffelTinyVocaTts(model_dir=tmp_path / "nonexistent")

    def _fail_kartoffel_load() -> tuple[Any, Any]:
        nonlocal kartoffel_loaded
        kartoffel_loaded = True
        raise AssertionError("Kartoffel _ensure_loaded must not be called when cancelled")

    monkeypatch.setattr(kartoffel, "_ensure_loaded", _fail_kartoffel_load)
    assert list(kartoffel.synthesize_stream("Hallo Welt.", cancel_event=cancel_ev)) == []
    assert kartoffel_loaded is False

    piper_loaded = False
    piper = LocalOnnxTts(model_path=tmp_path / "nonexistent.onnx")

    def _fail_piper_load() -> Any:
        nonlocal piper_loaded
        piper_loaded = True
        raise AssertionError("Piper _ensure_loaded must not be called when cancelled")

    monkeypatch.setattr(piper, "_ensure_loaded", _fail_piper_load)
    assert list(piper.synthesize_stream("Hello world.", cancel_event=cancel_ev)) == []
    assert piper_loaded is False
