"""Text-to-Speech providers: `KartoffelTinyVocaTts`, `LocalOnnxTts`, `SynthToneTts`, `MockTts`."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import os
import re
import struct
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hushfin.interfaces import (
    DEFAULT_KARTOFFEL_VOICE as DEFAULT_KARTOFFEL_VOICE,
)
from hushfin.interfaces import (
    DEFAULT_PIPER_EN_VOICE as DEFAULT_PIPER_EN_VOICE,
)
from hushfin.interfaces import LanguageCode, PcmChunk, SpokenLanguage, TtsProvider
from hushfin.voice.lang import detect_spoken_language

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_KARTOFFEL_IMPORT_LOCK = threading.Lock()

KARTOFFEL_REPO_ID = "SebastianBodza/Kartoffel-TinyVoca-v0.1"
KARTOFFEL_REVISION = "a7ba7dc2417b00ec6d0aea0f24835e9b35635ef9"
KARTOFFEL_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "kartoffel_tinyvoca.py",
    "src/dizione/**",
    "src/tiny_voca/**",
)


def is_local_tts_available() -> bool:
    """Return True if optional `[local-tts]` (`piper_tts` or `piper`) is importable."""
    return (
        importlib.util.find_spec("piper_tts") is not None
        or importlib.util.find_spec("piper") is not None
    )


def is_kartoffel_tts_available() -> bool:
    """Return True if optional `[kartoffel-tts]` dependencies are importable."""
    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("torch", "safetensors", "huggingface_hub", "numpy")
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
        self._lock = threading.Lock()
        self._voice: Any | None = None

    @property
    def name(self) -> str:
        return "piper-onnx"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def preload(self) -> None:
        """Eagerly load the Piper ONNX voice model into CPU memory."""
        self._ensure_loaded()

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
        with self._lock:
            piper_mod = self._import_piper()
            if self._voice is None:
                if self._model_path is None:
                    raise ValueError(
                        "LocalOnnxTts requires an ONNX voice `model_path` "
                        "(e.g. en_US-lessac-medium.onnx)."
                    )
                if not self._model_path.exists():
                    raise FileNotFoundError(
                        f"Piper ONNX voice model not found: {self._model_path}"
                    )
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
        if cancel_event is not None and cancel_event.is_set():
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


_HF_SHARED_BLOBS_MARKER = ".huggingface-shared-blobs"


def _resolve_hf_blobs_dirs(resolved_root: Path) -> tuple[Path, ...]:
    """Return canonical HF blob directories when `resolved_root` is a valid snapshot dir.

    Supports both per-repo `<repo_cache>/blobs/` and `huggingface_hub >= 2.x`
    cache-wide shared `<hub_cache>/blobs/` (validated by its non-symlink
    `.huggingface-shared-blobs` marker file).
    """
    if resolved_root.parent.name != "snapshots":
        return ()
    repo_dir = resolved_root.parent.parent
    repo_blobs = repo_dir / "blobs"
    if not repo_blobs.exists() or os.path.islink(repo_blobs) or not repo_blobs.is_dir():
        return ()

    allowed: list[Path] = [repo_blobs.resolve(strict=True)]

    shared_blobs = repo_dir.parent / "blobs"
    shared_marker = shared_blobs / _HF_SHARED_BLOBS_MARKER
    if (
        shared_blobs.exists()
        and not os.path.islink(shared_blobs)
        and shared_blobs.is_dir()
        and shared_marker.exists()
        and not os.path.islink(shared_marker)
        and shared_marker.is_file()
    ):
        allowed.append(shared_blobs.resolve(strict=True))

    return tuple(allowed)


def _is_within_allowed_roots(
    resolved_path: Path,
    resolved_root: Path,
    resolved_blobs_dirs: tuple[Path, ...],
) -> bool:
    if resolved_path.is_relative_to(resolved_root):
        return True
    return any(resolved_path.is_relative_to(blobs_dir) for blobs_dir in resolved_blobs_dirs)


def _resolve_contained_path(
    path: Path,
    *,
    resolved_root: Path,
    resolved_blobs_dirs: tuple[Path, ...],
    label: str,
    expect_file: bool = False,
    expect_dir: bool = False,
) -> Path:
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        if os.path.islink(path):
            raise ValueError(f"{label} is a broken symlink: {path}") from exc
        raise FileNotFoundError(f"{label} not found: {path}") from exc
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"{label} could not be resolved safely: {path}") from exc

    if not _is_within_allowed_roots(resolved, resolved_root, resolved_blobs_dirs):
        raise ValueError(
            f"{label} symlink target escapes snapshot directory: {path} -> {resolved}"
        )

    if expect_file and not resolved.is_file():
        raise ValueError(f"{label} path is not a regular file: {path}")
    if expect_dir and not resolved.is_dir():
        raise ValueError(f"{label} path is not a directory: {path}")
    return resolved


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _validate_kartoffel_snapshot(root_dir: Path) -> Path:
    """Validate snapshot directory, script, weights/config, and `src/` against symlink escapes."""
    try:
        resolved_root = root_dir.resolve(strict=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Kartoffel model directory not found: {root_dir}") from exc
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Kartoffel model directory not found: {root_dir}")

    resolved_blobs_dirs = _resolve_hf_blobs_dirs(resolved_root)

    script_path = root_dir / "kartoffel_tinyvoca.py"
    _resolve_contained_path(
        script_path,
        resolved_root=resolved_root,
        resolved_blobs_dirs=resolved_blobs_dirs,
        label="Kartoffel script",
        expect_file=True,
    )

    for asset_name in ("config.json", "model.safetensors"):
        asset_path = root_dir / asset_name
        if os.path.lexists(asset_path):
            _resolve_contained_path(
                asset_path,
                resolved_root=resolved_root,
                resolved_blobs_dirs=resolved_blobs_dirs,
                label=f"Kartoffel snapshot asset ({asset_name})",
                expect_file=True,
            )

    src_dir = root_dir / "src"
    if os.path.lexists(src_dir):
        resolved_src = _resolve_contained_path(
            src_dir,
            resolved_root=resolved_root,
            resolved_blobs_dirs=resolved_blobs_dirs,
            label="Kartoffel snapshot src",
            expect_dir=True,
        )
        pending_dirs: list[Path] = [resolved_src]
        visited_dirs: set[Path] = {resolved_src}
        while pending_dirs:
            current_dir = pending_dirs.pop()
            for walk_root, dirnames, filenames in os.walk(
                current_dir,
                followlinks=False,
                onerror=_raise_walk_error,
            ):
                walk_root_path = Path(walk_root)
                keep_dirnames: list[str] = []
                for dirname in dirnames:
                    entry = walk_root_path / dirname
                    resolved_entry = _resolve_contained_path(
                        entry,
                        resolved_root=resolved_root,
                        resolved_blobs_dirs=resolved_blobs_dirs,
                        label="Kartoffel snapshot asset",
                        expect_dir=True,
                    )
                    if os.path.islink(entry):
                        if resolved_entry not in visited_dirs:
                            visited_dirs.add(resolved_entry)
                            pending_dirs.append(resolved_entry)
                    elif resolved_entry not in visited_dirs:
                        visited_dirs.add(resolved_entry)
                        keep_dirnames.append(dirname)
                dirnames[:] = keep_dirnames

                for filename in filenames:
                    entry = walk_root_path / filename
                    _resolve_contained_path(
                        entry,
                        resolved_root=resolved_root,
                        resolved_blobs_dirs=resolved_blobs_dirs,
                        label="Kartoffel snapshot asset",
                        expect_file=True,
                    )

    return script_path


class KartoffelTinyVocaTts:
    """CPU-only 24 kHz German TTS provider backed by `SebastianBodza/Kartoffel-TinyVoca-v0.1`.

    Note: Upstream `kartoffel_tinyvoca.py` imports its bundled `tiny_voca` and `dizione`
    packages into process-global `sys.modules`. Switching `model_dir` to a different
    snapshot within the same Python process reuses those already-imported packages
    (single-snapshot-per-process behavior).
    """

    def __init__(
        self,
        *,
        voice: str = DEFAULT_KARTOFFEL_VOICE,
        repo_id: str = KARTOFFEL_REPO_ID,
        revision: str | None = KARTOFFEL_REVISION,
        model_dir: Path | str | None = None,
        chunk_ms: float = 20.0,
        seed: int = 1234,
    ) -> None:
        cleaned_voice = voice.strip()
        if not cleaned_voice:
            raise ValueError("KartoffelTinyVocaTts requires a non-empty `voice`.")
        self._voice = cleaned_voice
        self._repo_id = repo_id
        self._revision = revision
        self._model_dir = Path(model_dir).expanduser() if model_dir is not None else None
        self._chunk_ms = max(5.0, float(chunk_ms))
        self._seed = int(seed)
        self._sample_rate = 24000
        self._lock = threading.Lock()
        self._model: Any | None = None
        self._np: Any | None = None
        self._voices: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return "kartoffel-tinyvoca"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def voices(self) -> tuple[str, ...]:
        self._ensure_loaded()
        return self._voices

    def preload(self) -> None:
        """Eagerly load the Kartoffel-TinyVoca model into CPU memory."""
        self._ensure_loaded()

    def _import_dependencies(self) -> tuple[Any, Any]:
        missing: list[str] = []
        loaded: dict[str, Any] = {}
        for mod_name in ("torch", "numpy", "safetensors", "huggingface_hub"):
            try:
                loaded[mod_name] = importlib.import_module(mod_name)
            except ImportError:
                missing.append(mod_name)
        if missing:
            raise ImportError(
                "Kartoffel-TinyVoca German TTS requires the optional `[kartoffel-tts]` "
                f"dependencies (missing: {', '.join(missing)}). Install CPU-only PyTorch with: "
                "uv pip install --extra-index-url https://download.pytorch.org/whl/cpu "
                "'hushfin[kartoffel-tts]'"
            )
        return loaded["numpy"], loaded["huggingface_hub"]

    def _ensure_loaded(self) -> tuple[Any, Any]:
        with self._lock:
            if self._model is not None and self._np is not None:
                return self._model, self._np

            np_mod, hf_hub = self._import_dependencies()

            if self._model_dir is None:
                snapshot_raw = hf_hub.snapshot_download(
                    repo_id=self._repo_id,
                    revision=self._revision,
                    allow_patterns=list(KARTOFFEL_ALLOW_PATTERNS),
                )
                snapshot_dir = Path(snapshot_raw)
            else:
                snapshot_dir = Path(self._model_dir).expanduser()

            # Keep lexical `root_dir` and `script_path` for `spec_from_file_location` so
            # Hugging Face snapshot symlinks keep `Path(__file__).parent / "src"` intact,
            # while validating resolved symlink targets across script, weights/config, and `src/`.
            root_dir = Path(os.path.abspath(os.fspath(snapshot_dir)))
            script_path = _validate_kartoffel_snapshot(root_dir)

            digest = hashlib.sha256(str(script_path).encode("utf-8")).hexdigest()[:16]
            mod_name = f"_hushfin_kartoffel_tinyvoca_{digest}"
            with _KARTOFFEL_IMPORT_LOCK:
                module = sys.modules.get(mod_name)
                if module is None:
                    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
                    if spec is None or spec.loader is None:
                        raise ImportError(
                            f"Unable to load Kartoffel module spec from {script_path}"
                        )
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = module
                    orig_sys_path = list(sys.path)
                    try:
                        spec.loader.exec_module(module)
                        # Pre-import bundled `dizione` while the snapshot `src/` is on `sys.path`
                        # so restoring `sys.path` below never breaks lazy phonemizer imports.
                        if (root_dir / "src" / "dizione").is_dir() and "dizione" not in sys.modules:
                            importlib.import_module("dizione")
                    except Exception:
                        sys.modules.pop(mod_name, None)
                        raise
                    finally:
                        sys.path[:] = orig_sys_path

            model_cls = getattr(module, "KartoffelTinyVoca", None)
            if model_cls is None:
                raise ImportError(
                    f"Loaded Kartoffel module {script_path} does not define `KartoffelTinyVoca`."
                )

            model = model_cls.from_pretrained(str(root_dir), device="cpu", frontend="own")
            available_voices = tuple(str(v) for v in getattr(model, "voices", ()))
            if self._voice not in available_voices:
                sample = ", ".join(available_voices[:10])
                raise ValueError(
                    f"Invalid Kartoffel voice {self._voice!r}. "
                    f"Available voices ({len(available_voices)} total), e.g.: {sample}"
                )

            sr = getattr(model, "sample_rate", None)
            if isinstance(sr, int) and sr > 0:
                self._sample_rate = sr

            self._voices = available_voices
            self._model = model
            self._np = np_mod
            return self._model, self._np

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        """Yield 24 kHz s16le mono PCM chunks, aborting promptly when `cancel_event` is set."""
        sentences = split_sentences(text)
        if not sentences:
            return
        if cancel_event is not None and cancel_event.is_set():
            return

        model, np = self._ensure_loaded()
        sample_rate = self._sample_rate
        chunk_samples = max(1, int(sample_rate * (self._chunk_ms / 1000.0)))
        chunk_bytes = chunk_samples * 2

        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            try:
                wav = model.synthesize(sentence, voice=self._voice, seed=self._seed)
            except Exception as exc:
                if type(exc).__name__ == "NothingToPronounce":
                    continue
                raise

            wav_arr: Any | None = None
            finite_wav: Any | None = None
            clipped: Any | None = None
            pcm_i16: Any | None = None
            pcm_bytes = b""
            try:
                wav_arr = np.asarray(wav, dtype=np.float32)
                finite_wav = np.nan_to_num(wav_arr, nan=0.0, posinf=1.0, neginf=-1.0)
                clipped = np.clip(finite_wav, -1.0, 1.0)
                clipped *= 32767.0
                pcm_i16 = clipped.astype("<i2")
                pcm_bytes = bytes(pcm_i16.tobytes())
            finally:
                if hasattr(wav, "fill"):
                    try:
                        wav.fill(0.0)
                    except Exception:
                        pass
                if wav_arr is not None and wav_arr is not wav and hasattr(wav_arr, "fill"):
                    try:
                        wav_arr.fill(0.0)
                    except Exception:
                        pass
                if (
                    finite_wav is not None
                    and finite_wav is not wav_arr
                    and finite_wav is not wav
                    and hasattr(finite_wav, "fill")
                ):
                    try:
                        finite_wav.fill(0.0)
                    except Exception:
                        pass
                if clipped is not None and hasattr(clipped, "fill"):
                    try:
                        clipped.fill(0.0)
                    except Exception:
                        pass
                if pcm_i16 is not None and hasattr(pcm_i16, "fill"):
                    try:
                        pcm_i16.fill(0)
                    except Exception:
                        pass

            aligned_len = len(pcm_bytes) & ~1
            if aligned_len < 2:
                continue

            for offset in range(0, aligned_len, chunk_bytes):
                if cancel_event is not None and cancel_event.is_set():
                    return
                end = min(offset + chunk_bytes, aligned_len)
                yield PcmChunk(
                    data=pcm_bytes[offset:end],
                    sample_rate=sample_rate,
                    channels=1,
                    sample_width=2,
                    text_segment=sentence if offset == 0 else "",
                )


@dataclass(frozen=True, slots=True)
class TtsRouteDecision:
    """Per-turn German/English TTS routing decision."""

    language: SpokenLanguage
    provider: TtsProvider
    backend_name: str
    detection_source: str
    ambiguous: bool
    fallback_used: bool
    fallback_reason: str | None = None


class BilingualTtsRouter:
    """Per-turn German/English TTS router implementing `TtsProvider`.

    Routes German replies to `de_tts` (e.g. `KartoffelTinyVocaTts`) and English replies
    to `en_tts` (e.g. `LocalOnnxTts` with Piper ONNX), preserving each backend's native
    PCM sample rate and falling back gracefully to `de_tts` if the English backend is
    unavailable or fails to load.
    """

    def __init__(
        self,
        *,
        de_tts: TtsProvider,
        en_tts: TtsProvider | None = None,
        default_language: SpokenLanguage = "de",
        en_fallback_reason: str | None = None,
    ) -> None:
        self._de_tts = de_tts
        self._en_tts = en_tts
        self._default_language: SpokenLanguage = default_language
        self._lock = threading.Lock()
        self._en_fallback_reason: str | None = en_fallback_reason
        self._en_available: bool = en_tts is not None and en_fallback_reason is None
        self._de_preloaded: bool = False
        self._en_preloaded: bool = False
        self._last_language: SpokenLanguage | None = None
        self._last_backend: str | None = None
        self._last_sample_rate: int | None = None
        self._last_detection_source: str | None = None
        self._last_fallback_used: bool = False

    @property
    def de_tts(self) -> TtsProvider:
        return self._de_tts

    @property
    def en_tts(self) -> TtsProvider | None:
        return self._en_tts

    @property
    def en_ready(self) -> bool:
        with self._lock:
            return self._en_available and self._en_tts is not None

    @property
    def en_fallback_reason(self) -> str | None:
        with self._lock:
            return self._en_fallback_reason

    @property
    def name(self) -> str:
        with self._lock:
            en_name = (
                self._en_tts.name
                if self._en_available and self._en_tts is not None
                else "fallback"
            )
        return f"bilingual({self._de_tts.name}+{en_name})"

    @property
    def sample_rate(self) -> int:
        with self._lock:
            if self._last_sample_rate is not None:
                return self._last_sample_rate
        return self._de_tts.sample_rate

    def preload(self) -> None:
        """Warm-preload both German and English engines with graceful fallback for English."""
        de_preload = getattr(self._de_tts, "preload", None)
        if callable(de_preload):
            de_preload()
        with self._lock:
            self._de_preloaded = True
            en_tts = self._en_tts if self._en_available else None

        if en_tts is None:
            return

        en_preload = getattr(en_tts, "preload", None)
        if callable(en_preload):
            try:
                en_preload()
            except Exception as exc:
                with self._lock:
                    self._en_available = False
                    self._en_preloaded = False
                    self._en_fallback_reason = f"english TTS preload failed: {exc}"
                return
        with self._lock:
            self._en_preloaded = True

    def select_backend(
        self,
        text: str,
        *,
        prompt_language: LanguageCode = "auto",
        prompt_text: str | None = None,
    ) -> TtsRouteDecision:
        """Classify `text` and select the active German or English TTS backend."""
        detection = detect_spoken_language(
            text,
            prompt_language=prompt_language,
            prompt_text=prompt_text,
            default_language=self._default_language,
        )
        with self._lock:
            en_available = self._en_available and self._en_tts is not None
            en_tts = self._en_tts
            fallback_reason = self._en_fallback_reason

        if detection.language == "en":
            if en_available and en_tts is not None:
                return TtsRouteDecision(
                    language="en",
                    provider=en_tts,
                    backend_name=en_tts.name,
                    detection_source=detection.source,
                    ambiguous=detection.ambiguous,
                    fallback_used=False,
                )
            return TtsRouteDecision(
                language="en",
                provider=self._de_tts,
                backend_name=self._de_tts.name,
                detection_source=detection.source,
                ambiguous=detection.ambiguous,
                fallback_used=True,
                fallback_reason=fallback_reason or "english TTS backend unavailable",
            )

        return TtsRouteDecision(
            language="de",
            provider=self._de_tts,
            backend_name=self._de_tts.name,
            detection_source=detection.source,
            ambiguous=detection.ambiguous,
            fallback_used=False,
        )

    def _record_decision(
        self,
        decision: TtsRouteDecision,
        *,
        sample_rate: int | None = None,
    ) -> None:
        with self._lock:
            self._last_language = decision.language
            self._last_backend = decision.backend_name
            self._last_detection_source = decision.detection_source
            self._last_fallback_used = decision.fallback_used
            if sample_rate is not None and sample_rate > 0:
                self._last_sample_rate = sample_rate

    def synthesize_stream_for_decision(
        self,
        decision: TtsRouteDecision,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
        on_route: Callable[[TtsRouteDecision], None] | None = None,
    ) -> Iterator[PcmChunk]:
        """Synthesize using `decision`, preserving native sample rates with runtime EN fallback."""
        if cancel_event is not None and cancel_event.is_set():
            return

        active_decision = decision
        self._record_decision(active_decision)
        if on_route is not None:
            on_route(active_decision)

        yielded_any = False
        try:
            for chunk in active_decision.provider.synthesize_stream(
                text,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    return
                yielded_any = True
                self._record_decision(active_decision, sample_rate=chunk.sample_rate)
                yield chunk
            return
        except Exception as exc:
            # Only fall back to German/primary TTS if the English backend failed before yielding
            # any audio chunk and the turn was not cancelled.
            if (
                yielded_any
                or active_decision.provider is self._de_tts
                or (cancel_event is not None and cancel_event.is_set())
            ):
                raise
            reason = f"english TTS synthesis failed: {exc}"
            with self._lock:
                self._en_available = False
                self._en_preloaded = False
                self._en_fallback_reason = reason
            active_decision = TtsRouteDecision(
                language=active_decision.language,
                provider=self._de_tts,
                backend_name=self._de_tts.name,
                detection_source=active_decision.detection_source,
                ambiguous=active_decision.ambiguous,
                fallback_used=True,
                fallback_reason=reason,
            )
            self._record_decision(active_decision)
            if on_route is not None:
                on_route(active_decision)

        for chunk in self._de_tts.synthesize_stream(text, cancel_event=cancel_event):
            if cancel_event is not None and cancel_event.is_set():
                return
            self._record_decision(active_decision, sample_rate=chunk.sample_rate)
            yield chunk

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
        prompt_language: LanguageCode = "auto",
        prompt_text: str | None = None,
        on_route: Callable[[TtsRouteDecision], None] | None = None,
    ) -> Iterator[PcmChunk]:
        """Classify `text` and stream s16le mono PCM from the selected language backend."""
        decision = self.select_backend(
            text,
            prompt_language=prompt_language,
            prompt_text=prompt_text,
        )
        yield from self.synthesize_stream_for_decision(
            decision,
            text,
            cancel_event=cancel_event,
            on_route=on_route,
        )

    def status_snapshot(
        self,
        *,
        redact: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        """Return a JSON-safe, optionally redacted readiness & routing telemetry snapshot."""
        with self._lock:
            reason = self._en_fallback_reason
            if reason is not None and redact is not None:
                reason = redact(reason)
            return {
                "enabled": True,
                "de_backend": self._de_tts.name,
                "en_backend": self._en_tts.name if self._en_tts is not None else None,
                "de_preloaded": self._de_preloaded,
                "en_preloaded": self._en_preloaded,
                "en_ready": bool(self._en_available and self._en_tts is not None),
                "fallback_active": not bool(self._en_available and self._en_tts is not None),
                "fallback_reason": reason,
                "default_language": self._default_language,
                "last_language": self._last_language,
                "last_backend": self._last_backend,
                "last_sample_rate": self._last_sample_rate,
                "last_detection_source": self._last_detection_source,
                "last_fallback_used": self._last_fallback_used,
            }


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
