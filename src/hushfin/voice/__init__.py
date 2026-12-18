"""Swappable local Speech-to-Text and Text-to-Speech providers."""

from __future__ import annotations

from hushfin.voice.lang import LanguageDetection, detect_spoken_language, score_de_en
from hushfin.voice.stt import MockStt, OnnxAsrStt, is_local_stt_available
from hushfin.voice.tts import (
    BilingualTtsRouter,
    KartoffelTinyVocaTts,
    LocalOnnxTts,
    MockTts,
    SynthToneTts,
    TtsRouteDecision,
    is_kartoffel_tts_available,
    is_local_tts_available,
)

__all__ = [
    "BilingualTtsRouter",
    "KartoffelTinyVocaTts",
    "LanguageDetection",
    "LocalOnnxTts",
    "MockStt",
    "MockTts",
    "OnnxAsrStt",
    "SynthToneTts",
    "TtsRouteDecision",
    "detect_spoken_language",
    "is_kartoffel_tts_available",
    "is_local_stt_available",
    "is_local_tts_available",
    "score_de_en",
]
