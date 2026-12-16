"""Swappable local Speech-to-Text and Text-to-Speech providers."""

from __future__ import annotations

from hushfin.voice.stt import MockStt, OnnxAsrStt, is_local_stt_available
from hushfin.voice.tts import (
    KartoffelTinyVocaTts,
    LocalOnnxTts,
    MockTts,
    SynthToneTts,
    is_kartoffel_tts_available,
    is_local_tts_available,
)

__all__ = [
    "KartoffelTinyVocaTts",
    "LocalOnnxTts",
    "MockStt",
    "MockTts",
    "OnnxAsrStt",
    "SynthToneTts",
    "is_kartoffel_tts_available",
    "is_local_stt_available",
    "is_local_tts_available",
]
