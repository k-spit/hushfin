"""Typed protocols and domain models for Hushfin subsystems."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

LanguageCode = Literal["en", "de", "auto"]
SpokenLanguage = Literal["en", "de"]
DEFAULT_KARTOFFEL_VOICE = "m10"
DEFAULT_PIPER_EN_VOICE = "en_US-lessac-medium"


class TurnState(StrEnum):
    """Push-to-Talk voice turn finite state machine states."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class DaemonState(StrEnum):
    """Warm daemon toggle finite state machine states."""

    IDLE = "IDLE"
    LISTENING_NEXUS = "LISTENING_NEXUS"
    LISTENING_DICTATE = "LISTENING_DICTATE"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"


@dataclass(frozen=True, slots=True)
class AudioDevice:
    """Discovered PipeWire audio source or sink."""

    index: int
    name: str
    description: str
    kind: Literal["source", "sink"]
    mute: bool
    state: str = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class AudioHealth:
    """Non-mutating PipeWire discovery and health summary."""

    ok: bool
    input_device: AudioDevice | None
    output_device: AudioDevice | None
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Transcript:
    """Speech-to-text transcription result."""

    text: str
    language: str
    latency_ms: float
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class PcmChunk:
    """Raw mono s16le PCM audio chunk."""

    data: bytes
    sample_rate: int = 24000
    channels: int = 1
    sample_width: int = 2
    text_segment: str = ""


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redaction output metadata; never stores raw secret material."""

    text: str
    redacted: bool
    match_count: int
    rule_ids: tuple[str, ...] = ()
    backend: Literal["mcp-cordon", "builtin-fallback"] = "builtin-fallback"


@dataclass(frozen=True, slots=True)
class OrcaStatusSnapshot:
    """Read-only snapshot of Orca NEXUS items, active work, and agents."""

    ok: bool
    bot_name: str
    home_chat_present: bool
    open_item_count: int
    waiting_item_count: int
    in_progress_item_count: int
    needs_you_titles: tuple[str, ...] = ()
    active_work_count: int = 0
    working_agent_count: int = 0
    total_agent_count: int = 0
    query_latency_ms: float = 0.0
    speech_summary: str = ""
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ControlResponse:
    """Response returned by the local Unix domain control socket."""

    ok: bool
    command: str
    state: str = ""
    detail: str = ""
    flush_latency_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AudioIO(Protocol):
    """Explicit PipeWire-node audio capture, playback, and immediate flush."""

    def target_nodes(self) -> tuple[str | None, str | None]:
        """Return resolved (input_node_name, output_node_name) without mutating system state."""
        ...

    def check_health(self) -> AudioHealth:
        """Inspect PipeWire nodes and report mute warnings or missing targets."""
        ...

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 30.0,
    ) -> bytearray:
        """Capture mono 16 kHz s16le PCM into a mutable bytearray until stop_event or timeout."""
        ...

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        """Stream s16le mono PCM chunks to the target output node. Returns elapsed ms."""
        ...

    def flush(self) -> float:
        """Immediately halt active playback and return measured flush latency in milliseconds."""
        ...


@runtime_checkable
class SttProvider(Protocol):
    """Swappable Speech-to-Text provider contract."""

    @property
    def name(self) -> str:
        """Human-readable provider identifier."""
        ...

    def transcribe(
        self,
        pcm_s16le: bytes | bytearray | memoryview,
        *,
        sample_rate: int = 16000,
        language: LanguageCode = "en",
    ) -> Transcript:
        """Transcribe raw 16-bit signed little-endian mono PCM audio."""
        ...


@runtime_checkable
class TtsProvider(Protocol):
    """Swappable Text-to-Speech provider contract."""

    @property
    def name(self) -> str:
        """Human-readable provider identifier."""
        ...

    @property
    def sample_rate(self) -> int:
        """Output PCM sample rate in Hz."""
        ...

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        """Yield s16le mono PCM chunks, aborting promptly when cancel_event is set."""
        ...


@runtime_checkable
class Redactor(Protocol):
    """Secret and excluded-project redaction boundary."""

    @property
    def backend(self) -> Literal["mcp-cordon", "builtin-fallback"]:
        """Active redaction engine."""
        ...

    def redact_text(self, text: str) -> RedactionResult:
        """Redact sensitive patterns from a string."""
        ...

    def redact_value(self, value: Any) -> tuple[Any, RedactionResult]:
        """Recursively redact sensitive patterns from structured data."""
        ...


@runtime_checkable
class OrcaReadAdapter(Protocol):
    """Strictly read-only Orca CLI status inspection contract."""

    def fetch_status_snapshot(self, *, language: LanguageCode = "en") -> OrcaStatusSnapshot:
        """Query read-only Orca endpoints and return a speech-safe status snapshot."""
        ...
