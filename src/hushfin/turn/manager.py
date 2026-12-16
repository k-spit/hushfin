"""Push-to-Talk finite state machine and local speech barge-in / emergency stop manager.

Domain separation guarantee:
    `barge_in()` and `emergency_stop()` operate strictly on local TTS synthesis and local
    PipeWire audio playback. They hold no Orca write capability and NEVER cancel or stop
    Orca NEXUS workers.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TextIO

from hushfin.audio.pipewire import zero_bytearray
from hushfin.interfaces import (
    AudioIO,
    LanguageCode,
    OrcaReadAdapter,
    Redactor,
    SttProvider,
    Transcript,
    TtsProvider,
    TurnState,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Outcome of a single Push-to-Talk voice turn."""

    transcript: Transcript
    redacted_text: str
    response_text: str
    spoken: bool
    interrupted: bool
    playback_ms: float
    flush_latency_ms: float | None = None


class TurnManager:
    """Manages IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE transitions."""

    def __init__(
        self,
        *,
        audio: AudioIO,
        stt: SttProvider,
        tts: TtsProvider,
        redactor: Redactor | None = None,
        audit_logger: AuditLogger | None = None,
        orca_read: OrcaReadAdapter | None = None,
        keep_audio: bool = False,
        language: LanguageCode = "en",
    ) -> None:
        self._audio = audio
        self._stt = stt
        self._tts = tts
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._audit = audit_logger
        self._orca_read = orca_read
        self._keep_audio = keep_audio
        self._language: LanguageCode = language

        self._lock = threading.Lock()
        self._state: TurnState = TurnState.IDLE
        self._capture_stop_event = threading.Event()
        self._tts_cancel_event = threading.Event()
        self._last_flush_ms: float | None = None
        self._turn_count: int = 0

    @property
    def state(self) -> TurnState:
        with self._lock:
            return self._state

    @property
    def keep_audio(self) -> bool:
        return self._keep_audio

    @property
    def last_flush_ms(self) -> float | None:
        with self._lock:
            return self._last_flush_ms

    def status_dict(self) -> dict[str, Any]:
        """Return a JSON-safe status snapshot for the local control socket."""
        with self._lock:
            return {
                "state": self._state.value,
                "turns_completed": self._turn_count,
                "keep_audio": self._keep_audio,
                "language": self._language,
                "last_flush_ms": self._last_flush_ms,
                "stt_provider": self._stt.name,
                "tts_provider": self._tts.name,
            }

    def _set_state(self, new_state: TurnState) -> None:
        with self._lock:
            self._state = new_state

    def barge_in(self) -> float:
        """Immediately cancel local TTS synthesis and flush PipeWire output (< 50 ms target).

        Strictly local: never cancels, interrupts, or signals any Orca worker.
        """
        t0 = time.perf_counter()
        self._tts_cancel_event.set()
        self._capture_stop_event.set()
        flush_ms = self._audio.flush()
        total_ms = max(flush_ms, (time.perf_counter() - t0) * 1000.0)
        with self._lock:
            self._last_flush_ms = total_ms
            self._state = TurnState.IDLE
        if self._audit is not None:
            self._audit.log_event(
                "barge_in",
                {"flush_latency_ms": round(total_ms, 3), "scope": "local_audio_only"},
            )
        return total_ms

    def emergency_stop(self) -> float:
        """Local emergency stop alias: halts capture/playback and transitions to IDLE.

        Strictly local: never cancels or signals any Orca worker.
        """
        t0 = time.perf_counter()
        self._tts_cancel_event.set()
        self._capture_stop_event.set()
        flush_ms = self._audio.flush()
        total_ms = max(flush_ms, (time.perf_counter() - t0) * 1000.0)
        with self._lock:
            self._last_flush_ms = total_ms
            self._state = TurnState.IDLE
        if self._audit is not None:
            self._audit.log_event(
                "emergency_stop",
                {"flush_latency_ms": round(total_ms, 3), "scope": "local_audio_only"},
            )
        return total_ms

    def speak(self, text: str) -> tuple[bool, float]:
        """Synthesize and stream text through the target output node.

        Returns `(completed_without_interrupt, elapsed_ms)`.
        """
        redacted = self._redactor.redact_text(text).text
        self._tts_cancel_event.clear()
        self._set_state(TurnState.SPEAKING)
        interrupted = False
        elapsed_ms = 0.0
        try:
            chunks = self._tts.synthesize_stream(
                redacted,
                cancel_event=self._tts_cancel_event,
            )
            elapsed_ms = self._audio.play_stream(
                chunks,
                cancel_event=self._tts_cancel_event,
            )
            interrupted = self._tts_cancel_event.is_set()
        finally:
            self._set_state(TurnState.IDLE)
        return (not interrupted), elapsed_ms

    def run_ptt_turn(
        self,
        *,
        stop_capture_event: threading.Event | None = None,
        max_capture_seconds: float = 15.0,
        language: LanguageCode | None = None,
        response_builder: Callable[[str], str] | None = None,
        speak_response: bool = True,
    ) -> TurnResult:
        """Execute a complete Push-to-Talk turn: LISTENING -> THINKING -> SPEAKING -> IDLE."""
        active_lang = language if language is not None else self._language
        self._capture_stop_event.clear()
        self._tts_cancel_event.clear()

        if stop_capture_event is not None:
            capture_event = stop_capture_event
        else:
            capture_event = self._capture_stop_event

        self._set_state(TurnState.LISTENING)
        pcm = bytearray()
        try:
            pcm = self._audio.capture_16k(
                capture_event,
                max_seconds=max_capture_seconds,
            )
            self._set_state(TurnState.THINKING)
            transcript = self._stt.transcribe(
                pcm,
                sample_rate=16000,
                language=active_lang,
            )
        finally:
            if not self._keep_audio:
                zero_bytearray(pcm)

        redacted_res = self._redactor.redact_text(transcript.text)
        redacted_text = redacted_res.text

        if response_builder is not None:
            response_text = response_builder(redacted_text)
        else:
            response_text = self._default_response_for(redacted_text)

        redacted_response = self._redactor.redact_text(response_text).text

        spoken = False
        interrupted = False
        playback_ms = 0.0
        if speak_response and redacted_response:
            completed, playback_ms = self.speak(redacted_response)
            spoken = completed
            interrupted = not completed
        else:
            self._set_state(TurnState.IDLE)

        with self._lock:
            self._turn_count += 1
            flush_ms = self._last_flush_ms if interrupted else None

        if self._audit is not None:
            self._audit.log_event(
                "ptt_turn",
                {
                    "language": transcript.language,
                    "stt_provider": transcript.provider,
                    "stt_model": transcript.model,
                    "stt_latency_ms": round(transcript.latency_ms, 3),
                    "transcript": redacted_text,
                    "response": redacted_response,
                    "spoken": spoken,
                    "interrupted": interrupted,
                    "playback_ms": round(playback_ms, 3),
                    "keep_audio": self._keep_audio,
                },
            )

        return TurnResult(
            transcript=transcript,
            redacted_text=redacted_text,
            response_text=redacted_response,
            spoken=spoken,
            interrupted=interrupted,
            playback_ms=playback_ms,
            flush_latency_ms=flush_ms,
        )

    def _default_response_for(self, transcript_text: str) -> str:
        lowered = transcript_text.lower()
        if self._orca_read is not None and any(
            kw in lowered for kw in ("status", "waiting", "nexus", "agent", "working")
        ):
            snap = self._orca_read.fetch_status_snapshot()
            if snap.speech_summary:
                return snap.speech_summary
        if not transcript_text.strip():
            return "No speech detected."
        return f"Heard: {transcript_text.strip()}"


def run_interactive_listen(
    manager: TurnManager,
    *,
    dry_run: bool = False,
    once: bool = False,
    language: LanguageCode = "en",
    orca_read: OrcaReadAdapter | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> list[TurnResult]:
    """Run an interactive (or `--dry-run --once` automated) Push-to-Talk loop."""
    in_stream = input_stream if input_stream is not None else sys.stdin
    out_stream = output_stream if output_stream is not None else sys.stdout
    results: list[TurnResult] = []

    if dry_run and once:
        stop_ev = threading.Event()
        stop_ev.set()
        result = manager.run_ptt_turn(
            stop_capture_event=stop_ev,
            max_capture_seconds=0.1,
            language=language,
            speak_response=True,
        )
        results.append(result)
        out_stream.write(
            f"[dry-run] transcript={result.redacted_text!r} "
            f"response={result.response_text!r} spoken={result.spoken}\n"
        )
        out_stream.flush()
        return results

    out_stream.write(
        "Hushfin PTT ready: press [Enter] to start/stop recording, "
        "'s'+Enter to speak Orca status, 'q'+Enter or Ctrl+C to exit.\n"
    )
    out_stream.flush()

    while True:
        try:
            cmd_line = in_stream.readline()
        except KeyboardInterrupt:
            manager.emergency_stop()
            break
        if cmd_line == "":
            break
        cmd = cmd_line.strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        if cmd == "s":
            if orca_read is not None:
                snap = orca_read.fetch_status_snapshot()
                summary = snap.speech_summary or "Orca status unavailable."
            else:
                summary = "Orca read adapter is not configured."
            out_stream.write(f"[status] {summary}\n")
            out_stream.flush()
            manager.speak(summary)
            if once:
                break
            continue

        stop_ev = threading.Event()
        if dry_run:
            stop_ev.set()
        else:
            out_stream.write("Listening... press [Enter] to finish PTT.\n")
            out_stream.flush()

            def _wait_enter(ev: threading.Event = stop_ev) -> None:
                try:
                    in_stream.readline()
                finally:
                    ev.set()

            waiter = threading.Thread(target=_wait_enter, daemon=True)
            waiter.start()

        try:
            result = manager.run_ptt_turn(
                stop_capture_event=stop_ev,
                language=language,
                speak_response=True,
            )
            results.append(result)
            out_stream.write(f"[heard] {result.redacted_text}\n[reply] {result.response_text}\n")
            out_stream.flush()
        except KeyboardInterrupt:
            manager.emergency_stop()
            break

        if once:
            break

    return results
