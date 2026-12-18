"""Push-to-Talk finite state machine and local speech barge-in / emergency stop manager.

Domain separation guarantee:
    `barge_in()` and `emergency_stop()` operate strictly on local TTS synthesis and local
    PipeWire audio capture/playback. They hold no Orca write capability and NEVER cancel or stop
    Orca NEXUS workers.
"""

from __future__ import annotations

import io
import select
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
from hushfin.orca.adapter import is_status_query
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.tts import BilingualTtsRouter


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
        self._active_capture_stop_event: threading.Event | None = None
        self._tts_cancel_event = threading.Event()
        self._abort_generation: int = 0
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
                "tts_bilingual": isinstance(self._tts, BilingualTtsRouter),
            }

    def _set_state(self, new_state: TurnState) -> None:
        with self._lock:
            self._state = new_state

    def _is_aborted(self, start_generation: int) -> bool:
        with self._lock:
            return self._abort_generation != start_generation

    def _trigger_local_stop(self, audit_event: str) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._abort_generation += 1
            active_capture_ev = self._active_capture_stop_event
        self._tts_cancel_event.set()
        self._capture_stop_event.set()
        if active_capture_ev is not None:
            active_capture_ev.set()
        flush_ms = self._audio.flush()
        total_ms = max(flush_ms, (time.perf_counter() - t0) * 1000.0)
        with self._lock:
            self._last_flush_ms = total_ms
            self._state = TurnState.IDLE
        if self._audit is not None:
            self._audit.log_event(
                audit_event,
                {"flush_latency_ms": round(total_ms, 3), "scope": "local_audio_only"},
            )
        return total_ms

    def barge_in(self) -> float:
        """Immediately cancel local capture/TTS and flush PipeWire (< 50 ms target).

        Strictly local: never cancels, interrupts, or signals any Orca worker.
        """
        return self._trigger_local_stop("barge_in")

    def emergency_stop(self) -> float:
        """Local emergency stop alias: halts capture/playback and transitions to IDLE.

        Strictly local: never cancels or signals any Orca worker.
        """
        return self._trigger_local_stop("emergency_stop")

    def speak(
        self,
        text: str,
        *,
        _expected_abort_gen: int | None = None,
        prompt_language: LanguageCode = "auto",
        prompt_text: str | None = None,
    ) -> tuple[bool, float]:
        """Synthesize and stream text through the target output node.

        Returns `(completed_without_interrupt, elapsed_ms)`.
        """
        redacted = self._redactor.redact_text(text).text
        with self._lock:
            if _expected_abort_gen is not None and self._abort_generation != _expected_abort_gen:
                self._state = TurnState.IDLE
                return False, 0.0
            self._tts_cancel_event.clear()
            self._state = TurnState.SPEAKING

        interrupted = False
        elapsed_ms = 0.0
        try:
            if isinstance(self._tts, BilingualTtsRouter):
                chunks = self._tts.synthesize_stream(
                    redacted,
                    cancel_event=self._tts_cancel_event,
                    prompt_language=prompt_language,
                    prompt_text=prompt_text,
                )
            else:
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

        if stop_capture_event is not None:
            capture_event = stop_capture_event
        else:
            capture_event = self._capture_stop_event

        with self._lock:
            self._capture_stop_event.clear()
            self._tts_cancel_event.clear()
            start_gen = self._abort_generation
            self._active_capture_stop_event = capture_event
            self._state = TurnState.LISTENING

        pcm = bytearray()
        transcript: Transcript | None = None
        aborted_during_capture = False
        try:
            try:
                pcm = self._audio.capture_16k(
                    capture_event,
                    max_seconds=max_capture_seconds,
                )
            finally:
                with self._lock:
                    if self._active_capture_stop_event is capture_event:
                        self._active_capture_stop_event = None

            if self._is_aborted(start_gen):
                aborted_during_capture = True
            else:
                self._set_state(TurnState.THINKING)
                transcript = self._stt.transcribe(
                    pcm,
                    sample_rate=16000,
                    language=active_lang,
                )
        finally:
            if not self._keep_audio:
                zero_bytearray(pcm)

        if aborted_during_capture or transcript is None:
            self._set_state(TurnState.IDLE)
            empty_transcript = Transcript(
                text="",
                language=active_lang,
                latency_ms=0.0,
                provider=self._stt.name,
                model="",
            )
            with self._lock:
                self._turn_count += 1
                flush_ms = self._last_flush_ms
            if self._audit is not None:
                self._audit.log_event(
                    "ptt_turn",
                    {
                        "language": active_lang,
                        "stt_provider": self._stt.name,
                        "stt_model": "",
                        "stt_latency_ms": 0.0,
                        "transcript": "",
                        "response": "",
                        "spoken": False,
                        "interrupted": True,
                        "playback_ms": 0.0,
                        "keep_audio": self._keep_audio,
                    },
                )
            return TurnResult(
                transcript=empty_transcript,
                redacted_text="",
                response_text="",
                spoken=False,
                interrupted=True,
                playback_ms=0.0,
                flush_latency_ms=flush_ms,
            )

        redacted_res = self._redactor.redact_text(transcript.text)
        redacted_text = redacted_res.text

        if self._is_aborted(start_gen):
            self._set_state(TurnState.IDLE)
            with self._lock:
                self._turn_count += 1
                flush_ms = self._last_flush_ms
            if self._audit is not None:
                self._audit.log_event(
                    "ptt_turn",
                    {
                        "language": transcript.language,
                        "stt_provider": transcript.provider,
                        "stt_model": transcript.model,
                        "stt_latency_ms": round(transcript.latency_ms, 3),
                        "transcript": redacted_text,
                        "response": "",
                        "spoken": False,
                        "interrupted": True,
                        "playback_ms": 0.0,
                        "keep_audio": self._keep_audio,
                    },
                )
            return TurnResult(
                transcript=transcript,
                redacted_text=redacted_text,
                response_text="",
                spoken=False,
                interrupted=True,
                playback_ms=0.0,
                flush_latency_ms=flush_ms,
            )

        if response_builder is not None:
            response_text = response_builder(redacted_text)
        else:
            response_text = self._default_response_for(redacted_text, language=active_lang)

        redacted_response = self._redactor.redact_text(response_text).text

        spoken = False
        interrupted = False
        attempted_speech = False
        playback_ms = 0.0
        if self._is_aborted(start_gen):
            self._set_state(TurnState.IDLE)
            interrupted = True
        elif speak_response and redacted_response:
            attempted_speech = True
            completed, playback_ms = self.speak(
                redacted_response,
                _expected_abort_gen=start_gen,
                prompt_language=active_lang,
                prompt_text=redacted_text,
            )
            spoken = completed
            interrupted = not completed
        else:
            self._set_state(TurnState.IDLE)

        with self._lock:
            self._turn_count += 1
            flush_ms = self._last_flush_ms if interrupted else None

        if self._audit is not None:
            turn_payload: dict[str, Any] = {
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
            }
            if attempted_speech and isinstance(self._tts, BilingualTtsRouter):
                snap = self._tts.status_snapshot(
                    redact=lambda text: self._redactor.redact_text(text).text
                )
                turn_payload["tts_language"] = snap["last_language"]
                turn_payload["tts_backend"] = snap["last_backend"]
                turn_payload["tts_sample_rate"] = snap["last_sample_rate"]
                turn_payload["tts_fallback_used"] = snap["last_fallback_used"]
            self._audit.log_event("ptt_turn", turn_payload)

        return TurnResult(
            transcript=transcript,
            redacted_text=redacted_text,
            response_text=redacted_response,
            spoken=spoken,
            interrupted=interrupted,
            playback_ms=playback_ms,
            flush_latency_ms=flush_ms,
        )

    def _default_response_for(
        self,
        transcript_text: str,
        language: LanguageCode | None = None,
    ) -> str:
        active_lang: LanguageCode = language if language is not None else self._language
        if self._orca_read is not None and is_status_query(transcript_text):
            snap = self._orca_read.fetch_status_snapshot(language=active_lang)
            if snap.speech_summary:
                return snap.speech_summary
        cleaned = transcript_text.strip()
        if not cleaned:
            return "Keine Sprache erkannt." if active_lang == "de" else "No speech detected."
        if active_lang == "de":
            return f"Verstanden: {cleaned}"
        return f"Heard: {cleaned}"


def _stream_fileno(stream: TextIO) -> int | None:
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return None
    return fd if isinstance(fd, int) and fd >= 0 else None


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
                snap = orca_read.fetch_status_snapshot(language=language)
                fallback = (
                    "Orca-Status nicht verfügbar."
                    if language == "de"
                    else "Orca status unavailable."
                )
                summary = snap.speech_summary or fallback
            else:
                summary = (
                    "Orca-Leseadapter ist nicht konfiguriert."
                    if language == "de"
                    else "Orca read adapter is not configured."
                )
            out_stream.write(f"[status] {summary}\n")
            out_stream.flush()
            manager.speak(summary)
            if once:
                break
            continue

        stop_ev = threading.Event()
        waiter: threading.Thread | None = None
        if dry_run:
            stop_ev.set()
        else:
            out_stream.write("Listening... press [Enter] to finish PTT.\n")
            out_stream.flush()
            stream_fd = _stream_fileno(in_stream)

            if stream_fd is not None:
                def _wait_enter_select(
                    ev: threading.Event = stop_ev,
                    fd: int = stream_fd,
                ) -> None:
                    try:
                        while not ev.is_set():
                            ready, _, _ = select.select([fd], [], [], 0.05)
                            if ev.is_set():
                                return
                            if ready:
                                in_stream.readline()
                                ev.set()
                                return
                    except (OSError, ValueError):
                        ev.set()

                waiter = threading.Thread(target=_wait_enter_select, daemon=True)
            else:
                def _wait_enter_fallback(ev: threading.Event = stop_ev) -> None:
                    try:
                        in_stream.readline()
                    finally:
                        ev.set()

                waiter = threading.Thread(target=_wait_enter_fallback, daemon=True)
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
        finally:
            stop_ev.set()
            if waiter is not None:
                waiter.join(timeout=0.2)

        if once:
            break

    return results
