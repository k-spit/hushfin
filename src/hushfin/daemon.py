"""Warm Hushfin voice daemon and toggle state machine (`IDLE|LISTENING_*|PROCESSING|SPEAKING`)."""

from __future__ import annotations

import inspect
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from hushfin.audio.cues import CuePlayer
from hushfin.audio.pipewire import PipeWireError, zero_bytearray
from hushfin.clipboard.wayland import ClipboardAdapter, ClipboardError, DryRunClipboard
from hushfin.control.socket import ControlSocketServer
from hushfin.interfaces import (
    AudioHealth,
    AudioIO,
    ControlResponse,
    DaemonState,
    LanguageCode,
    OrcaReadAdapter,
    OrcaStatusSnapshot,
    PcmChunk,
    Redactor,
    SttProvider,
    TtsProvider,
)
from hushfin.orca.adapter import is_status_query
from hushfin.orca.bridge import (
    OrcaBridgeCancelledError,
    OrcaBridgeDisabledError,
    OrcaBridgeError,
    OrcaVoiceBridge,
    disabled_bridge_message,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor

ToggleMode = Literal["nexus", "dictate"]


class DaemonDryRunAudioIO:
    """In-memory audio I/O for `hushfin daemon --dry-run` with realistic stop/flush waits."""

    def __init__(self) -> None:
        self._flush_event = threading.Event()
        self._lock = threading.Lock()
        self._flush_seq = 0

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("dry-run-input", "dry-run-output")

    def check_health(self) -> AudioHealth:
        return AudioHealth(ok=True, input_device=None, output_device=None)

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 120.0,
    ) -> bytearray:
        with self._lock:
            start_seq = self._flush_seq
        deadline = time.monotonic() + max(0.05, float(max_seconds))
        while not stop_event.is_set():
            with self._lock:
                if self._flush_seq != start_seq:
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            stop_event.wait(timeout=min(0.02, remaining))
        return bytearray(b"\x01\x02" * 1600)

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._flush_event.clear()
            start_seq = self._flush_seq
        for chunk in chunks:
            with self._lock:
                flushed = self._flush_event.is_set() or self._flush_seq != start_seq
            if flushed or (cancel_event is not None and cancel_event.is_set()):
                break
            _ = len(chunk.data)
        return (time.perf_counter() - t0) * 1000.0

    def flush(self) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._flush_seq += 1
            self._flush_event.set()
        return (time.perf_counter() - t0) * 1000.0


class DryRunOrcaReadAdapter:
    """Deterministic offline Orca status double for `hushfin daemon --dry-run`."""

    def __init__(self, *, bot_name: str = "NEXUS") -> None:
        self._bot_name = bot_name

    @staticmethod
    def is_status_query(text: str) -> bool:
        """Return True when a transcript is a pure local status query."""
        return is_status_query(text)

    def fetch_status_snapshot(self, *, language: LanguageCode = "en") -> OrcaStatusSnapshot:
        summary = (
            f"{self._bot_name} hat keine offenen Elemente. Derzeit sind keine Worker aktiv."
            if language == "de"
            else (
                f"{self._bot_name} has no items waiting on you. "
                "No agents are actively working right now."
            )
        )
        return OrcaStatusSnapshot(
            ok=True,
            bot_name=self._bot_name,
            home_chat_present=True,
            open_item_count=0,
            waiting_item_count=0,
            in_progress_item_count=0,
            query_latency_ms=0.1,
            speech_summary=summary,
        )


def _try_preload_stt(stt: SttProvider, language: LanguageCode) -> None:
    preload_fn = getattr(stt, "preload", None)
    if callable(preload_fn):
        sig = inspect.signature(preload_fn)
        if "language" in sig.parameters:
            preload_fn(language=language)
        else:
            preload_fn()


def _try_preload_tts(tts: TtsProvider) -> None:
    preload_fn = getattr(tts, "preload", None)
    if callable(preload_fn):
        preload_fn()


class HushfinDaemon:
    """Thread-safe warm daemon coordinating toggle capture, dictation, Orca bridge, and TTS."""

    def __init__(
        self,
        *,
        audio: AudioIO,
        stt: SttProvider,
        tts: TtsProvider,
        redactor: Redactor | None = None,
        audit_logger: AuditLogger | None = None,
        orca_read: OrcaReadAdapter | None = None,
        orca_bridge: OrcaVoiceBridge | None = None,
        clipboard: ClipboardAdapter | None = None,
        socket_path: Path | None = None,
        language: LanguageCode = "auto",
        keep_audio: bool = False,
        max_capture_seconds: float = 120.0,
        audio_cues: bool = True,
        audit_dictation_text: bool = False,
        orca_prompt_bridge: bool = False,
        preload: bool = True,
        dry_run: bool = False,
        install_sigusr1: bool = True,
    ) -> None:
        self._audio = audio
        self._stt = stt
        self._tts = tts
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._audit = audit_logger
        self._orca_read = orca_read
        self._orca_bridge = orca_bridge
        self._clipboard: ClipboardAdapter = (
            clipboard
            if clipboard is not None
            else DryRunClipboard(redactor=self._redactor, redact_dictation=True)
        )
        self._socket_path = socket_path
        self._language: LanguageCode = language
        self._keep_audio = bool(keep_audio)
        self._max_capture_seconds = max(0.05, float(max_capture_seconds))
        self._audio_cues_enabled = bool(audio_cues)
        self._audit_dictation_text = bool(audit_dictation_text)
        self._orca_prompt_bridge = bool(orca_prompt_bridge)
        self._preload_enabled = bool(preload) and not bool(dry_run)
        self._dry_run = bool(dry_run)
        self._install_sigusr1 = bool(install_sigusr1)

        self._cues = CuePlayer(audio, enabled=self._audio_cues_enabled)

        self._lock = threading.Lock()
        self._toggle_start_lock = threading.Lock()
        self._state: DaemonState = DaemonState.IDLE
        self._active_mode: ToggleMode | None = None
        self._turn_generation: int = 0
        self._capture_stop_event: threading.Event | None = None
        self._cancel_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._last_flush_ms: float | None = None
        self._turns_completed: int = 0
        self._preloaded: bool = False
        self._last_error: str | None = None
        self._shutting_down: bool = False
        self._server: ControlSocketServer | None = None

    @property
    def state(self) -> DaemonState:
        with self._lock:
            return self._state

    @property
    def preloaded(self) -> bool:
        with self._lock:
            return self._preloaded

    @property
    def cue_player(self) -> CuePlayer:
        return self._cues

    def _is_current_gen(self, gen: int) -> bool:
        with self._lock:
            return self._turn_generation == gen

    def preload_models(self) -> bool:
        """Preload STT and TTS models into memory when enabled and not in `--dry-run`."""
        if not self._preload_enabled:
            return False
        _try_preload_stt(self._stt, self._language)
        _try_preload_tts(self._tts)
        with self._lock:
            self._preloaded = True
        return True

    def _status_dict_unlocked(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "mode": self._active_mode,
            "turns_completed": self._turns_completed,
            "language": self._language,
            "keep_audio": self._keep_audio,
            "audio_cues": self._audio_cues_enabled,
            "orca_prompt_bridge": self._orca_prompt_bridge,
            "dry_run": self._dry_run,
            "preloaded": self._preloaded,
            "last_flush_ms": self._last_flush_ms,
            "last_error": self._last_error,
            "stt_provider": self._stt.name,
            "tts_provider": self._tts.name,
        }

    def status_dict(self) -> dict[str, Any]:
        """Return a JSON-safe status snapshot for the control socket."""
        with self._lock:
            return self._status_dict_unlocked()

    def _reject_start_if_unavailable_unlocked(
        self,
        canonical_cmd: str,
    ) -> ControlResponse | None:
        if self._shutting_down:
            return ControlResponse(
                ok=False,
                command=canonical_cmd,
                state=self._state.value,
                detail="daemon is shutting down",
                extra=self._status_dict_unlocked(),
            )
        if self._state != DaemonState.IDLE:
            return ControlResponse(
                ok=False,
                command=canonical_cmd,
                state=self._state.value,
                detail=f"daemon busy in state {self._state.value}",
                extra=self._status_dict_unlocked(),
            )
        return None

    def handle_toggle(self, mode: str = "nexus") -> ControlResponse:
        """Handle `TOGGLE NEXUS` or `TOGGLE DICTATE` according to current daemon state."""
        normalized_mode: ToggleMode
        lowered = mode.strip().lower()
        if lowered == "dictate":
            normalized_mode = "dictate"
        elif lowered == "nexus":
            normalized_mode = "nexus"
        else:
            return ControlResponse(
                ok=False,
                command="TOGGLE",
                state=self.state.value,
                detail=f"unsupported toggle mode {mode!r}",
                extra=self.status_dict(),
            )

        canonical_cmd = f"TOGGLE {normalized_mode.upper()}"

        with self._lock:
            current_state = self._state
            shutting_down = self._shutting_down

        if shutting_down:
            return ControlResponse(
                ok=False,
                command=canonical_cmd,
                state=current_state.value,
                detail="daemon is shutting down",
                extra=self.status_dict(),
            )

        if current_state in (DaemonState.LISTENING_NEXUS, DaemonState.LISTENING_DICTATE):
            return self._stop_listening_and_process(canonical_cmd, normalized_mode)

        if current_state in (DaemonState.PROCESSING, DaemonState.SPEAKING):
            flush_ms = self._abort_active_turn(
                audit_event="daemon_barge_in",
                play_cancel_cue=False,
            )
            return ControlResponse(
                ok=True,
                command=canonical_cmd,
                state=DaemonState.IDLE.value,
                detail="interrupted",
                flush_latency_ms=flush_ms,
                extra=self.status_dict(),
            )

        # IDLE -> check mic mute status and start listening.
        return self._start_listening(canonical_cmd, normalized_mode)

    def _start_listening(self, canonical_cmd: str, mode: ToggleMode) -> ControlResponse:
        with self._toggle_start_lock:
            with self._lock:
                early_reject = self._reject_start_if_unavailable_unlocked(canonical_cmd)
                if early_reject is not None:
                    return early_reject

            try:
                health = self._audio.check_health()
            except (PipeWireError, OSError, RuntimeError) as exc:
                safe_err = self._redactor.redact_text(str(exc)).text
                with self._lock:
                    self._last_error = safe_err
                self._cues.play("error")
                return ControlResponse(
                    ok=False,
                    command=canonical_cmd,
                    state=DaemonState.IDLE.value,
                    detail=f"Audio check failed: {safe_err}",
                    extra=self.status_dict(),
                )

            if health.input_device is not None and health.input_device.mute:
                self._cues.play("mic_muted")
                if self._audit is not None:
                    self._audit.log_event(
                        "daemon_mic_muted",
                        {"mode": mode, "input_device": health.input_device.name},
                    )
                return ControlResponse(
                    ok=False,
                    command=canonical_cmd,
                    state=DaemonState.IDLE.value,
                    detail="Microphone is muted",
                    extra=self.status_dict(),
                )

            if not health.ok:
                err_msg = (
                    "; ".join(health.errors)
                    if health.errors
                    else "PipeWire target unavailable"
                )
                safe_err = self._redactor.redact_text(err_msg).text
                with self._lock:
                    self._last_error = safe_err
                self._cues.play("error")
                return ControlResponse(
                    ok=False,
                    command=canonical_cmd,
                    state=DaemonState.IDLE.value,
                    detail=safe_err,
                    extra=self.status_dict(),
                )

            target_state = (
                DaemonState.LISTENING_NEXUS
                if mode == "nexus"
                else DaemonState.LISTENING_DICTATE
            )
            stop_ev = threading.Event()
            cancel_ev = threading.Event()

            with self._lock:
                late_reject = self._reject_start_if_unavailable_unlocked(canonical_cmd)
                if late_reject is not None:
                    return late_reject
                self._turn_generation += 1
                gen = self._turn_generation
                self._state = target_state
                self._active_mode = mode
                self._capture_stop_event = stop_ev
                self._cancel_event = cancel_ev
                self._last_error = None
                worker = threading.Thread(
                    target=self._run_turn_worker,
                    args=(gen, mode, stop_ev, cancel_ev),
                    name=f"hushfin-turn-{gen}",
                    daemon=True,
                )
                self._worker_thread = worker
                worker.start()

        start_cue: Literal["nexus_start", "dictate_start"] = (
            "nexus_start" if mode == "nexus" else "dictate_start"
        )
        self._cues.play(start_cue)
        return ControlResponse(
            ok=True,
            command=canonical_cmd,
            state=target_state.value,
            detail=f"listening ({mode})",
            extra=self.status_dict(),
        )

    def _stop_listening_and_process(
        self,
        canonical_cmd: str,
        requested_mode: ToggleMode,
    ) -> ControlResponse:
        with self._lock:
            if self._state not in (DaemonState.LISTENING_NEXUS, DaemonState.LISTENING_DICTATE):
                return ControlResponse(
                    ok=False,
                    command=canonical_cmd,
                    state=self._state.value,
                    detail=f"state changed to {self._state.value}",
                    extra=self._status_dict_unlocked(),
                )
            stop_ev = self._capture_stop_event
            active_mode = self._active_mode or requested_mode
            self._state = DaemonState.PROCESSING

        if stop_ev is not None:
            stop_ev.set()
        self._cues.play("send_done")
        return ControlResponse(
            ok=True,
            command=canonical_cmd,
            state=DaemonState.PROCESSING.value,
            detail=f"processing ({active_mode})",
            extra=self.status_dict(),
        )

    def _abort_active_turn(
        self,
        *,
        audit_event: str,
        play_cancel_cue: bool,
    ) -> float:
        t0 = time.perf_counter()
        with self._lock:
            was_active = self._state != DaemonState.IDLE
            self._turn_generation += 1
            cancel_ev = self._cancel_event
            stop_ev = self._capture_stop_event
            self._cancel_event = None
            self._capture_stop_event = None
            self._active_mode = None
            self._state = DaemonState.IDLE

        if cancel_ev is not None:
            cancel_ev.set()
        if stop_ev is not None:
            stop_ev.set()
        if self._orca_bridge is not None:
            self._orca_bridge.cancel_active_wait()
        self._cues.cancel()
        flush_ms = self._audio.flush()
        total_ms = max(flush_ms, (time.perf_counter() - t0) * 1000.0)

        with self._lock:
            self._last_flush_ms = total_ms

        if play_cancel_cue and was_active:
            self._cues.play("cancel")

        if self._audit is not None:
            self._audit.log_event(
                audit_event,
                {
                    "was_active": was_active,
                    "flush_latency_ms": round(total_ms, 3),
                    "scope": "local_audio_and_bridge_wait",
                },
            )
        return total_ms

    def handle_cancel(self) -> ControlResponse:
        """Immediately abort any active capture/processing/speaking and play cancel cue."""
        with self._lock:
            was_active = self._state != DaemonState.IDLE
        flush_ms = self._abort_active_turn(
            audit_event="daemon_cancel",
            play_cancel_cue=True,
        )
        return ControlResponse(
            ok=True,
            command="CANCEL",
            state=DaemonState.IDLE.value,
            detail="cancelled" if was_active else "already idle",
            flush_latency_ms=flush_ms,
            extra=self.status_dict(),
        )

    def handle_stop(self) -> float:
        """Emergency stop handler for control socket `STOP` and `SIGUSR1`."""
        return self._abort_active_turn(
            audit_event="emergency_stop",
            play_cancel_cue=False,
        )

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        """Wait until the active background turn finishes (useful for tests & shutdown)."""
        deadline = time.monotonic() + max(0.05, float(timeout))
        while time.monotonic() < deadline:
            with self._lock:
                worker = self._worker_thread
                state = self._state
            if state == DaemonState.IDLE and (worker is None or not worker.is_alive()):
                return True
            if worker is not None and worker.is_alive():
                worker.join(timeout=min(0.05, max(0.005, deadline - time.monotonic())))
            else:
                time.sleep(0.01)
        return self.state == DaemonState.IDLE

    def _run_turn_worker(
        self,
        gen: int,
        mode: ToggleMode,
        stop_ev: threading.Event,
        cancel_ev: threading.Event,
    ) -> None:
        pcm = bytearray()
        try:
            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return

            try:
                pcm = self._audio.capture_16k(
                    stop_ev,
                    max_seconds=self._max_capture_seconds,
                )
                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return

                # If capture ended due to max_capture_seconds timeout (still in LISTENING_*
                # and stop_ev not set), transition cleanly to PROCESSING and emit send_done cue.
                auto_stopped = False
                with self._lock:
                    if self._turn_generation != gen or cancel_ev.is_set():
                        return
                    if (
                        self._state
                        in (DaemonState.LISTENING_NEXUS, DaemonState.LISTENING_DICTATE)
                        and not stop_ev.is_set()
                    ):
                        auto_stopped = True
                    self._state = DaemonState.PROCESSING
                if auto_stopped:
                    self._cues.play("send_done")

                transcript = self._stt.transcribe(
                    pcm,
                    sample_rate=16000,
                    language=self._language,
                )
            finally:
                if not self._keep_audio:
                    zero_bytearray(pcm)

            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return

            turn_lang: LanguageCode = (
                "de"
                if transcript.language == "de"
                else "en"
                if transcript.language == "en"
                else self._language
            )
            if mode == "dictate":
                self._finish_dictate_turn(gen, transcript.text, cancel_ev)
            else:
                self._finish_nexus_turn(gen, transcript.text, cancel_ev, language=turn_lang)
        except OrcaBridgeCancelledError:
            return
        except Exception as exc:
            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return
            safe_err = self._redactor.redact_text(str(exc)).text
            with self._lock:
                if self._turn_generation == gen:
                    self._last_error = safe_err
            self._cues.play("error")
            if self._audit is not None:
                self._audit.log_event(
                    "daemon_turn_error",
                    {"mode": mode, "error": safe_err},
                )
        finally:
            with self._lock:
                if self._turn_generation == gen:
                    self._state = DaemonState.IDLE
                    self._active_mode = None
                    self._capture_stop_event = None
                    self._cancel_event = None

    def _finish_dictate_turn(
        self,
        gen: int,
        raw_text: str,
        cancel_ev: threading.Event,
    ) -> None:
        if cancel_ev.is_set() or not self._is_current_gen(gen):
            return
        stripped = raw_text.strip()
        if not stripped:
            if self._audit is not None:
                self._audit.log_event("daemon_dictate", {"empty": True, "copied": False})
            return

        try:
            copy_res = self._clipboard.copy_text(stripped)
        except ClipboardError as exc:
            safe_err = self._redactor.redact_text(str(exc)).text
            with self._lock:
                if self._turn_generation == gen:
                    self._last_error = safe_err
            self._cues.play("error")
            if self._audit is not None:
                self._audit.log_event(
                    "daemon_dictate_error",
                    {"error": safe_err},
                )
            return

        if cancel_ev.is_set() or not self._is_current_gen(gen):
            return

        with self._lock:
            self._turns_completed += 1
        if self._audit is not None:
            payload: dict[str, Any] = {
                "copied": True,
                "redacted": copy_res.redacted,
                "char_count": copy_res.char_count,
                "notified": copy_res.notified,
            }
            if self._audit_dictation_text:
                payload["text"] = self._redactor.redact_text(copy_res.copied_text).text
            self._audit.log_event("daemon_dictate", payload)

    def _finish_nexus_turn(
        self,
        gen: int,
        raw_text: str,
        cancel_ev: threading.Event,
        *,
        language: LanguageCode | None = None,
    ) -> None:
        if cancel_ev.is_set() or not self._is_current_gen(gen):
            return

        active_lang: LanguageCode = language if language is not None else self._language
        redacted_prompt = self._redactor.redact_text(raw_text).text.strip()
        if not redacted_prompt:
            if self._audit is not None:
                self._audit.log_event("daemon_nexus_turn", {"empty": True, "spoken": False})
            return

        route = "local_status"
        reply_text = ""

        if self._orca_read is not None and is_status_query(redacted_prompt):
            snap = self._orca_read.fetch_status_snapshot(language=active_lang)
            reply_text = snap.speech_summary
        elif self._orca_prompt_bridge and self._orca_bridge is not None:
            route = "orca_prompt_bridge"
            try:
                bridge_reply = self._orca_bridge.send_prompt(
                    redacted_prompt,
                    language=active_lang,
                    cancel_event=cancel_ev,
                )
                reply_text = bridge_reply.spoken_text
            except OrcaBridgeCancelledError:
                return
            except OrcaBridgeDisabledError as exc:
                route = "bridge_disabled"
                reply_text = str(exc)
            except OrcaBridgeError as exc:
                safe_err = self._redactor.redact_text(str(exc)).text
                with self._lock:
                    if self._turn_generation == gen:
                        self._last_error = safe_err
                self._cues.play("error")
                if self._audit is not None:
                    self._audit.log_event(
                        "daemon_bridge_error",
                        {"error": safe_err},
                    )
                return
        else:
            route = "bridge_disabled"
            reply_text = disabled_bridge_message(active_lang)

        if cancel_ev.is_set() or not self._is_current_gen(gen):
            return

        safe_reply = self._redactor.redact_text(reply_text).text.strip()
        if not safe_reply:
            return

        # Wait briefly so any short `send_done` cue finishes before TTS playback opens `pw-play`.
        if not cancel_ev.is_set():
            self._cues.wait_idle(timeout=0.25)

        with self._lock:
            if self._turn_generation != gen or cancel_ev.is_set():
                return
            self._state = DaemonState.SPEAKING

        chunks = self._tts.synthesize_stream(safe_reply, cancel_event=cancel_ev)
        playback_ms = self._audio.play_stream(chunks, cancel_event=cancel_ev)
        interrupted = cancel_ev.is_set() or not self._is_current_gen(gen)

        with self._lock:
            if self._turn_generation == gen:
                self._turns_completed += 1

        if self._audit is not None:
            self._audit.log_event(
                "daemon_nexus_turn",
                {
                    "route": route,
                    "language": active_lang,
                    "transcript": redacted_prompt,
                    "response": safe_reply,
                    "spoken": not interrupted,
                    "interrupted": interrupted,
                    "playback_ms": round(playback_ms, 3),
                    "keep_audio": self._keep_audio,
                },
            )

    def start_server(self) -> ControlSocketServer:
        """Start the local `SO_PEERCRED` control socket server wired to this daemon."""
        if self._socket_path is None:
            raise ValueError("HushfinDaemon requires `socket_path` to start its control server.")
        server = ControlSocketServer(
            self._socket_path,
            on_stop=self.handle_stop,
            on_status=self.status_dict,
            on_toggle=self.handle_toggle,
            on_cancel=self.handle_cancel,
            install_sigusr1=self._install_sigusr1,
        )
        server.start()
        self._server = server
        return server

    def shutdown(self) -> None:
        """Cancel any active turn, close control socket, and unlink socket cleanly."""
        with self._lock:
            self._shutting_down = True
        self._abort_active_turn(
            audit_event="daemon_shutdown",
            play_cancel_cue=False,
        )
        server = self._server
        self._server = None
        if server is not None:
            server.close()
        self._cues.wait_idle(timeout=0.3)
        self.wait_for_idle(timeout=1.0)

    def serve_forever(self, *, stop_event: threading.Event | None = None) -> int:
        """Preload models, bind control socket, and serve until SIGINT/SIGTERM or stop_event."""
        shutdown_ev = stop_event if stop_event is not None else threading.Event()

        self.preload_models()
        self.start_server()

        installed_signals = False
        prev_sigint: Any = None
        prev_sigterm: Any = None

        def _handle_shutdown_signal(_signum: int, _frame: Any) -> None:
            shutdown_ev.set()

        if threading.current_thread() is threading.main_thread():
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_shutdown_signal)
            signal.signal(signal.SIGTERM, _handle_shutdown_signal)
            installed_signals = True

        try:
            while not shutdown_ev.is_set():
                shutdown_ev.wait(timeout=0.2)
        finally:
            if installed_signals and threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            self.shutdown()
        return 0
