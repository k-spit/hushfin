"""Warm Hushfin voice daemon and toggle state machine (`IDLE|LISTENING_*|PROCESSING|SPEAKING`)."""

from __future__ import annotations

import inspect
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from hushfin.audio.cues import CuePlayer
from hushfin.audio.ducking import DEFAULT_INITIAL_DUCK_WAIT_S, StreamDucker, journal_exists
from hushfin.audio.pipewire import PipeWireError, zero_bytearray
from hushfin.clipboard.paste import (
    DictationPaster,
    PasteResult,
    PinnedPasteTarget,
    PinResult,
)
from hushfin.clipboard.wayland import (
    ClipboardAdapter,
    ClipboardError,
    ClipboardOwnershipHandle,
    DryRunClipboard,
)
from hushfin.config import (
    DEFAULT_DUCK_LEVEL_PERCENT,
    MAX_DUCK_LEVEL_PERCENT,
    default_duck_state_path,
)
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
    BridgeReply,
    OrcaBridgeCancelledError,
    OrcaBridgeDisabledError,
    OrcaBridgeError,
    OrcaVoiceBridge,
    disabled_bridge_message,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.lang import detect_spoken_language
from hushfin.voice.tts import BilingualTtsRouter, TtsRouteDecision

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
        paster: DictationPaster | None = None,
        socket_path: Path | None = None,
        language: LanguageCode = "auto",
        keep_audio: bool = False,
        max_capture_seconds: float = 120.0,
        audio_cues: bool = True,
        audit_dictation_text: bool = False,
        dictate_auto_paste: bool = False,
        dictate_paste_portal: bool = False,
        orca_prompt_bridge: bool = False,
        duck_other_apps: bool = False,
        duck_level_percent: int = DEFAULT_DUCK_LEVEL_PERCENT,
        ducker: StreamDucker | None = None,
        duck_state_path: Path | None = None,
        duck_apply_timeout_s: float = DEFAULT_INITIAL_DUCK_WAIT_S,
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
        if isinstance(dictate_auto_paste, bool) is False:
            raise ValueError("dictate_auto_paste must be a boolean.")
        if isinstance(dictate_paste_portal, bool) is False:
            raise ValueError("dictate_paste_portal must be a boolean.")
        self._dictate_auto_paste = dictate_auto_paste
        self._dictate_paste_portal = dictate_paste_portal
        self._paster: DictationPaster | None = paster
        self._orca_prompt_bridge = bool(orca_prompt_bridge)
        self._preload_enabled = bool(preload) and not bool(dry_run)
        self._dry_run = bool(dry_run)
        self._install_sigusr1 = bool(install_sigusr1)

        if isinstance(duck_other_apps, bool) is False:
            raise ValueError("duck_other_apps must be a boolean.")
        if (
            isinstance(duck_level_percent, bool)
            or not isinstance(duck_level_percent, int)
            or not 0 <= duck_level_percent <= MAX_DUCK_LEVEL_PERCENT
        ):
            raise ValueError(
                f"duck_level_percent must be an integer between 0 and {MAX_DUCK_LEVEL_PERCENT}."
            )
        self._duck_other_apps = duck_other_apps
        self._duck_level_percent = duck_level_percent
        self._duck_apply_timeout_s = max(0.0, float(duck_apply_timeout_s))
        self._duck_state_path: Path = (
            duck_state_path if duck_state_path is not None else default_duck_state_path()
        )
        self._ducker: StreamDucker | None = ducker
        if self._ducker is None and self._duck_other_apps and not self._dry_run:
            self._ducker = self._build_ducker()
        elif self._ducker is not None:
            self._ducker.on_error = self._on_ducking_error
        # Serializes begin/restore; lock order is always `_duck_lock` -> `_lock`, never reverse.
        self._duck_lock = threading.Lock()
        self._duck_owner_gen: int | None = None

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
        self._active_tts_language: str | None = None
        self._active_tts_backend: str | None = None
        self._last_tts_language: str | None = None
        self._last_tts_backend: str | None = None
        self._last_tts_sample_rate: int | None = None
        self._last_tts_detection_source: str | None = None
        self._last_tts_fallback_used: bool = False
        self._dictate_pin_gen: int | None = None
        self._dictate_pin_result: PinResult | None = None
        self._dictate_pin_ready: threading.Event | None = None
        self._dictate_pasted_gens: deque[int] = deque(maxlen=64)
        self._last_dictate_paste: dict[str, Any] | None = None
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

    # ------------------------------------------------------------------
    # Background-audio ducking (opt-in). Every entry point is fail-open: ducking problems are
    # recorded (redacted) and never raise into the capture/turn path.
    # ------------------------------------------------------------------

    def _build_ducker(self) -> StreamDucker:
        return StreamDucker(
            level_percent=self._duck_level_percent,
            journal_path=self._duck_state_path,
            redact=lambda text: self._redactor.redact_text(text).text,
            on_error=self._on_ducking_error,
        )

    def _on_ducking_error(self, message: str) -> None:
        try:
            message = self._redactor.redact_text(message).text
        except Exception:
            message = "ducking error (message withheld: redaction failed)"
        with self._lock:
            self._last_error = f"ducking: {message}"
        if self._audit is not None:
            try:
                self._audit.log_event("daemon_ducking_error", {"error": message})
            except Exception:
                pass

    def _note_ducking_exception(self, exc: BaseException) -> None:
        try:
            self._on_ducking_error(self._redactor.redact_text(str(exc)).text)
        except Exception:
            pass

    @property
    def ducking_enabled(self) -> bool:
        return self._duck_other_apps and self._ducker is not None

    def _begin_ducking(
        self,
        gen: int,
        *,
        wait_for_apply: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Duck other apps for turn `gen` unless a newer turn already superseded it."""
        ducker = self._ducker
        if self._dry_run or not self._duck_other_apps or ducker is None:
            return
        started = False
        try:
            with self._duck_lock:
                if not self._is_current_gen(gen) or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    return
                if self._duck_owner_gen is not None and self._duck_owner_gen != gen:
                    ducker.restore()  # leftover of an older turn: restore before re-ducking
                self._duck_owner_gen = gen
                started = bool(ducker.begin())
        except Exception as exc:
            self._note_ducking_exception(exc)
            return

        if wait_for_apply and started:
            try:
                ducker.wait_until_applied(
                    timeout_s=self._duck_apply_timeout_s,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                self._note_ducking_exception(exc)

    def _restore_ducking_for_current_turn(self, gen: int) -> None:
        """Restore ducking owned by `gen` only while `gen` is still the current turn."""
        ducker = self._ducker
        if self._dry_run or ducker is None:
            return
        try:
            with self._duck_lock:
                if not self._is_current_gen(gen) or self._duck_owner_gen != gen:
                    return
                self._duck_owner_gen = None
                ducker.restore()
        except Exception as exc:
            self._note_ducking_exception(exc)

    def _restore_ducking(self, max_gen: int | None) -> None:
        """Restore ducked streams if the current ducking belongs to turn `<= max_gen`.

        A stale worker (older generation) can therefore never restore ducking that a newer turn
        started; `max_gen=None` forces a restore (shutdown).
        """
        ducker = self._ducker
        if self._dry_run or ducker is None:
            return
        try:
            with self._duck_lock:
                owner = self._duck_owner_gen
                if max_gen is not None and owner is not None and owner > max_gen:
                    return
                if owner is None and not ducker.active and not ducker.ducked_indices():
                    return
                self._duck_owner_gen = None
                ducker.restore()
        except Exception as exc:
            self._note_ducking_exception(exc)

    def _recover_ducking_orphans(self) -> None:
        """Restore volumes left ducked by a crashed daemon (journal), before serving."""
        if self._dry_run:
            return
        try:
            ducker = self._ducker
            if ducker is None:
                if not journal_exists(self._duck_state_path):
                    return
                ducker = self._build_ducker()
            restored = ducker.recover_orphans()
            if restored and self._audit is not None:
                self._audit.log_event("daemon_ducking_orphan_recovery", {"streams": restored})
        except Exception as exc:
            self._note_ducking_exception(exc)

    def preload_models(self) -> bool:
        """Preload STT and TTS models into memory when enabled and not in `--dry-run`."""
        if not self._preload_enabled:
            return False
        _try_preload_stt(self._stt, self._language)
        _try_preload_tts(self._tts)
        if isinstance(self._tts, BilingualTtsRouter):
            fallback_reason = self._tts.en_fallback_reason
            if fallback_reason is not None and self._audit is not None:
                safe_reason = self._redactor.redact_text(fallback_reason).text
                self._audit.log_event(
                    "daemon_tts_fallback",
                    {
                        "phase": "preload",
                        "de_backend": self._tts.de_tts.name,
                        "en_backend": (
                            self._tts.en_tts.name if self._tts.en_tts is not None else None
                        ),
                        "reason": safe_reason,
                    },
                )
        with self._lock:
            self._preloaded = True
        return True

    def _status_dict_unlocked(self) -> dict[str, Any]:
        bilingual_status: dict[str, Any] = (
            self._tts.status_snapshot(
                redact=lambda text: self._redactor.redact_text(text).text
            )
            if isinstance(self._tts, BilingualTtsRouter)
            else {"enabled": False}
        )
        return {
            "state": self._state.value,
            "mode": self._active_mode,
            "turns_completed": self._turns_completed,
            "language": self._language,
            "keep_audio": self._keep_audio,
            "audio_cues": self._audio_cues_enabled,
            "dictate_auto_paste": self._dictate_auto_paste,
            "dictate_paste_portal": self._dictate_paste_portal,
            "last_dictate_paste": (
                dict(self._last_dictate_paste) if self._last_dictate_paste is not None else None
            ),
            "orca_prompt_bridge": self._orca_prompt_bridge,
            "duck_other_apps": self._duck_other_apps,
            "ducking_active": bool(self._ducker is not None and self._ducker.active),
            "dry_run": self._dry_run,
            "preloaded": self._preloaded,
            "last_flush_ms": self._last_flush_ms,
            "last_error": self._last_error,
            "stt_provider": self._stt.name,
            "tts_provider": self._tts.name,
            "tts_bilingual": isinstance(self._tts, BilingualTtsRouter),
            "tts_active_language": self._active_tts_language,
            "tts_active_backend": self._active_tts_backend,
            "tts_last_language": self._last_tts_language,
            "tts_last_backend": self._last_tts_backend,
            "tts_last_sample_rate": self._last_tts_sample_rate,
            "tts_bilingual_status": bilingual_status,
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
            pin_ready: threading.Event | None = (
                threading.Event()
                if mode == "dictate" and self._dictate_auto_paste and not self._dry_run
                else None
            )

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
                self._dictate_pin_gen = gen if pin_ready is not None else None
                self._dictate_pin_result = None
                self._dictate_pin_ready = pin_ready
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

    def _call_pin_focused_target(
        self,
        paster: DictationPaster,
        cancel_ev: threading.Event | None,
    ) -> PinResult:
        pin_fn = paster.pin_focused_target
        params: Mapping[str, inspect.Parameter]
        try:
            params = inspect.signature(pin_fn).parameters
        except (TypeError, ValueError):
            params = {}
        supports_cancel = "cancel_event" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if supports_cancel:
            return pin_fn(cancel_event=cancel_ev)
        return pin_fn()

    def _pin_dictate_target(
        self,
        gen: int,
        pin_ready: threading.Event | None,
        cancel_ev: threading.Event | None = None,
    ) -> None:
        """Pin the focused editable chat target at dictation-finish time off the socket thread."""
        if pin_ready is None:
            return
        try:
            if (
                (cancel_ev is not None and cancel_ev.is_set())
                or not self._is_current_gen(gen)
                or not self._dictate_auto_paste
                or self._dry_run
            ):
                return
            paster = self._paster
            if paster is None:
                pin_res = PinResult(
                    pinned=None,
                    reason="backend_unavailable",
                    detail="No dictation paster backend configured.",
                )
            else:
                try:
                    pin_res = self._call_pin_focused_target(paster, cancel_ev)
                except Exception as exc:
                    safe_err = self._redactor.redact_text(str(exc)).text
                    pin_res = PinResult(
                        pinned=None,
                        reason="process_error",
                        detail=f"Target pin failed: {safe_err}",
                    )
            if cancel_ev is not None and cancel_ev.is_set():
                return
            with self._lock:
                if (
                    self._turn_generation == gen
                    and self._dictate_pin_gen == gen
                    and self._dictate_pin_result is None
                ):
                    self._dictate_pin_result = pin_res
        finally:
            pin_ready.set()

    def wait_for_dictate_pin(self, timeout: float = 2.0) -> bool:
        """Wait until the active turn's stop-time target pin completes (useful for tests)."""
        with self._lock:
            pin_ready = self._dictate_pin_ready
        if pin_ready is None:
            return True
        return pin_ready.wait(timeout=max(0.05, float(timeout)))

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
            gen = self._turn_generation
            stop_ev = self._capture_stop_event
            cancel_ev = self._cancel_event
            active_mode = self._active_mode or requested_mode
            pin_ready = (
                self._dictate_pin_ready
                if active_mode == "dictate" and self._dictate_pin_gen == gen
                else None
            )
            self._state = DaemonState.PROCESSING

        if stop_ev is not None:
            stop_ev.set()
        self._cues.play("send_done")
        # Offload AT-SPI pinning off the single-threaded ControlSocketServer selector so
        # STOP/CANCEL/SIGUSR1/STATUS remain < 50 ms responsive while focus is pinned promptly.
        if active_mode == "dictate" and pin_ready is not None:
            pin_thread = threading.Thread(
                target=self._pin_dictate_target,
                args=(gen, pin_ready, cancel_ev),
                name=f"hushfin-pin-{gen}",
                daemon=True,
            )
            pin_thread.start()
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
            abort_gen = self._turn_generation
            cancel_ev = self._cancel_event
            stop_ev = self._capture_stop_event
            pin_ready = self._dictate_pin_ready
            self._cancel_event = None
            self._capture_stop_event = None
            self._dictate_pin_gen = None
            self._dictate_pin_result = None
            self._dictate_pin_ready = None
            self._active_mode = None
            self._active_tts_language = None
            self._active_tts_backend = None
            self._state = DaemonState.IDLE

        if cancel_ev is not None:
            cancel_ev.set()
        if stop_ev is not None:
            stop_ev.set()
        if pin_ready is not None:
            pin_ready.set()
        if self._orca_bridge is not None:
            self._orca_bridge.cancel_active_wait()
        self._cues.cancel()
        flush_ms = self._audio.flush()
        total_ms = max(flush_ms, (time.perf_counter() - t0) * 1000.0)

        with self._lock:
            self._last_flush_ms = total_ms

        # Latency above excludes this: restoring other apps' volume must not slow the abort.
        self._restore_ducking(abort_gen)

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

            # Duck right after the mic-muted check passed and capture is about to start.
            self._begin_ducking(gen)

            try:
                try:
                    pcm = self._audio.capture_16k(
                        stop_ev,
                        max_seconds=self._max_capture_seconds,
                    )
                finally:
                    if mode == "dictate":
                        # DICTATE restores as soon as capture ends (stop, auto-stop, cancel, error).
                        self._restore_ducking(gen)
                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return

                # If capture ended due to max_capture_seconds timeout (still in LISTENING_*
                # and stop_ev not set), transition cleanly to PROCESSING and emit send_done cue.
                auto_stopped = False
                auto_pin_ready: threading.Event | None = None
                with self._lock:
                    if self._turn_generation != gen or cancel_ev.is_set():
                        return
                    if (
                        self._state
                        in (DaemonState.LISTENING_NEXUS, DaemonState.LISTENING_DICTATE)
                        and not stop_ev.is_set()
                    ):
                        auto_stopped = True
                        if mode == "dictate" and self._dictate_pin_gen == gen:
                            auto_pin_ready = self._dictate_pin_ready
                    self._state = DaemonState.PROCESSING
                if auto_stopped:
                    self._cues.play("send_done")
                    if mode == "dictate" and auto_pin_ready is not None:
                        self._pin_dictate_target(gen, auto_pin_ready, cancel_ev)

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
            # Safety-net restore when a turn ends (empty transcript, capture/STT/bridge/TTS error,
            # cancel, or normal completion). A stale worker (older generation) is a no-op and can
            # never restore a newer turn's ducking.
            self._restore_ducking(gen)
            with self._lock:
                if self._turn_generation == gen:
                    self._state = DaemonState.IDLE
                    self._active_mode = None
                    self._active_tts_language = None
                    self._active_tts_backend = None
                    self._capture_stop_event = None
                    self._cancel_event = None
                    if self._dictate_pin_gen == gen:
                        pin_ready = self._dictate_pin_ready
                        self._dictate_pin_gen = None
                        self._dictate_pin_result = None
                        self._dictate_pin_ready = None
                        if pin_ready is not None:
                            pin_ready.set()

    def _record_dictate_paste(self, gen: int, result: PasteResult) -> None:
        status_dict = result.to_status_dict()
        with self._lock:
            if self._turn_generation == gen:
                self._last_dictate_paste = status_dict

    def _await_dictate_pin(
        self,
        gen: int,
        cancel_ev: threading.Event,
    ) -> PinResult | None:
        with self._lock:
            if self._turn_generation != gen or self._dictate_pin_gen != gen:
                return None
            pin_ready = self._dictate_pin_ready
            existing = self._dictate_pin_result
        if existing is not None:
            return existing
        if pin_ready is not None:
            deadline = time.monotonic() + 2.0
            while not pin_ready.is_set():
                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                pin_ready.wait(timeout=min(0.02, remaining))
        with self._lock:
            if self._turn_generation != gen or self._dictate_pin_gen != gen:
                return None
            return self._dictate_pin_result

    def _call_paste_pinned_target(
        self,
        paster: DictationPaster,
        pinned: PinnedPasteTarget,
        text: str,
        *,
        ownership: ClipboardOwnershipHandle | None,
        cancel_ev: threading.Event,
    ) -> PasteResult:
        paste_fn = paster.paste_pinned_target
        params: Mapping[str, inspect.Parameter]
        try:
            params = inspect.signature(paste_fn).parameters
        except (TypeError, ValueError):
            params = {}
        supports_ownership = "clipboard_ownership" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if supports_ownership:
            return paste_fn(
                pinned,
                text,
                clipboard_ownership=ownership,
                cancel_event=cancel_ev,
            )
        return paste_fn(pinned, text, cancel_event=cancel_ev)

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
            if self._dictate_auto_paste:
                empty_paste = PasteResult(status="skipped", reason="empty_text")
                self._record_dictate_paste(gen, empty_paste)
            if self._audit is not None:
                empty_payload: dict[str, Any] = {"empty": True, "copied": False}
                if self._dictate_auto_paste:
                    empty_payload["paste_status"] = "skipped"
                    empty_payload["paste_reason"] = "empty_text"
                self._audit.log_event("daemon_dictate", empty_payload)
            return

        try:
            copy_res = self._clipboard.copy_text(stripped)
        except ClipboardError as exc:
            safe_err = self._redactor.redact_text(str(exc)).text
            with self._lock:
                if self._turn_generation == gen:
                    self._last_error = safe_err
            if self._dictate_auto_paste:
                self._record_dictate_paste(
                    gen,
                    PasteResult(status="skipped", reason="clipboard_failed"),
                )
            self._cues.play("error")
            if self._audit is not None:
                err_payload: dict[str, Any] = {"error": safe_err}
                if self._dictate_auto_paste:
                    err_payload["paste_status"] = "skipped"
                    err_payload["paste_reason"] = "clipboard_failed"
                self._audit.log_event("daemon_dictate_error", err_payload)
            return

        try:
            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return

            paste_res: PasteResult | None = None
            if self._dictate_auto_paste:
                if self._dry_run:
                    paste_res = PasteResult(
                        status="skipped",
                        reason="dry_run",
                        backend="dry_run",
                    )
                elif not copy_res.copied_text:
                    paste_res = PasteResult(status="skipped", reason="empty_text")
                else:
                    pin_res = self._await_dictate_pin(gen, cancel_ev)
                    if cancel_ev.is_set() or not self._is_current_gen(gen):
                        return
                    with self._lock:
                        already_pasted = gen in self._dictate_pasted_gens
                        if not already_pasted:
                            self._dictate_pasted_gens.append(gen)
                    if already_pasted:
                        paste_res = PasteResult(
                            status="skipped", reason="duplicate_paste_prevented"
                        )
                    elif self._paster is None:
                        paste_res = PasteResult(
                            status="skipped",
                            reason="backend_unavailable",
                            detail="No dictation paster backend configured.",
                        )
                    elif pin_res is None:
                        paste_res = PasteResult(status="skipped", reason="target_unavailable")
                    elif pin_res.pinned is None:
                        pin_status: Literal["skipped", "failed"] = (
                            "failed"
                            if pin_res.reason in ("process_error", "timeout")
                            else "skipped"
                        )
                        paste_res = PasteResult(
                            status=pin_status,
                            reason=pin_res.reason,
                            target_app=pin_res.target_app,
                            target_role=pin_res.target_role,
                            target_kind=pin_res.target_kind,
                            detail=pin_res.detail,
                        )
                    else:
                        try:
                            paste_res = self._call_paste_pinned_target(
                                self._paster,
                                pin_res.pinned,
                                copy_res.copied_text,
                                ownership=copy_res.ownership,
                                cancel_ev=cancel_ev,
                            )
                        except Exception as exc:
                            safe_paste_err = self._redactor.redact_text(str(exc)).text
                            paste_res = PasteResult(
                                status="failed",
                                reason="process_error",
                                target_app=pin_res.target_app,
                                target_role=pin_res.target_role,
                                target_kind=pin_res.target_kind,
                                detail=f"Paste execution failed: {safe_paste_err}",
                            )
                self._record_dictate_paste(gen, paste_res)

            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return
        finally:
            if copy_res.ownership is not None:
                # Detach ownership monitor cleanly without killing `wl-copy`, preserving manual
                # Ctrl+V fallback and releasing the monitor pipe FD immediately.
                copy_res.ownership.detach()

        with self._lock:
            self._turns_completed += 1
        if self._audit is not None:
            payload: dict[str, Any] = {
                "copied": True,
                "redacted": copy_res.redacted,
                "char_count": copy_res.char_count,
                "notified": copy_res.notified,
            }
            if paste_res is not None:
                payload["paste_status"] = paste_res.status
                payload["paste_reason"] = paste_res.reason
                payload["paste_backend"] = paste_res.backend
                payload["paste_target_app"] = paste_res.target_app
                payload["paste_target_role"] = paste_res.target_role
                payload["paste_target_kind"] = paste_res.target_kind
                payload["paste_verified"] = paste_res.verified
                payload["paste_replaced_selection"] = paste_res.replaced_selection
            if self._audit_dictation_text:
                payload["text"] = self._redactor.redact_text(copy_res.copied_text).text
            self._audit.log_event("daemon_dictate", payload)

    def _send_bridge_prompt(
        self,
        prompt_text: str,
        *,
        language: LanguageCode,
        cancel_event: threading.Event,
        on_prompt_sent: Callable[[], None],
    ) -> BridgeReply:
        assert self._orca_bridge is not None
        send_fn = self._orca_bridge.send_prompt
        params: Mapping[str, inspect.Parameter]
        try:
            params = inspect.signature(send_fn).parameters
        except (TypeError, ValueError):
            params = {}
        supports_callback = "on_prompt_sent" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if supports_callback:
            return send_fn(
                prompt_text,
                language=language,
                cancel_event=cancel_event,
                on_prompt_sent=on_prompt_sent,
            )
        return send_fn(
            prompt_text,
            language=language,
            cancel_event=cancel_event,
        )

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

        prompt_reply_lang: LanguageCode = active_lang
        if active_lang == "auto":
            prompt_det = detect_spoken_language(redacted_prompt, default_language="en")
            if not prompt_det.ambiguous:
                prompt_reply_lang = prompt_det.language

        route = "local_status"
        reply_text = ""

        if self._orca_read is not None and is_status_query(redacted_prompt):
            self._restore_ducking_for_current_turn(gen)
            snap = self._orca_read.fetch_status_snapshot(language=prompt_reply_lang)
            reply_text = snap.speech_summary
        elif self._orca_prompt_bridge and self._orca_bridge is not None:
            route = "orca_prompt_bridge"

            def _on_prompt_sent() -> None:
                if cancel_ev.is_set():
                    return
                self._restore_ducking_for_current_turn(gen)

            try:
                bridge_reply = self._send_bridge_prompt(
                    redacted_prompt,
                    language=prompt_reply_lang,
                    cancel_event=cancel_ev,
                    on_prompt_sent=_on_prompt_sent,
                )
                reply_text = bridge_reply.spoken_text
            except OrcaBridgeCancelledError:
                return
            except OrcaBridgeDisabledError as exc:
                self._restore_ducking_for_current_turn(gen)
                route = "bridge_disabled"
                reply_text = str(exc)
            except OrcaBridgeError as exc:
                self._restore_ducking(gen)
                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return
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
            # Ensure normal playback during TTS preparation even if a custom bridge stub did not
            # invoke `on_prompt_sent`.
            self._restore_ducking_for_current_turn(gen)
        else:
            self._restore_ducking_for_current_turn(gen)
            route = "bridge_disabled"
            reply_text = disabled_bridge_message(prompt_reply_lang)

        if cancel_ev.is_set() or not self._is_current_gen(gen):
            return

        safe_reply = self._redactor.redact_text(reply_text).text.strip()
        if not safe_reply:
            return

        turn_tts_language: str = prompt_reply_lang
        turn_tts_backend: str = self._tts.name
        turn_tts_sample_rate: int | None = None
        turn_tts_detection_source: str = "configured"
        turn_tts_fallback_used: bool = False
        turn_tts_fallback_reason: str | None = None

        # Keep normal playback during TTS preparation until the first audible PCM chunk is ready.
        if isinstance(self._tts, BilingualTtsRouter):
            decision = self._tts.select_backend(
                safe_reply,
                prompt_language=active_lang,
                prompt_text=redacted_prompt,
            )

            def _on_tts_route(active_dec: TtsRouteDecision) -> None:
                nonlocal turn_tts_language, turn_tts_backend, turn_tts_detection_source
                nonlocal turn_tts_fallback_used, turn_tts_fallback_reason
                prev_fallback = turn_tts_fallback_used
                turn_tts_language = active_dec.language
                turn_tts_backend = active_dec.backend_name
                turn_tts_detection_source = active_dec.detection_source
                turn_tts_fallback_used = active_dec.fallback_used
                turn_tts_fallback_reason = (
                    self._redactor.redact_text(active_dec.fallback_reason).text
                    if active_dec.fallback_reason is not None
                    else None
                )
                with self._lock:
                    if self._turn_generation == gen:
                        self._active_tts_language = active_dec.language
                        self._active_tts_backend = active_dec.backend_name
                if (
                    active_dec.fallback_used
                    and not prev_fallback
                    and active_dec.fallback_reason is not None
                    and active_dec.fallback_reason.startswith("english TTS synthesis failed:")
                    and self._audit is not None
                ):
                    self._audit.log_event(
                        "daemon_tts_fallback",
                        {
                            "phase": "synthesize",
                            "language": active_dec.language,
                            "backend": active_dec.backend_name,
                            "reason": turn_tts_fallback_reason,
                        },
                    )

            chunks = self._tts.synthesize_stream_for_decision(
                decision,
                safe_reply,
                cancel_event=cancel_ev,
                on_route=_on_tts_route,
            )
        else:
            with self._lock:
                if self._turn_generation == gen:
                    self._active_tts_language = prompt_reply_lang
                    self._active_tts_backend = self._tts.name
            chunks = self._tts.synthesize_stream(safe_reply, cancel_event=cancel_ev)

        first_chunk: PcmChunk | None = None
        playback_ms = 0.0
        spoke_audio = False
        try:
            for candidate in chunks:
                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return
                if candidate.data:
                    first_chunk = candidate
                    turn_tts_sample_rate = candidate.sample_rate
                    break

            if cancel_ev.is_set() or not self._is_current_gen(gen):
                return

            if first_chunk is not None:
                # Wait briefly so any short `send_done` cue finishes before TTS opens `pw-play`.
                if not cancel_ev.is_set():
                    self._cues.wait_idle(timeout=0.25)

                with self._lock:
                    if self._turn_generation != gen or cancel_ev.is_set():
                        return
                    self._state = DaemonState.SPEAKING

                # Fresh volume snapshot + duck immediately before audible TTS starts.
                self._begin_ducking(gen, wait_for_apply=True, cancel_event=cancel_ev)

                if cancel_ev.is_set() or not self._is_current_gen(gen):
                    return

                def _chained_chunks(
                    head: PcmChunk = first_chunk,
                    tail: Iterator[PcmChunk] = chunks,
                ) -> Iterator[PcmChunk]:
                    yield head
                    yield from tail

                try:
                    playback_ms = self._audio.play_stream(
                        _chained_chunks(),
                        cancel_event=cancel_ev,
                    )
                    spoke_audio = True
                finally:
                    self._restore_ducking(gen)
        finally:
            with self._lock:
                if self._turn_generation == gen:
                    self._active_tts_language = None
                    self._active_tts_backend = None
            close_fn = getattr(chunks, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        interrupted = cancel_ev.is_set() or not self._is_current_gen(gen)

        with self._lock:
            if self._turn_generation == gen:
                self._turns_completed += 1
                if first_chunk is not None or spoke_audio:
                    self._last_tts_language = turn_tts_language
                    self._last_tts_backend = turn_tts_backend
                    self._last_tts_sample_rate = turn_tts_sample_rate
                    self._last_tts_detection_source = turn_tts_detection_source
                    self._last_tts_fallback_used = turn_tts_fallback_used

        if self._audit is not None:
            audit_payload: dict[str, Any] = {
                "route": route,
                "language": active_lang,
                "tts_language": turn_tts_language,
                "tts_backend": turn_tts_backend,
                "tts_sample_rate": turn_tts_sample_rate,
                "tts_detection_source": turn_tts_detection_source,
                "tts_fallback_used": turn_tts_fallback_used,
                "transcript": redacted_prompt,
                "response": safe_reply,
                "spoken": spoke_audio and not interrupted,
                "interrupted": interrupted,
                "playback_ms": round(playback_ms, 3),
                "keep_audio": self._keep_audio,
            }
            if turn_tts_fallback_reason is not None:
                audit_payload["tts_fallback_reason"] = turn_tts_fallback_reason
            self._audit.log_event("daemon_nexus_turn", audit_payload)

    def _create_server(self) -> ControlSocketServer:
        if self._socket_path is None:
            raise ValueError("HushfinDaemon requires `socket_path` to start its control server.")
        return ControlSocketServer(
            self._socket_path,
            on_stop=self.handle_stop,
            on_status=self.status_dict,
            on_toggle=self.handle_toggle,
            on_cancel=self.handle_cancel,
            install_sigusr1=self._install_sigusr1,
        )

    def start_server(self) -> ControlSocketServer:
        """Start the local `SO_PEERCRED` control socket server wired to this daemon."""
        server = self._create_server()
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
        self._restore_ducking(None)
        server = self._server
        self._server = None
        if server is not None:
            server.close()
        self._cues.wait_idle(timeout=0.3)
        self.wait_for_idle(timeout=1.0)

    def serve_forever(self, *, stop_event: threading.Event | None = None) -> int:
        """Bind control socket, recover orphans, preload models, and serve until shutdown."""
        shutdown_ev = stop_event if stop_event is not None else threading.Event()

        # Claim exclusive control-socket ownership first so a rejected second instance cannot
        # touch a running daemon's ducking journal or waste time preloading models.
        server = self._create_server()
        server.bind()

        installed_signals = False
        prev_sigint: Any = None
        prev_sigterm: Any = None
        try:
            # Before serving (and before slow model preloading): undo ducking a crash left behind.
            self._recover_ducking_orphans()
            self.preload_models()
            server.start()
            self._server = server

            def _handle_shutdown_signal(_signum: int, _frame: Any) -> None:
                shutdown_ev.set()

            if threading.current_thread() is threading.main_thread():
                prev_sigint = signal.getsignal(signal.SIGINT)
                prev_sigterm = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGINT, _handle_shutdown_signal)
                signal.signal(signal.SIGTERM, _handle_shutdown_signal)
                installed_signals = True

            while not shutdown_ev.is_set():
                shutdown_ev.wait(timeout=0.2)
        finally:
            if installed_signals and threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            if self._server is None:
                server.close()
            self.shutdown()
        return 0
