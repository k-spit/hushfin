"""Opt-in direct Orca NEXUS voice prompt bridge with redaction and cooperative cancellation."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hushfin.interfaces import LanguageCode, Redactor
from hushfin.orca.adapter import (
    OrcaAdapterError,
    OrcaCommandRunner,
    resolve_orca_cli_binary,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor

PopenTextFactory = Callable[..., subprocess.Popen[str]]

MAX_SPEECH_CLEAN_INPUT_CHARS = 8000
MAX_SPOKEN_CHARS = 700

_MD_IMAGE_RE = re.compile(
    r"!\[([^\]\[\n]{0,200})\]\([^()\s]{1,1800}(?:\([^()\s]{0,200}\)[^()\s]{0,200})?\)"
)
_MD_LINK_RE = re.compile(
    r"\[([^\]\[\n]{1,200})\]\([^()\s]{1,1800}(?:\([^()\s]{0,200}\)[^()\s]{0,200})?\)"
)
_MD_HEADING_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^[ \t]*>[ \t]?")
_MD_HR_RE = re.compile(r"(?m)^[ \t]{0,3}(?:[-*_][ \t]*){3,200}$")
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*+][ \t]+")
_MD_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,500})`")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^\n*]{1,500})\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^\n_]{1,500})__(?!\w)")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^\n*]{1,500})\*(?!\*)")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^\n_]{1,500})_(?!\w)")
_MD_STRIKE_RE = re.compile(r"~~([^\n~]{1,500})~~")
_FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")

BRIDGE_PROMPT_SUBJECT = "Hushfin voice prompt"
# Bounded in-process memory of message ids already drained/delivered (never spoken twice).
SEEN_MESSAGE_ID_LIMIT = 500
# A consuming `check` returns one FIFO batch; drain at most this many batches before each send.
_DRAIN_MAX_BATCHES = 5
# Re-wait (until the overall reply deadline) when a batch held no reply to THIS prompt.
_REWAIT_MIN_REMAINING_S = 0.25
_REWAIT_BACKOFF_S = 0.05
# The bridge Run is dedicated to this bridge. `orchestration reply` always yields type `status`,
# so only worker lifecycle messages are excluded from reply candidates.
_NOISE_MESSAGE_TYPES: frozenset[str] = frozenset({"worker_done", "escalation"})
_STALE_RUN_ERROR_CODES: frozenset[str] = frozenset(
    {
        "run_not_found",
        "run_closed",
        "unknown_run",
        "run_expired",
        "invalid_run",
        "run_ended",
        "run_completed",
        "run_archived",
        "missing_run",
    }
)
_STALE_RUN_CODE_TOKENS: tuple[str, ...] = (
    "not_found",
    "missing",
    "closed",
    "unknown",
    "expired",
    "ended",
    "completed",
    "archived",
    "invalid",
    "gone",
)
_STALE_RUN_MESSAGE_PHRASES: tuple[str, ...] = (
    "not found",
    "does not exist",
    "doesn't exist",
    "unknown run",
    "missing run",
    "no such run",
    "invalid run",
    "run closed",
    "is closed",
    "already closed",
    "has closed",
    "expired",
    "has ended",
    "already ended",
)

BRIDGE_TERMINAL_TITLE = "Hushfin"
DEFAULT_BRIDGE_WORKTREE_SELECTOR = "active"
_TERMINAL_GONE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "stable_pane_required",
        "terminal_not_found",
        "terminal_gone",
        "terminal_closed",
        "terminal_exited",
        "terminal_expired",
        "terminal_stale",
        "unknown_terminal",
        "invalid_terminal",
        "handle_not_found",
        "stale_terminal_handle",
        "terminal_handle_stale",
        "invalid_terminal_handle",
    }
)
_TERMINAL_GONE_CODE_TOKENS: tuple[str, ...] = (
    "not_found",
    "missing",
    "closed",
    "unknown",
    "expired",
    "exited",
    "invalid",
    "stale",
    "gone",
)
_TERMINAL_GONE_MESSAGE_PHRASES: tuple[str, ...] = (
    "not found",
    "does not exist",
    "doesn't exist",
    "no such",
    "unknown",
    "invalid",
    "closed",
    "exited",
    "stale",
    "no longer",
)


class OrcaBridgeError(OrcaAdapterError):
    """Base error for opt-in Orca NEXUS voice prompt forwarding."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.error_message = error_message


class OrcaBridgeDisabledError(OrcaBridgeError):
    """Raised when prompt forwarding is attempted while `orca_prompt_bridge` is False."""


class OrcaBridgeCancelledError(OrcaBridgeError):
    """Raised when an active Orca prompt bridge wait is cancelled cooperatively."""


class OrcaBridgeTimeoutError(OrcaBridgeError):
    """Raised when NEXUS does not reply within `orca_reply_timeout_s`."""


@dataclass(frozen=True, slots=True)
class BridgeReply:
    """Redacted and speech-cleaned reply returned by Orca NEXUS."""

    run_id: str
    raw_reply: str
    spoken_text: str
    latency_ms: float
    redacted: bool


def disabled_bridge_message(language: LanguageCode = "en") -> str:
    """Return a localized explanation when `orca_prompt_bridge = false`."""
    if language == "de":
        return (
            "Direkte Orca-Prompt-Weiterleitung ist deaktiviert "
            "(orca_prompt_bridge = false in config.toml). "
            "Lokale Statusabfragen und der Diktat-Modus bleiben aktiv."
        )
    return (
        "Direct Orca prompt forwarding is disabled "
        "(orca_prompt_bridge = false in config.toml). "
        "Local status queries and clipboard dictation mode remain active."
    )


def _strip_fenced_code_blocks(text: str, *, notice: str) -> str:
    """Replace Markdown fenced code blocks in linear O(N) time without regex backtracking."""
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        match = _FENCE_LINE_RE.match(line)
        if not in_fence:
            if match is not None:
                marker = match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out.append(notice)
            else:
                out.append(line)
        else:
            if match is not None:
                marker = match.group(1)
                trailing = line[match.end() :].strip()
                if marker[0] == fence_char and len(marker) >= fence_len and not trailing:
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
    return "\n".join(out)


def clean_for_speech(
    text: str,
    *,
    language: LanguageCode = "en",
    max_input_chars: int = MAX_SPEECH_CLEAN_INPUT_CHARS,
) -> str:
    """Convert Markdown text into clean, natural spoken prose in bounded linear time."""
    if not text or not text.strip():
        return ""

    bounded_text = text[: max(1, int(max_input_chars))] if len(text) > max_input_chars else text
    code_notice = "Codeblock ausgelassen." if language == "de" else "Code block omitted."
    cleaned = _strip_fenced_code_blocks(bounded_text, notice=code_notice)
    cleaned = _MD_IMAGE_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _MD_HR_RE.sub(" ", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_BOLD_STAR_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_BOLD_UNDER_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_ITALIC_STAR_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_ITALIC_UNDER_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _MD_STRIKE_RE.sub(lambda m: m.group(1), cleaned)
    # Remove any leftover stray backticks or unmatched markdown emphasis markers.
    cleaned = cleaned.replace("`", "").replace("**", "")
    # Normalize lines into single-spaced spoken prose.
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned


def _spoken_truncation_suffix(language: LanguageCode = "en") -> str:
    if language == "de":
        return "Details im Chat."
    return "Details are in the chat."


def cap_spoken_text(
    text: str,
    *,
    language: LanguageCode = "en",
    max_chars: int = MAX_SPOKEN_CHARS,
    force_suffix: bool = False,
) -> str:
    """Cap spoken prose to ~`max_chars` at a sentence boundary with a localized chat notice."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return ""

    suffix = _spoken_truncation_suffix(language)
    if len(cleaned) <= max_chars and not force_suffix:
        return cleaned

    if len(cleaned) <= max_chars and force_suffix:
        if cleaned.endswith(suffix):
            return cleaned
        if len(cleaned) + 1 + len(suffix) <= max_chars:
            return f"{cleaned} {suffix}"

    budget = max(1, max_chars - len(suffix) - 1)
    window = cleaned[:budget]
    min_cut = max(1, budget // 3)

    sentence_cut = -1
    for match in _SENTENCE_END_RE.finditer(window):
        end_idx = match.start() + 1
        if end_idx >= min_cut:
            sentence_cut = end_idx
    if (
        sentence_cut == -1
        and len(cleaned) > budget
        and cleaned[budget].isspace()
        and window
        and window[-1] in ".!?"
        and len(window) >= min_cut
    ):
        sentence_cut = len(window)

    if sentence_cut > 0:
        prefix = window[:sentence_cut].rstrip()
        return f"{prefix} {suffix}"

    ellipsis = "..."
    word_budget = max(1, budget - len(ellipsis))
    word_window = cleaned[:word_budget]
    space_idx = word_window.rfind(" ")
    if space_idx >= max(1, word_budget // 3):
        prefix = word_window[:space_idx].rstrip(" ,;:-")
    else:
        prefix = word_window.rstrip(" ,;:-")
    if not prefix:
        prefix = word_window.strip()
    return f"{prefix}{ellipsis} {suffix}"


def _is_stale_run_error(exc: OrcaBridgeError) -> bool:
    """Return True only when an Orca JSON error envelope indicates a missing/closed/unknown Run."""
    if exc.error_code is None and exc.error_message is None:
        return False
    code = (exc.error_code or "").strip().lower()
    msg = (exc.error_message or "").strip().lower()
    if code in _STALE_RUN_ERROR_CODES:
        return True
    if "run" in code and any(tok in code for tok in _STALE_RUN_CODE_TOKENS):
        return True
    if "run" in msg and any(phrase in msg for phrase in _STALE_RUN_MESSAGE_PHRASES):
        return True
    return False


def _is_terminal_gone_error(exc: OrcaBridgeError) -> bool:
    """Return True only when an Orca JSON error envelope says our terminal handle is unusable.

    Such errors are explicit rejections (nothing was delivered), unlike timeouts or unparsable
    output, which carry no error code and are never treated as "terminal gone".
    """
    if exc.error_code is None and exc.error_message is None:
        return False
    code = (exc.error_code or "").strip().lower()
    msg = (exc.error_message or "").strip().lower()
    if code in _TERMINAL_GONE_ERROR_CODES or "stable_pane" in code:
        return True
    if "no stable pane identity" in msg:
        return True
    if "terminal" in code and any(tok in code for tok in _TERMINAL_GONE_CODE_TOKENS):
        return True
    if (
        "terminal" in msg
        and "handle" in msg
        and any(phrase in msg for phrase in _TERMINAL_GONE_MESSAGE_PHRASES)
    ):
        return True
    return False


def _is_keepalive_object(obj: Any) -> bool:
    return isinstance(obj, dict) and ("_keepalive" in obj or "_heartbeat" in obj)


def parse_orca_json_output(raw_stdout: str) -> dict[str, Any]:
    """Parse JSON envelope from `orca-ide`, filtering any `_keepalive`/`_heartbeat` lines."""
    stripped = raw_stdout.strip()
    if not stripped:
        raise OrcaBridgeError("Orca CLI returned empty JSON output.")

    try:
        parsed: Any = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict) and not _is_keepalive_object(parsed):
        return parsed

    # Filter out single-line JSON keepalive/heartbeat objects, then try parsing remainder.
    kept_lines: list[str] = []
    for line in stripped.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        try:
            line_obj = json.loads(candidate)
        except json.JSONDecodeError:
            kept_lines.append(line)
            continue
        if _is_keepalive_object(line_obj):
            continue
        kept_lines.append(line)

    joined = "\n".join(kept_lines).strip()
    if joined:
        try:
            joined_obj: Any = json.loads(joined)
            if isinstance(joined_obj, dict) and not _is_keepalive_object(joined_obj):
                return joined_obj
        except json.JSONDecodeError:
            pass

    for line in reversed(kept_lines):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            line_obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(line_obj, dict) and not _is_keepalive_object(line_obj):
            return line_obj

    raise OrcaBridgeError("Failed to parse JSON envelope from Orca CLI output.")


def _extract_message_text(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if not isinstance(entry, dict):
        return ""
    for key in ("body", "text", "content", "message"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    payload = entry.get("payload")
    if isinstance(payload, dict):
        for key in ("body", "text", "content", "message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _extract_message_type(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    raw_type = entry.get("type")
    if isinstance(raw_type, str) and raw_type.strip():
        return raw_type.strip().lower()
    payload = entry.get("payload")
    if isinstance(payload, dict):
        nested = payload.get("type")
        if isinstance(nested, str) and nested.strip():
            return nested.strip().lower()
    return ""


def _extract_message_sender(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    for key in ("from", "from_handle"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    payload = entry.get("payload")
    if isinstance(payload, dict):
        for key in ("from", "from_handle"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _extract_message_subject(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    val = entry.get("subject")
    if isinstance(val, str) and val.strip():
        return val.strip()
    payload = entry.get("payload")
    if isinstance(payload, dict):
        nested = payload.get("subject")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return ""


def _sender_matches_bot(sender: str, bot_name: str) -> bool:
    sender_norm = sender.strip().lower()
    bot_norm = bot_name.strip().lower()
    if not sender_norm or not bot_norm:
        return False
    return sender_norm == f"bot:{bot_norm}" or bot_norm in sender_norm


def new_prompt_nonce() -> str:
    """Return a fresh per-prompt correlation nonce (8 hex chars)."""
    return secrets.token_hex(4)


def prompt_subject(nonce: str) -> str:
    """Unique subject of one prompt; `orchestration reply` answers with `Re: <this subject>`."""
    return f"{BRIDGE_PROMPT_SUBJECT} [{nonce}]"


def _is_reply_subject(subject: str) -> bool:
    subj = subject.strip().lower()
    return subj.startswith("re:") and BRIDGE_PROMPT_SUBJECT.lower() in subj


def _is_reply_to_prompt(subject: str, nonce: str) -> bool:
    """True only for `Re: Hushfin voice prompt [<nonce>]` (case-insensitive, trimmed)."""
    clean_nonce = nonce.strip().lower()
    if not clean_nonce:
        return False
    subj = subject.strip().lower()
    if not subj.startswith("re:"):
        return False
    return subj[3:].strip() == prompt_subject(clean_nonce).lower()


def _collect_check_entries(result: dict[str, Any]) -> list[Any]:
    """Flatten the message entries of a `check --json` result (all observed container shapes)."""
    candidates: list[Any] = []
    for container_key in ("messages", "deliveries", "items", "inbox"):
        items = result.get(container_key)
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and isinstance(entry.get("messages"), list):
                    candidates.extend(entry["messages"])
                else:
                    candidates.append(entry)
    for delivery_key in ("delivery", "Delivery"):
        delivery = result.get(delivery_key)
        if isinstance(delivery, dict):
            nested = delivery.get("messages")
            if isinstance(nested, list):
                candidates.extend(nested)
            else:
                candidates.append(delivery)
        elif isinstance(delivery, list):
            for entry in delivery:
                if isinstance(entry, dict) and isinstance(entry.get("messages"), list):
                    candidates.extend(entry["messages"])
                else:
                    candidates.append(entry)
    return candidates


def _extract_message_id(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    for key in ("id", "message_id", "messageId"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def extract_message_ids(result: dict[str, Any]) -> list[str]:
    """Return the ids of every message in a `check --json` result (messages lacking ids skipped)."""
    ids: list[str] = []
    for entry in _collect_check_entries(result):
        msg_id = _extract_message_id(entry)
        if msg_id:
            ids.append(msg_id)
    return ids


def _extract_reply_from_check_result(
    result: dict[str, Any],
    *,
    nonce: str,
    bot_name: str | None = None,
    own_handle: str | None = None,
    ignore_ids: Collection[str] | None = None,
) -> str | None:
    """Select the reply to THIS prompt from `orchestration check --wait --json` output.

    `orchestration reply --id <msg>` always answers with subject `Re: <original subject>`, and
    every prompt is sent with a unique subject `Hushfin voice prompt [<nonce>]`. Therefore only a
    message whose subject matches `Re: Hushfin voice prompt [<nonce>]` (case-insensitive, trimmed)
    is an answer; there is deliberately no fallback to other messages, so a missing reply ends in
    the normal timeout error and never in a wrong spoken answer.

    Excluded: our own terminal's messages and ids in `ignore_ids` (already drained/delivered).
    The newest matching message wins; a sender matching `bot_name` is only a tie-breaker between
    several nonce-matching messages.
    """
    ignored = ignore_ids if ignore_ids is not None else ()
    own = own_handle.strip() if own_handle else ""
    entries: list[Any] = _collect_check_entries(result)
    if not entries:
        # A lone message object instead of a list.
        entries = [result]

    matches: list[tuple[str, str]] = []
    for entry in entries:
        if ignored and _extract_message_id(entry) in ignored:
            continue
        if _extract_message_type(entry) in _NOISE_MESSAGE_TYPES:
            continue
        if not _is_reply_to_prompt(_extract_message_subject(entry), nonce):
            continue
        text = _extract_message_text(entry)
        if not text:
            continue
        sender = _extract_message_sender(entry)
        if own and sender == own:
            continue
        matches.append((sender, text))

    if not matches:
        return None
    newest_first = list(reversed(matches))
    if bot_name:
        for sender, text in newest_first:
            if _sender_matches_bot(sender, bot_name):
                return text
    return newest_first[0][1]


def _default_run_command(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _default_popen_text(cmd: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


class OrcaVoiceBridge:
    """Opt-in voice prompt bridge forwarding redacted prompts to `bot:<name>` via Orca Runs."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        cli_path: str | None = None,
        bot_name: str = "NEXUS",
        reply_timeout_s: float = 90.0,
        redactor: Redactor | None = None,
        audit_logger: AuditLogger | None = None,
        env: Mapping[str, str] | None = None,
        runner: OrcaCommandRunner | None = None,
        popen_factory: PopenTextFactory | None = None,
        command_timeout_s: float = 10.0,
        worktree: str | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._configured_cli_path = cli_path
        self._bot_name = bot_name
        self._reply_timeout_s = max(1.0, float(reply_timeout_s))
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._audit = audit_logger
        self._env = env
        self._runner = runner if runner is not None else _default_run_command
        self._popen_factory: PopenTextFactory = (
            popen_factory if popen_factory is not None else _default_popen_text
        )
        self._command_timeout_s = max(1.0, float(command_timeout_s))
        configured_worktree = worktree.strip() if isinstance(worktree, str) else ""
        self._configured_worktree: str | None = configured_worktree or None

        self._terminal_lock = threading.Lock()
        self._terminal_handle: str | None = None
        self._run_lock = threading.Lock()
        self._run_id: str | None = None
        self._wait_lock = threading.Lock()
        self._active_wait_proc: subprocess.Popen[str] | None = None
        self._seen_lock = threading.Lock()
        self._seen_message_ids: OrderedDict[str, None] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def bot_name(self) -> str:
        return self._bot_name

    @property
    def run_id(self) -> str | None:
        with self._run_lock:
            return self._run_id

    @property
    def terminal_handle(self) -> str | None:
        with self._terminal_lock:
            return self._terminal_handle

    def resolve_binary(self) -> str:
        """Resolve `orca-ide` using the exact `/usr/bin/orca` screen-reader guard."""
        return resolve_orca_cli_binary(self._configured_cli_path, env=self._env)

    def _redact_err(self, text: str) -> str:
        return self._redactor.redact_text(text).text

    def cancel_active_wait(self) -> None:
        """Immediately terminate any active `orchestration check --wait` subprocess."""
        with self._wait_lock:
            proc = self._active_wait_proc
        if proc is not None:
            self._terminate_wait_proc(proc)

    @staticmethod
    def _terminate_wait_proc(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass

    # ------------------------------------------------------------------
    # Mailbox hygiene: a stray extra reply left in the bridge Run mailbox must never be spoken
    # for a later prompt (that shifts every following answer by one).
    # ------------------------------------------------------------------

    def _remember_message_ids(self, ids: Collection[str]) -> None:
        """Remember ids already drained/delivered (bounded to `SEEN_MESSAGE_ID_LIMIT`)."""
        if not ids:
            return
        with self._seen_lock:
            for msg_id in ids:
                self._seen_message_ids[msg_id] = None
                self._seen_message_ids.move_to_end(msg_id)
            while len(self._seen_message_ids) > SEEN_MESSAGE_ID_LIMIT:
                self._seen_message_ids.popitem(last=False)

    def _seen_ids_snapshot(self) -> frozenset[str]:
        with self._seen_lock:
            return frozenset(self._seen_message_ids)

    def _drain_mailbox(self, binary: str, handle: str, run_id: str) -> int:
        """Consume everything already waiting in the bridge mailbox (non-blocking, no `--wait`).

        Verified against the real CLI: a plain `orchestration check --terminal <h> --run <r>` is an
        immediate consuming read of the oldest unread FIFO batch (empty `messages` once drained).
        Drain failures are non-fatal: the subsequent send surfaces any real identity/run problem and
        the seen-id set still protects against re-speaking known messages.
        """
        drained = 0
        for _ in range(_DRAIN_MAX_BATCHES):
            cmd = [
                binary,
                "orchestration",
                "check",
                "--terminal",
                handle,
                "--run",
                run_id,
                "--json",
            ]
            try:
                batch = self._run_json_command(cmd)
            except OrcaBridgeError as exc:
                if self._audit is not None:
                    self._audit.log_event(
                        "orca_bridge_mailbox_drain_error",
                        {"run_id": run_id, "error": self._redact_err(str(exc))},
                    )
                break
            entries = _collect_check_entries(batch)
            if not entries:
                break
            ids = extract_message_ids(batch)
            self._remember_message_ids(ids)
            drained += len(entries)
        return drained

    def _run_json_command(self, cmd: list[str]) -> dict[str, Any]:
        try:
            proc = self._runner(cmd, self._command_timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            raise OrcaBridgeError(
                f"Failed executing Orca bridge command: {self._redact_err(str(exc))}"
            ) from exc

        stdout = (proc.stdout or "").strip()
        if not stdout:
            stderr = self._redact_err((proc.stderr or "").strip())
            raise OrcaBridgeError(
                f"Orca bridge command returned empty stdout (rc={proc.returncode}): {stderr}"
            )

        envelope = parse_orca_json_output(stdout)
        if not envelope.get("ok", False):
            err = envelope.get("error")
            if isinstance(err, dict):
                code = self._redact_err(str(err.get("code", "error")))
                msg = self._redact_err(str(err.get("message", "unknown error")))
                raise OrcaBridgeError(
                    f"Orca CLI error ({code}): {msg}",
                    error_code=code,
                    error_message=msg,
                )
            raise OrcaBridgeError(f"Orca CLI returned ok=false (rc={proc.returncode}).")

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise OrcaBridgeError("Unexpected Orca envelope: `result` must be an object.")
        return result

    # ------------------------------------------------------------------
    # Terminal identity: Orca needs a stable caller terminal for every orchestration command.
    # A headless daemon has no ORCA_TERMINAL_HANDLE, so we own a dedicated "Hushfin" terminal tab.
    # ------------------------------------------------------------------

    def _worktree_selector(self) -> str:
        return self._configured_worktree or DEFAULT_BRIDGE_WORKTREE_SELECTOR

    def _worktree_error(
        self, detail: str, *, cause: OrcaBridgeError | None = None
    ) -> OrcaBridgeError:
        selector = self._worktree_selector()
        origin = "configured" if self._configured_worktree else "default"
        detail = detail.strip()
        if not detail.endswith((".", "!", "?")):
            detail += "."
        return OrcaBridgeError(
            f"Could not create the {BRIDGE_TERMINAL_TITLE!r} terminal tab in Orca for the "
            f"{origin} worktree selector {selector!r}: {detail} "
            "Set `orca_bridge_worktree` in config.toml to a workspace Orca knows "
            '(for example "path:/path/to/worktree" or "name:<display name>"; list them with '
            "`orca-ide worktree ps --json`) and make sure Orca is running.",
            error_code=cause.error_code if cause is not None else None,
            error_message=cause.error_message if cause is not None else None,
        )

    def _find_existing_terminal(self, binary: str, *, exclude: str | None) -> str | None:
        result = self._run_json_command([binary, "terminal", "list", "--json"])
        terminals = result.get("terminals")
        if not isinstance(terminals, list):
            raise OrcaBridgeError("Unexpected Orca `terminal list` envelope: no `terminals` list.")
        for entry in terminals:
            if not isinstance(entry, dict):
                continue
            title = entry.get("title")
            handle = entry.get("handle")
            if title != BRIDGE_TERMINAL_TITLE or not isinstance(handle, str) or not handle.strip():
                continue
            if exclude is not None and handle == exclude:
                continue
            if entry.get("verdict", "live") != "live":
                continue
            if entry.get("connected", True) is False or entry.get("writable", True) is False:
                continue
            if "worktreeId" in entry and not entry.get("worktreeId"):
                # Background handle without a worktree: Orca rejects it as a caller identity.
                continue
            return handle.strip()
        return None

    def _create_terminal(self, binary: str) -> str:
        cmd = [
            binary,
            "terminal",
            "create",
            "--title",
            BRIDGE_TERMINAL_TITLE,
            "--worktree",
            self._worktree_selector(),
            "--keep-open",
            "--json",
        ]
        try:
            result = self._run_json_command(cmd)
        except OrcaBridgeError as exc:
            if exc.error_code is None:
                raise
            raise self._worktree_error(str(exc), cause=exc) from exc
        terminal = result.get("terminal")
        info = terminal if isinstance(terminal, dict) else result
        handle_raw = info.get("handle")
        handle = handle_raw.strip() if isinstance(handle_raw, str) else ""
        if not handle:
            raise OrcaBridgeError("Orca `terminal create` did not return a terminal `handle`.")
        if "worktreeId" in info and not info.get("worktreeId"):
            # Without a worktree Orca issues an unusable background handle; discard it.
            try:
                self._run_json_command(
                    [binary, "terminal", "close", "--terminal", handle, "--json"]
                )
            except OrcaBridgeError:
                pass
            raise self._worktree_error("Orca did not bind the new terminal to a worktree.")
        return handle

    def _ensure_terminal_handle(self, binary: str, *, force_new: bool = False) -> str:
        """Return the stable `Hushfin` terminal handle, reusing a live titled tab when possible."""
        with self._terminal_lock:
            if not force_new and self._terminal_handle:
                return self._terminal_handle
            stale = self._terminal_handle if force_new else None
            handle = self._find_existing_terminal(binary, exclude=stale)
            if handle is None:
                handle = self._create_terminal(binary)
            changed = handle != self._terminal_handle
            self._terminal_handle = handle
        if changed:
            # A Run belongs to the terminal that created it; never reuse it across identities.
            with self._run_lock:
                self._run_id = None
        return handle

    def _invalidate_identity(self) -> None:
        with self._terminal_lock:
            self._terminal_handle = None
        with self._run_lock:
            self._run_id = None

    def _create_run(self, binary: str, handle: str) -> str:
        cmd = [
            binary,
            "orchestration",
            "run-create",
            "--from",
            handle,
            "--objective",
            "Hushfin Voice Session",
            "--json",
        ]
        result = self._run_json_command(cmd)
        run_obj = result.get("run")
        run_id_raw = result.get("run_id") or result.get("runId") or result.get("id")
        if not run_id_raw and isinstance(run_obj, dict):
            run_id_raw = run_obj.get("id") or run_obj.get("run_id") or run_obj.get("runId")
        run_id = str(run_id_raw).strip() if run_id_raw else ""
        if not run_id:
            raise OrcaBridgeError("Orca `run-create` did not return a `run_id`.")
        return run_id

    def _ensure_run_id(self, binary: str, handle: str, *, force_new: bool = False) -> str:
        with self._run_lock:
            if not force_new and self._run_id:
                return self._run_id
        new_id = self._create_run(binary, handle)
        with self._run_lock:
            self._run_id = new_id
            return new_id

    def _acquire_identity_and_run(self, binary: str) -> tuple[str, str, bool]:
        """Return `(handle, run_id, run_was_cached)`; retries once if the terminal is gone."""
        handle = self._ensure_terminal_handle(binary)
        had_cached_run = self.run_id is not None
        try:
            return handle, self._ensure_run_id(binary, handle), had_cached_run
        except OrcaBridgeError as exc:
            if not _is_terminal_gone_error(exc):
                raise
        # `run-create` was explicitly rejected (nothing sent): recreate the terminal once.
        handle = self._ensure_terminal_handle(binary, force_new=True)
        return handle, self._ensure_run_id(binary, handle, force_new=True), False

    @staticmethod
    def _write_private_body_file(redacted_text: str) -> tuple[Path, Path]:
        """Write already-redacted prompt text into a `0600` file inside a `0700` temp dir."""
        temp_dir = Path(tempfile.mkdtemp(prefix="hushfin-bridge-"))
        body_path = temp_dir / "prompt.txt"
        try:
            os.chmod(temp_dir, stat.S_IRWXU)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(body_path, flags, stat.S_IRUSR | stat.S_IWUSR)
            try:
                os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
                encoded = redacted_text.encode("utf-8")
                view = memoryview(encoded)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("Short write while writing private Orca bridge prompt file.")
                    written += n
            finally:
                os.close(fd)
        except Exception:
            OrcaVoiceBridge._cleanup_private_body_file(temp_dir, body_path)
            raise
        return temp_dir, body_path

    @staticmethod
    def _cleanup_private_body_file(temp_dir: Path, body_path: Path) -> None:
        try:
            body_path.unlink(missing_ok=True)
        except OSError:
            pass
        shutil.rmtree(temp_dir, ignore_errors=True)

    def _send_to_run(
        self, binary: str, run_id: str, handle: str, body_path: Path, subject: str
    ) -> dict[str, Any]:
        cmd = [
            binary,
            "orchestration",
            "send",
            "--from",
            handle,
            "--to",
            f"bot:{self._bot_name}",
            "--run",
            run_id,
            "--type",
            "question",
            "--subject",
            subject,
            "--body-file",
            str(body_path),
            "--json",
        ]
        return self._run_json_command(cmd)

    def _wait_for_reply(
        self,
        binary: str,
        run_id: str,
        handle: str,
        *,
        cancel_event: threading.Event | None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge wait cancelled before start.")

        wait_s = self._reply_timeout_s if timeout_s is None else max(0.5, float(timeout_s))
        timeout_ms = int(wait_s * 1000)
        cmd = [
            binary,
            "orchestration",
            "check",
            "--terminal",
            handle,
            "--run",
            run_id,
            "--wait",
            "--timeout-ms",
            str(timeout_ms),
            "--json",
        ]
        try:
            proc = self._popen_factory(cmd)
        except (OSError, subprocess.SubprocessError) as exc:
            raise OrcaBridgeError(
                f"Failed starting Orca check --wait: {self._redact_err(str(exc))}"
            ) from exc

        with self._wait_lock:
            if cancel_event is not None and cancel_event.is_set():
                aborted_early = True
            else:
                self._active_wait_proc = proc
                aborted_early = False

        if aborted_early:
            self._terminate_wait_proc(proc)
            raise OrcaBridgeCancelledError("Orca bridge wait cancelled.")

        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []

        def _drain(stream: Any, sink: list[str]) -> None:
            if stream is None:
                return
            try:
                data = stream.read()
                if data:
                    sink.append(str(data))
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

        t_out = threading.Thread(
            target=_drain, args=(proc.stdout, stdout_chunks), daemon=True
        )
        t_err = threading.Thread(
            target=_drain, args=(proc.stderr, stderr_chunks), daemon=True
        )
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + wait_s + 5.0
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    self._terminate_wait_proc(proc)
                    raise OrcaBridgeCancelledError("Orca bridge wait cancelled.")
                if time.monotonic() >= deadline:
                    self._terminate_wait_proc(proc)
                    raise OrcaBridgeTimeoutError(
                        f"Timed out waiting for {self._bot_name} reply after "
                        f"{self._reply_timeout_s:.1f}s."
                    )
                if cancel_event is not None:
                    cancel_event.wait(0.015)
                else:
                    time.sleep(0.015)
        finally:
            with self._wait_lock:
                if self._active_wait_proc is proc:
                    self._active_wait_proc = None
            if proc.poll() is None:
                self._terminate_wait_proc(proc)
            t_out.join(timeout=0.3)
            t_err.join(timeout=0.3)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge wait cancelled.")

        raw_stdout = "".join(stdout_chunks).strip()
        raw_stderr = "".join(stderr_chunks).strip()
        if not raw_stdout:
            safe_err = self._redact_err(raw_stderr)
            raise OrcaBridgeError(
                f"Orca `check --wait` returned empty stdout (rc={proc.returncode}): {safe_err}"
            )

        envelope = parse_orca_json_output(raw_stdout)
        if not envelope.get("ok", False):
            err = envelope.get("error")
            if isinstance(err, dict):
                code = self._redact_err(str(err.get("code", "error")))
                msg = self._redact_err(str(err.get("message", "unknown error")))
                raise OrcaBridgeError(
                    f"Orca CLI error ({code}): {msg}",
                    error_code=code,
                    error_message=msg,
                )
            raise OrcaBridgeError(f"Orca `check --wait` returned ok=false (rc={proc.returncode}).")

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise OrcaBridgeError("Unexpected Orca check envelope: `result` must be an object.")
        return result

    def send_prompt(
        self,
        prompt_text: str,
        *,
        language: LanguageCode = "en",
        cancel_event: threading.Event | None = None,
        on_prompt_sent: Callable[[], None] | None = None,
    ) -> BridgeReply:
        """Send a redacted prompt to `bot:<bot_name>` and wait cooperatively for its reply.

        If `on_prompt_sent` is provided, it is invoked once Orca has accepted the prompt for
        sending (including after a terminal-gone or stale-run resend) and before waiting for the
        matching reply. It is never called when sending fails, is disabled, or is cancelled before
        acceptance.
        """
        if not self._enabled:
            raise OrcaBridgeDisabledError(disabled_bridge_message(language))

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge call cancelled before start.")

        t0 = time.perf_counter()
        binary = self.resolve_binary()

        # Redact prompt BEFORE writing to any temporary file.
        prompt_redaction = self._redactor.redact_text(prompt_text)
        safe_prompt = prompt_redaction.text.strip()
        if not safe_prompt:
            raise OrcaBridgeError("Cannot send an empty prompt to Orca.")

        handle, run_id, had_cached_run = self._acquire_identity_and_run(binary)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge cancelled before send.")

        # Consume anything already waiting so a stray/late reply from an earlier prompt can never
        # be mistaken for the answer to this one.
        drained_count = self._drain_mailbox(binary, handle, run_id)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge cancelled before send.")

        # A reply is only accepted for this exact prompt: unique subject per prompt (retries of
        # the same prompt reuse it, so a resend after a rejected identity stays correlated).
        nonce = new_prompt_nonce()
        subject = prompt_subject(nonce)

        temp_dir, body_path = self._write_private_body_file(safe_prompt)
        try:
            try:
                self._send_to_run(binary, run_id, handle, body_path, subject)
            except OrcaBridgeError as exc:
                if _is_terminal_gone_error(exc):
                    if cancel_event is not None and cancel_event.is_set():
                        raise OrcaBridgeCancelledError(
                            "Orca bridge cancelled before resend."
                        ) from exc
                    # Orca explicitly rejected our caller identity (nothing delivered): recreate
                    # the terminal and its Run once, then resend exactly once.
                    handle = self._ensure_terminal_handle(binary, force_new=True)
                    run_id = self._ensure_run_id(binary, handle, force_new=True)
                    if cancel_event is not None and cancel_event.is_set():
                        raise OrcaBridgeCancelledError(
                            "Orca bridge cancelled before resend."
                        ) from exc
                    self._send_to_run(binary, run_id, handle, body_path, subject)
                elif had_cached_run and _is_stale_run_error(exc):
                    if cancel_event is not None and cancel_event.is_set():
                        raise OrcaBridgeCancelledError(
                            "Orca bridge cancelled before resend."
                        ) from exc
                    # Cached Run was explicitly reported missing/closed/unknown; recreate once.
                    run_id = self._ensure_run_id(binary, handle, force_new=True)
                    if cancel_event is not None and cancel_event.is_set():
                        raise OrcaBridgeCancelledError(
                            "Orca bridge cancelled before resend."
                        ) from exc
                    self._send_to_run(binary, run_id, handle, body_path, subject)
                else:
                    raise
        finally:
            self._cleanup_private_body_file(temp_dir, body_path)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge cancelled after send.")

        if on_prompt_sent is not None:
            on_prompt_sent()

        extracted: str | None = None
        reply_deadline = time.monotonic() + self._reply_timeout_s
        attempt = 0
        while True:
            remaining = reply_deadline - time.monotonic()
            if attempt > 0:
                if remaining < _REWAIT_MIN_REMAINING_S:
                    break
                if cancel_event is not None:
                    cancel_event.wait(_REWAIT_BACKOFF_S)
                else:
                    time.sleep(_REWAIT_BACKOFF_S)
            try:
                check_result = self._wait_for_reply(
                    binary,
                    run_id,
                    handle,
                    cancel_event=cancel_event,
                    timeout_s=remaining if attempt > 0 else None,
                )
                attempt += 1
            except OrcaBridgeError as exc:
                if _is_terminal_gone_error(exc):
                    # The prompt may already be delivered: never resend; rebuild identity next time.
                    self._invalidate_identity()
                raise
            # Never speak a message id that was already drained or delivered; only after the
            # selection do we mark every id of this batch as seen (they are consumed either way).
            extracted = _extract_reply_from_check_result(
                check_result,
                bot_name=self._bot_name,
                own_handle=handle,
                ignore_ids=self._seen_ids_snapshot(),
                nonce=nonce,
            )
            self._remember_message_ids(extract_message_ids(check_result))
            if extracted:
                break
        if not extracted:
            raise OrcaBridgeTimeoutError(
                f"No reply message received from {self._bot_name} within "
                f"{self._reply_timeout_s:.1f}s."
            )

        # Defensively redact raw reply AND speech-cleaned text; cap spoken prose for TTS.
        reply_redaction = self._redactor.redact_text(extracted)
        was_input_truncated = len(reply_redaction.text) > MAX_SPEECH_CLEAN_INPUT_CHARS
        spoken = clean_for_speech(reply_redaction.text, language=language)
        spoken = cap_spoken_text(
            spoken,
            language=language,
            max_chars=MAX_SPOKEN_CHARS,
            force_suffix=was_input_truncated,
        )
        spoken_redaction = self._redactor.redact_text(spoken)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        any_redacted = (
            prompt_redaction.redacted
            or reply_redaction.redacted
            or spoken_redaction.redacted
        )

        if self._audit is not None:
            self._audit.log_event(
                "orca_voice_bridge",
                {
                    "run_id": run_id,
                    "bot_name": self._bot_name,
                    "language": language,
                    "nonce": nonce,
                    "prompt": safe_prompt,
                    "reply": reply_redaction.text,
                    "spoken_text": spoken_redaction.text,
                    "latency_ms": round(elapsed_ms, 3),
                    "drained_stale_messages": drained_count,
                },
            )

        return BridgeReply(
            run_id=run_id,
            raw_reply=reply_redaction.text,
            spoken_text=spoken_redaction.text,
            latency_ms=elapsed_ms,
            redacted=any_redacted,
        )
