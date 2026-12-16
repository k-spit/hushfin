"""Opt-in direct Orca NEXUS voice prompt bridge with redaction and cooperative cancellation."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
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

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>\s?")
_MD_HR_RE = re.compile(r"(?m)^\s*(?:[-*_]\s*){3,}$")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_MD_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^\n*]+)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"(?<!\w)__([^\n_]+)__(?!\w)")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*([^\n*]+)\*(?!\*)")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^\n_]+)_(?!\w)")
_MD_STRIKE_RE = re.compile(r"~~([^\n~]+)~~")
_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


class OrcaBridgeError(OrcaAdapterError):
    """Base error for opt-in Orca NEXUS voice prompt forwarding."""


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


def clean_for_speech(text: str, *, language: LanguageCode = "en") -> str:
    """Convert Markdown text into clean, natural spoken prose."""
    if not text or not text.strip():
        return ""

    code_notice = "Codeblock ausgelassen." if language == "de" else "Code block omitted."
    cleaned = _strip_fenced_code_blocks(text, notice=code_notice)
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


def _extract_reply_from_check_result(result: dict[str, Any]) -> str | None:
    """Extract reply text from `orchestration check --wait --json` result shapes."""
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

    extracted: list[str] = []
    for entry in candidates:
        text = _extract_message_text(entry)
        if text:
            extracted.append(text)
    if extracted:
        return "\n\n".join(extracted)

    direct = _extract_message_text(result)
    return direct if direct else None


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

        self._run_lock = threading.Lock()
        self._run_id: str | None = None
        self._wait_lock = threading.Lock()
        self._active_wait_proc: subprocess.Popen[str] | None = None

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
                raise OrcaBridgeError(f"Orca CLI error ({code}): {msg}")
            raise OrcaBridgeError(f"Orca CLI returned ok=false (rc={proc.returncode}).")

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise OrcaBridgeError("Unexpected Orca envelope: `result` must be an object.")
        return result

    def _create_run(self, binary: str) -> str:
        cmd = [
            binary,
            "orchestration",
            "run-create",
            "--objective",
            "Hushfin Voice Session",
            "--json",
        ]
        result = self._run_json_command(cmd)
        run_id_raw = result.get("run_id") or result.get("id")
        if not run_id_raw and isinstance(result.get("run"), dict):
            run_id_raw = result["run"].get("id") or result["run"].get("run_id")
        run_id = str(run_id_raw).strip() if run_id_raw else ""
        if not run_id:
            raise OrcaBridgeError("Orca `run-create` did not return a `run_id`.")
        return run_id

    def _ensure_run_id(self, binary: str, *, force_new: bool = False) -> str:
        with self._run_lock:
            if not force_new and self._run_id:
                return self._run_id
        new_id = self._create_run(binary)
        with self._run_lock:
            self._run_id = new_id
            return new_id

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

    def _send_to_run(self, binary: str, run_id: str, body_path: Path) -> dict[str, Any]:
        cmd = [
            binary,
            "orchestration",
            "send",
            "--to",
            f"bot:{self._bot_name}",
            "--run",
            run_id,
            "--type",
            "question",
            "--subject",
            "Hushfin voice prompt",
            "--body-file",
            str(body_path),
            "--json",
        ]
        return self._run_json_command(cmd)

    def _wait_for_reply(
        self,
        binary: str,
        run_id: str,
        *,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge wait cancelled before start.")

        timeout_ms = int(self._reply_timeout_s * 1000)
        cmd = [
            binary,
            "orchestration",
            "check",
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

        deadline = time.monotonic() + self._reply_timeout_s + 5.0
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
                raise OrcaBridgeError(f"Orca CLI error ({code}): {msg}")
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
    ) -> BridgeReply:
        """Send a redacted prompt to `bot:<bot_name>` and wait cooperatively for its reply."""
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

        had_cached_run = self.run_id is not None
        run_id = self._ensure_run_id(binary)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge cancelled before send.")

        temp_dir, body_path = self._write_private_body_file(safe_prompt)
        try:
            try:
                self._send_to_run(binary, run_id, body_path)
            except OrcaBridgeError:
                if not had_cached_run:
                    raise
                # Cached Run may have been closed or reset; lazily recreate once and retry.
                run_id = self._ensure_run_id(binary, force_new=True)
                self._send_to_run(binary, run_id, body_path)
        finally:
            self._cleanup_private_body_file(temp_dir, body_path)

        if cancel_event is not None and cancel_event.is_set():
            raise OrcaBridgeCancelledError("Orca bridge cancelled after send.")

        check_result = self._wait_for_reply(binary, run_id, cancel_event=cancel_event)
        extracted = _extract_reply_from_check_result(check_result)
        if not extracted:
            raise OrcaBridgeTimeoutError(
                f"No reply message received from {self._bot_name} within "
                f"{self._reply_timeout_s:.1f}s."
            )

        # Defensively redact raw reply AND speech-cleaned text.
        reply_redaction = self._redactor.redact_text(extracted)
        spoken = clean_for_speech(reply_redaction.text, language=language)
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
                    "prompt": safe_prompt,
                    "reply": reply_redaction.text,
                    "spoken_text": spoken_redaction.text,
                    "latency_ms": round(elapsed_ms, 3),
                },
            )

        return BridgeReply(
            run_id=run_id,
            raw_reply=reply_redaction.text,
            spoken_text=spoken_redaction.text,
            latency_ms=elapsed_ms,
            redacted=any_redacted,
        )
