"""Strictly read-only `orca-ide` JSON CLI adapter with screen-reader guard and redaction."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hushfin.interfaces import OrcaStatusSnapshot, Redactor
from hushfin.security.redaction import HushfinRedactor

# Hard Phase 1 read-only allowlist. Mutation commands are structurally impossible to execute.
ALLOWED_READONLY_SUBCOMMANDS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("bot", "item", "list"),
        ("bot", "work", "list"),
        ("agent", "list"),
        ("bot", "chats"),
    }
)

_FORBIDDEN_SCREEN_READER_PATHS: frozenset[str] = frozenset(
    {
        "/usr/bin/orca",
        "/bin/orca",
        "/usr/local/bin/orca",
    }
)

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_LONG_SHA_RE = re.compile(r"\b[0-9a-fA-F]{12,40}\b")
_POSIX_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")

OrcaCommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


class OrcaAdapterError(RuntimeError):
    """Base error for Orca CLI binary discovery or read-only query failures."""


class UnsafeOrcaBinaryError(OrcaAdapterError):
    """Raised when a configured or discovered binary points to the GNOME `orca` screen reader."""


class OrcaReadOnlyViolationError(OrcaAdapterError):
    """Raised if code attempts to invoke any non-read-only Orca subcommand."""


def _default_runner(args: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def validate_orca_binary_path(raw_path: str | Path) -> str:
    """Validate that a binary path is NOT `/usr/bin/orca` or the GNOME `orca` screen reader."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise UnsafeOrcaBinaryError("Orca CLI binary path cannot be empty.")

    if raw_str == "orca":
        raise UnsafeOrcaBinaryError(
            "Refusing to execute bare `orca`: that resolves to the GNOME screen reader, "
            "not `orca-ide`."
        )

    candidate = Path(raw_str).expanduser()
    resolved = candidate.resolve(strict=False)

    for check in (candidate, resolved):
        normalized = str(check)
        if normalized in _FORBIDDEN_SCREEN_READER_PATHS:
            raise UnsafeOrcaBinaryError(
                f"Refusing to execute {raw_str!r} (resolved to {resolved}): "
                "bare `orca` / `/usr/bin/orca` is the GNOME screen reader, not `orca-ide`."
            )

    if resolved.name == "orca" or candidate.name == "orca":
        sibling_ide = candidate.with_name("orca-ide")
        if sibling_ide.is_file() and os.access(sibling_ide, os.X_OK):
            resolved_sibling = sibling_ide.resolve(strict=False)
            if str(resolved_sibling) not in _FORBIDDEN_SCREEN_READER_PATHS:
                return str(sibling_ide)
        raise UnsafeOrcaBinaryError(
            f"Refusing to execute {raw_str!r} (resolved to {resolved}): "
            "executable is named `orca` without a verified `orca-ide` shim sibling."
        )

    return str(candidate)


def resolve_orca_cli_binary(
    configured_path: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str:
    """Resolve `orca-ide` cleanly while explicitly rejecting `/usr/bin/orca`."""
    source_env = env if env is not None else os.environ

    if configured_path is not None and configured_path.strip():
        return validate_orca_binary_path(configured_path)

    env_cmd = source_env.get("ORCA_CLI_COMMAND", "").strip()
    if env_cmd:
        return validate_orca_binary_path(env_cmd)

    local_bin = Path.home() / ".local" / "bin" / "orca-ide"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return validate_orca_binary_path(local_bin)

    which_ide = which_fn("orca-ide")
    if which_ide:
        return validate_orca_binary_path(which_ide)

    raise OrcaAdapterError(
        "Could not locate `orca-ide` CLI binary. Set `ORCA_CLI_COMMAND`, install "
        "`~/.local/bin/orca-ide`, or configure `orca_cli_path` in config.toml."
    )


def assert_readonly_subcommand(subcommand: Sequence[str]) -> None:
    """Enforce the Phase 1 strictly read-only command allowlist."""
    tokens = tuple(subcommand)
    for allowed in ALLOWED_READONLY_SUBCOMMANDS:
        if len(tokens) >= len(allowed) and tokens[: len(allowed)] == allowed:
            rest = tokens[len(allowed) :]
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "--json":
                    i += 1
                elif tok == "--bot" and i + 1 < len(rest):
                    i += 2
                else:
                    raise OrcaReadOnlyViolationError(
                        f"Disallowed flag or positional argument {tok!r} in read-only Orca call."
                    )
            return
    raise OrcaReadOnlyViolationError(
        f"Subcommand {tokens!r} is not permitted in Phase 1 read-only mode."
    )


def _clean_for_speech(text: str) -> str:
    """Strip UUIDs, long SHAs, file paths, and excess whitespace for concise speech output."""
    cleaned = _UUID_RE.sub("", text)
    cleaned = _LONG_SHA_RE.sub("", cleaned)
    cleaned = _POSIX_PATH_RE.sub("", cleaned)
    cleaned = cleaned.replace("\n", " ").replace("\r", " ")
    cleaned = " ".join(cleaned.split()).strip(" -:;,.")
    if len(cleaned) > 120:
        cleaned = cleaned[:117].rstrip() + "..."
    return cleaned


def format_speech_summary(
    *,
    bot_name: str,
    waiting_item_count: int,
    in_progress_item_count: int,
    needs_you_titles: Sequence[str],
    active_work_count: int,
    working_agent_count: int,
    home_chat_present: bool,
    redactor: Redactor | None = None,
) -> str:
    """Build a concise, redacted, speech-friendly Orca status summary."""
    parts: list[str] = []
    if not home_chat_present:
        parts.append(f"{bot_name} Home Chat was not detected.")

    if waiting_item_count > 0:
        noun = "item" if waiting_item_count == 1 else "items"
        if needs_you_titles:
            top_titles = ", ".join(_clean_for_speech(t) for t in needs_you_titles[:2] if t.strip())
            if top_titles:
                parts.append(
                    f"{bot_name} has {waiting_item_count} waiting {noun}, including: {top_titles}."
                )
            else:
                parts.append(f"{bot_name} has {waiting_item_count} waiting {noun}.")
        else:
            parts.append(f"{bot_name} has {waiting_item_count} waiting {noun}.")
    else:
        parts.append(f"{bot_name} has no items waiting on you.")

    if in_progress_item_count > 0:
        noun = "item" if in_progress_item_count == 1 else "items"
        parts.append(f"{in_progress_item_count} {noun} in progress.")

    if working_agent_count > 0 or active_work_count > 0:
        agent_noun = "agent" if working_agent_count == 1 else "agents"
        parts.append(
            f"{working_agent_count} {agent_noun} actively working across "
            f"{active_work_count} tracked work items."
        )
    else:
        parts.append("No agents are actively working right now.")

    raw_summary = " ".join(parts)
    active_redactor = redactor if redactor is not None else HushfinRedactor()
    return active_redactor.redact_text(raw_summary).text


class OrcaCliReadAdapter:
    """Strictly read-only Orca CLI JSON adapter for Milestone 1."""

    def __init__(
        self,
        *,
        cli_path: str | None = None,
        bot_name: str = "NEXUS",
        redactor: Redactor | None = None,
        runner: OrcaCommandRunner | None = None,
        timeout: float = 8.0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._configured_cli_path = cli_path
        self._bot_name = bot_name
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()
        self._runner = runner if runner is not None else _default_runner
        self._timeout = timeout
        self._env = env

    @property
    def bot_name(self) -> str:
        return self._bot_name

    def resolve_binary(self) -> str:
        """Resolve and validate the `orca-ide` binary path."""
        return resolve_orca_cli_binary(self._configured_cli_path, env=self._env)

    def _run_readonly_json(self, subcommand: Sequence[str]) -> dict[str, Any]:
        assert_readonly_subcommand(subcommand)
        binary = self.resolve_binary()
        cmd = [binary, *subcommand]
        try:
            proc = self._runner(cmd, self._timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise OrcaAdapterError(f"Failed executing read-only Orca command: {exc}") from exc

        stdout = (proc.stdout or "").strip()
        if not stdout:
            stderr = (proc.stderr or "").strip()
            raise OrcaAdapterError(
                f"Orca command returned empty stdout (rc={proc.returncode}): {stderr}"
            )
        try:
            envelope: Any = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise OrcaAdapterError(f"Invalid JSON from Orca CLI: {exc}") from exc

        if not isinstance(envelope, dict):
            raise OrcaAdapterError("Unexpected Orca JSON envelope: expected object.")
        if not envelope.get("ok", False):
            err = envelope.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message", "unknown error"))
                code = str(err.get("code", "error"))
                raise OrcaAdapterError(f"Orca CLI error ({code}): {msg}")
            raise OrcaAdapterError("Orca CLI returned ok=false.")

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise OrcaAdapterError("Unexpected Orca envelope: `result` must be an object.")
        return result

    def list_items(self) -> dict[str, Any]:
        return self._run_readonly_json(("bot", "item", "list", "--bot", self._bot_name, "--json"))

    def list_work(self) -> dict[str, Any]:
        return self._run_readonly_json(("bot", "work", "list", "--bot", self._bot_name, "--json"))

    def list_agents(self) -> dict[str, Any]:
        return self._run_readonly_json(("agent", "list", "--json"))

    def list_chats(self) -> dict[str, Any]:
        return self._run_readonly_json(("bot", "chats", "--bot", self._bot_name, "--json"))

    def fetch_status_snapshot(self) -> OrcaStatusSnapshot:
        """Query read-only Orca endpoints and return a speech-safe, redacted snapshot."""
        t0 = time.perf_counter()
        warnings: list[str] = []
        errors: list[str] = []

        home_chat_present = False
        open_item_count = 0
        waiting_item_count = 0
        in_progress_item_count = 0
        needs_you_titles: list[str] = []
        active_work_count = 0
        working_agent_count = 0
        total_agent_count = 0

        try:
            self.resolve_binary()
        except OrcaAdapterError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return OrcaStatusSnapshot(
                ok=False,
                bot_name=self._bot_name,
                home_chat_present=False,
                open_item_count=0,
                waiting_item_count=0,
                in_progress_item_count=0,
                query_latency_ms=elapsed_ms,
                speech_summary="Orca CLI is not available.",
                errors=(str(exc),),
            )

        def _call_safe(
            fn: Callable[[], dict[str, Any]],
        ) -> tuple[dict[str, Any] | None, OrcaAdapterError | None]:
            try:
                return fn(), None
            except OrcaAdapterError as exc:
                return None, exc

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_chats = pool.submit(_call_safe, self.list_chats)
            f_items = pool.submit(_call_safe, self.list_items)
            f_work = pool.submit(_call_safe, self.list_work)
            f_agents = pool.submit(_call_safe, self.list_agents)

            chats_res, chats_err = f_chats.result()
            items_res, items_err = f_items.result()
            work_res, work_err = f_work.result()
            agents_res, agents_err = f_agents.result()

        if chats_err is not None:
            warnings.append(f"bot chats unavailable: {chats_err}")
        elif chats_res is not None:
            chats = chats_res.get("chats", [])
            if isinstance(chats, list):
                home_chat_present = any(
                    isinstance(c, dict) and bool(c.get("home")) and not bool(c.get("closed"))
                    for c in chats
                )

        if items_err is not None:
            errors.append(f"bot item list failed: {items_err}")
        elif items_res is not None:
            raw_items = items_res.get("items", [])
            counts = items_res.get("counts", {})
            if isinstance(raw_items, list):
                open_item_count = len(raw_items)
                for item in raw_items:
                    if not isinstance(item, dict):
                        continue
                    status = str(item.get("status", "")).lower()
                    title = str(item.get("title", "")).strip()
                    if status == "waiting":
                        waiting_item_count += 1
                        if title:
                            needs_you_titles.append(self._redactor.redact_text(title).text)
                    elif status == "in_progress":
                        in_progress_item_count += 1
            if isinstance(counts, dict):
                if isinstance(counts.get("waiting"), int):
                    waiting_item_count = max(waiting_item_count, int(counts["waiting"]))
                if isinstance(counts.get("in_progress"), int):
                    in_progress_item_count = max(in_progress_item_count, int(counts["in_progress"]))

        if work_err is not None:
            warnings.append(f"bot work list unavailable: {work_err}")
        elif work_res is not None:
            work_items = work_res.get("items", [])
            if isinstance(work_items, list):
                active_work_count = len(work_items)

        if agents_err is not None:
            errors.append(f"agent list failed: {agents_err}")
        elif agents_res is not None:
            agents = agents_res.get("agents", [])
            if isinstance(agents, list):
                total_agent_count = len(agents)
                working_agent_count = sum(
                    1
                    for a in agents
                    if isinstance(a, dict)
                    and str(a.get("state", "")).lower() in ("working", "running", "active")
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok = len(errors) == 0

        summary = format_speech_summary(
            bot_name=self._bot_name,
            waiting_item_count=waiting_item_count,
            in_progress_item_count=in_progress_item_count,
            needs_you_titles=needs_you_titles,
            active_work_count=active_work_count,
            working_agent_count=working_agent_count,
            home_chat_present=home_chat_present,
            redactor=self._redactor,
        )

        return OrcaStatusSnapshot(
            ok=ok,
            bot_name=self._bot_name,
            home_chat_present=home_chat_present,
            open_item_count=open_item_count,
            waiting_item_count=waiting_item_count,
            in_progress_item_count=in_progress_item_count,
            needs_you_titles=tuple(needs_you_titles),
            active_work_count=active_work_count,
            working_agent_count=working_agent_count,
            total_agent_count=total_agent_count,
            query_latency_ms=elapsed_ms,
            speech_summary=summary,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )
