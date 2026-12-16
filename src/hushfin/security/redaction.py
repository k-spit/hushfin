"""Secret and excluded-project redaction backed by mcp-cordon with fail-closed fallback."""

from __future__ import annotations

import importlib
import os
import re
import urllib.parse
from collections.abc import Iterable
from typing import Any, Literal

from hushfin.interfaces import RedactionResult

# Linear-time O(N) PEM private key marker regex (zero spanning [\s\S]*? backtracking).
_PEM_MARKER_RE = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_PEM_MAX_BODY_CHARS = 4096

# Linear-time O(N) non-whitespace token finder for URL-encoded excluded-project variations.
_NON_WS_TOKEN_RE = re.compile(r"[^\s'\"<>]+")
_HEX_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")

# Linear-time, ReDoS-safe fallback patterns used when optional `mcp-cordon` is not installed.
_FALLBACK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,100}\b"),
    ),
    (
        "github_fine_grained_pat",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,120}\b"),
    ),
    (
        "aws_access_key_id",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,100}\b"),
    ),
    (
        "openai_or_anthropic_key",
        re.compile(r"\bsk-(?:proj-|ant-api\d{2}-)?[A-Za-z0-9_-]{20,140}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,256}\b"),
    ),
    (
        "generic_kv_secret",
        re.compile(
            r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|password)"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{8,160}['\"]?"
        ),
    ),
)


def _redact_private_key_blocks(text: str) -> tuple[str, int]:
    """Redact PEM private-key blocks in strict O(N) linear time without regex backtracking."""
    if "-----BEGIN " not in text or "PRIVATE KEY-----" not in text:
        return text, 0

    spans: list[tuple[int, int]] = []
    pending_begin: re.Match[str] | None = None

    for match in _PEM_MARKER_RE.finditer(text):
        kind = match.group(1)
        if kind == "BEGIN":
            pending_begin = match
        elif kind == "END" and pending_begin is not None:
            body_len = match.start() - pending_begin.end()
            if 0 <= body_len <= _PEM_MAX_BODY_CHARS:
                spans.append((pending_begin.start(), match.end()))
                pending_begin = None
            else:
                pending_begin = None

    if not spans:
        return text, 0

    parts: list[str] = []
    last_idx = 0
    for start, end in spans:
        parts.append(text[last_idx:start])
        parts.append("[REDACTED:private_key_block]")
        last_idx = end
    parts.append(text[last_idx:])
    return "".join(parts), len(spans)


def _compile_project_pattern(project: str) -> re.Pattern[str]:
    """Compile an excluded-project pattern for literal, percent-encoded, and suffix forms."""
    pieces: list[str] = []
    for ch in project:
        if ch.isalnum():
            pieces.append(re.escape(ch))
        else:
            pct = urllib.parse.quote(ch, safe="")
            pieces.append(rf"(?:{re.escape(ch)}|{re.escape(pct)})")
    body = "".join(pieces)
    return re.compile(
        rf"(?<![A-Za-z0-9]){body}[0-9]*(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def _load_mcp_cordon() -> Any | None:
    try:
        return importlib.import_module("mcp_cordon")
    except ImportError:
        return None


def is_mcp_cordon_available() -> bool:
    """Return True if the optional `mcp-cordon` library can be imported."""
    return _load_mcp_cordon() is not None


class HushfinRedactor:
    """Redactor using `mcp-cordon` when installed and ReDoS-safe fallback rules otherwise."""

    def __init__(
        self,
        *,
        exclude_projects: Iterable[str] = (),
        force_fallback: bool = False,
    ) -> None:
        # Sort longest-first so longer names (e.g. `acme-corp`) match before substrings (`corp`).
        unique_projects = {p.strip() for p in exclude_projects if p and p.strip()}
        self._exclude_projects: tuple[str, ...] = tuple(
            sorted(unique_projects, key=len, reverse=True)
        )
        self._exclude_patterns: tuple[re.Pattern[str], ...] = tuple(
            _compile_project_pattern(project) for project in self._exclude_projects
        )
        self._cordon: Any | None = None if force_fallback else _load_mcp_cordon()

    @property
    def backend(self) -> Literal["mcp-cordon", "builtin-fallback"]:
        """Active redaction engine identifier."""
        return "mcp-cordon" if self._cordon is not None else "builtin-fallback"

    def _apply_exclude_patterns(self, text: str) -> tuple[str, int]:
        count = 0
        out = text
        for pattern in self._exclude_patterns:
            out, replaced = pattern.subn("[REDACTED:excluded_project]", out)
            count += replaced
        return out, count

    def _scrub_excluded_projects(self, text: str) -> tuple[str, int]:
        if not text or not self._exclude_patterns:
            return text, 0
        out = text
        count = 0

        # Decode percent-encoded URI tokens (e.g. `%63orp`, `%61cme%2Dcorp`) BEFORE literal
        # matching so partial literal suffixes cannot break longest-first matching (`acme-corp`).
        if "%" in out and _HEX_ESCAPE_RE.search(out) is not None:
            extra_hits = 0

            def _replace_encoded_token(match: re.Match[str]) -> str:
                nonlocal extra_hits
                raw_tok = match.group(0)
                if "%" not in raw_tok:
                    return raw_tok
                decoded = urllib.parse.unquote(raw_tok)
                if decoded == raw_tok:
                    return raw_tok
                scrubbed_tok, hits = self._apply_exclude_patterns(decoded)
                if hits > 0:
                    extra_hits += hits
                    return scrubbed_tok
                return raw_tok

            out = _NON_WS_TOKEN_RE.sub(_replace_encoded_token, out)
            count += extra_hits

        out, literal_hits = self._apply_exclude_patterns(out)
        count += literal_hits
        return out, count

    def _redact_text_fallback(self, text: str) -> RedactionResult:
        if not text:
            return RedactionResult(
                text=text,
                redacted=False,
                match_count=0,
                rule_ids=(),
                backend="builtin-fallback",
            )
        out = text
        total_matches = 0
        rules_hit: list[str] = []

        out, pem_hits = _redact_private_key_blocks(out)
        if pem_hits > 0:
            total_matches += pem_hits
            rules_hit.append("private_key_block")

        for rule_id, pattern in _FALLBACK_RULES:
            out, replaced = pattern.subn(f"[REDACTED:{rule_id}]", out)
            if replaced > 0:
                total_matches += replaced
                rules_hit.append(rule_id)

        out, excluded_hits = self._scrub_excluded_projects(out)
        if excluded_hits > 0:
            total_matches += excluded_hits
            rules_hit.append("excluded_project")

        return RedactionResult(
            text=out,
            redacted=total_matches > 0,
            match_count=total_matches,
            rule_ids=tuple(dict.fromkeys(rules_hit)),
            backend="builtin-fallback",
        )

    def redact_text(self, text: str) -> RedactionResult:
        """Redact secrets and configured excluded project names from text."""
        if not text:
            return RedactionResult(
                text=text,
                redacted=False,
                match_count=0,
                rule_ids=(),
                backend=self.backend,
            )

        if self._cordon is None:
            return self._redact_text_fallback(text)

        cordon_res = self._cordon.redact_text(text)
        out_text: str = str(cordon_res.text)
        rules_hit: list[str] = [str(m.rule_id) for m in cordon_res.matches]
        total_matches = len(cordon_res.matches)

        out_text, excluded_hits = self._scrub_excluded_projects(out_text)
        if excluded_hits > 0:
            total_matches += excluded_hits
            rules_hit.append("excluded_project")

        return RedactionResult(
            text=out_text,
            redacted=total_matches > 0,
            match_count=total_matches,
            rule_ids=tuple(dict.fromkeys(rules_hit)),
            backend="mcp-cordon",
        )

    def redact_value(self, value: Any) -> tuple[Any, RedactionResult]:
        """Recursively redact secrets and excluded projects from structured payloads."""
        rules_acc: list[str] = []
        matches_acc = [0]
        scrubbed = self._walk_value(value, set(), rules_acc, matches_acc)
        return scrubbed, RedactionResult(
            text="",
            redacted=matches_acc[0] > 0,
            match_count=matches_acc[0],
            rule_ids=tuple(dict.fromkeys(rules_acc)),
            backend=self.backend,
        )

    def _walk_value(
        self,
        node: Any,
        seen: set[int],
        rules_acc: list[str],
        matches_acc: list[int],
    ) -> Any:
        if isinstance(node, str):
            res = self.redact_text(node)
            if res.redacted:
                matches_acc[0] += res.match_count
                rules_acc.extend(res.rule_ids)
            return res.text
        if isinstance(node, os.PathLike):
            raw_path = str(os.fspath(node))
            res = self.redact_text(raw_path)
            if res.redacted:
                matches_acc[0] += res.match_count
                rules_acc.extend(res.rule_ids)
            return res.text
        if node is None or isinstance(node, (bool, int, float)):
            return node
        if isinstance(node, (bytes, bytearray, memoryview)):
            return node
        node_id = id(node)
        if node_id in seen:
            return "[REDACTED:cycle]"
        seen.add(node_id)
        try:
            if isinstance(node, dict):
                return {
                    self._walk_value(k, seen, rules_acc, matches_acc): self._walk_value(
                        v, seen, rules_acc, matches_acc
                    )
                    for k, v in node.items()
                }
            if isinstance(node, list):
                return [self._walk_value(item, seen, rules_acc, matches_acc) for item in node]
            if isinstance(node, tuple):
                return tuple(
                    self._walk_value(item, seen, rules_acc, matches_acc) for item in node
                )
            if isinstance(node, set):
                return {self._walk_value(item, seen, rules_acc, matches_acc) for item in node}
            if isinstance(node, frozenset):
                return frozenset(
                    self._walk_value(item, seen, rules_acc, matches_acc) for item in node
                )
            return node
        finally:
            seen.discard(node_id)
