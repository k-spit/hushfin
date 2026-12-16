"""Secret and excluded-project redaction backed by mcp-cordon with fail-closed fallback."""

from __future__ import annotations

import importlib
import re
from collections.abc import Iterable
from typing import Any, Literal

from hushfin.interfaces import RedactionResult

# Linear-time, ReDoS-safe fallback patterns used when optional `mcp-cordon` is not installed.
_FALLBACK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]{1,40}PRIVATE KEY-----[\s\S]{0,4096}?"
            r"-----END [A-Z0-9 ]{1,40}PRIVATE KEY-----"
        ),
    ),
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
        self._exclude_projects: tuple[str, ...] = tuple(
            p.strip() for p in exclude_projects if p and p.strip()
        )
        self._exclude_patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(project)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            for project in self._exclude_projects
        )
        self._cordon: Any | None = None if force_fallback else _load_mcp_cordon()

    @property
    def backend(self) -> Literal["mcp-cordon", "builtin-fallback"]:
        """Active redaction engine identifier."""
        return "mcp-cordon" if self._cordon is not None else "builtin-fallback"

    def _scrub_excluded_projects(self, text: str) -> tuple[str, int]:
        if not text or not self._exclude_patterns:
            return text, 0
        count = 0
        out = text
        for pattern in self._exclude_patterns:
            out, replaced = pattern.subn("[REDACTED:excluded_project]", out)
            count += replaced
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
        if self._cordon is not None:
            scan_res = self._cordon.scan_value(value, mode="redact")
            rules_hit: list[str] = []
            for finding in scan_res.findings:
                for match in finding.matches:
                    rules_hit.append(str(match.rule_id))
            total_matches = int(scan_res.total_matches)
            scrubbed, excluded_hits = self._walk_excluded_projects(scan_res.value, set())
            if excluded_hits > 0:
                total_matches += excluded_hits
                rules_hit.append("excluded_project")
            return scrubbed, RedactionResult(
                text="",
                redacted=total_matches > 0,
                match_count=total_matches,
                rule_ids=tuple(dict.fromkeys(rules_hit)),
                backend="mcp-cordon",
            )

        rules_acc: list[str] = []
        matches_acc = [0]
        scrubbed = self._walk_fallback(value, set(), rules_acc, matches_acc)
        return scrubbed, RedactionResult(
            text="",
            redacted=matches_acc[0] > 0,
            match_count=matches_acc[0],
            rule_ids=tuple(dict.fromkeys(rules_acc)),
            backend="builtin-fallback",
        )

    def _walk_excluded_projects(self, node: Any, seen: set[int]) -> tuple[Any, int]:
        if not self._exclude_patterns:
            return node, 0
        if isinstance(node, str):
            return self._scrub_excluded_projects(node)
        if node is None or isinstance(node, (bool, int, float)):
            return node, 0
        if isinstance(node, (bytes, bytearray, memoryview)):
            return node, 0
        node_id = id(node)
        if node_id in seen:
            return node, 0
        seen.add(node_id)
        try:
            if isinstance(node, dict):
                total = 0
                out_dict: dict[Any, Any] = {}
                for k, v in node.items():
                    nk, kc = self._walk_excluded_projects(k, seen)
                    nv, vc = self._walk_excluded_projects(v, seen)
                    out_dict[nk] = nv
                    total += kc + vc
                return out_dict, total
            if isinstance(node, list):
                total = 0
                out_list: list[Any] = []
                for item in node:
                    ni, ic = self._walk_excluded_projects(item, seen)
                    out_list.append(ni)
                    total += ic
                return out_list, total
            if isinstance(node, tuple):
                total = 0
                out_items: list[Any] = []
                for item in node:
                    ni, ic = self._walk_excluded_projects(item, seen)
                    out_items.append(ni)
                    total += ic
                return tuple(out_items), total
            return node, 0
        finally:
            seen.discard(node_id)

    def _walk_fallback(
        self,
        node: Any,
        seen: set[int],
        rules_acc: list[str],
        matches_acc: list[int],
    ) -> Any:
        if isinstance(node, str):
            res = self._redact_text_fallback(node)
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
                    self._walk_fallback(k, seen, rules_acc, matches_acc): self._walk_fallback(
                        v, seen, rules_acc, matches_acc
                    )
                    for k, v in node.items()
                }
            if isinstance(node, list):
                return [self._walk_fallback(item, seen, rules_acc, matches_acc) for item in node]
            if isinstance(node, tuple):
                return tuple(
                    self._walk_fallback(item, seen, rules_acc, matches_acc) for item in node
                )
            return node
        finally:
            seen.discard(node_id)
