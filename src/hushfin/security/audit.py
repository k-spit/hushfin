"""Redacted JSONL audit logger with strict 0700 directory and 0600 file permissions."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hushfin.interfaces import Redactor
from hushfin.security.redaction import HushfinRedactor

AUDIT_FILENAME = "events.jsonl"


def _strip_binary(value: Any) -> Any:
    """Ensure raw PCM/binary payloads are never written to audit logs."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "[OMITTED:binary_payload]"
    if isinstance(value, dict):
        return {str(k): _strip_binary(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_binary(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_binary(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class AuditLogger:
    """Writes strictly redacted JSONL audit records to a user-private directory."""

    def __init__(
        self,
        audit_dir: Path,
        *,
        redactor: Redactor | None = None,
    ) -> None:
        self._audit_dir = audit_dir
        self._log_path = audit_dir / AUDIT_FILENAME
        self._redactor: Redactor = redactor if redactor is not None else HushfinRedactor()

    @property
    def audit_dir(self) -> Path:
        return self._audit_dir

    @property
    def log_path(self) -> Path:
        return self._log_path

    def ensure_directory(self) -> Path:
        """Create the audit directory with mode 0700 if needed."""
        self._audit_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self._audit_dir, stat.S_IRWXU)
        return self._audit_dir

    def log_event(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Redact and append a structured JSONL event record."""
        self.ensure_directory()
        sanitized_input = _strip_binary(dict(payload or {}))
        redacted_payload, redaction_meta = self._redactor.redact_value(sanitized_input)

        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            "redaction": {
                "backend": redaction_meta.backend,
                "redacted": redaction_meta.redacted,
                "match_count": redaction_meta.match_count,
                "rule_ids": list(redaction_meta.rule_ids),
            },
            "payload": redacted_payload,
        }

        line = json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(self._log_path, flags, stat.S_IRUSR | stat.S_IWUSR)
        try:
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

        return record
