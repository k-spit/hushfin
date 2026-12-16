"""Redacted JSONL audit logger with strict 0700 directory and 0600 file permissions."""

from __future__ import annotations

import fcntl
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


def _strip_binary(value: Any, seen: set[int] | None = None) -> Any:
    """Ensure raw PCM/binary payloads are never written to audit logs, with cycle protection."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "[OMITTED:binary_payload]"
    if isinstance(value, os.PathLike):
        return str(os.fspath(value))
    if value is None or isinstance(value, (str, bool, int, float)):
        return value

    active_seen = seen if seen is not None else set()
    node_id = id(value)
    if node_id in active_seen:
        return "[OMITTED:cycle]"
    active_seen.add(node_id)
    try:
        if isinstance(value, Mapping):
            return {str(k): _strip_binary(v, active_seen) for k, v in value.items()}
        if isinstance(value, list):
            return [_strip_binary(item, active_seen) for item in value]
        if isinstance(value, tuple):
            return [_strip_binary(item, active_seen) for item in value]
        if isinstance(value, (set, frozenset)):
            return [_strip_binary(item, active_seen) for item in value]
        return value
    finally:
        active_seen.discard(node_id)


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
        """Create and verify the audit directory (real dir, uid-owned, mode 0700)."""
        uid = os.getuid()
        self._audit_dir.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        st = os.lstat(self._audit_dir)
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Audit directory {self._audit_dir} must not be a symlink.")
        if not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(f"Audit path {self._audit_dir} is not a directory.")
        if st.st_uid != uid:
            raise PermissionError(
                f"Audit directory {self._audit_dir} is owned by uid {st.st_uid}, expected {uid}."
            )
        if stat.S_IMODE(st.st_mode) != stat.S_IRWXU:
            os.chmod(self._audit_dir, stat.S_IRWXU)
        return self._audit_dir

    def log_event(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Redact and append a structured JSONL event record without following symlinks."""
        self.ensure_directory()
        sanitized_input = _strip_binary(payload if payload is not None else {})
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

        encoded = (json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(self._log_path, flags, stat.S_IRUSR | stat.S_IWUSR)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Audit log {self._log_path} must be a regular file.")
            uid = os.getuid()
            if st.st_uid != uid:
                raise PermissionError(
                    f"Audit log {self._log_path} is owned by uid {st.st_uid}, expected {uid}."
                )
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                view = memoryview(encoded)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("Short write (0 bytes) while appending audit record.")
                    written += n
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

        return record
