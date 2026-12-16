"""Strictly read-only Orca CLI adapter for Milestone 1."""

from __future__ import annotations

from hushfin.orca.adapter import (
    ALLOWED_READONLY_SUBCOMMANDS,
    OrcaAdapterError,
    OrcaCliReadAdapter,
    OrcaReadOnlyViolationError,
    UnsafeOrcaBinaryError,
    format_speech_summary,
    resolve_orca_cli_binary,
    validate_orca_binary_path,
)

__all__ = [
    "ALLOWED_READONLY_SUBCOMMANDS",
    "OrcaAdapterError",
    "OrcaCliReadAdapter",
    "OrcaReadOnlyViolationError",
    "UnsafeOrcaBinaryError",
    "format_speech_summary",
    "resolve_orca_cli_binary",
    "validate_orca_binary_path",
]
