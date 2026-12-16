"""Tests for real mcp-cordon redaction, builtin fallback, exclude_projects, and AuditLogger."""

from __future__ import annotations

import json
import stat
from pathlib import Path

from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor, is_mcp_cordon_available


def _synthetic_github_token() -> str:
    return "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _synthetic_aws_key() -> str:
    return "AKIA" + "IOSFODNN7EXAMPLE"


def _synthetic_key_fixture() -> str:
    return "sk-" + "proj-" + "Xy9zAb12Cd34Ef56Gh78Ij90Kl12Mn34"


def test_real_mcp_cordon_backend_redacts_secrets_and_excluded_projects() -> None:
    # Ensure real mcp-cordon is active in the test environment (never silently skipped).
    assert is_mcp_cordon_available() is True

    redactor = HushfinRedactor(exclude_projects=("acme-corp", "private-vault"))
    assert redactor.backend == "mcp-cordon"

    gh = _synthetic_github_token()
    aws = _synthetic_aws_key()
    raw = f"Deploy acme-corp with token {gh} and key {aws} in private-vault."

    res = redactor.redact_text(raw)
    assert res.backend == "mcp-cordon"
    assert res.redacted is True
    assert res.match_count >= 3
    assert gh not in res.text
    assert aws not in res.text
    assert "acme-corp" not in res.text
    assert "private-vault" not in res.text
    assert "[REDACTED:excluded_project]" in res.text

    structured = {"nested": {"token": gh, "project": "acme-corp", "ok": True}}
    clean_val, val_res = redactor.redact_value(structured)
    assert val_res.backend == "mcp-cordon"
    assert val_res.redacted is True
    assert gh not in json.dumps(clean_val)
    assert "acme-corp" not in json.dumps(clean_val)


def test_builtin_fallback_backend_redacts_secrets_and_excluded_projects() -> None:
    redactor = HushfinRedactor(
        exclude_projects=("client-x",),
        force_fallback=True,
    )
    assert redactor.backend == "builtin-fallback"

    gh = _synthetic_github_token()
    fake_cred = _synthetic_key_fixture()
    raw = f"Check client-x using {gh} and {fake_cred}."

    res = redactor.redact_text(raw)
    assert res.backend == "builtin-fallback"
    assert res.redacted is True
    assert gh not in res.text
    assert fake_cred not in res.text
    assert "client-x" not in res.text
    assert "excluded_project" in res.rule_ids

    clean_val, val_res = redactor.redact_value({"items": [gh, "client-x"]})
    assert val_res.redacted is True
    assert gh not in json.dumps(clean_val)
    assert "client-x" not in json.dumps(clean_val)


def test_audit_logger_permissions_redaction_and_binary_omission(tmp_path: Path) -> None:
    audit_dir = tmp_path / "state" / "audit"
    redactor = HushfinRedactor(exclude_projects=("secret-proj",))
    logger = AuditLogger(audit_dir, redactor=redactor)

    gh = _synthetic_github_token()
    record = logger.log_event(
        "ptt_turn",
        {
            "transcript": f"Inspect secret-proj token {gh}",
            "raw_audio": bytearray(b"\x01\x02\x03\x04"),
        },
    )

    assert stat.S_IMODE(audit_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(logger.log_path.stat().st_mode) == 0o600

    persisted = logger.log_path.read_text(encoding="utf-8")
    assert gh not in persisted
    assert "secret-proj" not in persisted
    assert "[OMITTED:binary_payload]" in persisted

    parsed = json.loads(persisted.strip())
    assert parsed["event_type"] == "ptt_turn"
    assert parsed["redaction"]["redacted"] is True
    assert parsed["redaction"]["backend"] == "mcp-cordon"
    assert record["payload"]["raw_audio"] == "[OMITTED:binary_payload]"
