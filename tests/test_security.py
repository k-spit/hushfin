"""Tests for real mcp-cordon redaction, builtin fallback, exclude_projects, and AuditLogger."""

from __future__ import annotations

import errno
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor, is_mcp_cordon_available


def _require_cordon() -> bool:
    return os.environ.get("HUSHFIN_REQUIRE_CORDON", "").strip().lower() in ("1", "true", "yes")


def _synthetic_github_token() -> str:
    return "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def _synthetic_aws_key() -> str:
    return "AKIA" + "IOSFODNN7EXAMPLE"


def _synthetic_key_fixture() -> str:
    return "sk-" + "proj-" + "Xy9zAb12Cd34Ef56Gh78Ij90Kl12Mn34"


def _synthetic_pem_block() -> str:
    header = "-----" + "BEGIN RSA PRIVATE KEY" + "-----"
    footer = "-----" + "END RSA PRIVATE KEY" + "-----"
    body = "MIIEowIBAAKCAQEAn0tAReaLKeyJuStASyNthEtIcTeStPaYlOaD"
    return f"{header}\n{body}\n{footer}"


def test_real_mcp_cordon_backend_redacts_secrets_and_excluded_projects() -> None:
    if not is_mcp_cordon_available():
        if _require_cordon():
            pytest.fail("HUSHFIN_REQUIRE_CORDON=1 is set, but `mcp-cordon` is not installed.")
        pytest.skip("Optional `mcp-cordon` is not installed in this environment.")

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

    structured = {
        "nested": {
            "token": gh,
            "project": "acme-corp",
            "ok": True,
            "path": Path(f"/srv/acme-corp/{gh}"),
            "tags": {"acme-corp", gh},
            "frozen": frozenset({"private-vault", aws}),
        }
    }
    clean_val, val_res = redactor.redact_value(structured)
    assert val_res.backend == "mcp-cordon"
    assert val_res.redacted is True
    assert isinstance(clean_val["nested"]["tags"], set)
    assert isinstance(clean_val["nested"]["frozen"], frozenset)
    rendered = repr(clean_val)
    assert gh not in rendered
    assert aws not in rendered
    assert "acme-corp" not in rendered
    assert "private-vault" not in rendered


def test_builtin_fallback_backend_redacts_secrets_and_excluded_projects() -> None:
    redactor = HushfinRedactor(
        exclude_projects=("client-x",),
        force_fallback=True,
    )
    assert redactor.backend == "builtin-fallback"

    gh = _synthetic_github_token()
    fake_cred = _synthetic_key_fixture()
    pem = _synthetic_pem_block()
    raw = f"Check client-x using {gh}, {fake_cred}, and {pem}."

    res = redactor.redact_text(raw)
    assert res.backend == "builtin-fallback"
    assert res.redacted is True
    assert gh not in res.text
    assert fake_cred not in res.text
    assert "MIIEowIBAAKCAQEA" not in res.text
    assert "[REDACTED:private_key_block]" in res.text
    assert "client-x" not in res.text
    assert "excluded_project" in res.rule_ids

    clean_val, val_res = redactor.redact_value(
        {
            "items": [gh, "client-x"],
            "path": Path(f"/srv/client-x/{gh}"),
            "set_val": {"client-x", gh},
            "frozenset_val": frozenset({"client-x"}),
        }
    )
    assert val_res.redacted is True
    assert isinstance(clean_val["set_val"], set)
    assert isinstance(clean_val["frozenset_val"], frozenset)
    rendered = repr(clean_val)
    assert gh not in rendered
    assert "client-x" not in rendered


def test_fallback_private_key_scanner_linear_time_under_50ms_on_100kb() -> None:
    # B-6: 100 KB repeated PEM headers (both unclosed and trailing END) must run in < 50 ms.
    redactor = HushfinRedactor(force_fallback=True)
    header = "-----" + "BEGIN A PRIVATE KEY" + "-----"
    footer = "-----" + "END A PRIVATE KEY" + "-----"

    payload_no_end = header * 3500  # ~101.5 KB
    t0 = time.perf_counter()
    res1 = redactor.redact_text(payload_no_end)
    elapsed_no_end_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_no_end_ms < 50.0, f"Unclosed 100KB PEM took {elapsed_no_end_ms:.2f} ms"
    assert res1.redacted is False

    payload_trailing_end = payload_no_end + footer
    t1 = time.perf_counter()
    res2 = redactor.redact_text(payload_trailing_end)
    elapsed_with_end_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed_with_end_ms < 50.0, f"Trailing-END 100KB PEM took {elapsed_with_end_ms:.2f} ms"
    assert res2.redacted is True
    assert "private_key_block" in res2.rule_ids


def test_exclude_projects_longest_first_numeric_suffix_and_percent_encoded() -> None:
    # NB-5: Longest-first matching, alphanumeric/digit suffixes, and URL-encoded variations.
    redactor = HushfinRedactor(
        exclude_projects=("corp", "corp-secret", "acme-corp"),
        force_fallback=True,
    )

    res_longest = redactor.redact_text("ACME-CORP deploy corp-secret now")
    assert res_longest.text == "[REDACTED:excluded_project] deploy [REDACTED:excluded_project] now"

    res_suffix = redactor.redact_text("Repo acme-corp2 and uri file:///srv/acme%2Dcorp/main.py")
    assert "acme-corp" not in res_suffix.text.lower()
    assert "acme%2dcorp" not in res_suffix.text.lower()
    assert res_suffix.text.count("[REDACTED:excluded_project]") == 2

    res_full_pct = redactor.redact_text("file:///srv/%61cme%2Dcorp/main.py")
    assert "[REDACTED:excluded_project]" in res_full_pct.text
    assert "%61cme" not in res_full_pct.text


def test_percent_token_scrubbing_linear_time_and_leading_percent_both_backends() -> None:
    # R-1: 100 KB pathological `%` inputs must execute in < 50 ms on BOTH mcp-cordon and
    # builtin-fallback, and leading-`%` tokens (`%63orp`, `%61cme-corp`) must be fully redacted.
    backends: list[HushfinRedactor] = [
        HushfinRedactor(
            exclude_projects=("corp", "corp-secret", "acme-corp"),
            force_fallback=True,
        )
    ]
    if is_mcp_cordon_available():
        cordon_redactor = HushfinRedactor(
            exclude_projects=("corp", "corp-secret", "acme-corp"),
            force_fallback=False,
        )
        assert cordon_redactor.backend == "mcp-cordon"
        backends.append(cordon_redactor)
    elif _require_cordon():
        pytest.fail("HUSHFIN_REQUIRE_CORDON=1 is set, but `mcp-cordon` is not installed.")

    payload_tail = "a" * 100_000 + "%ZZ"
    payload_repeated = "a%z" * 33_000

    for redactor in backends:
        for label, payload in (("tail_100kb", payload_tail), ("repeated_99kb", payload_repeated)):
            t0 = time.perf_counter()
            res = redactor.redact_text(payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 50.0, (
                f"{redactor.backend} {label} took {elapsed_ms:.2f} ms (expected < 50 ms)"
            )
            assert res.redacted is False

        res_lead_short = redactor.redact_text("Check %63orp now")
        assert res_lead_short.redacted is True
        assert res_lead_short.text == "Check [REDACTED:excluded_project] now"

        res_lead_long = redactor.redact_text("Check %61cme-corp now")
        assert res_lead_long.redacted is True
        assert res_lead_long.text == "Check [REDACTED:excluded_project] now"
        assert "%61cme" not in res_lead_long.text


def test_fallback_redacts_unencrypted_pkcs8_private_key() -> None:
    # R-3: Standard unencrypted PKCS#8 `BEGIN PRIVATE KEY` must be redacted in builtin-fallback.
    redactor = HushfinRedactor(force_fallback=True)
    header = "-----" + "BEGIN PRIVATE KEY" + "-----"
    footer = "-----" + "END PRIVATE KEY" + "-----"
    body = "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQCtest"
    pkcs8_block = f"{header}\n{body}\n{footer}"

    res = redactor.redact_text(f"Exported key:\n{pkcs8_block}\ndone")
    assert res.backend == "builtin-fallback"
    assert res.redacted is True
    assert "private_key_block" in res.rule_ids
    assert body not in res.text
    assert header not in res.text
    assert "[REDACTED:private_key_block]" in res.text


def test_audit_logger_permissions_redaction_and_binary_omission(tmp_path: Path) -> None:
    audit_dir = tmp_path / "state" / "audit"
    redactor = HushfinRedactor(exclude_projects=("secret-proj",))
    if _require_cordon():
        assert redactor.backend == "mcp-cordon"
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
    assert parsed["redaction"]["backend"] == redactor.backend
    assert record["payload"]["raw_audio"] == "[OMITTED:binary_payload]"


def test_audit_logger_refuses_symlinks_and_handles_cyclic_payloads(tmp_path: Path) -> None:
    # B-4: Pre-existing symlink at events.jsonl must fail closed via O_NOFOLLOW without chmod/write.
    audit_dir = tmp_path / "audit_sym"
    audit_dir.mkdir(mode=0o700)
    canary = tmp_path / "canary_target.txt"
    canary.write_text("UNTOUCHED\n", encoding="utf-8")
    canary.chmod(0o644)

    (audit_dir / "events.jsonl").symlink_to(canary)
    logger = AuditLogger(audit_dir, redactor=HushfinRedactor(force_fallback=True))
    with pytest.raises(OSError) as exc_info:
        logger.log_event("test_symlink", {"msg": "should fail"})
    assert exc_info.value.errno == errno.ELOOP
    assert stat.S_IMODE(canary.stat().st_mode) == 0o644
    assert canary.read_text(encoding="utf-8") == "UNTOUCHED\n"

    # B-4: Symlink audit_dir must also be rejected.
    real_dir = tmp_path / "real_audit_dir"
    real_dir.mkdir(mode=0o700)
    link_dir = tmp_path / "link_audit_dir"
    link_dir.symlink_to(real_dir)
    link_logger = AuditLogger(link_dir, redactor=HushfinRedactor(force_fallback=True))
    with pytest.raises(PermissionError, match="symlink"):
        link_logger.log_event("test_dir_symlink", {"msg": "should fail"})

    # NB-5: Cyclic payloads must not raise RecursionError.
    good_logger = AuditLogger(
        tmp_path / "audit_cycle",
        redactor=HushfinRedactor(force_fallback=True),
    )
    cyclic: dict[str, Any] = {"name": "root"}
    cyclic["self"] = cyclic
    rec = good_logger.log_event("cycle_test", cyclic)
    assert rec["payload"]["self"] == "[OMITTED:cycle]"
