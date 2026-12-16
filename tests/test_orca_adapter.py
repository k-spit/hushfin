"""Tests for strictly read-only Orca CLI adapter, GNOME screen-reader guard, and redaction."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hushfin.orca.adapter import (
    OrcaCliReadAdapter,
    OrcaReadOnlyViolationError,
    UnsafeOrcaBinaryError,
    assert_readonly_subcommand,
    resolve_orca_cli_binary,
    validate_orca_binary_path,
)
from hushfin.security.redaction import HushfinRedactor


def test_refuses_usr_bin_orca_and_symlinks_to_screen_reader(tmp_path: Path) -> None:
    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path("/usr/bin/orca")

    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path("orca")

    with pytest.raises(UnsafeOrcaBinaryError):
        resolve_orca_cli_binary("/usr/bin/orca")

    with pytest.raises(UnsafeOrcaBinaryError):
        resolve_orca_cli_binary(None, env={"ORCA_CLI_COMMAND": "/usr/bin/orca"})

    # Symlink masquerading as `orca-ide` but resolving to `/usr/bin/orca` MUST be rejected.
    fake_link = tmp_path / "orca-ide"
    fake_link.symlink_to("/usr/bin/orca")
    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path(fake_link)

    # A verified Orca shim directory with sibling `orca-ide` resolves cleanly to `orca-ide`.
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim_orca = shim_dir / "orca"
    shim_ide = shim_dir / "orca-ide"
    shim_orca.write_text("#!/bin/sh\n", encoding="utf-8")
    shim_ide.write_text("#!/bin/sh\n", encoding="utf-8")
    shim_orca.chmod(0o755)
    shim_ide.chmod(0o755)
    assert validate_orca_binary_path(shim_orca) == str(shim_ide)


def test_readonly_allowlist_blocks_all_write_subcommands() -> None:
    # Allowed read-only commands
    assert_readonly_subcommand(("bot", "item", "list", "--bot", "NEXUS", "--json"))
    assert_readonly_subcommand(("bot", "work", "list", "--bot", "NEXUS", "--json"))
    assert_readonly_subcommand(("agent", "list", "--json"))
    assert_readonly_subcommand(("bot", "chats", "--bot", "NEXUS", "--json"))

    # Disallowed mutation/actuation commands MUST fail closed.
    forbidden = [
        ("agent", "send", "orca_session_id:1234", "--json"),
        ("orchestration", "worker-stop", "dispatch:123", "--json"),
        ("bot", "item", "set", "1", "--status", "done"),
        ("computer", "click", "10", "20"),
        ("bot", "item", "list", "--delete"),
    ]
    for cmd in forbidden:
        with pytest.raises(OrcaReadOnlyViolationError):
            assert_readonly_subcommand(cmd)


def test_envelope_parsing_and_redacted_speech_summary() -> None:
    fake_token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    recorded_calls: list[list[str]] = []

    def _mock_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        recorded_calls.append(cmd)
        sub = tuple(cmd[1:])
        if sub[:3] == ("bot", "chats", "--bot"):
            payload = {
                "ok": True,
                "result": {
                    "bot": "NEXUS",
                    "chats": [
                        {
                            "id": "11111111-2222-3333-4444-555555555555",
                            "title": "Home",
                            "home": True,
                            "closed": False,
                        }
                    ],
                },
            }
        elif sub[:3] == ("bot", "item", "list"):
            payload = {
                "ok": True,
                "result": {
                    "items": [
                        {
                            "uid": "item-1",
                            "status": "waiting",
                            "title": (
                                f"Review private-proj token {fake_token} "
                                "11111111-2222-3333-4444-555555555555"
                            ),
                        },
                        {
                            "uid": "item-2",
                            "status": "in_progress",
                            "title": "Build Milestone 1",
                        },
                    ],
                    "counts": {"waiting": 1, "in_progress": 1, "done": 4},
                },
            }
        elif sub[:3] == ("bot", "work", "list"):
            payload = {
                "ok": True,
                "result": {
                    "items": [{"id": "w1", "state": "working"}, {"id": "w2", "state": "done"}]
                },
            }
        elif sub[:2] == ("agent", "list"):
            payload = {
                "ok": True,
                "result": {
                    "agents": [
                        {"state": "working"},
                        {"state": "done"},
                        {"state": "done"},
                    ]
                },
            }
        else:
            raise AssertionError(f"Unexpected Orca command: {cmd}")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    redactor = HushfinRedactor(exclude_projects=("private-proj",))
    adapter = OrcaCliReadAdapter(
        cli_path="/opt/orca/bin/orca-ide",
        bot_name="NEXUS",
        redactor=redactor,
        runner=_mock_runner,
    )

    snap = adapter.fetch_status_snapshot()
    assert snap.ok is True
    assert snap.home_chat_present is True
    assert snap.open_item_count == 2
    assert snap.waiting_item_count == 1
    assert snap.in_progress_item_count == 1
    assert snap.active_work_count == 2
    assert snap.working_agent_count == 1
    assert snap.total_agent_count == 3
    assert snap.query_latency_ms >= 0.0

    # Verify speech summary omits raw secrets, excluded projects, and UUIDs.
    assert fake_token not in snap.speech_summary
    assert "private-proj" not in snap.speech_summary
    assert "11111111-2222-3333-4444-555555555555" not in snap.speech_summary
    assert "1 waiting item" in snap.speech_summary
    assert "1 agent actively working" in snap.speech_summary
    assert len(recorded_calls) == 4


def test_orca_error_envelope_handled_gracefully() -> None:
    def _error_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        err = {"ok": False, "error": {"code": "runtime_unavailable", "message": "daemon stopped"}}
        return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps(err), stderr="")

    adapter = OrcaCliReadAdapter(
        cli_path="/opt/orca/bin/orca-ide",
        runner=_error_runner,
    )
    snap = adapter.fetch_status_snapshot()
    assert snap.ok is False
    assert len(snap.errors) >= 1
