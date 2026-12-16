"""Tests for strictly read-only Orca CLI adapter, GNOME screen-reader guard, and redaction."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hushfin.orca.adapter import (
    OrcaAdapterError,
    OrcaCliReadAdapter,
    OrcaReadOnlyViolationError,
    UnsafeOrcaBinaryError,
    assert_readonly_subcommand,
    format_speech_summary,
    resolve_orca_cli_binary,
    validate_orca_binary_path,
)
from hushfin.security.redaction import HushfinRedactor


def _make_fake_orca_ide(directory: Path, name: str = "orca-ide") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / name
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    return exe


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


def test_bare_name_path_sibling_symlink_and_wrapper_guards(tmp_path: Path) -> None:
    # B-7: Bare command name resolved through PATH to symlink -> /usr/bin/orca MUST fail closed.
    poison_dir = tmp_path / "poison_path"
    poison_dir.mkdir()
    poison_link = poison_dir / "orca-ide"
    poison_link.symlink_to("/usr/bin/orca")

    with pytest.raises(UnsafeOrcaBinaryError):
        resolve_orca_cli_binary(
            None,
            env={"ORCA_CLI_COMMAND": "orca-ide"},
            which_fn=lambda cmd: str(poison_link) if cmd == "orca-ide" else None,
        )

    # Bare command name missing from PATH must fail closed with OrcaAdapterError.
    with pytest.raises(OrcaAdapterError):
        resolve_orca_cli_binary(
            "nonexistent-orca-ide",
            which_fn=lambda _cmd: None,
        )

    # B-7: Sibling `orca-ide` that symlinks to `.../custom/orca` must be rejected recursively.
    custom_dir = tmp_path / "custom"
    custom_orca = _make_fake_orca_ide(custom_dir, name="orca")
    bad_shim_dir = tmp_path / "bad_shim"
    bad_shim_dir.mkdir()
    bad_shim_orca = _make_fake_orca_ide(bad_shim_dir, name="orca")
    (bad_shim_dir / "orca-ide").symlink_to(custom_orca)
    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path(bad_shim_orca)

    # B-7: Defense-in-depth header check rejects copies/wrappers of GNOME screen reader.
    gnome_copy = tmp_path / "gnome_copy_orca_ide"
    gnome_copy.write_text(
        "#!/usr/bin/python3\n# Copyright 2010-2012 The Orca Team\nimport orca\n",
        encoding="utf-8",
    )
    gnome_copy.chmod(0o755)
    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path(gnome_copy)

    wrapper = tmp_path / "wrapper_orca_ide"
    wrapper.write_text("#!/bin/sh\nexec /usr/bin/orca \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    with pytest.raises(UnsafeOrcaBinaryError):
        validate_orca_binary_path(wrapper)

    # Non-executable file fails closed with OrcaAdapterError.
    non_exec = tmp_path / "non_exec_orca_ide"
    non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(OrcaAdapterError):
        validate_orca_binary_path(non_exec)


def test_readonly_allowlist_blocks_all_write_subcommands_and_bad_bot_flags() -> None:
    # Allowed read-only commands
    assert_readonly_subcommand(("bot", "item", "list", "--bot", "NEXUS", "--json"))
    assert_readonly_subcommand(("bot", "work", "list", "--bot", "NEXUS", "--json"))
    assert_readonly_subcommand(("agent", "list", "--json"))
    assert_readonly_subcommand(("bot", "chats", "--bot", "NEXUS", "--json"))

    # Disallowed mutation/actuation commands and NB-6 --bot / --json bypasses MUST fail closed.
    forbidden = [
        ("agent", "send", "orca_session_id:1234", "--json"),
        ("orchestration", "worker-stop", "dispatch:123", "--json"),
        ("bot", "item", "set", "1", "--status", "done"),
        ("computer", "click", "10", "20"),
        ("bot", "item", "list", "--delete"),
        ("bot", "item", "list", "--bot", "--delete", "--json"),
        ("agent", "list", "--bot", "NEXUS", "--json"),
        ("bot", "chats", "--bot", "--json"),
        ("bot", "chats", "--bot", "", "--json"),
        ("agent", "list"),  # missing --json
    ]
    for cmd in forbidden:
        with pytest.raises(OrcaReadOnlyViolationError):
            assert_readonly_subcommand(cmd)


def test_envelope_parsing_and_redacted_speech_summary(tmp_path: Path) -> None:
    fake_token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    recorded_calls: list[list[str]] = []
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")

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
        cli_path=str(fake_bin),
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


def test_orca_error_stderr_and_error_message_are_redacted(tmp_path: Path) -> None:
    # B-5: Secrets & excluded projects in raw stderr and error.message MUST be redacted.
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"

    def _leaking_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        sub = tuple(cmd[1:])
        if sub[:2] == ("bot", "chats") or sub[:3] == ("bot", "work", "list"):
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=f"auth failure for acme-corp with token {secret}",
            )
        err = {
            "ok": False,
            "error": {
                "code": f"acme-corp:{secret}",
                "message": f"failed syncing acme-corp using {secret}",
            },
        }
        return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps(err), stderr="")

    redactor = HushfinRedactor(exclude_projects=("acme-corp",))
    adapter = OrcaCliReadAdapter(
        cli_path=str(fake_bin),
        redactor=redactor,
        runner=_leaking_runner,
    )
    snap = adapter.fetch_status_snapshot()
    assert snap.ok is False
    assert len(snap.warnings) == 2
    assert len(snap.errors) == 2

    combined = "\n".join([*snap.warnings, *snap.errors])
    assert secret not in combined
    assert "acme-corp" not in combined
    assert "[REDACTED" in combined


def test_format_speech_summary_redacts_before_truncation() -> None:
    # NB-7: Token straddling the 117-char truncation boundary must be redacted before truncation.
    secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    long_title = ("A" * 110) + " " + secret + " trailing"
    redactor = HushfinRedactor(exclude_projects=("acme-corp",), force_fallback=True)

    summary = format_speech_summary(
        bot_name="acme-corp-bot",
        waiting_item_count=1,
        in_progress_item_count=0,
        needs_you_titles=[long_title],
        active_work_count=0,
        working_agent_count=0,
        home_chat_present=True,
        redactor=redactor,
    )
    assert "ghp_" not in summary
    assert "Z9y8X7" not in summary
    assert "acme-corp" not in summary


def test_format_speech_summary_german_phrasing_and_redaction_parity() -> None:
    secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    long_title = ("B" * 110) + " " + secret + " ende"
    redactor = HushfinRedactor(exclude_projects=("acme-corp",), force_fallback=True)

    # English default stays byte-identical.
    en_idle = format_speech_summary(
        bot_name="NEXUS",
        waiting_item_count=0,
        in_progress_item_count=0,
        needs_you_titles=[],
        active_work_count=0,
        working_agent_count=0,
        home_chat_present=True,
        redactor=redactor,
        language="en",
    )
    assert en_idle == (
        "NEXUS has no items waiting on you. No agents are actively working right now."
    )

    de_idle = format_speech_summary(
        bot_name="NEXUS",
        waiting_item_count=0,
        in_progress_item_count=0,
        needs_you_titles=[],
        active_work_count=0,
        working_agent_count=0,
        home_chat_present=True,
        redactor=redactor,
        language="de",
    )
    assert "NEXUS hat keine offenen Elemente." in de_idle
    assert "Derzeit sind keine Worker aktiv." in de_idle

    de_active = format_speech_summary(
        bot_name="acme-corp-bot",
        waiting_item_count=2,
        in_progress_item_count=1,
        needs_you_titles=[long_title, "Zweite Aufgabe"],
        active_work_count=2,
        working_agent_count=1,
        home_chat_present=False,
        redactor=redactor,
        language="de",
    )
    assert "Home-Chat wurde nicht erkannt" in de_active
    assert "2 Elemente, die auf deine Rückmeldung warten" in de_active
    assert "1 Element ist in Bearbeitung." in de_active
    assert "1 aktiver Worker bei 2 verfolgten Aufgaben." in de_active
    assert "ghp_" not in de_active
    assert "Z9y8X7" not in de_active
    assert "acme-corp" not in de_active


def test_orca_adapter_german_unavailable_summary() -> None:
    adapter = OrcaCliReadAdapter(cli_path="/nonexistent/path/to/orca-ide")
    snap = adapter.fetch_status_snapshot(language="de")
    assert snap.ok is False
    assert snap.speech_summary == "Die Orca-CLI ist nicht verfügbar."
