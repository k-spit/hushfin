"""Tests for Wayland `wl-copy` clipboard adapter and opt-in Orca NEXUS voice prompt bridge."""

from __future__ import annotations

import json
import re
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from hushfin.clipboard.wayland import (
    ClipboardError,
    WaylandClipboard,
)
from hushfin.orca.adapter import UnsafeOrcaBinaryError
from hushfin.orca.bridge import (
    BRIDGE_PROMPT_SUBJECT,
    MAX_SPEECH_CLEAN_INPUT_CHARS,
    MAX_SPOKEN_CHARS,
    SEEN_MESSAGE_ID_LIMIT,
    OrcaBridgeCancelledError,
    OrcaBridgeDisabledError,
    OrcaBridgeError,
    OrcaBridgeTimeoutError,
    OrcaVoiceBridge,
    _extract_reply_from_check_result,
    _is_reply_subject,
    _is_reply_to_prompt,
    cap_spoken_text,
    clean_for_speech,
    disabled_bridge_message,
    extract_message_ids,
    parse_orca_json_output,
)
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor


def _make_fake_orca_ide(directory: Path, name: str = "orca-ide") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / name
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    return exe


NONCE = "0a1b2c3d"
# Fake `check` payloads are written with the fixed NONCE; the harnesses swap it for the nonce of the
# prompt that was actually sent, exactly like a real `orchestration reply` echoes `Re: <subject>`.
REPLY_SUBJECT = f"Re: Hushfin voice prompt [{NONCE}]"


def _send_nonce(send_cmd: list[str]) -> str:
    """Nonce embedded in the unique `--subject` of a `send` command (`<prefix> [<8 hex>]`)."""
    subject = send_cmd[send_cmd.index("--subject") + 1]
    match = re.fullmatch(rf"{re.escape(BRIDGE_PROMPT_SUBJECT)} \[([0-9a-f]{{8}})\]", subject)
    assert match is not None, f"unexpected prompt subject: {subject!r}"
    return match.group(1)


HANDLE_A = "term_aaaaaaaa-0000-4000-8000-000000000001"
HANDLE_B = "term_bbbbbbbb-0000-4000-8000-000000000002"


def _ok(cmd: list[str], result: dict[str, object]) -> subprocess.CompletedProcess[str]:
    stdout = json.dumps({"ok": True, "result": result})
    return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


def _err(cmd: list[str], code: str, message: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        cmd,
        1,
        stdout=json.dumps({"ok": False, "error": {"code": code, "message": message}}),
        stderr="",
    )


def _with_unique_ids(payload: dict[str, object], wait_no: int) -> dict[str, object]:
    """Copy a `check --wait` payload with per-wait unique message ids (ids are never reused)."""
    cloned = json.loads(json.dumps(payload))
    result = cloned.get("result")
    if isinstance(result, dict) and isinstance(result.get("messages"), list):
        for entry in result["messages"]:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                entry["id"] = f"{entry['id']}#w{wait_no}"
    return cloned  # type: ignore[no-any-return]


def _terminal_entry(
    handle: str,
    *,
    title: str = "Hushfin",
    verdict: str = "live",
    worktree_id: str = "repo::/work/tree",
) -> dict[str, object]:
    return {
        "handle": handle,
        "title": title,
        "verdict": verdict,
        "connected": verdict == "live",
        "writable": verdict == "live",
        "worktreeId": worktree_id,
    }


class FakeOrcaTerminals:
    """Mocked `orca-ide terminal list/create/close` backend (no live Orca)."""

    def __init__(
        self,
        existing: list[dict[str, object]] | None = None,
        *,
        create_handles: tuple[str, ...] = (HANDLE_A, HANDLE_B),
        create_error: tuple[str, str] | None = None,
        create_worktree_id: str = "repo::/work/tree",
    ) -> None:
        self.terminals: list[dict[str, object]] = list(existing or [])
        self._create_handles = list(create_handles)
        self.create_error = create_error
        self.create_worktree_id = create_worktree_id
        self.list_calls: list[list[str]] = []
        self.create_calls: list[list[str]] = []
        self.close_calls: list[list[str]] = []

    def handle(self, cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        if cmd[1] != "terminal":
            return None
        if cmd[2] == "list":
            self.list_calls.append(cmd)
            return _ok(cmd, {"terminals": list(self.terminals)})
        if cmd[2] == "create":
            self.create_calls.append(cmd)
            if self.create_error is not None:
                return _err(cmd, *self.create_error)
            handle = self._create_handles.pop(0)
            self.terminals.append(
                _terminal_entry(handle, worktree_id=self.create_worktree_id)
            )
            return _ok(
                cmd,
                {
                    "terminal": {
                        "handle": handle,
                        "title": cmd[cmd.index("--title") + 1],
                        "worktreeId": self.create_worktree_id,
                    }
                },
            )
        if cmd[2] == "close":
            self.close_calls.append(cmd)
            return _ok(cmd, {"close": {"handle": cmd[cmd.index("--terminal") + 1]}})
        raise AssertionError(f"Unexpected terminal command: {cmd}")

    def wrap(
        self,
        runner: Callable[[list[str], float], subprocess.CompletedProcess[str]],
    ) -> Callable[[list[str], float], subprocess.CompletedProcess[str]]:
        def _wrapped(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
            handled = self.handle(cmd)
            return handled if handled is not None else runner(cmd, timeout)

        return _wrapped


def _with_terminals(
    runner: Callable[[list[str], float], subprocess.CompletedProcess[str]],
) -> Callable[[list[str], float], subprocess.CompletedProcess[str]]:
    return FakeOrcaTerminals().wrap(runner)


# ---------------------------------------------------------------------------
# 1. Wayland Dictation-to-Clipboard Adapter
# ---------------------------------------------------------------------------


def test_wayland_clipboard_writes_stdin_only_and_redacts_secrets() -> None:
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    recorded: list[tuple[list[str], bytes | None, float]] = []

    def _runner(
        args: list[str],
        stdin_bytes: bytes | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]:
        recorded.append((args, stdin_bytes, timeout))
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    redactor = HushfinRedactor(exclude_projects=("secret-proj",), force_fallback=True)
    clip = WaylandClipboard(
        redactor=redactor,
        redact_dictation=True,
        desktop_notifications=False,
        which_fn=lambda name: f"/usr/bin/{name}" if name == "wl-copy" else None,
        runner=_runner,
    )

    res = clip.copy_text(f"Deploy secret-proj with token {secret}")
    assert len(recorded) == 1
    cmd_args, stdin_data, timeout_s = recorded[0]

    # Transcript must NEVER appear in argv; strictly UTF-8 bytes via stdin with explicit MIME type.
    assert cmd_args == ["/usr/bin/wl-copy", "--type", "text/plain;charset=utf-8"]
    assert timeout_s > 0
    assert stdin_data is not None
    decoded = stdin_data.decode("utf-8")
    assert secret not in decoded
    assert "secret-proj" not in decoded
    assert "[REDACTED:" in decoded

    assert res.copied_text == decoded
    assert res.redacted is True
    assert res.match_count >= 2
    assert res.notified is False


def test_wayland_clipboard_unredacted_copy_still_redacts_optional_notification() -> None:
    secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    recorded: list[tuple[list[str], bytes | None]] = []

    def _runner(
        args: list[str],
        stdin_bytes: bytes | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        recorded.append((args, stdin_bytes))
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    redactor = HushfinRedactor(force_fallback=True)
    clip = WaylandClipboard(
        redactor=redactor,
        redact_dictation=False,
        desktop_notifications=True,
        which_fn=lambda name: f"/usr/bin/{name}" if name in ("wl-copy", "notify-send") else None,
        runner=_runner,
    )

    res = clip.copy_text(f"Raw token {secret}")
    assert len(recorded) == 2

    wl_args, wl_stdin = recorded[0]
    assert wl_args == ["/usr/bin/wl-copy", "--type", "text/plain;charset=utf-8"]
    assert wl_stdin == f"Raw token {secret}".encode()
    assert res.copied_text == f"Raw token {secret}"
    assert res.redacted is False
    assert res.notified is True

    # Desktop notification must pass --app-name=Hushfin and ONLY redacted summary text.
    notify_args, notify_stdin = recorded[1]
    assert notify_args[0] == "/usr/bin/notify-send"
    assert "--app-name=Hushfin" in notify_args
    assert notify_stdin is None
    joined_notify = " ".join(notify_args)
    assert secret not in joined_notify
    assert "[REDACTED:" in joined_notify


def test_wayland_clipboard_fail_closed_errors_and_best_effort_notify() -> None:
    secret = "ghp_" + "B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9"
    redactor = HushfinRedactor(force_fallback=True)

    # Missing wl-copy fails closed
    clip_missing = WaylandClipboard(redactor=redactor, which_fn=lambda _name: None)
    with pytest.raises(ClipboardError, match="wl-copy"):
        clip_missing.copy_text("hello")

    # Non-zero exit raises ClipboardError with redacted stderr
    def _failing_runner(
        args: list[str],
        stdin_bytes: bytes | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes, timeout
        return subprocess.CompletedProcess(
            args,
            1,
            stdout=b"",
            stderr=f"wayland error near {secret}".encode(),
        )

    clip_fail = WaylandClipboard(
        redactor=redactor,
        which_fn=lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
        runner=_failing_runner,
    )
    with pytest.raises(ClipboardError) as exc_info:
        clip_fail.copy_text("hello")
    assert secret not in str(exc_info.value)
    assert "status 1" in str(exc_info.value)

    # Timeout raises ClipboardError
    def _timeout_runner(
        args: list[str],
        stdin_bytes: bytes | None,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes]:
        del stdin_bytes
        raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)

    clip_timeout = WaylandClipboard(
        redactor=redactor,
        which_fn=lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
        runner=_timeout_runner,
    )
    with pytest.raises(ClipboardError, match="timed out"):
        clip_timeout.copy_text("hello")

    # Missing notify-send when desktop_notifications=True never fails copy
    clip_no_notify = WaylandClipboard(
        redactor=redactor,
        desktop_notifications=True,
        which_fn=lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
        runner=lambda args, _stdin, _t: subprocess.CompletedProcess(args, 0, b"", b""),
    )
    ok_res = clip_no_notify.copy_text("clean text")
    assert ok_res.copied_text == "clean text"
    assert ok_res.mime_type == "text/plain;charset=utf-8"
    assert ok_res.notified is False

    # Literal markup- and script-like transcripts MUST always pass explicit plain UTF-8 MIME type.
    seen_markup: list[tuple[list[str], bytes | None]] = []

    def _markup_runner(
        args: list[str], stdin_bytes: bytes | None, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        seen_markup.append((args, stdin_bytes))
        return subprocess.CompletedProcess(args, 0, b"", b"")

    clip_markup = WaylandClipboard(
        redactor=redactor,
        which_fn=lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
        runner=_markup_runner,
    )
    for sample in (
        "#!/bin/bash\necho hi",
        '<?xml version="1.0"?><a/>',
        "<html><b>literal markup</b></html>",
    ):
        res_m = clip_markup.copy_text(sample)
        assert res_m.copied_text == sample
        assert res_m.mime_type == "text/plain;charset=utf-8"
    assert len(seen_markup) == 3
    for cmd_args, stdin_bytes in seen_markup:
        assert cmd_args == ["/usr/bin/wl-copy", "--type", "text/plain;charset=utf-8"]
        assert stdin_bytes is not None


# ---------------------------------------------------------------------------
# 2. Opt-In Direct Orca NEXUS Voice Prompt Bridge
# ---------------------------------------------------------------------------


def test_bridge_disabled_by_default_and_refuses_gnome_screen_reader(tmp_path: Path) -> None:
    called = False

    def _never_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal called
        del cmd, timeout
        called = True
        raise AssertionError("Subprocess must never run when bridge is disabled.")

    bridge = OrcaVoiceBridge(enabled=False, runner=_never_runner)
    with pytest.raises(OrcaBridgeDisabledError, match="orca_prompt_bridge = false"):
        bridge.send_prompt("Summarize today's commits", language="en")
    with pytest.raises(OrcaBridgeDisabledError, match="deaktiviert"):
        bridge.send_prompt("Fasse die Commits zusammen", language="de")
    assert called is False
    assert "orca_prompt_bridge = false" in disabled_bridge_message("en")
    assert "orca_prompt_bridge = false" in disabled_bridge_message("de")

    # /usr/bin/orca and symlinks to /usr/bin/orca MUST be rejected even when enabled=True.
    bad_bridge = OrcaVoiceBridge(enabled=True, cli_path="/usr/bin/orca")
    with pytest.raises(UnsafeOrcaBinaryError):
        bad_bridge.send_prompt("Hello")

    link = tmp_path / "orca-ide"
    link.symlink_to("/usr/bin/orca")
    symlink_bridge = OrcaVoiceBridge(enabled=True, cli_path=str(link))
    with pytest.raises(UnsafeOrcaBinaryError):
        symlink_bridge.send_prompt("Hello")


def test_bridge_full_lifecycle_redacted_body_file_permissions_keepalive_and_cleanup(
    tmp_path: Path,
) -> None:
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    prompt_secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    reply_secret = "AKIA" + "IOSFODNN7EXAMPLE"
    redactor = HushfinRedactor(exclude_projects=("secret-proj",), force_fallback=True)
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)

    run_creates = 0
    observed_body_paths: list[Path] = []
    observed_body_contents: list[str] = []
    observed_body_modes: list[tuple[int, int]] = []
    fail_second_send_once = True
    nonces: list[str] = []

    def _mock_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal run_creates, fail_second_send_once
        del timeout
        assert cmd[0] == str(fake_bin)
        if cmd[1:3] == ["orchestration", "run-create"]:
            assert cmd[cmd.index("--from") + 1] == HANDLE_A
            assert "--objective" in cmd
            assert "Hushfin Voice Session" in cmd
            assert "--json" in cmd
            run_creates += 1
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"ok": True, "result": {"run_id": f"run_{run_creates}"}}),
                stderr="",
            )
        if cmd[1:3] == ["orchestration", "send"]:
            assert "--to" in cmd and "bot:NEXUS" in cmd
            assert cmd[cmd.index("--from") + 1] == HANDLE_A
            assert "--type" in cmd and "question" in cmd
            nonces.append(_send_nonce(cmd))
            body_idx = cmd.index("--body-file") + 1
            body_path = Path(cmd[body_idx])
            observed_body_paths.append(body_path)
            observed_body_modes.append(
                (
                    stat.S_IMODE(body_path.parent.stat().st_mode),
                    stat.S_IMODE(body_path.stat().st_mode),
                )
            )
            observed_body_contents.append(body_path.read_text(encoding="utf-8"))
            if len(observed_body_paths) == 2 and fail_second_send_once:
                fail_second_send_once = False
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=json.dumps(
                        {"ok": False, "error": {"code": "RUN_CLOSED", "message": "run expired"}}
                    ),
                    stderr="",
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"ok": True, "result": {"sent": True}}),
                stderr="",
            )
        if cmd[1:3] == ["orchestration", "check"]:
            # Non-blocking mailbox drain before each send: never `--wait`.
            assert "--wait" not in cmd
            return _ok(cmd, {"messages": []})
        raise AssertionError(f"Unexpected runner command: {cmd}")

    def _mock_popen(cmd: list[str]) -> subprocess.Popen[str]:
        assert cmd[1:3] == ["orchestration", "check"]
        assert cmd[cmd.index("--terminal") + 1] == HANDLE_A
        assert "--run" in cmd
        assert "--wait" in cmd
        assert "--timeout-ms" in cmd
        assert "--json" in cmd
        # Emit keepalive lines on BOTH stderr and stdout + Delivery JSON payload with Markdown
        # and a secret that must be defensively redacted.
        reply_md = (
            f"## Status\n\nCheck [the PR](https://example.com/pr/1) for **secret-proj** "
            f"with key `{reply_secret}`.\n\n```python\nprint('hidden code')\n```\n"
        )
        envelope = {
            "ok": True,
            "result": {
                "Delivery": {
                    "id": "del_1",
                    "messages": [{"body": reply_md, "subject": REPLY_SUBJECT}],
                }
            },
        }
        envelope_text = json.dumps(envelope).replace(NONCE, nonces[-1])
        script = (
            "import json, sys\n"
            'sys.stderr.write(\'{"_keepalive": true}\\n\')\n'
            'sys.stdout.write(\'{"_keepalive": 1}\\n\')\n'
            'sys.stdout.write(\'{"_heartbeat": 2}\\n\')\n'
            f"sys.stdout.write({json.dumps(envelope_text + chr(10))})\n"
        )
        return subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        bot_name="NEXUS",
        reply_timeout_s=15.0,
        redactor=redactor,
        audit_logger=audit,
        runner=_with_terminals(_mock_runner),
        popen_factory=_mock_popen,
    )

    reply1 = bridge.send_prompt(
        f"Check secret-proj using {prompt_secret}",
        language="en",
    )
    assert run_creates == 1
    assert bridge.run_id == "run_1"
    assert reply1.run_id == "run_1"
    assert reply1.redacted is True

    # Secret must have been redacted BEFORE writing body file, with 0700 dir / 0600 file.
    assert observed_body_modes[0] == (0o700, 0o600)
    assert prompt_secret not in observed_body_contents[0]
    assert "secret-proj" not in observed_body_contents[0]
    assert "[REDACTED:" in observed_body_contents[0]
    # Temp file and temp dir must be cleaned up after send.
    assert not observed_body_paths[0].exists()
    assert not observed_body_paths[0].parent.exists()

    # Reply must be defensively redacted and Markdown stripped for speech.
    assert reply_secret not in reply1.raw_reply
    assert reply_secret not in reply1.spoken_text
    assert "secret-proj" not in reply1.spoken_text
    assert "https://example.com" not in reply1.spoken_text
    assert "the PR" in reply1.spoken_text
    assert "Code block omitted." in reply1.spoken_text
    assert "print('hidden code')" not in reply1.spoken_text
    assert "##" not in reply1.spoken_text
    assert "**" not in reply1.spoken_text

    # Audit log must exist with 0600 perms and contain zero raw secrets.
    assert stat.S_IMODE(audit.log_path.stat().st_mode) == 0o600
    audit_text = audit.log_path.read_text(encoding="utf-8")
    assert prompt_secret not in audit_text
    assert reply_secret not in audit_text
    assert "orca_voice_bridge" in audit_text

    # Second prompt: cached run_1 fails on send -> bridge lazily recreates run_2 and succeeds!
    reply2 = bridge.send_prompt("Second prompt", language="en")
    assert run_creates == 2
    assert bridge.run_id == "run_2"
    assert reply2.run_id == "run_2"
    assert not observed_body_paths[-1].exists()
    assert not observed_body_paths[-1].parent.exists()


def test_bridge_body_file_cleaned_up_on_send_error(tmp_path: Path) -> None:
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    seen_paths: list[Path] = []

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "run-create"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"run_id": "run_err"}}), stderr=""
            )
        if cmd[1:3] == ["orchestration", "send"]:
            seen_paths.append(Path(cmd[cmd.index("--body-file") + 1]))
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout=json.dumps({"ok": False, "error": {"code": "FAIL", "message": "boom"}}),
                stderr="",
            )
        if cmd[1:3] == ["orchestration", "check"]:
            return _ok(cmd, {"messages": []})
        raise AssertionError(cmd)

    bridge = OrcaVoiceBridge(enabled=True, cli_path=str(fake_bin), runner=_with_terminals(_runner))
    with pytest.raises(OrcaBridgeError, match="FAIL"):
        bridge.send_prompt("Trigger send failure")

    assert len(seen_paths) == 1
    assert not seen_paths[0].exists()
    assert not seen_paths[0].parent.exists()


def test_bridge_immediate_cooperative_cancellation_terminates_wait_subprocess(
    tmp_path: Path,
) -> None:
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    spawned: list[subprocess.Popen[str]] = []
    started = threading.Event()

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "run-create"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"run_id": "run_c"}}), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
        )

    def _slow_popen(cmd: list[str]) -> subprocess.Popen[str]:
        del cmd
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        spawned.append(proc)
        started.set()
        return proc

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        reply_timeout_s=30.0,
        runner=_with_terminals(_runner),
        popen_factory=_slow_popen,
    )

    cancel_ev = threading.Event()
    caught: list[BaseException] = []

    def _worker() -> None:
        try:
            bridge.send_prompt("Wait for slow reply", cancel_event=cancel_ev)
        except BaseException as exc:
            caught.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert started.wait(timeout=1.0) is True

    t0 = time.perf_counter()
    cancel_ev.set()
    t.join(timeout=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert not t.is_alive()
    assert len(caught) == 1
    assert isinstance(caught[0], OrcaBridgeCancelledError)
    assert elapsed_ms < 250.0, f"cancellation took {elapsed_ms:.1f} ms"
    assert len(spawned) == 1
    assert spawned[0].poll() is not None


def test_bridge_timeout_when_check_returns_empty_messages(tmp_path: Path) -> None:
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "run-create"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"run_id": "run_t"}}), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
        )

    def _empty_check_popen(cmd: list[str]) -> subprocess.Popen[str]:
        del cmd
        payload = json.dumps({"ok": True, "result": {"messages": []}})
        return subprocess.Popen(
            [sys.executable, "-c", f"print({payload!r})"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        reply_timeout_s=1.0,
        runner=_with_terminals(_runner),
        popen_factory=_empty_check_popen,
    )
    with pytest.raises(OrcaBridgeTimeoutError, match="No reply message"):
        bridge.send_prompt("Hello?")


def test_parse_orca_json_output_and_clean_for_speech_markdown() -> None:
    raw = (
        '{"_keepalive":true}\n'
        '{"_heartbeat":true}\n'
        '{"ok":true,"result":{"deliveries":[{"messages":[{"body":"Hi"}]}]}}\n'
    )
    parsed = parse_orca_json_output(raw)
    assert parsed["ok"] is True

    md = (
        "# Heading\n"
        "- **Bold** and *italic* and `inline_code`\n"
        "> Quoted [link text](https://example.org/x) ![chart](https://example.org/img.png)\n"
        "```bash\necho secret\n```\n"
        "~~~python\nx = 1\n~~~\n"
        "Done."
    )
    en_spoken = clean_for_speech(md, language="en")
    assert "Heading" in en_spoken
    assert "Bold and italic and inline_code" in en_spoken
    assert "link text" in en_spoken
    assert "https://example.org" not in en_spoken
    assert "echo secret" not in en_spoken
    assert "x = 1" not in en_spoken
    assert en_spoken.count("Code block omitted.") == 2
    assert "#" not in en_spoken
    assert "**" not in en_spoken
    assert "`" not in en_spoken

    de_spoken = clean_for_speech("Siehe:\n```py\npass\n```\nFertig.", language="de")
    assert "Codeblock ausgelassen." in de_spoken
    assert "pass" not in de_spoken


def test_clean_for_speech_redos_bounded_and_non_quadratic() -> None:
    # Regression for B-1: pathological 50 KB inputs must never trigger quadratic backtracking.
    mixed_50kb = (
        "# Heading\n> quote [x ![a]( [a]( **bold** `code` _it_ ~~strike~~\n---\n" * 800
    )[:50_000]
    pathological_cases: dict[str, str] = {
        "unmatched_brackets": "[x" * 25_000,
        "unmatched_images": "![a](" * 10_000,
        "unmatched_links": "[a](" * 12_500,
        "mixed_50kb": mixed_50kb,
    }

    for label, payload in pathological_cases.items():
        assert len(payload) == 50_000
        # Measure small (12.5 KB) vs full (50 KB) to verify non-quadratic scaling.
        t_small_0 = time.perf_counter()
        clean_for_speech(payload[:12_500], language="en")
        small_ms = (time.perf_counter() - t_small_0) * 1000.0

        t_full_0 = time.perf_counter()
        clean_for_speech(payload, language="en")
        full_ms = (time.perf_counter() - t_full_0) * 1000.0

        assert full_ms < 250.0, f"{label} took {full_ms:.2f} ms (exceeded 250 ms CI gate)"
        # Quadratic growth on 4x input would be ~16x; bounded/capped cleaning must stay well under.
        assert full_ms < max(50.0, small_ms * 6.0), (
            f"{label} scaled super-linearly: 12.5KB={small_ms:.2f}ms vs 50KB={full_ms:.2f}ms"
        )

    # Verify input cap truncates beyond MAX_SPEECH_CLEAN_INPUT_CHARS before regex processing.
    tail_marker = "TAIL_BEYOND_CAP_SENTINEL"
    oversized = ("Hello world. " * 700) + tail_marker
    assert len(oversized) > MAX_SPEECH_CLEAN_INPUT_CHARS
    cleaned_oversized = clean_for_speech(oversized, language="en")
    assert tail_marker not in cleaned_oversized

    # Normal Markdown links (including balanced parentheses), images, fences, and bold still work.
    normal = (
        "Read [Python](https://en.wikipedia.org/wiki/Python_(programming_language)) "
        "and ![diagram](https://example.org/d.png) with **bold** text.\n"
        "```python\nprint('secret')\n```\nEnd."
    )
    cleaned_normal = clean_for_speech(normal, language="en")
    assert "Read Python and diagram with bold text." in cleaned_normal
    assert "Code block omitted." in cleaned_normal
    assert "https://" not in cleaned_normal
    assert "print('secret')" not in cleaned_normal


def test_extract_reply_real_54_message_batch_sender_and_noise_filtering() -> None:
    # Regression for NB-1: real Orca check shape with 54 mixed-type messages.
    messages: list[dict[str, object]] = []
    for idx in range(50):
        noise_type = ("worker_done", "status", "escalation")[idx % 3]
        messages.append(
            {
                "id": f"msg_{idx}",
                "type": noise_type,
                "from": f"worker:agent_{idx % 4}",
                "subject": f"Noise {idx}",
                "body": f"Noise body number {idx} should never be spoken.",
                "priority": "normal",
                "payload": {},
            }
        )
    messages.append(
        {
            "id": "msg_50",
            "type": "reply",
            "from": "bot:NEXUS",
            "subject": REPLY_SUBJECT,
            "body": "Earlier NEXUS reply.",
            "priority": "normal",
            "payload": {},
        }
    )
    messages.append(
        {
            "id": "msg_51",
            "type": "reply",
            "from": "bot:NEXUS",
            "subject": REPLY_SUBJECT,
            "body": "Newest NEXUS reply.",
            "priority": "normal",
            "payload": {},
        }
    )
    messages.append(
        {
            "id": "msg_52",
            "type": "status",
            "from": "worker:monitor",
            "subject": "Status ping",
            "body": "Non-bot status is only a fallback; the bot sender is preferred.",
            "priority": "low",
            "payload": {},
        }
    )
    messages.append(
        {
            "id": "msg_53",
            "type": "worker_done",
            "from": "worker:codex",
            "subject": "Finished",
            "body": "Worker finished noise.",
            "priority": "normal",
            "payload": {},
        }
    )
    assert len(messages) == 54

    envelope_result = {"messages": messages}
    selected = _extract_reply_from_check_result(envelope_result, bot_name="NEXUS", nonce=NONCE)
    assert selected == "Newest NEXUS reply."
    # Without the nonce in a `Re:` subject nothing in this batch is an answer to the prompt.
    assert (
        _extract_reply_from_check_result(envelope_result, bot_name="NEXUS", nonce="ffffffff")
        is None
    )

    # Case-insensitive `from_handle` matching also works.
    handle_result = {
        "messages": [
            {
                "id": "m1",
                "type": "reply",
                "from_handle": "bot:nexus",
                "subject": REPLY_SUBJECT,
                "body": "Matched via from_handle.",
                "priority": "normal",
                "payload": {},
            }
        ]
    }
    assert _extract_reply_from_check_result(
        handle_result, bot_name="NEXUS", nonce=NONCE
    ) == ("Matched via from_handle.")

    # No fallback when nothing carries the nonce: newest question/reply/handoff is NOT accepted.
    fallback_messages = [
        {
            "id": "f1",
            "type": "worker_done",
            "from": "worker:a",
            "subject": "done",
            "body": "Noise 1",
            "priority": "normal",
            "payload": {},
        },
        {
            "id": "f2",
            "type": "question",
            "from": "worker:b",
            "subject": "q",
            "body": "Older question.",
            "priority": "normal",
            "payload": {},
        },
        {
            "id": "f3",
            "type": "handoff",
            "from": "worker:c",
            "subject": "h",
            "body": "Newest handoff.",
            "priority": "normal",
            "payload": {},
        },
        {
            "id": "f4",
            "type": "escalation",
            "from": "worker:d",
            "subject": "e",
            "body": "Escalation noise.",
            "priority": "high",
            "payload": {},
        },
    ]
    # There is NO fallback to other message types: without a nonce-carrying `Re:` it is None.
    assert (
        _extract_reply_from_check_result(
            {"messages": fallback_messages}, bot_name="NEXUS", nonce=NONCE
        )
        is None
    )

    # Lifecycle-noise-only batch returns None (never speaks worker_done/escalation).
    noise_only = [
        {
            "id": "n1",
            "type": "worker_done",
            "from": "worker:a",
            "subject": "done",
            "body": "Done.",
            "priority": "normal",
            "payload": {},
        },
        {
            "id": "n3",
            "type": "escalation",
            "from": "worker:b",
            "subject": "esc",
            "body": "Blocked.",
            "priority": "high",
            "payload": {},
        },
    ]
    assert (
        _extract_reply_from_check_result({"messages": noise_only}, bot_name="NEXUS", nonce=NONCE)
        is None
    )


def test_bridge_spoken_cap_and_full_reply_in_audit_only(tmp_path: Path) -> None:
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    reply_secret = "ghp_" + "C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0"
    redactor = HushfinRedactor(force_fallback=True)
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)

    long_sentences = [
        f"Sentence {idx} confirms that milestone check {idx} completed cleanly."
        for idx in range(1, 30)
    ]
    long_reply = " ".join(long_sentences) + f" Secret token {reply_secret} stays redacted."
    assert len(long_reply) > 1500

    # Real 54-message batch shape with 53 noise messages + 1 long bot:NEXUS reply.
    batch: list[dict[str, object]] = [
        {
            "id": f"noise_{i}",
            "type": ("worker_done", "status", "escalation")[i % 3],
            "from": f"worker:w{i % 3}",
            "subject": f"s{i}",
            "body": f"Noise message {i} should never be spoken.",
            "priority": "normal",
            "payload": {},
        }
        for i in range(53)
    ]
    batch.append(
        {
            "id": "reply_54",
            "type": "reply",
            "from": "bot:NEXUS",
            "subject": REPLY_SUBJECT,
            "body": long_reply,
            "priority": "normal",
            "payload": {},
        }
    )

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "send"]:
            sent_nonces.append(_send_nonce(cmd))
        if cmd[1:3] == ["orchestration", "run-create"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"run_id": "run_cap"}}), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
        )

    waits = 0
    sent_nonces: list[str] = []

    def _popen(cmd: list[str]) -> subprocess.Popen[str]:
        nonlocal waits
        del cmd
        waits += 1
        payload = json.dumps(
            _with_unique_ids({"ok": True, "result": {"messages": batch}}, waits)
        ).replace(NONCE, sent_nonces[-1])
        return subprocess.Popen(
            [sys.executable, "-c", f"print({payload!r})"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        bot_name="NEXUS",
        redactor=redactor,
        audit_logger=audit,
        runner=_with_terminals(_runner),
        popen_factory=_popen,
    )

    en_reply = bridge.send_prompt("Summarize the batch", language="en")
    assert len(en_reply.spoken_text) <= MAX_SPOKEN_CHARS
    assert en_reply.spoken_text.endswith(". Details are in the chat.")
    assert "Noise message" not in en_reply.spoken_text
    assert reply_secret not in en_reply.spoken_text
    assert reply_secret not in en_reply.raw_reply
    assert len(en_reply.raw_reply) > 1500
    assert "Sentence 29" in en_reply.raw_reply
    assert "Sentence 29" not in en_reply.spoken_text

    de_reply = bridge.send_prompt("Fasse alles zusammen", language="de")
    assert len(de_reply.spoken_text) <= MAX_SPOKEN_CHARS
    assert de_reply.spoken_text.endswith(". Details im Chat.")

    # Full redacted reply is preserved in the audit event only.
    audit_lines = [
        json.loads(line)
        for line in audit.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audit_lines) == 2
    first_event = audit_lines[0]["payload"]
    assert "Sentence 29" in first_event["reply"]
    assert reply_secret not in first_event["reply"]
    assert first_event["spoken_text"] == en_reply.spoken_text

    # Also verify cap_spoken_text handles short text and no-punctuation fallback cleanly.
    assert cap_spoken_text("Short reply.", language="en") == "Short reply."
    run_on = "word " * 300
    capped_run_on = cap_spoken_text(run_on, language="en")
    assert len(capped_run_on) <= MAX_SPOKEN_CHARS
    assert capped_run_on.endswith("... Details are in the chat.")


def test_bridge_no_duplicate_resend_on_non_stale_errors(tmp_path: Path) -> None:
    # Regression for NB-3: only recreate Run and resend on explicit missing/closed/unknown Run.
    fake_bin = _make_fake_orca_ide(tmp_path / "bin")
    run_creates = 0
    send_calls = 0
    send_mode = "ok"
    dup_nonces: list[str] = []

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal run_creates, send_calls
        if cmd[1:3] == ["orchestration", "run-create"]:
            run_creates += 1
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"ok": True, "result": {"run_id": f"run_{run_creates}"}}),
                stderr="",
            )
        if cmd[1:3] == ["orchestration", "send"]:
            send_calls += 1
            dup_nonces.append(_send_nonce(cmd))
            if send_mode == "ok":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
                )
            if send_mode == "bad_json":
                return subprocess.CompletedProcess(cmd, 0, stdout="<<<not valid json>>>", stderr="")
            if send_mode == "timeout":
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if send_mode == "generic_error":
                return subprocess.CompletedProcess(
                    cmd,
                    1,
                    stdout=json.dumps(
                        {"ok": False, "error": {"code": "INTERNAL_ERROR", "message": "upstream"}}
                    ),
                    stderr="",
                )
            if send_mode == "run_not_found_once":
                if send_calls == 5:
                    return subprocess.CompletedProcess(
                        cmd,
                        1,
                        stdout=json.dumps(
                            {
                                "ok": False,
                                "error": {
                                    "code": "RUN_NOT_FOUND",
                                    "message": "Run run_1 does not exist",
                                },
                            }
                        ),
                        stderr="",
                    )
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
                )
        if cmd[1:3] == ["orchestration", "check"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"messages": []}}), stderr=""
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    waits = 0

    def _popen(cmd: list[str]) -> subprocess.Popen[str]:
        nonlocal waits
        del cmd
        waits += 1
        payload = json.dumps(
            _with_unique_ids(
                {
                    "ok": True,
                    "result": {
                        "messages": [
                            {
                                "id": "m1",
                                "type": "reply",
                                "from": "bot:NEXUS",
                                "subject": REPLY_SUBJECT,
                                "body": "All good.",
                                "priority": "normal",
                                "payload": {},
                            }
                        ]
                    },
                },
                waits,
            )
        ).replace(NONCE, dup_nonces[-1])
        return subprocess.Popen(
            [sys.executable, "-c", f"print({payload!r})"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        runner=_with_terminals(_runner),
        popen_factory=_popen,
    )

    # Prime cached run_1.
    r1 = bridge.send_prompt("First prompt")
    assert r1.run_id == "run_1"
    assert run_creates == 1
    assert send_calls == 1

    # 1. Malformed JSON after send MUST NOT resend.
    send_mode = "bad_json"
    with pytest.raises(OrcaBridgeError, match="parse JSON"):
        bridge.send_prompt("Prompt with parse failure")
    assert send_calls == 2
    assert run_creates == 1

    # 2. Timeout during send MUST NOT resend.
    send_mode = "timeout"
    with pytest.raises(OrcaBridgeError, match="Failed executing"):
        bridge.send_prompt("Prompt with timeout")
    assert send_calls == 3
    assert run_creates == 1

    # 3. Non-stale Orca error code MUST NOT resend.
    send_mode = "generic_error"
    with pytest.raises(OrcaBridgeError, match="INTERNAL_ERROR"):
        bridge.send_prompt("Prompt with generic error")
    assert send_calls == 4
    assert run_creates == 1

    # 4. Explicit RUN_NOT_FOUND DOES recreate the Run and retry once.
    send_mode = "run_not_found_once"
    r2 = bridge.send_prompt("Prompt after run expired")
    assert r2.run_id == "run_2"
    assert run_creates == 2
    assert send_calls == 6


def test_wayland_clipboard_default_runner_captures_redacted_stderr_without_hanging(
    tmp_path: Path,
) -> None:
    # Regression for N-1: real default runner must not hang when wl-copy forks a daemon child
    # keeping stderr open, AND must capture bounded, redacted stderr on non-zero exit.
    pid_file = tmp_path / "grandchild.pid"
    forking_wl_copy = tmp_path / "fake-wl-copy-fork"
    forking_wl_copy.write_text(
        f"#!{sys.executable}\n"
        "import subprocess, sys\n"
        "data = sys.stdin.buffer.read()\n"
        "assert data == b'hello wayland'\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(2.0)'],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=None,\n"
        ")\n"
        f"open({str(pid_file)!r}, 'w', encoding='utf-8').write(str(child.pid))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    forking_wl_copy.chmod(0o755)

    clip_ok = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        wl_copy_binary=str(forking_wl_copy),
        timeout=3.0,
    )
    t0 = time.perf_counter()
    res = clip_ok.copy_text("hello wayland")
    elapsed = time.perf_counter() - t0
    try:
        assert res.copied_text == "hello wayland"
        assert elapsed < 1.0, f"default runner hung on forked child stderr ({elapsed:.2f}s)"
    finally:
        if pid_file.exists():
            import os
            import signal

            try:
                os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGTERM)
            except (OSError, ValueError):
                pass

    # Failing wl-copy with secret + >4 KB stderr produces bounded, redacted ClipboardError.
    secret = "ghp_" + "D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0u1"
    failing_wl_copy = tmp_path / "fake-wl-copy-fail"
    failing_wl_copy.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "sys.stdin.buffer.read()\n"
        f"sys.stderr.write('Failed to connect to compositor with {secret} ' + 'x' * 16384)\n"
        "sys.stderr.flush()\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    failing_wl_copy.chmod(0o755)

    clip_fail = WaylandClipboard(
        redactor=HushfinRedactor(force_fallback=True),
        wl_copy_binary=str(failing_wl_copy),
        timeout=3.0,
    )
    with pytest.raises(ClipboardError) as exc_info:
        clip_fail.copy_text("hello")
    err_text = str(exc_info.value)
    assert "Failed to connect to compositor" in err_text
    assert secret not in err_text
    assert "[REDACTED:" in err_text
    assert len(err_text) < 5000


# ---------------------------------------------------------------------------
# 3. Bridge terminal identity (`--from` / `--terminal`, "Hushfin" terminal tab)
# ---------------------------------------------------------------------------


class _BridgeHarness:
    """Mocked runner + popen recording every Orca command the bridge issues."""

    def __init__(
        self,
        tmp_path: Path,
        terminals: FakeOrcaTerminals,
        *,
        worktree: str | None = None,
        reply_timeout_s: float = 90.0,
    ) -> None:
        self.fake_bin = _make_fake_orca_ide(tmp_path / "bin")
        self.nonces: list[str] = []
        self.terminals = terminals
        self.run_creates: list[list[str]] = []
        self.sends: list[list[str]] = []
        self.checks: list[list[str]] = []
        self.drains: list[list[str]] = []
        # FIFO batches already sitting in the bridge mailbox; each non-blocking check consumes one.
        self.mailbox_batches: list[list[dict[str, object]]] = []
        # Optional per-wait payload queue (falls back to `check_payload` when exhausted).
        self.wait_queue: list[dict[str, object]] = []
        self.events: list[str] = []
        self._waits = 0
        # Per-call overrides: callables returning a CompletedProcess or None for "ok".
        self.run_create_hook: Callable[[list[str]], subprocess.CompletedProcess[str] | None] = (
            lambda cmd: None
        )
        self.send_hook: Callable[[list[str]], subprocess.CompletedProcess[str] | None] = (
            lambda cmd: None
        )
        self.check_payload: dict[str, object] = {
            "ok": True,
            "result": {
                "messages": [
                    {
                        "id": "m1",
                        "type": "reply",
                        "from": "bot:NEXUS",
                        "subject": REPLY_SUBJECT,
                        "body": "All good.",
                        "payload": {},
                    }
                ]
            },
        }
        self.bridge = OrcaVoiceBridge(
            enabled=True,
            cli_path=str(self.fake_bin),
            runner=terminals.wrap(self._runner),
            popen_factory=self._popen,
            worktree=worktree,
            reply_timeout_s=reply_timeout_s,
        )

    def _runner(self, cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "run-create"]:
            self.run_creates.append(cmd)
            hooked = self.run_create_hook(cmd)
            if hooked is not None:
                return hooked
            # Real Orca returns camelCase `runId`.
            return _ok(cmd, {"runId": f"run_{len(self.run_creates)}", "objective": "x"})
        if cmd[1:3] == ["orchestration", "send"]:
            self.sends.append(cmd)
            self.nonces.append(_send_nonce(cmd))
            self.events.append("send")
            hooked = self.send_hook(cmd)
            if hooked is not None:
                return hooked
            return _ok(cmd, {"sent": True})
        if cmd[1:3] == ["orchestration", "check"]:
            # Immediate consuming read used to drain the mailbox (never `--wait`).
            assert "--wait" not in cmd
            self.drains.append(cmd)
            self.events.append("drain")
            drained = self.mailbox_batches.pop(0) if self.mailbox_batches else []
            return _ok(cmd, {"messages": drained})
        raise AssertionError(f"Unexpected cmd: {cmd}")

    def _popen(self, cmd: list[str]) -> subprocess.Popen[str]:
        self.checks.append(cmd)
        self.events.append("wait")
        self._waits += 1
        if self.wait_queue:
            payload = json.dumps(self.wait_queue.pop(0))
        else:
            payload = json.dumps(_with_unique_ids(self.check_payload, self._waits))
        payload = payload.replace(NONCE, self.nonces[-1])
        return subprocess.Popen(
            [sys.executable, "-c", f"print({payload!r})"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_bridge_creates_hushfin_terminal_once_and_passes_identity_everywhere(
    tmp_path: Path,
) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)

    first = h.bridge.send_prompt("First prompt")
    second = h.bridge.send_prompt("Second prompt")

    assert first.run_id == "run_1" and second.run_id == "run_1"
    assert len(terminals.create_calls) == 1
    assert len(terminals.list_calls) == 1
    create_cmd = terminals.create_calls[0]
    assert _flag(create_cmd, "--title") == "Hushfin"
    assert "--keep-open" in create_cmd and "--json" in create_cmd
    assert _flag(create_cmd, "--worktree") == "active"
    assert h.bridge.terminal_handle == HANDLE_A

    assert len(h.run_creates) == 1
    assert _flag(h.run_creates[0], "--from") == HANDLE_A
    assert len(h.sends) == 2
    for send_cmd in h.sends:
        assert _flag(send_cmd, "--from") == HANDLE_A
        assert _flag(send_cmd, "--to") == "bot:NEXUS"
        assert _flag(send_cmd, "--run") == "run_1"
    assert len(h.checks) == 2
    for check_cmd in h.checks:
        assert _flag(check_cmd, "--terminal") == HANDLE_A
        assert _flag(check_cmd, "--run") == "run_1"
        assert "--wait" in check_cmd


def test_bridge_reuses_existing_live_hushfin_terminal_without_creating(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals(
        existing=[
            _terminal_entry("term_other", title="Some Agent"),
            _terminal_entry("term_dead", verdict="exited"),
            _terminal_entry("term_background", worktree_id=""),
            _terminal_entry(HANDLE_B),
        ]
    )
    h = _BridgeHarness(tmp_path, terminals)

    h.bridge.send_prompt("Hello")

    assert terminals.create_calls == []
    assert h.bridge.terminal_handle == HANDLE_B
    assert _flag(h.run_creates[0], "--from") == HANDLE_B
    assert _flag(h.sends[0], "--from") == HANDLE_B
    assert _flag(h.checks[0], "--terminal") == HANDLE_B

    # A restarted daemon (fresh bridge) reuses the same tab instead of piling up new ones.
    h2 = _BridgeHarness(tmp_path / "second", terminals)
    h2.bridge.send_prompt("Hello again")
    assert terminals.create_calls == []
    assert h2.bridge.terminal_handle == HANDLE_B


def test_bridge_uses_configured_worktree_selector_for_terminal_create(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals, worktree="  path:/work/tree  ")
    h.bridge.send_prompt("Hello")
    assert _flag(terminals.create_calls[0], "--worktree") == "path:/work/tree"


def test_bridge_recreates_terminal_once_when_send_reports_terminal_gone(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)
    h.bridge.send_prompt("Prime")
    assert h.bridge.terminal_handle == HANDLE_A

    # Orca now rejects the cached identity before delivering anything.
    terminals.terminals.clear()
    gone_once = [True]

    def _send_hook(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        if _flag(cmd, "--from") == HANDLE_A and gone_once:
            gone_once.clear()
            return _err(
                cmd,
                "stable_pane_required",
                "The coordinator terminal has no stable pane identity.",
            )
        return None

    h.send_hook = _send_hook
    reply = h.bridge.send_prompt("After terminal closed")

    assert len(terminals.create_calls) == 2
    assert h.bridge.terminal_handle == HANDLE_B
    # prime send + rejected send + exactly one retry on the fresh identity and fresh Run.
    assert [_flag(c, "--from") for c in h.sends] == [HANDLE_A, HANDLE_A, HANDLE_B]
    assert [_flag(c, "--from") for c in h.run_creates] == [HANDLE_A, HANDLE_B]
    assert reply.run_id == "run_2"
    assert _flag(h.sends[-1], "--run") == "run_2"
    assert _flag(h.checks[-1], "--terminal") == HANDLE_B


def test_bridge_recreates_terminal_once_when_run_create_reports_terminal_gone(
    tmp_path: Path,
) -> None:
    terminals = FakeOrcaTerminals(
        existing=[_terminal_entry(HANDLE_A)], create_handles=(HANDLE_B,)
    )
    h = _BridgeHarness(tmp_path, terminals)
    rejected = [True]

    def _run_create_hook(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        if _flag(cmd, "--from") == HANDLE_A and rejected:
            rejected.clear()
            return _err(cmd, "stable_pane_required", "no stable pane identity")
        return None

    h.run_create_hook = _run_create_hook
    # The stale titled tab is still listed as live, so the retry must skip it and create a new one.
    reply = h.bridge.send_prompt("Hello")

    assert len(terminals.create_calls) == 1
    assert [_flag(c, "--from") for c in h.run_creates] == [HANDLE_A, HANDLE_B]
    assert [_flag(c, "--from") for c in h.sends] == [HANDLE_B]
    assert reply.run_id == "run_2"


def test_bridge_terminal_gone_retry_is_bounded_to_one_resend(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals(create_handles=(HANDLE_A, HANDLE_B, "term_never"))
    h = _BridgeHarness(tmp_path, terminals)

    def _always_gone(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        return _err(cmd, "stable_pane_required", "no stable pane identity")

    h.send_hook = _always_gone
    with pytest.raises(OrcaBridgeError, match="stable_pane_required"):
        h.bridge.send_prompt("Never delivered")

    assert len(h.sends) == 2
    assert len(terminals.create_calls) == 2
    assert h.checks == []


def test_bridge_never_resends_after_ambiguous_send_failure_with_identity(
    tmp_path: Path,
) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)
    h.bridge.send_prompt("Prime")
    assert len(h.sends) == 1

    def _timeout(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=10.0)

    def _garbage(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        return subprocess.CompletedProcess(cmd, 0, stdout="<<<not json>>>", stderr="")

    def _internal(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        return _err(cmd, "INTERNAL_ERROR", "upstream")

    def _no_sender(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        return _err(cmd, "no_active_sender_terminal", "Could not determine the calling terminal")

    expected_sends = 1
    for hook in (_timeout, _garbage, _internal, _no_sender):
        h.send_hook = hook
        with pytest.raises(OrcaBridgeError):
            h.bridge.send_prompt("Ambiguous")
        expected_sends += 1
        assert len(h.sends) == expected_sends
    assert len(terminals.create_calls) == 1
    assert len(h.run_creates) == 1
    assert h.bridge.terminal_handle == HANDLE_A


def test_bridge_terminal_gone_during_wait_never_resends_and_rebuilds_identity_next_time(
    tmp_path: Path,
) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)
    good_payload = h.check_payload
    h.check_payload = {
        "ok": False,
        "error": {"code": "stable_pane_required", "message": "no stable pane identity"},
    }
    with pytest.raises(OrcaBridgeError, match="stable_pane_required"):
        h.bridge.send_prompt("Delivered but wait failed")
    assert len(h.sends) == 1
    assert h.bridge.terminal_handle is None
    assert h.bridge.run_id is None

    h.check_payload = good_payload
    reply = h.bridge.send_prompt("Next prompt")
    assert reply.raw_reply == "All good."
    assert len(h.sends) == 2
    assert len(h.run_creates) == 2


def test_bridge_unresolvable_worktree_gives_actionable_error_and_sends_nothing(
    tmp_path: Path,
) -> None:
    terminals = FakeOrcaTerminals(
        create_error=(
            "selector_not_found",
            "No Orca workspace contains the current directory: /",
        )
    )
    h = _BridgeHarness(tmp_path, terminals)
    with pytest.raises(OrcaBridgeError) as exc_info:
        h.bridge.send_prompt("Hello")
    text = str(exc_info.value)
    assert "orca_bridge_worktree" in text
    assert "'active'" in text and "default" in text
    assert "selector_not_found" in text
    assert "Orca is running" in text
    assert h.run_creates == [] and h.sends == [] and h.checks == []
    assert h.bridge.terminal_handle is None

    configured = _BridgeHarness(tmp_path / "cfg", terminals, worktree="name:missing")
    with pytest.raises(OrcaBridgeError, match="configured worktree selector 'name:missing'"):
        configured.bridge.send_prompt("Hello")


def test_bridge_discards_terminal_that_orca_did_not_bind_to_a_worktree(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals(create_worktree_id="")
    h = _BridgeHarness(tmp_path, terminals)
    with pytest.raises(OrcaBridgeError, match="orca_bridge_worktree"):
        h.bridge.send_prompt("Hello")
    assert len(terminals.close_calls) == 1
    assert _flag(terminals.close_calls[0], "--terminal") == HANDLE_A
    assert h.run_creates == []


def test_terminal_gone_error_classifier_is_precise() -> None:
    from hushfin.orca.bridge import _is_stale_run_error, _is_terminal_gone_error

    def _e(code: str | None, msg: str | None) -> OrcaBridgeError:
        return OrcaBridgeError("x", error_code=code, error_message=msg)

    assert _is_terminal_gone_error(_e("stable_pane_required", "anything"))
    assert _is_terminal_gone_error(_e("terminal_not_found", "x"))
    assert _is_terminal_gone_error(_e("terminal_handle_stale", "terminal_handle_stale"))
    assert _is_terminal_gone_error(_e("error", "The terminal handle is no longer valid"))
    assert _is_terminal_gone_error(_e("x", "coordinator has no stable pane identity"))
    # Not terminal-gone: missing identity, run errors, transport/parse failures, plain errors.
    assert not _is_terminal_gone_error(_e("no_active_sender_terminal", "Could not determine"))
    assert not _is_terminal_gone_error(_e("RUN_NOT_FOUND", "Run run_1 does not exist"))
    assert not _is_terminal_gone_error(_e("INTERNAL_ERROR", "upstream"))
    assert not _is_terminal_gone_error(_e(None, None))
    assert not _is_terminal_gone_error(OrcaBridgeError("Failed executing Orca bridge command"))
    # And a terminal-gone envelope is never mistaken for a stale Run.
    assert not _is_stale_run_error(_e("stable_pane_required", "no stable pane identity"))


# ---------------------------------------------------------------------------
# 4. Reply selection against the real observed `orchestration reply` shape
# ---------------------------------------------------------------------------

OWN_HANDLE = "term_bd27309b-0000-4000-8000-00000000cafe"
NEXUS_SESSION = "orca_session_id:7f3c2a10-5b6d-4e8f-9a1b-2c3d4e5f6a7b"


def _msg(
    msg_id: str,
    msg_type: str,
    sender: str,
    subject: str,
    body: str,
) -> dict[str, object]:
    return {
        "id": msg_id,
        "type": msg_type,
        "from": sender,
        "subject": subject,
        "body": body,
        "priority": "normal",
        "payload": {},
    }


def _observed_batch() -> list[dict[str, object]]:
    """Real shape: NEXUS answered via `orchestration reply` => type status, session-id sender."""
    return [
        _msg("m1", "worker_done", "worker:codex", "Finished", "Worker finished noise."),
        _msg("m2", "question", OWN_HANDLE, "Hushfin voice prompt", "Our own outgoing prompt."),
        _msg("m3", "escalation", "worker:claude", "Blocked", "Escalation noise."),
        _msg(
            "msg_79b98936b024",
            "status",
            NEXUS_SESSION,
            REPLY_SUBJECT,
            "NEXUS is waiting on two review items.",
        ),
        _msg("m5", "worker_done", "worker:codex", "Finished again", "Late worker noise."),
        _msg("m6", "question", OWN_HANDLE, "Hushfin voice prompt", "Our own later prompt."),
    ]


def test_extract_reply_accepts_observed_status_reply_from_session_id_sender() -> None:
    result = {"messages": _observed_batch()}
    selected = _extract_reply_from_check_result(
        result, bot_name="NEXUS", own_handle=OWN_HANDLE, nonce=NONCE
    )
    assert selected == "NEXUS is waiting on two review items."

    # A lone observed reply (exact check --json shape) is also accepted.
    lone = {"messages": [_observed_batch()[3]]}
    assert _extract_reply_from_check_result(
        lone, bot_name="NEXUS", own_handle=OWN_HANDLE, nonce=NONCE
    ) == ("NEXUS is waiting on two review items.")


def test_extract_reply_excludes_own_terminal_messages() -> None:
    own_only = {"messages": [_msg("o1", "status", OWN_HANDLE, REPLY_SUBJECT, "Echo.")]}
    assert _extract_reply_from_check_result(own_only, own_handle=OWN_HANDLE, nonce=NONCE) is None
    # Without knowing our handle the same message would be a candidate.
    assert _extract_reply_from_check_result(own_only, nonce=NONCE) == "Echo."

    noise_and_own = {"messages": _observed_batch()[:3] + _observed_batch()[4:]}
    assert (
        _extract_reply_from_check_result(
            noise_and_own, bot_name="NEXUS", own_handle=OWN_HANDLE, nonce=NONCE
        )
        is None
    )


def test_extract_reply_requires_re_prefix_and_the_exact_nonce_and_has_no_fallback() -> None:
    def _pick(*messages: dict[str, object], nonce: str = NONCE) -> str | None:
        return _extract_reply_from_check_result(
            {"messages": list(messages)}, bot_name="NEXUS", own_handle=OWN_HANDLE, nonce=nonce
        )

    answer = _msg("a", "status", NEXUS_SESSION, f"re: hushfin VOICE prompt [{NONCE}]", "Answer.")
    assert _pick(answer) == "Answer."  # `Re:` and the subject text are case-insensitive

    # Newer messages that are NOT answers to this prompt never win over the answer.
    wrong = [
        _msg("b", "status", "worker:other", "Unrelated status", "Newer unrelated status."),
        _msg("c", "handoff", "bot:NEXUS", "Heads up", "Newer bot handoff."),
        _msg("d", "status", NEXUS_SESSION, "Re: Hushfin voice prompt", "Re: but no nonce."),
        _msg("e", "status", NEXUS_SESSION, "Re: Hushfin voice prompt [deadbeef]", "Other nonce."),
        _msg("f", "status", NEXUS_SESSION, f"Hushfin voice prompt [{NONCE}]", "No Re: prefix."),
        _msg("g", "status", NEXUS_SESSION, f"Fwd: Re: Hushfin voice prompt [{NONCE}]", "Fwd."),
    ]
    assert _pick(answer, *wrong) == "Answer."
    # ... and with only wrong messages there is NO fallback: the result is None (=> timeout).
    assert _pick(*wrong) is None
    assert _pick(answer, nonce="ffffffff") is None
    assert _pick(answer, nonce="") is None

    # Lifecycle messages are ignored even if they carry the nonce.
    for noise_type in ("worker_done", "escalation"):
        assert _pick(_msg("n", noise_type, "worker:x", REPLY_SUBJECT, "Noise.")) is None

    # Newest nonce-matching answer wins; the bot name is only a tie-breaker between matches.
    older = _msg("h", "status", "bot:NEXUS", REPLY_SUBJECT, "Older bot answer.")
    newer = _msg("i", "status", NEXUS_SESSION, REPLY_SUBJECT, "Newer session answer.")
    assert _extract_reply_from_check_result(
        {"messages": [older, newer]}, own_handle=OWN_HANDLE, nonce=NONCE
    ) == "Newer session answer."
    assert _pick(older, newer) == "Older bot answer."
    assert _pick(newer) == "Newer session answer."  # bot name is never required

    # `Re:` alone, or our subject without `Re:`, is not a reply subject.
    assert not _is_reply_subject("Re: something else")
    assert not _is_reply_subject("Hushfin voice prompt")
    assert _is_reply_subject("  RE: Hushfin voice prompt ")


def test_bridge_end_to_end_with_observed_status_reply_caps_and_redacts(tmp_path: Path) -> None:
    reply_secret = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    long_body = (
        " ".join(f"Sentence {i} reports that item {i} is fine." for i in range(1, 60))
        + f" Token {reply_secret} stays hidden."
    )
    terminals = FakeOrcaTerminals(existing=[_terminal_entry(OWN_HANDLE)])
    h = _BridgeHarness(tmp_path, terminals)
    batch = _observed_batch()
    batch[3] = _msg(
        "msg_79b98936b024", "status", NEXUS_SESSION, REPLY_SUBJECT, long_body
    )
    h.check_payload = {"ok": True, "result": {"messages": batch}}

    reply = h.bridge.send_prompt("What is NEXUS waiting on?")

    assert reply.run_id == "run_1"
    assert _flag(h.checks[0], "--terminal") == OWN_HANDLE
    assert reply_secret not in reply.raw_reply
    assert reply.redacted is True
    assert "Sentence 59" in reply.raw_reply
    assert len(reply.spoken_text) <= MAX_SPOKEN_CHARS
    assert "Worker finished noise" not in reply.raw_reply
    assert "Our own" not in reply.raw_reply
    assert reply.spoken_text.endswith("Details are in the chat.")


# ---------------------------------------------------------------------------
# 5. Mailbox hardening: drain before send, seen-id set, no off-by-one replies
# ---------------------------------------------------------------------------


def _reply(msg_id: str, body: str) -> dict[str, object]:
    """Exact observed shape of a NEXUS answer (`orchestration reply` => type status)."""
    return _msg(msg_id, "status", NEXUS_SESSION, REPLY_SUBJECT, body)


def _wait_result(*messages: dict[str, object]) -> dict[str, object]:
    return {"ok": True, "result": {"messages": list(messages)}}


def test_bridge_drains_mailbox_before_send_and_never_speaks_stale_reply(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals(existing=[_terminal_entry(OWN_HANDLE)])
    h = _BridgeHarness(tmp_path, terminals)
    h.mailbox_batches = [[_reply("msg_stale0001", "STALE answer to an earlier prompt.")]]
    h.wait_queue = [_wait_result(_reply("msg_fresh0001", "Fresh answer."))]

    reply = h.bridge.send_prompt("What is NEXUS waiting on?")

    assert reply.raw_reply == "Fresh answer."
    assert "STALE" not in reply.spoken_text
    # Drain (non-blocking, never --wait, bound to our terminal and Run) strictly precedes send.
    assert h.events.index("drain") < h.events.index("send") < h.events.index("wait")
    drain_cmd = h.drains[0]
    assert drain_cmd[1:3] == ["orchestration", "check"]
    assert _flag(drain_cmd, "--terminal") == OWN_HANDLE
    assert _flag(drain_cmd, "--run") == "run_1"
    assert "--wait" not in drain_cmd and "--json" in drain_cmd


def test_bridge_drain_consumes_every_waiting_batch_until_empty(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    h.mailbox_batches = [
        [_reply("msg_s1", "stale one"), _reply("msg_s2", "stale two")],
        [_reply("msg_s3", "stale three")],
    ]
    h.wait_queue = [_wait_result(_reply("msg_new", "The real answer."))]
    reply = h.bridge.send_prompt("Hello")
    assert reply.raw_reply == "The real answer."
    assert len(h.drains) == 3  # two non-empty batches + the empty one that ends the drain
    assert h.mailbox_batches == []


def test_bridge_two_prompts_in_a_row_are_not_shifted_by_a_stray_extra_reply(
    tmp_path: Path,
) -> None:
    """Off-by-one regression from the live test: a stray extra reply shifted every later answer."""
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    # Prompt 1 is answered, then NEXUS also leaves a stray duplicate reply in the mailbox.
    h.wait_queue = [_wait_result(_reply("msg_a1", "Answer one."))]
    first = h.bridge.send_prompt("First question")
    assert first.raw_reply == "Answer one."
    h.mailbox_batches = [[_reply("msg_a1_stray", "Answer one, again.")]]

    # Prompt 2 must be answered by ITS reply, not by the stray leftover of prompt 1.
    h.wait_queue = [_wait_result(_reply("msg_a2", "Answer two."))]
    second = h.bridge.send_prompt("Second question")
    assert second.raw_reply == "Answer two."

    h.wait_queue = [_wait_result(_reply("msg_a3", "Answer three."))]
    third = h.bridge.send_prompt("Third question")
    assert third.raw_reply == "Answer three."
    assert h.drains and all("--wait" not in c for c in h.drains)


def test_bridge_never_speaks_an_already_seen_id_even_when_the_drain_is_unavailable(
    tmp_path: Path,
) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    h.wait_queue = [_wait_result(_reply("msg_b1", "Answer one."))]
    assert h.bridge.send_prompt("One").raw_reply == "Answer one."

    # The drain command now fails; the redelivered old id plus a new one arrive in one batch.
    original_runner = h._runner

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["orchestration", "check"]:
            return _err(cmd, "internal_error", "boom")
        return original_runner(cmd, timeout)

    h.bridge._runner = FakeOrcaTerminals().wrap(_runner)  # type: ignore[assignment]
    h.wait_queue = [
        _wait_result(_reply("msg_b1", "Answer one."), _reply("msg_b2", "Answer two."))
    ]
    reply = h.bridge.send_prompt("Two")
    assert reply.raw_reply == "Answer two."


def test_bridge_waits_on_when_a_batch_only_holds_seen_or_noise_messages(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    h.wait_queue = [_wait_result(_reply("msg_c1", "Answer one."))]
    h.bridge.send_prompt("One")

    h.wait_queue = [
        _wait_result(_reply("msg_c1", "Answer one.")),  # already delivered: skipped
        _wait_result(_msg("n1", "worker_done", "worker:x", "Done", "Noise.")),  # lifecycle noise
        _wait_result(_reply("msg_c2", "Answer two.")),
    ]
    reply = h.bridge.send_prompt("Two")
    assert reply.raw_reply == "Answer two."
    assert len([e for e in h.events if e == "wait"]) == 4  # 1 for prompt one + 3 for prompt two


def test_bridge_times_out_instead_of_speaking_only_stale_messages(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals(), reply_timeout_s=1.0)
    h.mailbox_batches = [[_reply("msg_d0", "Stale.")]]
    h.wait_queue = [_wait_result(_reply("msg_d0", "Stale."))]
    h.check_payload = _wait_result()  # nothing else ever arrives
    with pytest.raises(OrcaBridgeTimeoutError, match="No reply message"):
        h.bridge.send_prompt("Hello?")


def test_bridge_drain_failure_is_non_fatal_and_send_still_happens(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    original_runner = h._runner

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["orchestration", "check"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        return original_runner(cmd, timeout)

    h.bridge._runner = FakeOrcaTerminals().wrap(_runner)  # type: ignore[assignment]
    reply = h.bridge.send_prompt("Hello")
    assert reply.raw_reply == "All good."
    assert len(h.sends) == 1


def test_seen_message_id_set_is_bounded_and_evicts_oldest(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    bridge = h.bridge
    bridge._remember_message_ids([f"msg_{i}" for i in range(SEEN_MESSAGE_ID_LIMIT + 100)])
    seen = bridge._seen_ids_snapshot()
    assert len(seen) == SEEN_MESSAGE_ID_LIMIT
    assert "msg_0" not in seen and "msg_99" not in seen
    assert f"msg_{SEEN_MESSAGE_ID_LIMIT + 99}" in seen


def test_extract_reply_ignores_seen_ids_and_message_ids_are_collected() -> None:
    batch = {"messages": [_reply("msg_old", "Old answer."), _reply("msg_new", "New answer.")]}
    assert extract_message_ids(batch) == ["msg_old", "msg_new"]
    assert (
        _extract_reply_from_check_result(
            batch, own_handle=OWN_HANDLE, ignore_ids={"msg_new"}, nonce=NONCE
        )
        == "Old answer."
    )
    assert (
        _extract_reply_from_check_result(
            batch, own_handle=OWN_HANDLE, ignore_ids={"msg_old", "msg_new"}, nonce=NONCE
        )
        is None
    )
    # Real `Delivery` envelope shape (single message, no top-level `messages`).
    delivery = {"Delivery": {"id": "del_1", "messages": [_reply("msg_x", "Via delivery.")]}}
    assert extract_message_ids(delivery) == ["msg_x"]
    assert (
        _extract_reply_from_check_result(delivery, ignore_ids={"msg_x"}, nonce=NONCE) is None
    )
    assert _extract_reply_from_check_result(delivery, nonce=NONCE) == "Via delivery."


# ---------------------------------------------------------------------------
# 6. Per-prompt nonce: only `Re: <this prompt's subject>` is the answer
# ---------------------------------------------------------------------------

STRAY_NONCE = "deadbeef"


def _stray(msg_id: str, body: str, nonce: str = STRAY_NONCE) -> dict[str, object]:
    """A late reply to some EARLIER prompt (subject carries that prompt's nonce)."""
    return _msg(msg_id, "status", NEXUS_SESSION, f"Re: Hushfin voice prompt [{nonce}]", body)


def test_every_prompt_is_sent_with_a_unique_nonce_subject(tmp_path: Path) -> None:
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    for i in range(3):
        h.bridge.send_prompt(f"Question {i}")
    subjects = [_flag(c, "--subject") for c in h.sends]
    assert len(set(subjects)) == 3
    assert all(re.fullmatch(r"Hushfin voice prompt \[[0-9a-f]{8}\]", sub) for sub in subjects)
    assert all(sub.startswith(BRIDGE_PROMPT_SUBJECT) for sub in subjects)
    assert h.nonces == [sub[-9:-1] for sub in subjects]


def test_stray_reply_arriving_after_the_drain_in_the_same_wait_batch_is_ignored(
    tmp_path: Path,
) -> None:
    """(a) A stray reply of prompt N must not be spoken for prompt N+1."""
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    h.wait_queue = [_wait_result(_reply("msg_n1", "Answer to prompt N."))]
    assert h.bridge.send_prompt("Prompt N").raw_reply == "Answer to prompt N."

    # Prompt N+1: one stray (from N) is already in the mailbox and gets drained ...
    h.mailbox_batches = [[_stray("msg_stray_pre", "Stray from N, before the drain.")]]
    # ... another one lands AFTER the drain, inside the same `check --wait` batch as the real
    # answer, and is even the newest message of that batch.
    h.wait_queue = [
        _wait_result(
            _reply("msg_n2", "Answer to prompt N+1."),
            _stray("msg_stray_late", "Stray from N, after the drain."),
        )
    ]
    second = h.bridge.send_prompt("Prompt N+1")
    assert second.raw_reply == "Answer to prompt N+1."
    assert "Stray" not in second.spoken_text

    # Only strays arrive in a batch: they are consumed but never spoken; the real answer follows.
    h.wait_queue = [
        _wait_result(_stray("msg_stray_a", "Late duplicate one.")),
        _wait_result(_stray("msg_stray_b", "Late duplicate two.", nonce="cafef00d")),
        _wait_result(_reply("msg_n3", "Answer to prompt N+2.")),
    ]
    third = h.bridge.send_prompt("Prompt N+2")
    assert third.raw_reply == "Answer to prompt N+2."


def test_reply_without_or_with_another_nonce_is_never_spoken_and_times_out(
    tmp_path: Path,
) -> None:
    """(b) A missing reply ends in the normal timeout error, never in a wrong spoken answer."""
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals(), reply_timeout_s=1.0)
    h.check_payload = _wait_result()
    h.wait_queue = [
        _wait_result(_msg("w1", "status", NEXUS_SESSION, "Re: Hushfin voice prompt", "No nonce.")),
        _wait_result(_stray("w2", "Another nonce.")),
        _wait_result(_msg("w3", "status", NEXUS_SESSION, "Something else", "Unrelated status.")),
        _wait_result(_msg("w4", "reply", "bot:NEXUS", "Topic", "Newest bot handoff-ish.")),
        _wait_result(
            _msg("w5", "status", NEXUS_SESSION, f"Hushfin voice prompt [{NONCE}]", "No Re:.")
        ),
    ]
    with pytest.raises(OrcaBridgeTimeoutError, match="No reply message"):
        h.bridge.send_prompt("Hello?")
    assert h.wait_queue == [], "every non-matching batch was consumed and re-waited on"


def test_two_prompts_in_a_row_use_different_nonces_and_never_cross_answers(
    tmp_path: Path,
) -> None:
    """(c) Prompt 2's reply (with prompt 1's nonce attached to a leftover) cannot be mixed up."""
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    h.wait_queue = [_wait_result(_reply("msg_r1", "Answer one."))]
    first = h.bridge.send_prompt("First")
    first_nonce = h.nonces[-1]
    assert first.raw_reply == "Answer one."

    # A duplicate reply to prompt 1 (carrying prompt 1's REAL nonce) shows up during prompt 2.
    stray_for_first = _stray("msg_r1_dup", "Answer one, again.", nonce=first_nonce)
    h.wait_queue = [_wait_result(stray_for_first, _reply("msg_r2", "Answer two."))]
    second = h.bridge.send_prompt("Second")
    second_nonce = h.nonces[-1]
    assert second.raw_reply == "Answer two."
    assert first_nonce != second_nonce

    h.wait_queue = [_wait_result(_reply("msg_r3", "Answer three."))]
    assert h.bridge.send_prompt("Third").raw_reply == "Answer three."
    assert len({*h.nonces}) == 3


def test_resend_after_rejected_identity_keeps_the_same_nonce(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)
    h.bridge.send_prompt("Prime")
    terminals.terminals.clear()
    gone_once = [True]

    def _send_hook(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        if _flag(cmd, "--from") == HANDLE_A and gone_once:
            gone_once.clear()
            return _err(cmd, "stable_pane_required", "no stable pane identity")
        return None

    h.send_hook = _send_hook
    reply = h.bridge.send_prompt("After terminal closed")
    assert reply.raw_reply == "All good."
    assert h.nonces[-1] == h.nonces[-2]  # the retry of the same prompt stays correlated
    assert _flag(h.sends[-1], "--subject") == _flag(h.sends[-2], "--subject")


def test_audit_logs_the_nonce_and_nothing_more_about_correlation(tmp_path: Path) -> None:
    terminals = FakeOrcaTerminals()
    h = _BridgeHarness(tmp_path, terminals)
    audit = AuditLogger(tmp_path / "audit", redactor=HushfinRedactor(force_fallback=True))
    h.bridge._audit = audit
    h.bridge.send_prompt("Hello")
    events = [
        json.loads(line)
        for line in audit.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = events[-1]["payload"]
    assert payload["nonce"] == h.nonces[-1]
    assert "subject" not in payload


def test_is_reply_to_prompt_enforces_exact_subject_contract_and_rejects_near_matches(
    tmp_path: Path,
) -> None:
    """Only `Re: Hushfin voice prompt [<nonce>]` (case-insensitive, trimmed) matches."""
    valid_subjects = [
        f"Re: Hushfin voice prompt [{NONCE}]",
        f"re: hushfin VOICE prompt [{NONCE}]",
        f"  RE:   Hushfin voice prompt [{NONCE.upper()}]  ",
        f"Re:Hushfin voice prompt [{NONCE}]",
        f"\tre:\tHushfin voice prompt [{NONCE}]\n",
    ]
    for subj in valid_subjects:
        assert _is_reply_to_prompt(subj, NONCE), f"expected valid subject to match: {subj!r}"
        assert (
            _extract_reply_from_check_result(
                {"messages": [_msg("ok", "status", NEXUS_SESSION, subj, "Matched.")]},
                bot_name="NEXUS",
                own_handle=OWN_HANDLE,
                nonce=NONCE,
            )
            == "Matched."
        )

    near_matches = [
        f"Re: Unrelated topic [{NONCE}]",
        f"Re: commit {NONCE} failed",
        f"Re: {NONCE}",
        f"Re: Hushfin voice prompt {NONCE}",
        f"Re: Hushfin voice prompt ({NONCE})",
        f"Re: Hushfin voice prompt [[{NONCE}]]",
        f"Re: Hushfin voice prompt [{NONCE}ff]",
        f"Re: Hushfin voice prompt [ff{NONCE}]",
        f"Re: Hushfin voice prompt [{NONCE}] extra",
        f"Re: Re: Hushfin voice prompt [{NONCE}]",
        f"Re: Fwd: Hushfin voice prompt [{NONCE}]",
        f"Fwd: Re: Hushfin voice prompt [{NONCE}]",
        f"Re: Not Hushfin voice prompt [{NONCE}]",
        f"Re: Hushfin voice prompt[{NONCE}]",
        f"Re: Hushfin voice prompt [ {NONCE} ]",
        f"Hushfin voice prompt [{NONCE}]",
        "Re: Hushfin voice prompt []",
        "Re: Hushfin voice prompt",
        "Re: Hushfin voice prompt [deadbeef]",
    ]
    for subj in near_matches:
        assert not _is_reply_to_prompt(subj, NONCE), f"near-match must be rejected: {subj!r}"
    assert not _is_reply_to_prompt(REPLY_SUBJECT, "")
    assert not _is_reply_to_prompt(REPLY_SUBJECT, "   ")

    # None of the near-matches are selected by _extract_reply_from_check_result.
    near_batch = {
        "messages": [
            _msg(f"nm_{idx}", "status", NEXUS_SESSION, subj, f"Near-match {idx}")
            for idx, subj in enumerate(near_matches)
        ]
    }
    assert (
        _extract_reply_from_check_result(
            near_batch, bot_name="NEXUS", own_handle=OWN_HANDLE, nonce=NONCE
        )
        is None
    )

    # End-to-end: a mailbox containing only near-match subjects times out instead of speaking them.
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals(), reply_timeout_s=1.0)
    h.check_payload = _wait_result()
    h.wait_queue = [
        _wait_result(
            _msg("n1", "status", NEXUS_SESSION, f"Re: Unrelated topic [{NONCE}]", "Wrong 1."),
            _msg("n2", "status", NEXUS_SESSION, f"Re: Hushfin voice prompt {NONCE}", "Wrong 2."),
            _msg(
                "n3", "status", NEXUS_SESSION, f"Re: Hushfin voice prompt [{NONCE}ff]", "Wrong 3."
            ),
            _msg(
                "n4",
                "status",
                NEXUS_SESSION,
                f"Re: Re: Hushfin voice prompt [{NONCE}]",
                "Wrong 4.",
            ),
        )
    ]
    with pytest.raises(OrcaBridgeTimeoutError, match="No reply message"):
        h.bridge.send_prompt("Hello?")
    assert h.wait_queue == []


def test_bridge_on_prompt_sent_fires_after_accepted_send_and_before_reply_wait(
    tmp_path: Path,
) -> None:
    """`on_prompt_sent` fires strictly after send acceptance and before `check --wait` starts."""
    h = _BridgeHarness(tmp_path, FakeOrcaTerminals())
    wait_started = threading.Event()
    release_wait = threading.Event()
    sent_fired = threading.Event()

    orig_popen = h._popen

    def _blocking_popen(cmd: list[str]) -> subprocess.Popen[str]:
        h.events.append("wait_start")
        wait_started.set()
        release_wait.wait(timeout=5.0)
        return orig_popen(cmd)

    h.bridge._popen_factory = _blocking_popen

    def _on_sent() -> None:
        h.events.append("prompt_sent")
        sent_fired.set()

    replies: list[str] = []
    worker = threading.Thread(
        target=lambda: replies.append(
            h.bridge.send_prompt("Delayed reply question", on_prompt_sent=_on_sent).raw_reply
        ),
        daemon=True,
    )
    worker.start()

    # Callback MUST fire BEFORE `check --wait` finishes (not when send_prompt returns!).
    assert wait_started.wait(timeout=2.0)
    assert sent_fired.is_set() is True
    assert replies == [], "send_prompt must still be blocked waiting for the reply"
    assert h.events == ["drain", "send", "prompt_sent", "wait_start"]

    release_wait.set()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert replies == ["All good."]
    assert h.events.count("prompt_sent") == 1


def test_bridge_on_prompt_sent_handles_resend_failures_cancel_and_timeout(tmp_path: Path) -> None:
    # 1. Stale-run resend: callback fires ONCE only after the resend succeeds (before wait).
    h_stale = _BridgeHarness(tmp_path / "stale", FakeOrcaTerminals())
    h_stale.bridge.send_prompt("Prime cached run")
    h_stale.events.clear()
    attempts = 0

    def _fail_first_stale(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _err(cmd, "RUN_CLOSED", "run closed")
        return None

    h_stale.send_hook = _fail_first_stale
    h_stale.bridge.send_prompt(
        "Retry after stale run",
        on_prompt_sent=lambda: h_stale.events.append("prompt_sent"),
    )
    assert h_stale.events == ["drain", "send", "send", "prompt_sent", "wait"]

    # 2. Terminal-gone resend: callback fires ONCE only after the resend succeeds (before wait).
    h_term = _BridgeHarness(tmp_path / "term", FakeOrcaTerminals())
    h_term.bridge.send_prompt("Prime terminal")
    h_term.events.clear()
    term_attempts = 0

    def _fail_first_term(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        nonlocal term_attempts
        term_attempts += 1
        if term_attempts == 1:
            return _err(cmd, "terminal_not_found", "terminal handle closed")
        return None

    h_term.send_hook = _fail_first_term
    h_term.bridge.send_prompt(
        "Retry after terminal gone",
        on_prompt_sent=lambda: h_term.events.append("prompt_sent"),
    )
    assert h_term.events == ["drain", "send", "send", "prompt_sent", "wait"]

    # 3. Non-retryable send failure: callback MUST NOT fire.
    h_err = _BridgeHarness(tmp_path / "err", FakeOrcaTerminals())
    h_err.send_hook = lambda cmd: _err(cmd, "INTERNAL_ERROR", "upstream failed")
    fired_err: list[str] = []
    with pytest.raises(OrcaBridgeError, match="INTERNAL_ERROR"):
        h_err.bridge.send_prompt("Boom", on_prompt_sent=lambda: fired_err.append("sent"))
    assert fired_err == []

    # 4. Failed resend (second send also fails): callback MUST NOT fire.
    h_resend_fail = _BridgeHarness(tmp_path / "resend_fail", FakeOrcaTerminals())
    h_resend_fail.bridge.send_prompt("Prime")
    h_resend_fail.send_hook = lambda cmd: _err(cmd, "RUN_CLOSED", "still closed")
    fired_resend_fail: list[str] = []
    with pytest.raises(OrcaBridgeError, match="RUN_CLOSED"):
        h_resend_fail.bridge.send_prompt(
            "Both fail", on_prompt_sent=lambda: fired_resend_fail.append("sent")
        )
    assert fired_resend_fail == []

    # 5. Cancelled before resend: callback MUST NOT fire and second send does not execute.
    h_cancel = _BridgeHarness(tmp_path / "cancel", FakeOrcaTerminals())
    h_cancel.bridge.send_prompt("Prime")
    cancel_ev = threading.Event()
    sends_after_prime = 0

    def _fail_and_cancel(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
        nonlocal sends_after_prime
        sends_after_prime += 1
        cancel_ev.set()
        return _err(cmd, "RUN_CLOSED", "closed")

    h_cancel.send_hook = _fail_and_cancel
    fired_cancel: list[str] = []
    with pytest.raises(OrcaBridgeCancelledError):
        h_cancel.bridge.send_prompt(
            "Cancel on retry",
            cancel_event=cancel_ev,
            on_prompt_sent=lambda: fired_cancel.append("sent"),
        )
    assert sends_after_prime == 1
    assert fired_cancel == []

    # 6. Reply timeout after accepted send: callback fires ONCE before wait times out.
    h_timeout = _BridgeHarness(tmp_path / "timeout", FakeOrcaTerminals(), reply_timeout_s=1.0)
    h_timeout.check_payload = _wait_result()
    fired_timeout: list[str] = []
    with pytest.raises(OrcaBridgeTimeoutError):
        h_timeout.bridge.send_prompt(
            "No answer",
            on_prompt_sent=lambda: fired_timeout.append("sent"),
        )
    assert fired_timeout == ["sent"]
