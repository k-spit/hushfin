"""Tests for Wayland `wl-copy` clipboard adapter and opt-in Orca NEXUS voice prompt bridge."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hushfin.clipboard.wayland import (
    ClipboardError,
    WaylandClipboard,
)
from hushfin.orca.adapter import UnsafeOrcaBinaryError
from hushfin.orca.bridge import (
    MAX_SPEECH_CLEAN_INPUT_CHARS,
    MAX_SPOKEN_CHARS,
    OrcaBridgeCancelledError,
    OrcaBridgeDisabledError,
    OrcaBridgeError,
    OrcaBridgeTimeoutError,
    OrcaVoiceBridge,
    _extract_reply_from_check_result,
    cap_spoken_text,
    clean_for_speech,
    disabled_bridge_message,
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

    # Transcript must NEVER appear in argv; strictly UTF-8 bytes via stdin.
    assert cmd_args == ["/usr/bin/wl-copy"]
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
    assert wl_args == ["/usr/bin/wl-copy"]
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
    assert ok_res.notified is False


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

    def _mock_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        nonlocal run_creates, fail_second_send_once
        del timeout
        assert cmd[0] == str(fake_bin)
        if cmd[1:3] == ["orchestration", "run-create"]:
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
            assert "--type" in cmd and "question" in cmd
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
        raise AssertionError(f"Unexpected runner command: {cmd}")

    def _mock_popen(cmd: list[str]) -> subprocess.Popen[str]:
        assert cmd[1:3] == ["orchestration", "check"]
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
                    "messages": [{"body": reply_md}],
                }
            },
        }
        script = (
            "import json, sys\n"
            'sys.stderr.write(\'{"_keepalive": true}\\n\')\n'
            'sys.stdout.write(\'{"_keepalive": 1}\\n\')\n'
            'sys.stdout.write(\'{"_heartbeat": 2}\\n\')\n'
            f"sys.stdout.write({json.dumps(json.dumps(envelope) + chr(10))})\n"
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
        runner=_mock_runner,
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
        raise AssertionError(cmd)

    bridge = OrcaVoiceBridge(enabled=True, cli_path=str(fake_bin), runner=_runner)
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
        runner=_runner,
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
        reply_timeout_s=5.0,
        runner=_runner,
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
            "subject": "Earlier reply",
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
            "subject": "Newest reply",
            "body": "Newest NEXUS reply.",
            "priority": "normal",
            "payload": {},
        }
    )
    messages.append(
        {
            "id": "msg_52",
            "type": "status",
            "from": "bot:NEXUS",
            "subject": "Status ping",
            "body": "Bot status noise should be ignored.",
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
    selected = _extract_reply_from_check_result(envelope_result, bot_name="NEXUS")
    assert selected == "Newest NEXUS reply."

    # Case-insensitive `from_handle` matching also works.
    handle_result = {
        "messages": [
            {
                "id": "m1",
                "type": "reply",
                "from_handle": "bot:nexus",
                "subject": "Reply",
                "body": "Matched via from_handle.",
                "priority": "normal",
                "payload": {},
            }
        ]
    }
    assert _extract_reply_from_check_result(handle_result, bot_name="NEXUS") == (
        "Matched via from_handle."
    )

    # Fallback when no message matches bot sender: newest question/reply/handoff only.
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
    assert _extract_reply_from_check_result(
        {"messages": fallback_messages}, bot_name="NEXUS"
    ) == "Newest handoff."

    # Noise-only batch returns None (never speaks worker_done/escalation/status).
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
            "id": "n2",
            "type": "status",
            "from": "bot:NEXUS",
            "subject": "st",
            "body": "Running.",
            "priority": "low",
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
    assert _extract_reply_from_check_result({"messages": noise_only}, bot_name="NEXUS") is None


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
            "subject": "Re: Hushfin voice prompt",
            "body": long_reply,
            "priority": "normal",
            "payload": {},
        }
    )

    def _runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        del timeout
        if cmd[1:3] == ["orchestration", "run-create"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"ok": True, "result": {"run_id": "run_cap"}}), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"ok": True, "result": {"sent": True}}), stderr=""
        )

    def _popen(cmd: list[str]) -> subprocess.Popen[str]:
        del cmd
        payload = json.dumps({"ok": True, "result": {"messages": batch}})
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
        runner=_runner,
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
        raise AssertionError(f"Unexpected cmd: {cmd}")

    def _popen(cmd: list[str]) -> subprocess.Popen[str]:
        del cmd
        payload = json.dumps(
            {
                "ok": True,
                "result": {
                    "messages": [
                        {
                            "id": "m1",
                            "type": "reply",
                            "from": "bot:NEXUS",
                            "subject": "ok",
                            "body": "All good.",
                            "priority": "normal",
                            "payload": {},
                        }
                    ]
                },
            }
        )
        return subprocess.Popen(
            [sys.executable, "-c", f"print({payload!r})"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    bridge = OrcaVoiceBridge(
        enabled=True,
        cli_path=str(fake_bin),
        runner=_runner,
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
