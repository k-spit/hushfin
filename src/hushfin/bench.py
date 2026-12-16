"""Reproducible, non-destructive Milestone 1 benchmark suite."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import platform
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hushfin import __version__
from hushfin.audio.pipewire import PipeWireAudioIO
from hushfin.config import HushfinConfig
from hushfin.control.socket import ControlSocketServer, send_control_command
from hushfin.interfaces import AudioIO, OrcaReadAdapter, Redactor
from hushfin.orca.adapter import OrcaCliReadAdapter
from hushfin.security.redaction import HushfinRedactor
from hushfin.voice.tts import SynthToneTts


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile on a non-empty sequence of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def summarize_samples(
    samples_ms: Sequence[float],
    *,
    target_p50_ms: float | None = None,
    target_p95_ms: float | None = None,
) -> dict[str, Any]:
    """Summarize latency samples in milliseconds with p50/p95 and target checks."""
    if not samples_ms:
        return {
            "n": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
            "target_p50_ms": target_p50_ms,
            "target_p95_ms": target_p95_ms,
            "passed": False,
        }
    p50 = percentile(samples_ms, 50.0)
    p95 = percentile(samples_ms, 95.0)
    mean = sum(samples_ms) / len(samples_ms)
    passed = True
    if target_p50_ms is not None and p50 > target_p50_ms:
        passed = False
    if target_p95_ms is not None and p95 > target_p95_ms:
        passed = False
    return {
        "n": len(samples_ms),
        "min_ms": round(min(samples_ms), 3),
        "mean_ms": round(mean, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(max(samples_ms), 3),
        "target_p50_ms": target_p50_ms,
        "target_p95_ms": target_p95_ms,
        "passed": passed,
    }


def _git_short_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def _build_synthetic_redaction_sample() -> tuple[str, str]:
    """Construct a synthetic credential string at runtime (never as a literal secret)."""
    fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    sample = (
        f"Ask NEXUS to check CI logs with token {fake_gh} for project status "
        "and confirm build health."
    )
    return sample, fake_gh


def benchmark_barge_in_flush(
    audio: AudioIO,
    *,
    runs: int = 20,
) -> dict[str, Any]:
    """Measure Unix socket STOP + SynthToneTts playback flush latency against target output node."""
    tts = SynthToneTts(
        sample_rate=24000,
        frequency_hz=440.0,
        amplitude=0.02,
        duration_ms=2500.0,
        chunk_ms=20.0,
    )
    end_to_end_samples: list[float] = []
    flush_only_samples: list[float] = []
    cancel_ev = threading.Event()
    playback_errors: list[str] = []

    def _on_stop() -> float:
        cancel_ev.set()
        return audio.flush()

    bench_tmp_base = "/tmp" if os.access("/tmp", os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=bench_tmp_base, prefix="hf-b-") as tmpdir:
        sock_path = Path(tmpdir) / "c.sock"
        with ControlSocketServer(
            sock_path,
            on_stop=_on_stop,
            install_sigusr1=False,
        ):
            for _ in range(runs):
                cancel_ev.clear()
                started = threading.Event()

                def _play(ready: threading.Event = started) -> None:
                    try:
                        ready.set()
                        audio.play_stream(
                            tts.synthesize_stream("benchmark tone", cancel_event=cancel_ev),
                            cancel_event=cancel_ev,
                        )
                    except Exception as exc:  # pragma: no cover - defensive capture
                        playback_errors.append(str(exc))

                player = threading.Thread(target=_play, daemon=True)
                player.start()
                started.wait(timeout=1.0)
                # Allow pw-play to initialize and begin consuming frames before STOP.
                time.sleep(0.06)

                t0 = time.perf_counter()
                resp = send_control_command(sock_path, "STOP")
                player.join(timeout=1.0)
                e2e_ms = (time.perf_counter() - t0) * 1000.0

                if not resp.ok:
                    playback_errors.append(f"STOP returned ok=false: {resp.detail}")
                end_to_end_samples.append(e2e_ms)
                if resp.flush_latency_ms is not None:
                    flush_only_samples.append(resp.flush_latency_ms)

    summary = summarize_samples(
        end_to_end_samples,
        target_p50_ms=30.0,
        target_p95_ms=50.0,
    )
    summary["server_flush_only"] = summarize_samples(
        flush_only_samples,
        target_p50_ms=30.0,
        target_p95_ms=50.0,
    )
    summary["errors"] = playback_errors
    summary["passed"] = bool(summary["passed"]) and not playback_errors
    return summary


def benchmark_orca_readonly(
    orca: OrcaReadAdapter,
    *,
    runs: int = 20,
) -> dict[str, Any]:
    """Measure read-only Orca CLI status query latency (strictly read-only)."""
    item_and_agent_samples: list[float] = []
    full_snapshot_samples: list[float] = []
    errors: list[str] = []

    for _ in range(runs):
        if isinstance(orca, OrcaCliReadAdapter):
            t0 = time.perf_counter()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f_items = pool.submit(orca.list_items)
                    f_agents = pool.submit(orca.list_agents)
                    f_items.result()
                    f_agents.result()
                item_and_agent_samples.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(str(exc))

        snap = orca.fetch_status_snapshot()
        full_snapshot_samples.append(snap.query_latency_ms)
        if not snap.ok:
            errors.extend(snap.errors)

    primary_samples = item_and_agent_samples if item_and_agent_samples else full_snapshot_samples
    summary = summarize_samples(
        primary_samples,
        target_p50_ms=200.0,
        target_p95_ms=400.0,
    )
    summary["full_4_call_snapshot"] = summarize_samples(full_snapshot_samples)
    summary["errors"] = list(dict.fromkeys(errors))
    summary["passed"] = bool(summary["passed"]) and not errors
    return summary


def benchmark_redaction(
    redactor: Redactor,
    *,
    runs: int = 20,
) -> dict[str, Any]:
    """Measure `HushfinRedactor` latency and assert synthetic credentials are redacted."""
    sample, synthetic_secret = _build_synthetic_redaction_sample()
    samples_ms: list[float] = []
    all_redacted = True

    # Warm once so rule compilation is separated from steady-state measurements.
    t_cold = time.perf_counter()
    warm_res = redactor.redact_text(sample)
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    if not warm_res.redacted or synthetic_secret in warm_res.text:
        all_redacted = False

    for _ in range(runs):
        t0 = time.perf_counter()
        res = redactor.redact_text(sample)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
        if not res.redacted or synthetic_secret in res.text:
            all_redacted = False

    summary = summarize_samples(
        samples_ms,
        target_p50_ms=5.0,
        target_p95_ms=15.0,
    )
    summary["backend"] = redactor.backend
    summary["cold_first_call_ms"] = round(cold_ms, 3)
    summary["all_synthetic_secrets_redacted"] = all_redacted
    summary["passed"] = bool(summary["passed"]) and all_redacted
    return summary


def run_m1_benchmarks(
    config: HushfinConfig,
    *,
    runs: int = 20,
    audio: AudioIO | None = None,
    orca: OrcaReadAdapter | None = None,
    redactor: Redactor | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Milestone 1 non-destructive benchmarks and optionally save JSON report."""
    active_redactor: Redactor = (
        redactor
        if redactor is not None
        else HushfinRedactor(exclude_projects=config.exclude_projects)
    )
    active_audio: AudioIO = (
        audio
        if audio is not None
        else PipeWireAudioIO(
            input_pattern=config.input_node_pattern,
            output_pattern=config.output_node_pattern,
            keep_audio=config.keep_audio,
        )
    )
    active_orca: OrcaReadAdapter = (
        orca
        if orca is not None
        else OrcaCliReadAdapter(
            cli_path=config.orca_cli_path,
            bot_name=config.orca_bot_name,
            redactor=active_redactor,
        )
    )

    health = active_audio.check_health()
    barge_in_result = benchmark_barge_in_flush(active_audio, runs=runs)
    orca_result = benchmark_orca_readonly(active_orca, runs=runs)
    redaction_result = benchmark_redaction(active_redactor, runs=runs)

    report: dict[str, Any] = {
        "milestone": "m1",
        "hushfin_version": __version__,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_short_sha(),
        "runs": runs,
        "environment": {
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count() or 0,
            "input_node_pattern": config.input_node_pattern,
            "output_node_pattern": config.output_node_pattern,
            "input_node_matched": health.input_device is not None,
            "input_node_muted": (
                health.input_device.mute if health.input_device is not None else None
            ),
            "output_node_matched": health.output_device is not None,
            "output_node_muted": (
                health.output_device.mute if health.output_device is not None else None
            ),
            "redaction_backend": active_redactor.backend,
        },
        "benchmarks": {
            "barge_in_stop_flush": barge_in_result,
            "orca_readonly_query": orca_result,
            "redaction": redaction_result,
        },
        "notes": [
            "Non-destructive Milestone 1 benchmark suite.",
            "Audio playback targeted matched output node only without modifying PipeWire defaults.",
            "Microphone mute state was intentionally left untouched by policy.",
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
