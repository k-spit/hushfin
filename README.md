# Hushfin — Voice & Wayland Companion for Orca NEXUS

> **Status:** **Milestone 1 (`v0.1.0a2`) implemented** — stdlib-only core package, fail-closed PipeWire H570e targeting, `< 30 ms` local barge-in / emergency stop, strictly read-only `orca-ide` adapter, `mcp-cordon` redaction, native German status/reply phrasing, optional CPU-only `Kartoffel-TinyVoca-v0.1` German TTS, and verified local benchmark harness (MIT open-source). Interactive spoken H570e microphone capture remains pending owner manual unmute and live speech check (H570e input is intentionally left untouched by safety policy).

**Hushfin** is a native, voice-controlled interface and GNOME Wayland perception/desktop-control companion that extends our existing **Orca** (`v1.4.308`) and **NEXUS** orchestration stack on Ubuntu `24.04.5 LTS`.

Hushfin does **not** replace Orca or invent a second orchestrator. Voice requests route cleanly through structured `orca-ide` JSON APIs to **NEXUS** (reasoning, repo/worktree management, worker delegation, items, and automations), while desktop observation and actuation pair Orca's native Linux AT-SPI provider (`orca-computer-use-linux`) with a thin GNOME Wayland portal helper (`hushfin-wayland`).

---

## Core Design Goals

1. **Extend Orca, don't replace it:** NEXUS stays the single orchestration authority across projects, Git worktrees, Codex/OpenCode/Antigravity workers, and scheduled automations.
2. **Wayland-native on Ubuntu GNOME:** Built explicitly for `XDG_SESSION_TYPE=wayland` (`ubuntu:GNOME`), PipeWire `1.0.5`, `ScreenCast` v5, `RemoteDesktop` v2 (`libei1`), AT-SPI, and ultrawide (`5120×1440`) coordinates—without switching to X11.
3. **Speech interruption ≠ task cancellation:** Barge-in stops local TTS playback immediately without aborting running NEXUS engineering agents unless explicitly commanded.
4. **Swappable backends everywhere:** Modular interfaces for Audio I/O, STT, TTS, Real-time Multimodal Voice, Orca Relay, Desktop Perception, Desktop Actuation, and Safety Policy.
5. **Security by construction:** Push-to-Talk default, hardware-isolated headset routing, GNOME-46-safe emergency stop (`< 50 ms` local abort), single-owner desktop lock, human confirmation gates unreachable by LLMs/MCP, and secret/path redaction via `mcp-cordon`.

---

## High-Level Architecture

```mermaid
flowchart LR
  Mic["Logitech H570e Mic (PipeWire Node)"] --> Audio["Audio & Turn Engine (PTT / VAD / Barge-in)"]
  Audio --> Voice["Swappable Voice Stack (Local STT/TTS or Live API)"]
  Voice --> Relay["Hushfin Orca-NEXUS Adapter (orca-ide --json)"]
  Relay --> NEXUS["NEXUS Home Chat & Orca Workers"]
  NEXUS --> Layer1["Layer 1: orca-ide computer (AT-SPI Actions)"]
  NEXUS --> Layer2["Layer 2: hushfin-wayland (Portal ScreenCast + RemoteDesktop)"]
  Layer1 --> Gate["Safety Gate, Desktop Lock & mcp-cordon Redaction"]
  Layer2 --> Gate
  Audio --> Spk["Logitech H570e Output (Isolated Sink)"]
```

---

## Verified Host Baseline (2026-12-16)

| Component | Verified Value |
|---|---|
| OS & Kernel | Ubuntu `24.04.5 LTS` (`Linux 7.0.0-44-generic x86_64`) |
| Desktop & Display | `ubuntu:GNOME` on Wayland (`wayland-0`), `Dell U4919DW` (`HDMI-1`, `5120×1440@60Hz`, scale `1.0`) |
| Desktop Portals | `xdg-desktop-portal 1.18.4` / `gnome 46.2`: `ScreenCast v5`, `RemoteDesktop v2`, `Screenshot v2`, `InputCapture v1`, `libei1 1.2.1` (**no** `GlobalShortcuts`) |
| Audio Stack | PipeWire `1.0.5` + WirePlumber `0.4.17` |
| Initial Headset | `Logitech H570e Stereo` (`046d:0a56`, sink `33`, source `50` currently muted) |
| Studio Audio Interface | `Focusrite Scarlett Solo 3rd Gen.` (`1235:8211`, default sink `51`; RØDE NT2-A optional in Phase 4) |
| Local Compute | `AMD Ryzen 7 5700X3D` (8C/16T), `62 GiB` RAM, `Radeon RX 6800/6800 XT` + `GeForce GTX 1070`, `rustc 1.86.0`, `python 3.12.3`, `node v24.15.0` |
| Remote Inference | Remote GPU server (RTX 3090 via loopback tunnel `http://127.0.0.1:18188/v1`) serving `qwen4-35b-a3b` (`n_ctx=65536`, text-only) |
| Orchestrator | Orca IDE `1.4.308` (`orca-ide`, `orca-computer-use-linux 1.0.0`) + NEXUS Home Chat |

---

## Installation & Quickstart (`v0.1.0a2`)

Hushfin targets **Python 3.12+** with a zero-dependency standard-library core and opt-in extras:

```bash
# Minimal core CLI (PipeWire targeting, Unix control socket, read-only Orca adapter, SynthToneTts)
pip install hushfin

# Optional local CPU ONNX speech extras (verified on Python 3.12 Linux x86_64)
pip install 'hushfin[local-stt]'   # onnx-asr, onnxruntime, huggingface-hub, numpy
pip install 'hushfin[local-tts]'   # piper-tts, onnxruntime, numpy
pip install 'hushfin[voice]'       # local-stt + local-tts
pip install 'hushfin[cordon]'      # mcp-cordon secret redaction engine

# Optional local CPU-only German neural TTS (Kartoffel-TinyVoca-v0.1, 74 German voices, 24 kHz)
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu 'hushfin[kartoffel-tts]'
```

> **German TTS Model Attribution:** The `[kartoffel-tts]` extra downloads [`SebastianBodza/Kartoffel-TinyVoca-v0.1`](https://huggingface.co/SebastianBodza/Kartoffel-TinyVoca-v0.1) by **Sebastian Bodza** (licensed under **CC-BY-4.0**), offering **74 German voices** at 24 kHz strictly on CPU using its bundled pure-Python German G2P frontend (`dizione`, no `espeak-ng` required). The `[local-stt]` extra now also includes `huggingface-hub>=0.25.0` directly for seamless `onnx-asr` model downloads.

### Milestone 1 CLI Commands

```bash
# Inspect PipeWire H570e node matching, mute warnings, Orca CLI guard, and extras (read-only)
hushfin doctor
hushfin doctor --json

# Read-only NEXUS status snapshot (never mutates Orca items or workers)
hushfin status
hushfin status --json
hushfin status --speak
hushfin status --speak --lang de --tts-provider kartoffel --tts-voice m10

# Push-to-Talk local voice loop (use --dry-run --once for unattended verification)
hushfin listen --dry-run --once --lang en
hushfin listen --lang en
hushfin listen --lang de --stt-model canary:180m-flash --tts-provider kartoffel --tts-voice m10

# Local emergency stop & control socket inspection (< 30 ms p50 playback flush)
hushfin stop
hushfin-ctl ping
hushfin-ctl status
hushfin-ctl stop

# Reproducible non-destructive Milestone 1 latency benchmark suite
hushfin bench --runs 20 --output benchmarks/results/m1-2026-12-16.json
```

### Verified Milestone 1 Highlights (2026-12-16, commit `375a874`)

- **Barge-in / `STOP` + PipeWire `H570e` flush (`SynthToneTts`, `n = 20`):** `3.42 ms` p50 / `3.48 ms` p95 (`<= 30 / 50 ms` target **PASS**; server-side flush `3.15 ms` p50).
- **Read-only Orca status (`bot item list` + `agent list`, concurrent, `n = 20`):** `254.46 ms` p50 / `288.72 ms` p95 (`p95 <= 400 ms` **PASS**, `p50` missed `<= 200 ms` target — `passed: false` in JSON — due to CLI cold spawn floor `~236 ms`; full 4-call snapshot `266.38 ms` p50).
- **`mcp-cordon` redaction (`n = 20`):** `0.047 ms` p50 / `0.059 ms` p95 (`100%` synthetic secrets redacted, **PASS**).
- **Pending owner verification:** Live spoken microphone PTT capture on the Logitech H570e (and local ONNX STT/TTS inference timings) once the owner manually unmutes the H570e input source.

---

## Documentation Index

| Document | Purpose |
|---|---|
| [RESEARCH.md](RESEARCH.md) | Source-code audit of Freefall & DeskDive, GNOME Wayland & Orca host verification, documented claims, assumptions, and open questions |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Modular architecture, bidirectional `orca-ide` adapter protocol, Wayland perception/control layers, model routing, and state machines |
| [ROADMAP.md](ROADMAP.md) | Phase 0–4 roadmap, exit gates, and concrete **Milestone 1** plan |
| [SECURITY.md](SECURITY.md) | Threat model, GNOME 46 emergency stop, exclusive desktop lock, `mcp-cordon` redaction, and prompt-injection defenses |
| [BENCHMARKS.md](BENCHMARKS.md) | Separation of unverified upstream claims vs. Hushfin's reproducible Phase 1–3 latency/resource benchmark suite |
| [docs/adr/001-desktop-backend-selection.md](docs/adr/001-desktop-backend-selection.md) | Formal ADR selecting the Hybrid Layered Architecture (`orca-ide computer` + custom Rust `hushfin-wayland`) over wholesale Freefall/DeskDive adoption |
