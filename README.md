# Hushfin — Voice & Wayland Companion for Orca NEXUS

> **Status:** Phase 0 (Research & Architecture) complete and ADR-001 accepted; **Phase 1 (Milestone 1 — `v0.1.0a1`) in progress** (MIT open-source).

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

## Documentation Index

| Document | Purpose |
|---|---|
| [RESEARCH.md](RESEARCH.md) | Source-code audit of Freefall & DeskDive, GNOME Wayland & Orca host verification, documented claims, assumptions, and open questions |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Modular architecture, bidirectional `orca-ide` adapter protocol, Wayland perception/control layers, model routing, and state machines |
| [ROADMAP.md](ROADMAP.md) | Phase 0–4 roadmap, exit gates, and concrete **Milestone 1** plan |
| [SECURITY.md](SECURITY.md) | Threat model, GNOME 46 emergency stop, exclusive desktop lock, `mcp-cordon` redaction, and prompt-injection defenses |
| [BENCHMARKS.md](BENCHMARKS.md) | Separation of unverified upstream claims vs. Hushfin's reproducible Phase 1–3 latency/resource benchmark suite |
| [docs/adr/001-desktop-backend-selection.md](docs/adr/001-desktop-backend-selection.md) | Formal ADR selecting the Hybrid Layered Architecture (`orca-ide computer` + custom Rust `hushfin-wayland`) over wholesale Freefall/DeskDive adoption |
