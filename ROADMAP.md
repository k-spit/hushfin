# Hushfin — Implementation Roadmap

Hushfin follows a strictly gated, incremental rollout so every capability is verified on real desktop hardware before exposing sensitive permissions or remote API spend.

---

## Phase Overview

| Phase | Goal | Desktop Input? | Status |
|---|---|---|---|
| **Phase 0** | Candidate code audits, GNOME Wayland / PipeWire / Orca verification, ADR-001 & architecture docs | None (read-only) | **Complete** |
| **Phase 1** | Standalone local voice prototype on Logitech H570e (PTT + local STT/TTS + emergency stop + latency harness) | None | **In Progress (Milestone 1)** |
| **Phase 2** | Bidirectional Orca NEXUS relay (`orca-ide` JSON adapter, request IDs, status queries, idle completion notifications) | None | Planned |
| **Phase 3** | Wayland screen perception + layered desktop control (`orca-ide computer` + custom Rust `hushfin-wayland` portal/PipeWire helper) | Gated (Allowlist + Lease + Confirm) | Planned |
| **Phase 4** | Full-duplex barge-in, optional wake word, cloud Realtime adapters, remote GPU `qwen4` fast path, optional RØDE NT2-A | Gated | Planned |

---

## Phase 1 — Standalone Prototype & Milestone 1 (`v0.1.0-alpha`)

**Objective:** Prove reliable, crystal-clear, `$0`-API voice capture, transcription, spoken feedback, and instant interruption on Ubuntu GNOME Wayland with **zero desktop control actions**.

**Scope & Deliverables (Milestone 1):**
1. **Initialize repo `hushfin`** (public MIT) seeded with Phase 0 documentation and `mcp-cordon` redaction support.
2. **PipeWire Node Targeting (`AudioIO`):**
   - Explicitly discover and bind **Logitech H570e Stereo** input + output nodes (never touching Scarlett Solo default sink).
   - Detect & warn clearly if source `50` is muted (`wpctl` check) without silently altering unrelated audio routing.
3. **Push-to-Talk Local Speech Loop:**
   - Swappable `SttProvider` (`onnx-asr` CPU: `parakeet:v3` English + `canary:180m-flash` EN/DE toggle tested against Ryzen 7 5700X3D).
   - Swappable `TtsProvider` (local CPU `Piper` / `Kokoro` ONNX streaming chunks to H570e).
   - Barge-in playback flush (`< 50 ms` stop latency) + local emergency abort (`hushfin-ctl stop` over Unix socket + `SIGUSR1`).
4. **Dry-Run Latency Harness + Read-Only Orca Probe:**
   - First-cut `orca-ide` read-only status summary (*"Hushfin, what is NEXUS waiting on?"* -> queries `bot item list --json` & `agent list --json` and speaks a summary; no writes or code execution yet).
   - Record real `p50`/`p95` benchmarks into `BENCHMARKS.md`.

**Milestone 1 Exit Gate:**
- 10/10 spoken PTT prompts transcribed accurately on H570e with H570e-only playback.
- Playback barge-in / emergency abort verified `< 50 ms`.
- Unit + integration tests pass with `mcp-cordon` redaction verified on synthetic secrets in transcripts/logs.
- Zero writes, zero system setting changes outside the `hushfin` virtualenv, zero GPU disruption.

---

## Phase 2 — Bidirectional NEXUS Integration (`v0.2.0`)

**Objective:** Turn Hushfin into a trustworthy hands-free remote control and telemetry link for NEXUS and running Orca agents.

**Deliverables:**
- Full `OrcaCliAdapter` wrapping `orca-ide`:
  - Dynamic active NEXUS Home Chat lookup (`bot chats --bot NEXUS --json`).
  - Idempotent dispatch (`agent send --retry-request <uuid> --json`), bounded turn wait (`agent wait`), reply reading (`agent read`), and structured voice summarization (code blocks/SHAs omitted or condensed for speech).
  - Read-only queries for workers, open items, and `Needs you` prompts (*"What needs me?"* -> spoken summary of pending items).
  - Safe voice approval relay (requires explicit confirmation phrase + item version check before recording answers).
  - Non-intrusive completion watcher polling `bot work list` / `bot item list` at a gentle interval when idle.
- Strict guarantee verified by tests: TTS speech interruption never stops or cancels running Orca workers.

**Phase 2 Exit Gate:**
- End-to-end spoken task submission -> NEXUS response -> concise spoken summary verified in a test item/thread.
- Simulated crash/retry test proves `--retry-request` produces zero duplicate prompts.

---

## Phase 3 — Visual Desktop Perception & Layered Control (`v0.3.0`)

**Objective:** Give NEXUS/Hushfin safe eyes and supervised hands on Ubuntu GNOME Wayland without switching to X11.

**Deliverables:**
- **Rust crate `hushfin-wayland` (`rustc 1.86+` compatible):**
  - `ScreenCast` v5 + PipeWire SHM frame grabber with `persist_mode=2` / `restore_token` caching.
  - Window / ROI cropper avoiding `5120×1440` -> `1706×480` full-screen detail loss.
  - `RemoteDesktop` v2 input injector (`NotifyPointerMotionAbsolute`, buttons, scroll, keysyms) gated by GNOME display bounds (`Mutter.DisplayConfig`).
  - Adapts Freefall `gate/rules.rs` chord rules + DeskDive `Envelope` + pixel-drift `recheck` + `hushfin-desktop.lock`.
- **Unified Desktop Orchestration Tooling (MCP / Internal):**
  - Routes AT-SPI-capable background operations through **Layer 1 (`orca-ide computer`)** first.
  - Uses **Layer 2 (`hushfin-wayland`)** only for screenshots ("What am I looking at?"), drags, hotkeys, canvas/3D apps (e.g. Blender), and visual verification.
  - Explicit application allowlist + excluded private apps (password managers, KeePass/1Password, terminals unless opted in).
  - Visual & OCR prompt-injection quarantine tags + `mcp-cordon` image-OCR/metadata scrubbing before screenshots or text leave the local trust boundary.
- **GNOME 46 Emergency Stop Wiring (Owner-Approved):**
  - Register GNOME Custom Shortcut (`Super+Escape` or owner's choice -> `hushfin-ctl stop`) + always-visible desktop Stop pill window + Unix socket preemption. Acting mode refuses to arm if stop listener is unavailable.

**Phase 3 Exit Gate:**
- Multi-app workflow (*"Open Blender and show me the latest assets"* / *"What am I looking at?"*) succeeds cleanly on `Dell U4919DW` without X11.
- Destructive action triggers local GUI confirmation dialog, rejects stale/drifted frames, and cannot be bypassed via voice or MCP.
- Emergency stop halts `RemoteDesktop` and releases all held keys/buttons within `< 50 ms`.

---

## Phase 4 — Full-Duplex, Wake-Word, Remote GPU & Studio Audio (`v0.4.0+`)

**Objective:** Upgrade ergonomics once security, NEXUS relay, and Wayland control are battle-tested.

**Deliverables:**
- **Full-Duplex & Wake Word:** Optional wake-word (`openWakeWord` / local keyword spotting) with acoustic echo gating + VAD, alongside PTT fallback.
- **Model Routing Expansion:**
  - Optional `gemini-4-live` / `gpt-realtime-2.1-mini` live bidirectional voice tier with NEXUS tool delegation (requires explicit owner key/budget approval).
  - Self-hosted fast-triage & grounding via remote GPU server RTX 3090 (`qwen4-35b-a3b` fast commands, plus optional VRAM-budgeted vision/speech sidecar if approved).
- **Multi-Mic Profile:** Optional **RØDE NT2-A** via **Focusrite Scarlett Solo (3rd Gen.)** PipeWire profile once desk acoustic isolation / AEC is validated (H570e stays supported fallback).
