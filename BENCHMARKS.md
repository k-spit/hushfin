# Hushfin — Benchmarks & Target Latency Protocol

> **Phase 1 Status (`v0.1.0a1`, 2026-12-16):** Non-destructive Milestone 1 local benchmarks have been recorded (`n = 20`) in [benchmarks/results/m1-2026-12-16.json](benchmarks/results/m1-2026-12-16.json). Interactive spoken microphone capture on the Logitech H570e (and live ONNX STT/TTS model inference timings) remains pending owner unmute and live speech verification, because the H570e input source is intentionally left untouched by safety policy.

---

## 1. Upstream Candidate Numbers (Reference Only — Not Applicable to GNOME Wayland)

Do **not** extrapolate these upstream numbers to our Ubuntu `24.04.5` GNOME Wayland (`5120×1440`) desktop:

| Project | Reported Metric | Reported Value | Why It Does Not Transfer to Hushfin's Host |
|---|---|---|---|
| Freefall (`BENCHMARKS.md`) | `scroll` / `find` local action `done p50` | `841–877 ms` | Measured on **Apple M1 Pro (`macOS 25.6`)** with a **simulated app** and mocked `300 ms` STT / `20 ms` ack. |
| Freefall (`BENCHMARKS.md`) | `click` / `search` with planner `done p50` | `2,981–3,290 ms` (`884 ms` warm Codex stub) | Mocked `1200 ms` LLM + mocked `400 ms` safety decider on simulated app; Linux Wayland code was never executed by author. |
| DeskDive (`README.md`) | `1920×1080` screen capture (`MIT-SHM`) | `5.74 ms p50` / `8.71 ms p95` | Measured on **Linux X11 (`i9-14900KF + RTX 4090`)**, NOT Wayland GNOME PipeWire `ScreenCast` at `5120×1440`. |
| DeskDive (`README.md`) | `os_gui_20` control loop / HUD Stop ack | `49.32 ms p50` / `10.74 ms` | Measured on **X11 / Xvfb**, whereas DeskDive's Wayland backend has zero input and zero HUD. |
| DeskDive (`README.md`) | `Dexter-1-0.8B` / `VLX-Decide-1.0-2B` | `24.83 ms` (`3,082 MiB` VRAM) / `403.71 ms` (`5,700 MiB` VRAM) | Measured on **RTX 4090** (`engine/` CUDA). Our local GPUs are `RX 6800/6900 XT` + `GTX 1070`, and remote RTX 3090 already holds `qwen4-35b-a3b`. |
| DeskDive (`README.md`) | `models/gemini-4-live` WebSocket audio | Setup `1,281–1,623 ms`; first audio `2,426–2,984 ms` | Cloud WebSocket baseline only; unverified from this host. |

---

## 2. Hushfin Verification Clocks & Target Latency Budgets

Starting in Phase 1, every milestone records raw runs (`n >= 20`, `p50` / `p95`, UTC timestamp, git SHA, hardware profile) using deterministic fixtures plus real hardware runs on our desktop (`Ryzen 7 5700X3D`, `62 GiB` RAM, `Dell U4919DW 5120×1440`, `Logitech H570e`, `orca-ide 1.4.308`).

### Phase 1 Targets — Voice Loop & Emergency Stop

| Metric | Measurement Definition | Target (`p50` / `p95`) | Notes |
|---|---|---|---|
| **PTT release -> STT final** | End of audio capture (`H570e`, 16 kHz mono) to final string | `<= 250 ms` / `<= 450 ms` | CPU `onnx-asr` (`parakeet:v3` & `canary:180m-flash` EN/DE) benchmarked locally |
| **TTS Time-to-First-Audio (TTFA)** | Input text ready -> first 24 kHz PCM block written to `H570e` PipeWire stream | `<= 150 ms` / `<= 300 ms` | Piper / Kokoro local ONNX sentence chunking |
| **Barge-in / Playback Flush** | `hushfin-ctl stop` / barge-in signal -> PipeWire sink drained & silenced | `<= 30 ms` / `<= 50 ms` | Must never leave audio playing after user interrupts |
| **Read-only Orca Status Query** | `orca-ide bot item list --json` + `agent list --json` | `<= 200 ms` / `<= 400 ms` | Direct structured answer without LLM round-trip |

### Phase 2 Targets — Bidirectional NEXUS Relay

| Metric | Measurement Definition | Target (`p50` / `p95`) | Notes |
|---|---|---|---|
| **`agent send` Ack** | Finalized transcript -> `orca-ide agent send ... --json` returns `requestId` | `<= 250 ms` / `<= 500 ms` | Followed immediately by short earcon / spoken ack |
| **Idempotent Replay Overhead** | Repeated `--retry-request <uuid>` check | `0` duplicate turns | Verified in unit + live tests |
| **End-to-End Turn (Simple Status)** | PTT release -> first spoken answer on `H570e` | Prompt/model bound (record exact `ms`) | Reported transparently split into `stt_ms + orca_send_ms + nexus_wait_ms + tts_ttfa_ms` |

### Phase 3 Targets — Wayland Perception & Control

| Metric | Measurement Definition | Target (`p50` / `p95`) | Notes |
|---|---|---|---|
| **Layer 1 (`orca-ide computer get-app-state`)** | Active app AT-SPI snapshot via Orca provider | Measure (`<= 300 ms` target) | Compare background AT-SPI vs PipeWire crop |
| **Layer 2 (`hushfin-wayland` PipeWire Frame)** | Grab latest `5120×1440` SHM frame + active ROI crop + JPEG/PNG encode | `<= 25 ms` / `<= 50 ms` | Contrast full ultrawide `5120×1440` vs active-window/ROI crop readability & size |
| **Layer 2 (`RemoteDesktop v2` Step)** | `NotifyPointerMotionAbsolute` + `NotifyPointerButton` round-trip | `<= 15 ms` / `<= 30 ms` | Includes post-action `Observation` re-capture |
| **`hushfin-ctl stop` (Wayland Acting Kill)** | Kill trigger -> held keys released & `RemoteDesktop` session closed | `<= 20 ms` / `<= 50 ms` | Hard release-blocker gate before any Phase 3 acting mode ships |

---

## 3. Reproducible Benchmark Harness Rules

1. **Zero silent hardware changes:** Audio device tests explicitly bind by PipeWire node name (`alsa_input.usb-Logitech_Inc_Logitech_H570e_Stereo*` / `alsa_output.usb-Logitech_Inc_Logitech_H570e_Stereo*`) rather than altering system defaults.
2. **Cold vs. Warm reporting:** Always report both cold model load time (first ONNX load into 62 GiB RAM) and warm steady-state `p50`/`p95`.
3. **Raw artifacts saved:** Each milestone run saves machine-readable JSON under `benchmarks/results/<milestone>-<date>.json` and updates tables in this file.

---

## 4. Verified Milestone 1 Local Results (`v0.1.0a1`, 2026-12-16)

- **Artifact:** [`benchmarks/results/m1-2026-12-16.json`](benchmarks/results/m1-2026-12-16.json) (recorded against code commit `375a874`)
- **Command:** `hushfin bench --runs 20 --output benchmarks/results/m1-2026-12-16.json`
- **Hardware / Runtime Profile:** Ubuntu `24.04.5 LTS` (`Linux x86_64`, 16 threads, `AMD Ryzen 7 5700X3D`, `62 GiB` RAM), Python `3.12.3`, PipeWire `1.0.5`, `Logitech H570e Stereo` explicit output sink (`input_node_muted = true`, intentionally untouched), `orca-ide 1.4.308`, `mcp-cordon 0.2.0`.

| Metric (`n = 20`) | Measured `p50` | Measured `p95` | Min / Max | Target (`p50` / `p95`) | Status |
|---|---|---|---|---|---|
| **Barge-in / `STOP` + PipeWire `pw-play` Flush** (`H570e` sink, `SynthToneTts`, end-to-end socket round-trip) | `3.42 ms` | `3.48 ms` | `1.32` / `3.54 ms` | `<= 30 ms` / `<= 50 ms` | **PASS** |
| **Server-side `PipeWireAudioIO.flush()` only** | `3.15 ms` | `3.17 ms` | `1.10` / `3.17 ms` | `<= 30 ms` / `<= 50 ms` | **PASS** |
| **Read-only Orca Status (`bot item list` + `agent list`, concurrent)** | `254.46 ms` | `288.72 ms` | `235.93` / `311.95 ms` | `<= 200 ms` / `<= 400 ms` | **`p95` PASS** (`passed: false` — `p50` ~54 ms above target due to CLI cold spawn floor `~236 ms`) |
| **Read-only Orca Full Snapshot (4 concurrent calls)** | `266.38 ms` | `294.96 ms` | `254.38` / `299.41 ms` | Reference | Recorded (`~4.7x` faster than sequential `~1,265 ms`) |
| **`mcp-cordon` Redaction (synthetic credential fixture)** | `0.047 ms` | `0.059 ms` | `0.045` / `0.060 ms` (cold `0.079 ms`) | `<= 5 ms` / `<= 15 ms` | **PASS** (`100%` redacted) |
| **Live H570e Mic PTT + Local ONNX STT (`onnx-asr`) / TTS (`piper-tts`)** | *Pending* | *Pending* | *Pending* | `<= 250 ms` / `<= 450 ms` (STT); `<= 150 ms` / `<= 300 ms` (TTFA) | Pending owner manual unmute of H570e input + live spoken verification |
