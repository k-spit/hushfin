# Phase 0 Research Audit — Freefall, DeskDive, Wayland & Orca

**Audit Date:** 2026-12-16  
**Scope:** Strictly read-only inspection of upstream candidate repositories, local Ubuntu `24.04.5 LTS` GNOME Wayland host capabilities, PipeWire audio topology, remote GPU inference endpoint, and installed Orca `1.4.308` interfaces.

> This report explicitly separates **(1) Verified Source-Code & Host Findings**, **(2) Documented Claims**, **(3) Assumptions**, and **(4) Unresolved Questions**.

---

## 1. Verified Source-Code & Host Findings

### 1.1 Candidate A — Freefall (`walidboulanouar/freefall`)

- **Repository Snapshot:** Verified at commit `6066e577` (`v0.2.0`, pushed `2026-12-16T10:59:12Z`), **MIT** license, `12,661` stars, `2,252` forks, `873` open issues.
- **Stack:** Python brain (`src/freefall/`, Python `>=3.12,<3.14` for `local-stt`), macOS Swift app (`app/`), and Rust platform clients (`clients/`, `edition = "2024"`, `rust-version = "1.85"`, `clients/Cargo.toml`).

**Verified Linux & Wayland Implementation (`clients/linux/`):**
- **Implemented primitives:** `clients/linux/src/portal_dbus.rs`, `pw.rs`, and `atspi_dbus.rs` implement real `org.freedesktop.portal.ScreenCast`, `org.freedesktop.portal.RemoteDesktop` (`NotifyPointerMotionAbsolute`, `NotifyPointerButton`, `NotifyPointerAxisDiscrete`, `NotifyKeyboardKeysym`), PipeWire SHM RGB capture (`BGRx`/`BGRA`/`RGBx`/`RGBA` via optional `pipewire = "=0.9.2"` feature), AT-SPI over D-Bus (`GetChildren`, `Action`, `EditableText`, `Component.GrabFocus`), and `x11rb` X11 capture/XTest.
- **Unverified on real Linux hardware by upstream:**
  - `clients/linux/src/portal_dbus.rs:5` — *"Never run on real Linux by its author: cross-checked from macOS."*
  - `clients/linux/src/pw.rs:8` — *"Never run on real Linux by its author; it needs libpipewire-0.3 and clang to build, so it is compiled only where those exist (the Linux CI job)."*
  - `clients/linux/src/atspi_dbus.rs:5` — *"Never run on real Linux by its author: cross-checked from macOS; the Xvfb end-to-end test exercises it against at-spi2-core and a GTK app."*
  - `docs/release-notes/v0.2.0.md:97` explicitly labels Windows and Linux *"previews"* where users should *"expect rough edges"*.
- **Critical GNOME 46 Wayland blocker (`GlobalShortcuts` fail-closed crash):**
  - `clients/linux/src/portal_dbus.rs:474-493` requires `org.freedesktop.portal.GlobalShortcuts` (`BindShortcuts` returning a non-empty `trigger_description`) to bind `LOGO+Escape`.
  - `clients/linux/src/lib.rs:232` catches any portal failure into `monitor = None`, and `require_monitor` (`lib.rs:84-93`) **refuses both `Mode::Drive` and `Mode::Background`** whenever `monitor` is `None`.
  - Live `busctl` verification on our host confirmed `org.freedesktop.portal.GlobalShortcuts` **does not exist** on Ubuntu 24.04 `xdg-desktop-portal-gnome 46.2`. Consequently, Freefall's Linux client fails closed and **cannot execute any Wayland desktop action or AT-SPI action on our host as written**.
- **Ultrawide `5120×1440` resolution loss:**
  - `clients/linux/src/pixels.rs:136-165, 191` sets `MAX_FRAME_WIDTH = 1920` and integer box-averages by `k = width.div_ceil(1920)`. On our `5120×1440` monitor, `k = 3`, shrinking full-screen captures to **`1706×480`** (only 480 vertical pixels — unusable for small IDE/terminal text without window/ROI cropping).
- **No portal `restore_token` persistence:** `portal_dbus.rs:143-168` does not pass `persist_mode` or `restore_token`, requiring interactive GNOME compositor picker consent on every session start.
- **Voice, Audio & MCP findings:**
  - `clients/linux` has zero audio crates; voice lives in Python `src/freefall/audio/` (`sounddevice==0.5.6`, `EnergyVAD` + `EarlyTranscriber` + partial `INTENT_COMPLETE` pre-triggering in `voice.py`).
  - `local_speech.py` pins `onnx-asr==0.13.0` + `onnxruntime==1.23.2` + `numpy==2.5.5` (CPU ONNX): `parakeet:v3` (~670 MB int8), `canary:180m-flash` (supports `en`, `de`, `es`, `fr`; ~582 MB), `whisper:small` (~250 MB), `whisper:turbo` (~1.09 GB).
  - **No standalone local TTS:** `audio_out` exists only inside cloud live WebSocket adapters (`live/openai.py`, `live/gemini.py`).
  - `src/freefall/mcp/__init__.py` exposes 9 MCP tools (`freefall_observe`, `freefall_run_task`, `freefall_act`, `freefall_stop`, etc.) backed by Freefall's own orchestrator/planner (`src/freefall/brain/loop.py`), directly overlapping Orca/NEXUS.
- **Reusable strengths:** `clients/brain/gate/src/rules.rs` provides a clean pure-Rust action classifier tracking held modifiers, close chords (`Ctrl+W`, `Ctrl+Q`, `Alt+F4`), send chords (`Ctrl+Enter`, `Alt+S`), delete chords, and newline-as-Return sanitization inside typed text.

---

### 1.2 Candidate B — DeskDive (`lymvista/DeskDive`)

- **Repository Snapshot:** Verified at commit `2fbecbb1` (`v0.2.0`, pushed `2026-12-16T06:10:05Z`), dual-licensed **`MIT OR Apache-2.0`** (`Cargo.toml:9`, `LICENSE-MIT`, `LICENSE-APACHE`; GitHub API reports `Apache-2.0`), `219` stars, `27` forks, `8` open issues.
- **Stack:** Pure Rust binary (`Cargo.toml`, `edition = "2024"`, **`rust-version = "1.89"`** — note our desktop currently has **`rustc 1.86.0`**, so DeskDive will not compile without updating Rust) plus optional Python CUDA sidecars (`engine/dexter`, `engine/vlx`, `engine/grounder`).

**Verified Linux & Wayland Implementation (`src/desktop/wayland.rs`):**
- **Feature-gated off by default & capture-only:** `Cargo.toml:14-19` puts Wayland behind `--features wayland`. `src/desktop/wayland.rs:1-4, 1328-1353` explicitly returns `Err(DesktopError::Unavailable("Wayland input".into()))` for **all input methods** (`move_to`, `button`, `wheel`, `key`, `type_text`) and disables click-through HUD overlays (`src/overlay/mod.rs:36`).
- **Incompatible with GNOME Wayland out of the box:** `CaptureTool::detect()` (`src/desktop/wayland.rs:53-109`) supports **only**:
  - `grim` (`wlr-screencopy` compositors such as Sway/Hyprland — fails on GNOME Mutter, which `wayland.rs:262-267` explicitly catches and refuses), or
  - KDE Plasma (`org.kde.KWin.ScreenShot2` with `spectacle` fallback).
  - There is **zero** `org.freedesktop.portal.ScreenCast`, **zero** PipeWire video, **zero** `org.freedesktop.portal.RemoteDesktop`, and **zero** AT-SPI accessibility tree integration in DeskDive.
- **Voice & Audio findings (`src/audio/linux.rs`, `src/models/`):**
  - `LinuxAudio` shells out to `arecord -f S16_LE -r 16000 -c 1 -t raw` and `aplay -f S16_LE -r 24000 -c 1 -t raw` without `-D` device targeting (dangerous on our multi-device PipeWire graph where default sink = Scarlett Solo and default source = Logitech H570e).
  - `src/models/speech/` supports `disabled`, `passthrough`, `gemini-live`, and `openai-transcribe` (`src/models/speech/openai.rs`, keyless-compatible HTTP `/audio/transcriptions` supporting local `whisper.cpp`/`faster-whisper`). No embedded local STT engine and **no standalone local TTS** outside `gemini-live`.
  - `src/models/brain/gemini_live.rs` implements clean 16 kHz PCM in / 24 kHz PCM out duplex WebSocket streaming with `EchoGate` barge-in, tool declarations, and `outputTranscription`.
- **Reusable strengths:**
  - `src/mcp.rs` (6-tool stdio JSON-RPC server): strong `Envelope` generation/scene-revision fencing preventing stale actions, biased `tokio::select!` allowing `session_stop` to preempt slow capture/action calls, and explicit omission of `structuredContent` on image-bearing tool responses (`mcp.rs:421-422`) so clients like Codex CLI do not drop image blocks.
  - `src/control/gate.rs`: `RepeatGuard` (blocks `>= 4` identical/near-identical clicks), `acts_on_desktop` partitioning, destructive-intent classifier, and post-confirmation `recheck` enforcing unchanged window focus, monitor geometry, and max per-channel pixel drift `<= 8`.

---

### 1.3 Prior Research vs. Verified Reality

| Claim from Prior Summary | Verified Source Reality |
|---|---|
| *"Freefall is the better immediate candidate for our Wayland desktop"* | **Refuted as an out-of-the-box runner.** Freefall has real portal/PipeWire code, *but* was never run on Linux by its author and **hard-refuses all acting modes** on Ubuntu 24.04 GNOME because `org.freedesktop.portal.GlobalShortcuts` does not exist here. Also downscales `5120×1440` to `1706×480`. |
| *"DeskDive may offer the stronger long-term execution architecture"* | **Partially true for safety/MCP patterns, false for Wayland backend.** DeskDive's architecture (`Envelope` fencing, `recheck` drift guard, out-of-band `session_stop`, stdio MCP, CUDA grounder sidecars) is clean, *but* its Wayland backend has zero input, zero portals/PipeWire, and does not capture on GNOME at all — plus it requires `rustc 1.89` vs local `1.86.0`. |

---

### 1.4 Local Host, Wayland & Orca `1.4.308` Verification

- **GNOME Wayland & Portals (`busctl`, `dpkg-query`, `gdbus`):**
  - Session: `XDG_SESSION_TYPE=wayland`, `XDG_CURRENT_DESKTOP=ubuntu:GNOME`, `WAYLAND_DISPLAY=wayland-0` (XWayland `:0` present but unused by policy).
  - Installed & active portals: `ScreenCast` **v5**, `RemoteDesktop` **v2**, `Screenshot` **v2**, `InputCapture` **v1**, `Clipboard`, `Notification`, `libei1 1.2.1`, `libportal1 0.7.1`, `xdg-permission-store`, `org.a11y.Bus` (`at-spi-bus-launcher`).
  - Missing portal: **`org.freedesktop.portal.GlobalShortcuts`** (`Keine derartige Schnittstelle`).
  - Monitor (`org.gnome.Mutter.DisplayConfig`): `HDMI-1`, `Dell U4919DW`, `5120×1440@59.977Hz`, logical scale `1.0` (single ultrawide display).
- **PipeWire Audio Graph (`wpctl status`):**
  - Default Sink: `* 51. Scarlett Solo (3rd Gen.)` (`vol: 0.17`).
  - Logitech H570e Stereo (`046d:0a56`): Sink `33` (`vol: 1.00`) and Default Source `* 50` (`[vol: 1.00 MUTED]`).
  - **Finding:** Default audio I/O is currently split across two physical USB devices and the H570e microphone is muted at the PipeWire node level. Explicit WirePlumber/PipeWire target node selection (`target.object`) is mandatory so TTS playback never escapes onto external studio speakers while the headset mic is live.
- **Remote GPU & Local Hardware:**
  - Loopback tunnel `http://127.0.0.1:18188/v1/models` is reachable, backed by `llamaswap` on a remote GPU server (RTX 3090) serving **`qwen4-35b-a3b`** (`max_model_len=65536`, `input_modalities=["text"]`, `output_modalities=["text"]`). No vision/STT/TTS models are exposed on `:18188` currently.
  - Local desktop has `Ryzen 7 5700X3D` (16 threads), `62 GiB` RAM, `AMD RX 6800/6800 XT/6900 XT`, `NVIDIA GTX 1070`, `python3 3.12.3`, `uv`, `node v24.15.0`, `rustc 1.86.0`, `ffmpeg`, `pw-record`, `pw-play`, `gst-launch-1.0`.
- **Orca CLI & Provider Verification (`~/.local/bin/orca-ide` & `ORCA_CLI_COMMAND`):**
  - **Binary safety:** Never call bare `orca` outside Orca-managed terminals — `orca-computer-use` docs confirm bare `orca` resolves to `/usr/bin/orca` (GNOME screen reader). Always use `ORCA_CLI_COMMAND` or `~/.local/bin/orca-ide`.
  - **Computer-use (`orca-computer-use-linux 1.0.0`):** Supports `apps.list`, `pids`, `windows.list`, `targetByIndex`, `elementFrames`, `disabledState`, `treeDiff`, `click`, `typeText`, `typeTextElement`, `pressKey`, `pasteText`, `scroll`, `setValue`, `performAction`. **Confirmed false/unsupported:** `screenshot`, `annotatedScreenshot`, `ocr`, `drag`, `hotkey`, `windows.focus`, `windows.moveResize`, `surfaces.*`.
  - **NEXUS addressing:** `orca-ide bot chats --bot NEXUS --json` resolves the active Home Chat (`id: <home-chat-id>`, `home: true`, `closed: false`). Verified via `orca-ide agent show orca_session_id:<id> --json` that it accepts:
    - `orca-ide agent send orca_session_id:<id> <text> [--now] [--retry-request <uuid>] --json` (30-day idempotency guarantee via `--retry-request`)
    - `orca-ide agent wait <request-id> [--timeout <sec>] --json`
    - `orca-ide agent read orca_session_id:<id> [--limit <n>] --json`
    - Terminal workers & dispatches use `orca-ide orchestration send`, `worker-read`, `worker-list`, and work queries use `orca-ide bot item list --json` / `bot work list --json` / `agent list --json`.

---

## 2. Documented Claims (Unverified Upstream Assertions)

The following numbers and claims appear in upstream documentation/benchmarks but were **not independently executed** in Phase 0:

1. **Freefall `BENCHMARKS.md` timing tables** (`838–917 ms` action p50 with Codex stub, `2030–2467 ms` action p50 with 1200 ms planner): Measured on Apple M1 Pro (`macOS / Darwin 25.6.0`, Python `3.11.11`) against a simulated app and mocked model latencies (`scripts/bench_speed.py`), not real Linux Wayland.
2. **DeskDive `README.md` benchmarks:**
   - `5.74 ms p50` 1080p capture (`MIT-SHM`), `2.3 µs` focus predicate, `49.32 ms` 20-step Xvfb control loop, `10.74 ms` HUD Stop ack — all measured on **Linux X11** (`i9-14900KF + RTX 4090`), not GNOME Wayland PipeWire.
   - `Dexter-1-0.8B` (`24.83 ms`, `3,082 MiB` VRAM), `VLX-Decide-1.0-2B` (`403.71 ms`, `5,700 MiB` VRAM), `gemini-4-live` (`2.4–3.0 s` first audio) — unverified on our desktop hardware or the remote RTX 3090 GPU server.
3. **Freefall packaging & local STT accuracy claims:** `Freefall-linux-x86_64.AppImage` and `onnx-asr` cross-language accuracy on real Logitech H570e speech in noisy conditions have not been tested locally yet.

---

## 3. Assumptions

1. The desktop will stay on **Ubuntu 24.04.5 LTS / GNOME Wayland** (`X11` switch remains disallowed).
2. During Phase 1 voice testing, the owner is willing to unmute Logitech H570e source `50` and dedicate the H570e mic/earpiece pair to Hushfin while leaving Scarlett Solo as general system sink.
3. The remote RTX 3090 GPU server currently prioritizes `qwen4-35b-a3b` (`64k` context), so self-hosted speech/vision models must not evict it without explicit approval and budget checks.
4. `mcp-cordon` (MIT, already published by owner on GitHub/npm + Python `packages/py` on `main`) is available as our local redaction dependency with zero licensing friction.

---

## 4. Unresolved Questions

1. **GNOME 46 Global Abort UX:** Since `org.freedesktop.portal.GlobalShortcuts` is absent on Ubuntu 24.04 GNOME, does the owner prefer triggering emergency stop via a **GNOME Custom Keybinding** (`org.gnome.settings-daemon.plugins.media-keys` invoking `hushfin-ctl stop`), an always-on-top small GTK4/layer-like stop pill, or both? (Note: we only propose binding it after Phase 1/3 explicit approval.)
2. **Language Coverage in STT/TTS:** Does Milestone 1 need bilingual **German + English** voice recognition (`canary:180m-flash` or `whisper:small`/`turbo`) from Day 1, or English-first (`parakeet:v3`) with German toggle?
3. **Implementation Language Split:** Approve keeping the main Hushfin voice/Orca-relay daemon in **Python 3.12 (`uv`)** + a tiny compiled **Rust `hushfin-wayland`** crate (`ScreenCast` + PipeWire + `RemoteDesktop` + `gate` rules), OR prefer everything in pure Rust?
4. **Cloud Live API Testing Scope:** Does the owner want Phase 1 limited strictly to **$0 incremental cost Hybrid** (local CPU STT + local Piper/Kokoro TTS + existing NEXUS via `orca-ide`), deferring `GEMINI_API_KEY` (`gemini-4-live`) / OpenAI Realtime benchmarks until Phase 2+?
5. **Repo Location & Visibility:** Resolved (`k-spit/hushfin`, public **MIT** repository).

---

## 5. Naming Audit & Lock-In (`SONAR` -> `Hushfin`)

The initial working codename `SONAR` was audited against GitHub and public package registries on 2026-12-16 and **rejected due to severe namespace collisions**:
- **GitHub collisions:** `Sonarr/Sonarr` (`18,057★`), `SonarSource/sonarqube` (`11,269★` + `SonarJS`, `sonar-java`, `sonar-dotnet`, `eslint-plugin-sonarjs`), `dphnAI/sonar` (`1,920★`, LLM inference engine), `sn4k3/NetSonar` (`1,665★`), `raskrebs/sonar` (`1,102★`), and `facebookresearch/SONAR` (`920★`, Meta FAIR's speech & text encoder/decoder suite — direct domain collision), plus Perplexity's commercial Sonar API.
- **Registry collisions:** `sonar` returned HTTP `200` (already claimed) on **PyPI**, **npm**, and **crates.io**.

A 2-round name selection with **Astra** (`gpt-6.3-astra`), **Qwen** (`qwen4-35b-a3b`), and **NEXUS** live-checked 29 candidates across GitHub, PyPI, npm, and crates.io, followed by a blind Top-3 consensus vote across 8 strictly unclaimed finalists (`waycall` & `podlark` 7 pts, `hushfin` 3 pts, `voxil` 1 pt). The owner selected and locked in **`Hushfin`** (`hushfin`):
- **Availability verified:** `0` exact GitHub repositories, `404` (unclaimed) on **PyPI**, **npm**, and **crates.io**, and zero competing developer, voice, or Wayland tools.
- **Identity:** Privacy-first local voice restraint (*"Hush"*) + quiet Orca ecosystem tie (*"Fin"*) without locking the brand to Wayland alone (`hushfin listen`, `hushfin status`, `hushfin stop`, `hushfin-wayland`).
