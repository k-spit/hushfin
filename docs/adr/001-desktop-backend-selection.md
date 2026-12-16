# ADR-001: Desktop Perception & Execution Backend Selection for Hushfin

- **Status:** Accepted
- **Date:** 2026-12-16
- **Deciders:** Owner & NEXUS (Hushfin Phase 0, formerly codenamed Project SONAR)
- **Target Host:** Ubuntu `24.04.5 LTS` (`ubuntu:GNOME`), Wayland (`wayland-0`), `Dell U4919DW` (`5120×1440`), Orca `1.4.308`

---

## 1. Context

Hushfin (formerly codenamed Project SONAR) needs a **GNOME Wayland-native** perception and desktop-control stack that extends Orca/NEXUS (`orca-computer-use-linux 1.0.0`) without forcing an X11 switch, without replacing NEXUS as orchestrator, and with an enforceable safety & redaction boundary.

Verified host & capability constraints discovered in Phase 0:
1. `orca-ide computer` already handles background AT-SPI discovery, snapshots, clicks, typing, `set-value`, `scroll`, and `tree-diff` — **but lacks** screenshots (`screenshot: false`), OCR (`ocr: false`), drag (`drag: false`), hotkeys (`hotkey: false`), and window focus/move (`focus: false`).
2. Ubuntu `24.04.5` GNOME (`xdg-desktop-portal-gnome 46.2`) exposes `ScreenCast v5`, `RemoteDesktop v2` (`libei1 1.2.1`), `Screenshot v2`, and `InputCapture v1`, **but does NOT expose `org.freedesktop.portal.GlobalShortcuts`**.
3. Our primary display is a single `5120×1440` ultrawide (`Dell U4919DW`, scale `1.0`).
4. PipeWire (`1.0.5`) currently defaults output to `Scarlett Solo` while input defaults to `Logitech H570e` (muted).

---

## 2. Options Evaluated

### Option 1: Adopt Freefall (`walidboulanouar/freefall`, MIT) Wholesale
- **Rejected.**
  - **Hard Blocker:** `clients/linux/src/lib.rs:84-93, 232` refuses both `Drive` and `Background` acting modes when `org.freedesktop.portal.GlobalShortcuts` is absent (verified absent on our GNOME 46 host).
  - **Untested Linux Backend:** Portal/PipeWire/AT-SPI modules carry explicit warnings *"Never run on real Linux by its author"* (`portal_dbus.rs:5`, `pw.rs:8`, `atspi_dbus.rs:5`).
  - **Ultrawide Detail Loss & Prompt Fatigue:** `pixels.rs:191` integer-downscales `5120×1440` (`k=3`) to `1706×480`, and `portal_dbus.rs` omits `persist_mode`/`restore_token`.
  - **Architectural Overlap:** Freefall's Python brain + 9-tool MCP server owns task loops competing directly with Orca/NEXUS.

### Option 2: Adopt DeskDive (`lymvista/DeskDive`, MIT OR Apache-2.0) Wholesale
- **Rejected.**
  - **Hard Blocker on GNOME Wayland:** `src/desktop/wayland.rs` is feature-gated off by default, capture-only (`Wayland input` returns `Unavailable`), has no Wayland HUD (`src/overlay/mod.rs:36`), and supports **only** `grim` (requires `wlr-screencopy`, fails on GNOME Mutter) or KDE `ScreenShot2`/`spectacle`. Zero portal ScreenCast, PipeWire, RemoteDesktop, or AT-SPI support.
  - **Toolchain Mismatch:** Requires `rust-version = "1.89"` (`Cargo.toml:5`), whereas the local host currently has `rustc 1.86.0`.
  - **Audio Targeting Gap:** `src/audio/linux.rs` shells out to `arecord`/`aplay` without PipeWire device selection, colliding with our Scarlett Solo / H570e split topology.

### Option 3: Long-Lived Fork of Freefall or DeskDive
- **Rejected.**
  - Forking Freefall drags along macOS SwiftUI code, Windows MSI/Win32 code, a full Python planner/decider loop, and conflicting orchestrator assumptions just to rewrite `clients/linux` portal/shortcut handling and ultrawide ROI logic.
  - Forking DeskDive still requires writing an entire GNOME portal + PipeWire + RemoteDesktop + AT-SPI backend from scratch inside a codebase designed around X11 and CUDA RTX 4090 assumptions.

### Option 4: Build 100% Pure From Scratch Ignoring Orca Computer-Use
- **Rejected.**
  - Reimplementing AT-SPI background element discovery/clicking/typing (`orca-computer-use-linux`) wastes effort and forfeits Orca's native background window handling (no focus stealing).

### Option 5: Hybrid Layered Architecture (RECOMMENDED)
Combine **native Orca capabilities + a focused GNOME Wayland Rust helper + swappable Python voice/relay daemon**, selectively adapting verified open-source patterns:

1. **Orchestration & Reasoning Authority:** Existing **NEXUS** via `orca-ide` JSON CLI (`bot chats`, `agent send --retry-request`, `agent wait`, `agent read`, `bot item`, `orchestration send`).
2. **Voice & Relay Daemon (Python 3.12, `uv`):**
   - Swappable `PipeWireNodeAudio` (targeting H570e explicitly), `onnx-asr` CPU STT (`parakeet:v3` / `canary:180m-flash`), local Piper/Kokoro ONNX TTS, optional Phase 4 Realtime Live WebSockets, and `mcp-cordon` redaction.
3. **Layer 1 Desktop Control (`orca-ide computer`):**
   - Default backend for background AT-SPI discovery, clicking, typing, scrolling, `set-value`, and `tree-diff` with zero pointer theft.
4. **Layer 2 Desktop Helper (`hushfin-wayland`, small standalone Rust binary targeting `rustc 1.86+`):**
   - Supplements **only** what Layer 1 lacks:
     - `org.freedesktop.portal.ScreenCast` v5 + PipeWire SHM frames with **`persist_mode=2` / `restore_token`**.
     - Active-window / **ROI crop** pipeline so `5120×1440` preserves native `1:1` readability before encoding.
     - `org.freedesktop.portal.RemoteDesktop` v2 (`NotifyPointerMotionAbsolute`, buttons, scroll, keysyms, drag, hotkeys) in `org.gnome.Mutter.DisplayConfig` logical coordinates.
     - **GNOME-46-safe emergency stop** (out-of-band Unix socket `STOP` + `SIGUSR1` + local Stop pill + optional GNOME custom keybinding — no `GlobalShortcuts` dependency).
   - **Code/Pattern Reuse (Permissive Licenses):**
     - Adapt pure-Rust safety chord/held-key rules (`MIT`, modeled on Freefall `clients/brain/gate/src/rules.rs`) and portal D-Bus/PipeWire frame patterns (`MIT`, fixed for `restore_token` + ultrawide ROI + GNOME abort).
     - Adapt `Envelope` scene/observation fencing, Codex CLI image schema fix, `RepeatGuard`, and post-confirmation pixel-drift `recheck` (`MIT OR Apache-2.0`, modeled on DeskDive `src/mcp.rs` & `src/control/gate.rs`), properly attributing upstream copyright notices in `NOTICE`.

---

## 3. Decision & Consequences

**Decision:** Adopt **Option 5 (Hybrid Layered Architecture)**.

**Positive Consequences:**
- Zero X11 downgrade needed; cleanly fits Ubuntu 24.04 GNOME Wayland.
- Avoids competing orchestrators (`Freefall` brain vs `NEXUS`).
- Zero `$` incremental API spend in Phases 1–3 (`$0` Hybrid local voice + existing Orca stack).
- Preserves remote RTX 3090 VRAM uninterrupted for `qwen4-35b-a3b`.
- Small, auditable codebase where every provider (`STT`, `TTS`, `OrcaAdapter`, `DesktopPerceptor`, `DesktopActuator`, `SafetyGate`) sits behind clean interfaces.

**Trade-offs & Risks:**
- **PipeWire/Portal integration testing:** Freefall's author never ran `clients/linux` on real Linux; we must write real local integration smoke tests in Phase 3 against our live GNOME 46 session (`Dell U4919DW`).
- **Build dependency for `hushfin-wayland`:** Only needed when entering Phase 3 (`libpipewire-0.3-dev` + `clang` check or pure `pipewire` IPC / `zbus`), keeping **Phase 1 & Phase 2 lightweight in Python without touching system Rust or dev headers yet**.

---

## 4. Verification Gates Across Phases

- **Gate 1 (End of Milestone 1):** PipeWire H570e capture/playback isolation + `< 50 ms` barge-in + local STT/TTS latency measured + `mcp-cordon` redaction + read-only `orca-ide` query.
- **Gate 2 (End of Phase 2):** Idempotent bidirectional NEXUS voice round-trip (`--retry-request`), verified separation of TTS barge-in from running workers.
- **Gate 3 (End of Phase 3):** Live `hushfin-wayland` `ScreenCast v5` (`restore_token` + ROI crop) + `RemoteDesktop v2` + GNOME 46 emergency stop `< 50 ms` + local confirmation drift check.
