# Hushfin — System Architecture

## 1. Architectural Principle: Extend Orca, Never Replace NEXUS

Hushfin acts exclusively as **ears, voice, eyes (on Wayland), and supervised hands** attached to **NEXUS**:

- **NEXUS / Orca owns:** codebase reasoning, project registry, Git worktrees, subagents/workers (`codex`, `antigravity`, `opencode`, `qwen-code`), automations, Bot Items, and approval decisions.
- **Hushfin owns:** PipeWire audio capture/playback, PTT/VAD & turn detection, STT/TTS (or Real-time Multimodal Voice), structured `orca-ide` command/response relay, Wayland ScreenCast + RemoteDesktop actuation supplementing `orca-ide computer`, hardware-level emergency stop, and `mcp-cordon` redaction.

---

## 2. System Topology

```mermaid
flowchart TB
  subgraph AudioLayer["Audio & Turn Engine"]
    H570["Logitech H570e Mic / Speakers (PipeWire Nodes)"]
    PTT["PTT Controller + Energy/Silero VAD"]
    Barge["Playback Controller & Barge-in Flush"]
  end

  subgraph VoiceLayer["Swappable Voice Providers"]
    LocalSTT["Local ONNX STT (onnx-asr CPU / faster-whisper)"]
    LocalTTS["Local ONNX TTS (Piper / Kokoro)"]
    LiveAPI["Cloud Realtime (Gemini Live / OpenAI Realtime)"]
  end

  subgraph RelayLayer["Orca NEXUS Adapter"]
    Router["Intent & Duplicate Guard (UUID idempotency)"]
    CLI["orca-ide --json Client"]
    Watcher["Notification & Item/Worker Poller"]
  end

  subgraph DesktopLayer["Layered Desktop Backend"]
    L1["Layer 1: orca-ide computer (AT-SPI Actions & TreeDiff)"]
    L2["Layer 2: hushfin-wayland Rust Helper (ScreenCast v5 + PipeWire + RemoteDesktop v2)"]
    Sanitizer["mcp-cordon Secret & Path Redaction"]
    Safety["Safety Gate, Drift Recheck & Desktop Lock"]
  end

  Orca["Orca 1.4.308 + NEXUS Home Chat + Workers"]

  H570 --> PTT --> LocalSTT
  PTT --> LiveAPI
  LocalSTT --> Router
  LiveAPI --> Router
  Router --> CLI --> Orca
  Orca --> Watcher --> VoiceLayer
  LocalTTS --> Barge --> H570
  LiveAPI --> Barge
  Orca --> L1
  Orca --> L2
  L1 --> Safety
  L2 --> Sanitizer --> Safety
```

---

## 3. Swappable Interface Contracts

All major subsystems sit behind narrow traits/protocols so no single vendor, model, or desktop backend can lock Hushfin in:

| Interface | Core Methods | Phase 1–2 Impl | Phase 3–4 / Optional Impl |
|---|---|---|---|
| `AudioIO` | `capture_16k()`, `play_24k()`, `flush()`, `target_node()` | `PipeWireNodeAudio` (`sounddevice` / `pw-*` bound explicitly to H570e) | RØDE NT2-A + Scarlett Solo node profile |
| `SttProvider` | `transcribe(pcm, rate, lang) -> Transcript` | `OnnxAsrStt` (`parakeet:v3` / `canary:180m-flash`) | `OpenAICompatStt` (remote GPU `faster-whisper`) |
| `TtsProvider` | `synthesize_stream(text) -> AsyncIter[PcmChunk]` | `PiperOnnxTts` / `KokoroOnnxTts` | `GeminiLiveVoice` / `OpenAIRealtimeVoice` |
| `TurnManager` | `on_ptt_start()`, `on_ptt_end()`, `on_barge_in()`, `interrupt_speech_only()` | PTT state machine (`Idle/Listening/Thinking/Speaking`) | Continuous VAD + Early Intent (`addressed_to_agent`) |
| `OrcaAdapter` | `resolve_nexus_chat()`, `send_to_nexus()`, `wait_turn()`, `read_turn()`, `list_work()`, `message_worker()` | `OrcaCliAdapter` (`orca-ide --json`) | Orca MCP / direct socket bridge (if added upstream) |
| `DesktopPerceptor` | `list_apps()`, `get_a11y_tree()`, `capture_region(target, max_size)` | Read-only (`list-apps`, `get-app-state`) | `PortalScreenCast` (window/ROI PipeWire frames) + optional OCR |
| `DesktopActuator` | `act_a11y()`, `act_pointer_key()`, `verify_no_drift()`, `abort_all()` | Disabled in Phase 1–2 | Layer 1 `orca-ide computer` + Layer 2 `PortalRemoteDesktop` |
| `SafetyGate` | `classify(action)`, `request_confirm()`, `check_lease()`, `scrub(payload)` | PTT + Read-only tool filter + `mcp-cordon` | Freefall-style chord rules + DeskDive drift recheck + Desktop Lease |

---

## 4. Bidirectional Orca NEXUS Integration

Hushfin treats `orca-ide` (verified `v1.4.308`) as a strict structured RPC layer—never typing simulated keystrokes into the Orca GUI window.

### 4.1 Dynamic Session Resolution & Messaging Flow

```mermaid
sequenceDiagram
  actor User
  participant Hushfin as "Hushfin Relay"
  participant Orca as "orca-ide CLI (--json)"
  participant NEXUS as "NEXUS Home Chat"

  User->>Hushfin: Voice PTT ("Ask NEXUS to review my-project")
  Hushfin->>Hushfin: Local STT -> redact secrets (mcp-cordon)
  Hushfin->>Orca: bot chats --bot NEXUS --json
  Orca-->>Hushfin: active Home Chat id (<home-chat-id>)
  Hushfin->>Orca: agent send orca_session_id:<home-chat-id> --retry-request <uuid> --json
  Orca-->>Hushfin: Accepted (requestId)
  Hushfin-->>User: Short ack chime ("Sent to NEXUS")
  Hushfin->>Orca: agent wait <requestId> --timeout 120 --json
  Orca-->>Hushfin: outcome = done
  Hushfin->>Orca: agent read orca_session_id:<home-chat-id> --limit 4 --json
  Orca-->>Hushfin: Latest NEXUS reply text
  Hushfin->>Hushfin: Condense for speech -> TTS chunked stream
  Hushfin-->>User: Speaks concise summary via H570e
  opt User speaks mid-sentence
    User->>Hushfin: Barge-in / "Stop talking"
    Hushfin->>Hushfin: Flush H570e playback ONLY (NEXUS agents untouched)
  end
```

### 4.2 Supported Operations & Separation of Concerns

1. **Duplicate-Request Prevention:** Hushfin generates a deterministic `retry_request` UUID per finalized voice turn before calling `orca-ide agent send ... --retry-request <uuid> --json`. Transient CLI retries never submit duplicate prompts.
2. **Explicit Agent & Session Selection:**
   - Default route: active NEXUS Home Chat (`bot chats --bot NEXUS --json` where `home == true && closed == false`).
   - Explicit status queries ("What are my agents working on?"): read directly via `bot item list --json`, `bot work list --json`, and `agent list --json` **without waking NEXUS** (~200 ms spoken answer instead of waiting for an LLM turn).
   - Directed follow-up ("Tell the my-project worker to..."): routed to NEXUS by default so NEXUS stays orchestrator, or directly to an explicitly named terminal/worker (`orchestration send --to dispatch:<id>`) only when the user names the target and approves direct routing.
3. **Speech Barge-In vs. Agent Abort:**
   - Saying *"Hold on" / "Shut up"* or triggering TTS barge-in **only cancels local audio playback**.
   - Canceling an engineering worker requires an explicit voice confirmation + `orca-ide orchestration worker-stop`, keeping coding agents safe from noisy room interruptions.
4. **Background Notifications:** A lightweight read-only poller diffs `bot item list --json` (newly `Needs you` items, newly finished workers, or automation wakes) and speaks non-intrusive notifications only when the user is idle and TTS is unmuted.

---

## 5. Layered Wayland Desktop Perception & Control (Phase 3)

Hushfin pairs Orca's native provider with a minimal custom Rust binary (`hushfin-wayland`) because neither Freefall nor DeskDive works cleanly on GNOME 46 Wayland out of the box:

- **Layer 1 (`orca-ide computer` — Preferred whenever applicable):**
  - Uses AT-SPI in the background without stealing focus or pointer (`list-apps`, `list-windows`, `get-app-state`, `tree-diff`, `click`, `type-text`, `set-value`, `scroll`, `perform-action`).
  - Ideal for native GTK/Electron/IDE controls where pixel coordinates are unnecessary.
- **Layer 2 (`hushfin-wayland` — Supplements what Layer 1 lacks):**
  - Compiled against system PipeWire & `zbus` (compatible with installed `rustc 1.86.0` / `libei1 1.2.1`), implementing:
    1. **Screenshots & Continuous Frame Ring:** `ScreenCast` v5 + PipeWire SHM (`OpenPipeWireRemote`) with **`persist_mode=2` + `restore_token`** stored under `XDG_STATE_HOME/hushfin/` so GNOME doesn't re-prompt every turn; supports `SOURCE_WINDOW` (private app streaming) and `SOURCE_MONITOR` + **active-window/ROI cropping before downscaling** so our `5120×1440` Dell monitor preserves crisp legible text instead of Freefall's `1706×480` full-screen squash.
    2. **Wayland Pointer, Drag & Hotkeys:** `RemoteDesktop` v2 (`NotifyPointerMotionAbsolute`, `NotifyPointerButton`, `NotifyPointerAxisDiscrete`, `NotifyKeyboardKeysym`), mapped in GNOME logical display coordinates from `org.gnome.Mutter.DisplayConfig`.
    3. **Optional Local OCR / Grounding:** Fast local OCR / crop-grounding triggered *only* on changed regions before invoking an LLM or executing a click.
    4. **Pre-Action Safety & Drift Fencing:** Adapts DeskDive's `Envelope` (`observation_id`, `scene_revision`) and post-confirmation pixel-drift `recheck` plus Freefall's `gate/rules.rs` held-key & destructive-chord rules.
    5. **Desktop Control Lease:** `hushfin-desktop.lock` guarantees at most one actor (human, `hushfin-wayland`, or an explicitly authorized agent session) controls input at a time.

---

## 6. Model Strategy Matrix

| Mode | STT | Reasoning / Orchestrator | Vision / Grounding | TTS | Cost Profile | Latency Profile | Best Phase |
|---|---|---|---|---|---|---|---|
| **Hybrid (Recommended Default)** | Local CPU `onnx-asr` (`parakeet:v3` / `canary:180m-flash`) | Existing **NEXUS** via `orca-ide` (`antigravity` / `codex` / `qwen-code`) | Crop + optional `qwen4` / `NEXUS` VLM only when needed | Local CPU **Piper / Kokoro ONNX** | **$0 incremental API cost** (uses existing Orca setup) | STT `~150–350 ms`; TTS first audio `~100–250 ms`; NEXUS turn `~1.5–5+ s` | **Phases 1–3** |
| **Self-Hosted (Offline + Remote GPU)** | Local CPU `onnx-asr` or remote GPU `faster-whisper` | `qwen4-35b-a3b` on remote RTX 3090 (`127.0.0.1:18188`) | Local GTX 1070 / RX 6800 XT or remote Qwen-VL / Grounder (needs swap/VRAM budget) | Local CPU Piper / GPU Kokoro | **$0 API** (electricity / GPU allocation only) | Low local STT/TTS; LLM TTFT depends on remote queue & VRAM | **Phase 4** (requires explicit remote GPU config approval) |
| **Cloud Real-Time Voice** | Built-in `gemini-4-live` or `gpt-realtime-2.1-mini` WebSocket | Realtime Voice model for banter, **delegating tool calls to NEXUS** | Live JPEG keyframes (`1 fps` ROI) | Built-in streaming 24 kHz PCM | Usage-based (`~$0.75–$32/M` audio tokens depending on tier) | Ultra-low conversational turn latency (`~400–1200 ms` banter) | **Phase 4** optional live mode |

### Remote GPU VRAM Constraint Note
The remote GPU server currently keeps `qwen4-35b-a3b` (`64k` context) loaded on the single RTX 3090 (24 GB VRAM) via `llamaswap`. Running heavy extra GPU vision/speech models simultaneously risks OOM or swapping `qwen4` out; therefore **CPU ONNX (`onnx-asr` + Piper/Kokoro on desktop Ryzen 7 5700X3D + 62 GiB RAM)** is our default local speech runtime in Phases 1–3, preserving remote GPU VRAM uninterrupted for coding agents.
