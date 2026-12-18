# Hushfin — Voice & Wayland Companion for Orca NEXUS

> **Status:** **Milestone 2 (`v0.2.0a1`) implemented** — warm toggle daemon (`hushfin daemon`) with `IDLE`/`LISTENING_NEXUS`/`LISTENING_DICTATE`/`PROCESSING`/`SPEAKING` state machine, extended `SO_PEERCRED` control socket (`TOGGLE NEXUS`, `TOGGLE DICTATE`, `CANCEL`, `STOP`, `PING`, `STATUS`), pure-stdlib 24 kHz audio cues, Wayland `wl-copy` dictation-to-clipboard with secret redaction, opt-in direct Orca NEXUS voice prompt bridge (`orca_prompt_bridge = false` default), and portable `systemd --user` service template — built on Milestone 1's zero-dependency core, fail-closed PipeWire targeting, `< 30 ms` local barge-in, read-only `orca-ide` adapter, and `mcp-cordon` redaction (MIT open-source).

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

## Installation & Quickstart (`v0.2.0a1`)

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

# Optional bilingual German + English local TTS (Kartoffel-TinyVoca + Piper ONNX)
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu 'hushfin[bilingual-tts]'
```

> **German & Bilingual TTS Attribution:** The `[kartoffel-tts]` extra downloads [`SebastianBodza/Kartoffel-TinyVoca-v0.1`](https://huggingface.co/SebastianBodza/Kartoffel-TinyVoca-v0.1) by **Sebastian Bodza** (licensed under **CC-BY-4.0**), offering **74 German voices** at 24 kHz strictly on CPU using its bundled pure-Python German G2P frontend (`dizione`, no `espeak-ng` required). For bilingual per-turn German/English TTS (`tts_bilingual = true`), English replies route to local CPU **Piper ONNX** (`[local-tts]`, e.g. `en_US-lessac-medium.onnx` at 22.05 kHz placed in `$XDG_DATA_HOME/hushfin/voices/`, with graceful fallback to the primary TTS backend if unavailable). The `[local-stt]` extra includes `huggingface-hub>=0.25.0` directly for seamless `onnx-asr` model downloads.

### Milestone 2: Warm Daemon, Toggle Modes & Wayland Dictation

Start the warm background daemon once (preloads local STT/TTS into CPU RAM when enabled, binds the `0600` `SO_PEERCRED`-verified Unix socket at `$XDG_RUNTIME_DIR/hushfin/control.sock`):

```bash
# Unattended end-to-end verification (in-memory audio, MockStt, SynthToneTts, DryRunClipboard)
hushfin daemon --dry-run

# Live warm daemon (CPU-only STT/TTS, audio cues enabled, read-only Orca default)
hushfin daemon --lang auto --stt-model auto --tts-provider kartoffel --tts-voice m10

# Skip eager model preload on startup if desired
hushfin daemon --no-preload
```

Control the running daemon via `hushfin-ctl` (designed for sub-10 ms desktop hotkey dispatch):

```bash
# Press once to start listening in NEXUS mode (chime), press again to stop & process,
# or press during PROCESSING/SPEAKING for immediate local barge-in (< 30 ms PipeWire flush):
hushfin-ctl toggle          # defaults to `nexus` (sends TOGGLE NEXUS)
hushfin-ctl toggle nexus    # explicit NEXUS voice mode
hushfin-ctl toggle dictate  # Wayland clipboard dictation mode (`wl-copy` via stdin)

# Abort immediately during LISTENING/PROCESSING/SPEAKING (zeros PCM, never transcribes/sends/copies):
hushfin-ctl cancel

# Emergency stop (local audio & pending bridge wait only — never stops Orca workers):
hushfin-ctl stop
hushfin-ctl ping
hushfin-ctl status --json
```

#### GNOME Custom Shortcuts (Option C: Toggle NEXUS + Dictate + Cancel)

Because GNOME 46 on Ubuntu 24.04 does not expose the `GlobalShortcuts` Wayland portal, bind `hushfin-ctl` directly in **Settings → Keyboard → View and Customize Shortcuts → Custom Shortcuts**:

| Action | Command | Suggested Shortcut |
|---|---|---|
| Toggle NEXUS Voice (start / stop / barge-in) | `hushfin-ctl toggle nexus` | `Super+Shift+V` (or `Super+Space` / unused media key) |
| Toggle Wayland Dictation (`wl-copy`) | `hushfin-ctl toggle dictate` | `Super+Shift+D` |
| Cancel / Abort Active Turn | `hushfin-ctl cancel` | `Super+Shift+Escape` |
| Emergency Local Audio Stop | `hushfin-ctl stop` | `Super+Ctrl+Escape` |

To surface visible feedback in GNOME when the daemon is stopped (instead of a silent exit code `1`), wrap the shortcut command with `notify-send` (replace `/path/to/hushfin-ctl` if it is not on your desktop session `PATH`):

```bash
sh -c 'hushfin-ctl toggle nexus || notify-send --app-name=Hushfin Hushfin "daemon not running"'
sh -c '/path/to/hushfin-ctl toggle dictate || notify-send --app-name=Hushfin Hushfin "daemon not running"'
```

> **Dictation & Clipboard Safety:** Dictation mode pipes UTF-8 text strictly to `wl-copy --type text/plain;charset=utf-8` via `stdin` (never via CLI `argv` or a shell, always offering explicit plain UTF-8 even for markup- or script-like transcripts) and applies `mcp-cordon` secret redaction by default (`redact_dictation = true`). Install `wl-clipboard` for `wl-copy`. By default, dictation audit events record only metadata (`copied`, `redacted`, `char_count`, `notified`) and omit dictated text (`audit_dictation_text = false`); set `audit_dictation_text = true` only if you explicitly want redacted dictation transcripts in the local `0600` audit log. Desktop notifications (`notify-send --app-name=Hushfin`) are opt-in (`desktop_notifications = false` by default) and always pass only a short, redacted summary.
>
> **Opt-In Focus-Pinned Chat Paste (`dictate_auto_paste` & `dictate_paste_portal`):** Set `dictate_auto_paste = true` in `~/.config/hushfin/config.toml` to attempt a single verified paste into the focused editable chat composer right after `wl-copy` succeeds (default `false` preserves clipboard-only workflows). Hushfin pins the focused editable chat target via AT-SPI when dictation finishes (prioritizing the focused Orca Chat composer), rejects terminals (including embedded xterm panes), password managers/fields, code editors, and non-chat controls fail-closed, re-verifies that the exact same target is still active and focused once text is ready, respects cursor/selection replacement semantics, and never sends `Enter` or invokes send actions. AT-SPI `EditableText` is always tried first for supported native editors/composers.
>
> **GNOME Wayland Keyboard-Only Portal Enrollment (`dictate_paste_portal`):** Native Wayland `orca-ide` uses a Chromium/Electron `contenteditable` ProseMirror chat composer that does not expose AT-SPI `EditableText`. To paste into it with `Ctrl+V` after `wl-copy`, explicitly enroll a keyboard-only `org.freedesktop.portal.RemoteDesktop` v2 grant (never pointer or screen capture; requires `wl-clipboard` plus system Python with `python3-gi` and `gir1.2-atspi-2.0` for the isolated AT-SPI/Gio helpers; normal dictation never triggers a surprise GNOME dialog):
>
> 1. Inspect portal readiness (read-only): `hushfin portal-paste status` (confirm `caller_app_id` matches the daemon context — `""` for `hushfin.service`).
> 2. Personally approve the GNOME Remote Desktop keyboard dialog: `hushfin portal-paste enroll` — toggle **Allow Remote Interaction**, check **Remember This Selection**, and click **Share** (stores the opaque `restore_token` privately at `$XDG_STATE_HOME/hushfin/remote-desktop-paste.json` with `0600` permissions, never logged).
> 3. Enable both opt-ins in `~/.config/hushfin/config.toml`: `dictate_auto_paste = true` and `dictate_paste_portal = true`.
> 4. Scoped verification: focus a disposable/draft Orca chat composer, press Numpad Minus, speak, press Numpad Minus again, confirm text appears in the composer without sending, and inspect `hushfin-ctl status --json` (`last_dictate_paste.backend == "wayland_remote_desktop_portal"`, zero transcript text).
> 5. **Local vs. GNOME Revocation:** Running `hushfin portal-paste revoke` deletes Hushfin's local private token file (immediately preventing Hushfin from attempting portal paste), and intentionally does **not** modify GNOME's `PermissionStore` (`remote-desktop` table), which remains managed by GNOME until revoked or expired there. Before emitting `Ctrl+V`, Hushfin validates non-focus-stealing live selection ownership (bound via an isolated `PR_SET_CHILD_SUBREAPER` monitor to this turn's `wl-copy --type text/plain;charset=utf-8` daemon — zero `wl-paste` calls, detecting plain, identical-text, rich HTML, image, clear, or clipboard-manager takeovers), exact pinned Orca chat AT-SPI focus (immediately before key emission), and non-empty `PermissionStore` data matching the caller `app_id`, failing closed without starting an interactive portal dialog or overwriting newer user clipboard contents when ownership is lost, focus changed, or the grant is unverified. When a turn ends or skips paste, the monitor detaches without terminating `wl-copy` so manual `Ctrl+V` remains usable.

#### Configuration & Opt-In Orca NEXUS Voice Prompt Bridge (`~/.config/hushfin/config.toml`)

Hushfin preserves Milestone 1's **strictly read-only Orca default**: `orca_prompt_bridge = false`. With the bridge disabled, local status queries (*"What is NEXUS waiting on?"*, *"Wie ist der Status?"*) and `DICTATE` clipboard mode work immediately, while general NEXUS prompts fail closed with a spoken notice without writing to Orca.

To opt in to direct NEXUS voice prompts over a dedicated Orca Run (`orchestration run-create`, `send --body-file` with `0600` redacted temp file, and cooperatively cancellable `check --wait`), explicitly enable `orca_prompt_bridge = true` in `~/.config/hushfin/config.toml`:

```toml
# ~/.config/hushfin/config.toml
default_language = "auto"        # "en", "de", or "auto"
orca_prompt_bridge = false       # Opt-in: set true to forward general NEXUS prompts
orca_reply_timeout_s = 90.0      # Range: 1.0 .. 600.0 seconds
# orca_bridge_worktree = "path:/path/to/worktree"   # Optional: Orca workspace hosting the "Hushfin" tab
max_capture_seconds = 120.0      # Range: 5.0 .. 600.0 seconds (bounded capture auto-stop)
audio_cues = true                # Pure-stdlib 24 kHz audio state chimes
redact_dictation = true          # Redact secrets via mcp-cordon before wl-copy
audit_dictation_text = false     # Privacy default: log dictation metadata only (no text)
desktop_notifications = false    # Opt-in best-effort notify-send on dictation copy
dictate_auto_paste = false       # Opt-in: focus-pinned paste into chat composer after wl-copy
dictate_paste_portal = false     # Opt-in: pre-enrolled GNOME RemoteDesktop keyboard-only Ctrl+V for native Orca chat
duck_other_apps = false          # Opt-in: lower other apps' playback while a toggle key is active
duck_level_percent = 15          # Integer 0 .. 90 (0 = silent but not muted)
tts_provider = "auto"            # "auto", "synth", "piper", or "kartoffel"
tts_voice = "m10"                # German voice ID for Kartoffel-TinyVoca (e.g. "m07", "m10")
tts_bilingual = false            # Opt-in: per-turn DE/EN language routing for spoken replies
tts_en_provider = "auto"         # English backend in bilingual mode: "auto", "piper", "synth", "kartoffel"
tts_en_voice = "en_US-lessac-medium"  # Piper voice resolved under $XDG_DATA_HOME/hushfin/voices/<voice>.onnx
# tts_en_model_path = "/path/to/en_US-lessac-medium.onnx"  # Optional explicit English ONNX voice path
```

##### Bilingual Per-Turn German/English TTS Routing (`tts_bilingual`)

Existing single-provider configs remain unchanged (`tts_bilingual = false` default). Setting `tts_bilingual = true` (or passing `--tts-bilingual` to `hushfin daemon` / `listen` / `status`) enables deterministic, zero-dependency per-turn language classification of the actual spoken reply:

- **German replies** (including German sentences with English software/DevOps terms such as *GitHub*, *CI*, *Docker*, *API*, *Merge*, *Commit*, *Pull Request*) route to the German backend (e.g. `KartoffelTinyVocaTts` at `24000 Hz`).
- **English replies** (including English sentences containing German proper nouns or place names) route to the local CPU English ONNX backend (`LocalOnnxTts` via `piper-tts`, default `en_US-lessac-medium` at `22050 Hz` under `$XDG_DATA_HOME/hushfin/voices/`).
- **Short/ambiguous replies** (e.g. `"OK"`, `"Done"`) fall back cleanly to the turn's prompt/STT language as a tie-breaker.
- **Warm preloading & graceful fallback:** `HushfinDaemon` preloads both engines into CPU RAM on startup; if `piper-tts` or the English `.onnx` model is missing, Hushfin stays up and falls back cleanly to the primary backend while surfacing readiness, active/last language, backend, sample rate, and fallback reason in `hushfin doctor --json`, `hushfin-ctl status --json`, and redacted `mcp-cordon` audit events. Per-backend PCM sample rates are preserved directly through `pw-play` (`media.role=Assistant`) alongside two-phase PipeWire music ducking and sub-50 ms barge-in.

##### The `Hushfin` terminal tab (bridge caller identity)

Orca only accepts orchestration commands from a known terminal. A headless `hushfin daemon` (for example under `systemd --user`) has no `ORCA_TERMINAL_HANDLE`, so without an identity Orca fails the first call with `no_active_sender_terminal`. When `orca_prompt_bridge = true`, Hushfin therefore owns one dedicated terminal tab titled **`Hushfin`** in Orca and passes its handle as the caller identity on every bridge call (`run-create --from`, `send --from`, and `check --terminal … --run … --wait`). Replies from NEXUS land in the mailbox of that terminal's Run.

- **Reuse, not tab pile-up:** on first use the bridge looks for an existing live terminal titled `Hushfin` (`orca-ide terminal list --json`) and reuses it, so daemon restarts do not create new tabs. Only if none exists it creates one with `orca-ide terminal create --title Hushfin --keep-open`. Leave the tab open; closing it is harmless, since Hushfin transparently recreates it once and rebuilds its Run (a prompt is never re-sent unless Orca explicitly rejected it before delivery).
- **Orca must be running:** the bridge talks to the running Orca app through `orca-ide`. If Orca is not running, bridge prompts fail with a clear error; status queries and dictation are unaffected.
- **Which workspace hosts the tab (`orca_bridge_worktree`):** Orca binds every terminal to a workspace. By default Hushfin asks for `active` (the workspace containing the daemon's working directory, which for a `systemd --user` service is your home directory). If your Orca has no workspace there, the bridge reports an error asking you to set `orca_bridge_worktree`. Pick any existing Orca workspace using a selector accepted by `orca-ide terminal create --worktree`:

```toml
# ~/.config/hushfin/config.toml
orca_bridge_worktree = "path:/path/to/an/orca/workspace"   # or "name:<display name>", "branch:<branch>", "id:<repo-id>::<path>"
```

  List the available workspaces with `orca-ide worktree ps --json`. The value must be a non-empty string; omit the key to use the `active` default.

##### Bridge mailbox behaviour (one prompt, one answer)

Replies land in the mailbox of the bridge's Run, and a stray extra reply (for example NEXUS answering twice, or a late answer to a prompt that already timed out) must never be spoken for the *next* prompt — that would shift every later answer by one. The bridge therefore:

1. **drains the mailbox before every `send`** with a plain, non-blocking consuming `orca-ide orchestration check --terminal <handle> --run <run> --json` (no `--wait`; it returns the oldest unread FIFO batch and marks it handled; repeated until empty) and remembers the drained message ids;
2. keeps a **bounded in-process set of already seen/delivered message ids** (last 500) and never speaks a message whose id it has seen;
3. **correlates every answer with its prompt by a nonce**: each prompt is sent with a unique subject `Hushfin voice prompt [<8 hex chars>]`, and `orchestration reply --id <msg>` always answers with `Re: <original subject>`. Only a message whose subject starts with `Re:` (case-insensitive) and contains that prompt's exact nonce is spoken. This closes the race where a stray reply lands after the drain: the `check --json` shape carries no timestamp or sequence (only `id`, `type`, `from`, `subject`, `body`), but a stray reply can only carry an earlier prompt's nonce. There is deliberately **no fallback** to other messages; if no matching reply arrives, the bridge keeps waiting on batches without a match (strays are consumed and remembered, never spoken) until `orca_reply_timeout_s` and then reports the normal timeout error. Several matching messages: the newest wins, a sender matching the bot name is only a tie-breaker. A resend of the same prompt after Orca rejected the identity reuses the same nonce, and the audit event logs the nonce.

Everything else is unchanged: terminal identity, own-handle exclusion, `worker_done`/`escalation` ignored, the 700-character spoken cap, redaction, stale-Run-only resend and cancel handling. A failing drain is non-fatal (it is audited, and the seen-id set and the nonce still apply).

#### Opt-in background-audio ducking (`duck_other_apps`)

Music with vocals near the headset microphone can be transcribed into your prompt. With `duck_other_apps = true` Hushfin lowers other apps' **playback streams** while a toggle key is active and restores them exactly afterwards. It is **off by default** and uses only `pactl` (no new dependencies).

```toml
# ~/.config/hushfin/config.toml
duck_other_apps = true
duck_level_percent = 15    # integer 0..90; 0 = silent but not muted
```

- **What is touched:** only `sink-inputs` (other applications' playback streams), via `pactl set-sink-input-volume <index> <raw per-channel volumes>`. Each channel is set to `round(original * level / 100)`, which keeps the left/right balance. Streams already at or below the target are skipped. Streams that start while ducking is active (a new browser tab, for example) are ducked too: a small stoppable thread polls every ~0.5 s.
- **What is never touched:** sink and source volumes, mute flags, default devices, any source (the microphone) and Hushfin's own audio. Cues and TTS are played by `pw-play` children of the daemon and are excluded by process tree (native PipeWire clients carry their pid on the owning client, so Hushfin resolves it via `pactl list clients`; if the pid is unavailable it falls back to the `pw-play`/`pw-cat` application name). Nothing is ever paused.
- **When:** ducking starts right after the microphone-muted check passes and capture starts. In `DICTATE` mode it is restored as soon as capture stops (toggle again, `max_capture_seconds` auto-stop, cancel, error). In `NEXUS` mode it ducks while listening and restores once Orca has accepted the prompt for sending (keeping normal playback while waiting for the reply and preparing TTS), then takes a fresh volume snapshot and ducks again immediately before audible TTS starts so user volume adjustments while waiting become the new restore baseline, and restores promptly when the reply finishes, fails or is interrupted (`CANCEL`, `STOP`, barge-in, shutdown/`SIGTERM`/`SIGINT`). A stale worker from an older turn can never restore or duck for a newer one. A hard cap restores everything after at most 300 s even if the state machine stalls.
- **Exact restore:** the original raw volumes of every ducked stream are restored only if it is still the same stream (same index *and* client/binary/pid/serial identity) and its volume still equals what Hushfin set. If you changed the volume yourself meanwhile it is left alone; if the stream is gone it is ignored; one failing stream never stops the others.
- **Crash recovery:** before the first change Hushfin writes a journal (original and target volumes plus stream identity) atomically to `$XDG_RUNTIME_DIR/hushfin/duck-state.json` (mode `0600` inside the `0700` runtime dir, `O_NOFOLLOW`). On daemon start, before serving, a leftover journal (after a crash or `kill -9`) is restored with the same identity/volume checks and then deleted, even if the option has since been turned off. A corrupt, world-readable or symlinked journal is never trusted: it is dropped without touching any volume.
- **Fail open:** a missing or failing `pactl` is logged (redacted) in `last_error` and the audit log, never delays or blocks recording and never raises into the capture path. If the journal cannot be written safely, nothing is ducked.
- **Visibility:** `hushfin doctor --json` reports `ducking.duck_other_apps`, `ducking.duck_level_percent` and `ducking.pactl_available`; the daemon `STATUS` extra reports `duck_other_apps` and `ducking_active`. `hushfin daemon --dry-run` never ducks.

#### `systemd --user` Service Setup

A portable user unit template is included at [`contrib/systemd/hushfin.service`](contrib/systemd/hushfin.service) (bound to `graphical-session.target` so `WAYLAND_DISPLAY` and PipeWire are available, with `TimeoutStartSec=120`, `Environment=HF_HUB_OFFLINE=1`, and `%h/.local/bin/hushfin` with no hardcoded user paths):

```bash
mkdir -p ~/.config/systemd/user
cp contrib/systemd/hushfin.service ~/.config/systemd/user/hushfin.service
systemctl --user daemon-reload
systemctl --user enable --now hushfin.service
systemctl --user status hushfin.service
```

If Hushfin is installed in a virtualenv (or if you want to pass model flags), add a `systemd --user` drop-in override with `systemctl --user edit hushfin`:

```ini
[Service]
ExecStart=
ExecStart=%h/path/to/hushfin/.venv/bin/hushfin daemon --lang auto --stt-model auto --tts-provider kartoffel --tts-voice m10
```

### Diagnostics, Status, PTT Listen & Benchmarks

```bash
# Inspect PipeWire node matching, clipboard tools, daemon socket reachability, Orca CLI guard & extras
hushfin doctor
hushfin doctor --json

# Read-only NEXUS status snapshot (never mutates Orca items or workers)
hushfin status
hushfin status --json
hushfin status --speak
hushfin status --speak --lang de --tts-provider kartoffel --tts-voice m10

# Interactive Push-to-Talk loop (Milestone 1)
hushfin listen --dry-run --once --lang en
hushfin listen --lang en
hushfin listen --lang de --stt-model canary:180m-flash --tts-provider kartoffel --tts-voice m10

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
