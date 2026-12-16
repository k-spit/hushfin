"""Opt-in background-audio ducking: lower other apps' playback while Hushfin listens.

Music with vocals near the headset microphone can be transcribed into a prompt. While a Hushfin
toggle key is active the per-stream volume of *other applications' playback streams*
(PulseAudio/PipeWire "sink-inputs") is lowered to a configured fraction and afterwards restored
exactly. Only `pactl` is used (stdlib only, no new dependencies).

Safety contract:

* Only sink-inputs are ever touched. Sink/source volumes, mute flags, default devices and any
  source (the microphone) are never changed.
* Hushfin's own audio (cues/TTS played by `pw-play` children of the daemon) is never ducked.
* The exact original per-channel raw volumes are journaled atomically (`0600` file inside the
  `0700` runtime dir, no symlink following) *before* the first change, so a crash cannot leave the
  system quiet: the next daemon start restores from the journal.
* Restoring verifies that it is still the same stream (index + client/binary/pid/serial identity)
  and that its volume still equals what we set; if the user changed it meanwhile it is left alone.
* Everything fails open: a missing/failing `pactl` is reported (redacted) and never raises into the
  capture path. A hard cap restores everything after at most `HARD_RESTORE_CAP_S` seconds.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

PactlRunner = Callable[[list[str], dict[str, str], float], subprocess.CompletedProcess[bytes]]
OwnPidsProvider = Callable[[], set[int]]

DUCK_STATE_FILENAME = "duck-state.json"
JOURNAL_VERSION = 1
HARD_RESTORE_CAP_S = 300.0
DEFAULT_POLL_INTERVAL_S = 0.5
DEFAULT_INITIAL_DUCK_WAIT_S = 0.5
MAX_DUCK_LEVEL_PERCENT = 90
# pipewire-pulse stores volumes as floats; allow a couple of raw units of round-trip drift when
# deciding whether the user changed a stream's volume after we ducked it.
VOLUME_TOLERANCE_RAW = 8
_MAX_JOURNAL_BYTES = 1 << 20
# Fallback own-stream detection (only when the process-tree approach is unavailable).
OWN_PLAYBACK_BINARIES: frozenset[str] = frozenset({"pw-play", "pw-cat"})
# Native PipeWire clients such as pw-play expose NO process id/binary on their sink-input; those
# live on the owning client (`pactl list clients`, matched through the sink-input `client` field).
_CLIENT_ID_KEYS: tuple[str, ...] = ("application.process.id", "pipewire.sec.pid")


class DuckingError(RuntimeError):
    """Raised for `pactl` failures or unsafe/corrupt journal state (never reaches capture)."""


class DuckingUnavailableError(DuckingError):
    """Raised when ducking cannot work at all in this environment (for example no `pactl`)."""


@dataclass(frozen=True, slots=True)
class StreamIdentity:
    """Properties that must match for a sink-input to count as 'the same stream'."""

    index: int
    client: str
    binary: str
    pid: str
    serial: str
    app_name: str

    def matches(self, other: StreamIdentity) -> bool:
        """Same stream? index/client/serial/app name must agree; pid/binary when both are known.

        pid/binary may be missing on one side when the client lookup was unavailable, so they
        only count when both sides carry them.
        """
        if (
            self.index != other.index
            or self.client != other.client
            or self.serial != other.serial
            or self.app_name != other.app_name
        ):
            return False
        if self.pid and other.pid and self.pid != other.pid:
            return False
        return not (self.binary and other.binary and self.binary != other.binary)

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "client": self.client,
            "binary": self.binary,
            "pid": self.pid,
            "serial": self.serial,
            "app_name": self.app_name,
        }

    @staticmethod
    def from_json(raw: Any) -> StreamIdentity:
        if not isinstance(raw, dict):
            raise DuckingError("Journal stream identity must be an object.")
        index = raw.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise DuckingError("Journal stream identity has no integer index.")
        return StreamIdentity(
            index=index,
            client=str(raw.get("client", "")),
            binary=str(raw.get("binary", "")),
            pid=str(raw.get("pid", "")),
            serial=str(raw.get("serial", "")),
            app_name=str(raw.get("app_name", "")),
        )


@dataclass(frozen=True, slots=True)
class SinkInput:
    """Parsed `pactl --format=json list sink-inputs` entry (playback stream of another app)."""

    identity: StreamIdentity
    volumes: tuple[int, ...]
    writable: bool


@dataclass(frozen=True, slots=True)
class DuckRecord:
    """One ducked stream: identity plus the exact original and the applied target volumes."""

    identity: StreamIdentity
    original: tuple[int, ...]
    target: tuple[int, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_json(),
            "original": list(self.original),
            "target": list(self.target),
        }

    @staticmethod
    def from_json(raw: Any) -> DuckRecord:
        if not isinstance(raw, dict):
            raise DuckingError("Journal stream record must be an object.")
        original = _as_int_tuple(raw.get("original"), "original")
        target = _as_int_tuple(raw.get("target"), "target")
        if len(original) != len(target):
            raise DuckingError("Journal stream record has mismatched channel counts.")
        return DuckRecord(
            identity=StreamIdentity.from_json(raw.get("identity")),
            original=original,
            target=target,
        )


def _as_int_tuple(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise DuckingError(f"Journal field {name!r} must be a non-empty list of integers.")
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise DuckingError(f"Journal field {name!r} must contain non-negative integers.")
        out.append(item)
    return tuple(out)


def _pactl_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    return env


def _default_pactl_runner(
    args: list[str],
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[bytes]:
    # Bytes, not text: pactl JSON may contain invalid UTF-8 in stream names (decoded leniently).
    return subprocess.run(
        args,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def pactl_available(pactl_binary: str | None = None) -> bool:
    """Return True when a usable `pactl` executable can be resolved."""
    if pactl_binary:
        return True
    return shutil.which("pactl") is not None


def compute_target_volumes(original: Sequence[int], level_percent: int) -> tuple[int, ...]:
    """Per-channel `round(original * level / 100)`; keeps the left/right balance."""
    return tuple(max(0, round(value * level_percent / 100)) for value in original)


def volumes_match(
    current: Sequence[int],
    expected: Sequence[int],
    *,
    tolerance: int = VOLUME_TOLERANCE_RAW,
) -> bool:
    """True when two per-channel raw volume vectors agree within `tolerance` raw units."""
    if len(current) != len(expected):
        return False
    return all(abs(a - b) <= tolerance for a, b in zip(current, expected, strict=True))


def parse_sink_inputs(raw_json: str) -> list[SinkInput]:
    """Parse `pactl --format=json list sink-inputs` output into stream records."""
    try:
        parsed: Any = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise DuckingError(f"Failed to parse pactl JSON for sink-inputs: {exc}") from exc
    if not isinstance(parsed, list):
        raise DuckingError("Unexpected pactl JSON shape for sink-inputs: expected list.")

    streams: list[SinkInput] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        index_raw = entry.get("index")
        if isinstance(index_raw, bool) or not isinstance(index_raw, int):
            continue
        volume = entry.get("volume")
        if not isinstance(volume, dict) or not volume:
            continue
        channel_order: list[str] = []
        channel_map = entry.get("channel_map")
        if isinstance(channel_map, str):
            channel_order = [c.strip() for c in channel_map.split(",") if c.strip()]
        if not channel_order or any(ch not in volume for ch in channel_order):
            channel_order = [str(k) for k in volume]
        values: list[int] = []
        for channel in channel_order:
            chan = volume.get(channel)
            raw_value = chan.get("value") if isinstance(chan, dict) else None
            if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
                values = []
                break
            values.append(raw_value)
        if not values:
            continue
        props_raw = entry.get("properties")
        props: Mapping[str, Any] = props_raw if isinstance(props_raw, dict) else {}
        identity = StreamIdentity(
            index=index_raw,
            client=str(entry.get("client", "")),
            binary=str(props.get("application.process.binary", "")),
            pid=str(props.get("application.process.id", "")),
            serial=str(props.get("object.serial", "")),
            app_name=str(props.get("application.name", "")),
        )
        writable = entry.get("volume_writable", True) is not False
        streams.append(SinkInput(identity=identity, volumes=tuple(values), writable=writable))
    return streams


def parse_client_processes(raw_json: str) -> dict[str, tuple[str, str]]:
    """Map `pactl list clients` index -> (process id, process binary) for stream enrichment."""
    try:
        parsed: Any = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise DuckingError(f"Failed to parse pactl JSON for clients: {exc}") from exc
    if not isinstance(parsed, list):
        raise DuckingError("Unexpected pactl JSON shape for clients: expected list.")
    clients: dict[str, tuple[str, str]] = {}
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        props = entry.get("properties")
        if not isinstance(props, dict):
            continue
        pid = ""
        for key in _CLIENT_ID_KEYS:
            candidate = str(props.get(key, "")).strip()
            if candidate:
                pid = candidate
                break
        binary = str(props.get("application.process.binary", "")).strip()
        clients[str(entry.get("index", ""))] = (pid, binary)
    return clients


def own_process_tree_pids(root_pid: int | None = None) -> set[int]:
    """Return `root_pid` (default: this process) plus all its live descendants via `/proc`."""
    root = root_pid if root_pid is not None else os.getpid()
    children: dict[int, list[int]] = {}
    seen_any = False
    with os.scandir("/proc") as it:
        for entry in it:
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/stat", "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            seen_any = True
            close = data.rfind(b")")
            fields = data[close + 2 :].split() if close != -1 else []
            if len(fields) < 2:
                continue
            try:
                ppid = int(fields[1])
            except ValueError:
                continue
            children.setdefault(ppid, []).append(int(entry.name))
    if not seen_any:
        raise OSError("/proc is not readable; cannot determine own process tree.")
    result = {root}
    stack = [root]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in result:
                result.add(child)
                stack.append(child)
    return result


# ---------------------------------------------------------------------------
# Journal helpers (atomic write, 0600 file in a private 0700 dir, no symlink following)
# ---------------------------------------------------------------------------


def _open_private_dir(directory: Path, *, create: bool) -> int:
    """Open the journal directory without following a final symlink; require a private dir."""
    if create:
        directory.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
    try:
        fd = os.open(
            directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
    except OSError as exc:
        raise DuckingError(f"Cannot open duck journal directory safely: {exc.strerror}") from exc
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid():
            raise DuckingError("Duck journal directory is not owned by the current user.")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise DuckingError("Duck journal directory must not be accessible by group/other.")
    except BaseException:
        os.close(fd)
        raise
    return fd


def write_journal(path: Path, records: Sequence[DuckRecord]) -> None:
    """Atomically write the duck journal (temp file + rename, `0600`, O_NOFOLLOW)."""
    payload = {
        "version": JOURNAL_VERSION,
        "writer_pid": os.getpid(),
        "written_at": time.time(),
        "streams": [rec.to_json() for rec in records],
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    dir_fd = _open_private_dir(path.parent, create=True)
    tmp_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            stat.S_IRUSR | stat.S_IWUSR,
            dir_fd=dir_fd,
        )
        try:
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write while writing duck journal.")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.rename(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except OSError as exc:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise DuckingError(f"Cannot write duck journal: {exc.strerror or exc}") from exc
    finally:
        os.close(dir_fd)


def delete_journal(path: Path) -> None:
    """Remove the journal (a symlink with that name is removed, never followed)."""
    try:
        dir_fd = _open_private_dir(path.parent, create=False)
    except DuckingError:
        # Directory missing or unsafe: nothing we can safely delete.
        if not path.parent.exists():
            return
        raise
    try:
        os.unlink(path.name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise DuckingError(f"Cannot delete duck journal: {exc.strerror or exc}") from exc
    finally:
        os.close(dir_fd)


def journal_exists(path: Path) -> bool:
    """True when a journal entry (file or symlink) exists; never follows symlinks."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return True


def read_journal(path: Path) -> list[DuckRecord] | None:
    """Read and validate the journal; None when absent. Raises DuckingError if unsafe/corrupt."""
    try:
        dir_fd = _open_private_dir(path.parent, create=False)
    except DuckingError:
        if not path.parent.exists():
            return None
        raise
    try:
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise DuckingError(f"Cannot open duck journal safely: {exc.strerror}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise DuckingError("Duck journal is not a regular file.")
            if st.st_uid != os.getuid():
                raise DuckingError("Duck journal is not owned by the current user.")
            if stat.S_IMODE(st.st_mode) & 0o077:
                raise DuckingError("Duck journal must not be accessible by group/other.")
            if st.st_size > _MAX_JOURNAL_BYTES:
                raise DuckingError("Duck journal is unreasonably large.")
            data = b""
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                data += chunk
                if len(data) > _MAX_JOURNAL_BYTES:
                    raise DuckingError("Duck journal is unreasonably large.")
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)

    try:
        parsed: Any = json.loads(data.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise DuckingError(f"Duck journal is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict) or parsed.get("version") != JOURNAL_VERSION:
        raise DuckingError("Duck journal has an unsupported version.")
    streams = parsed.get("streams")
    if not isinstance(streams, list):
        raise DuckingError("Duck journal has no stream list.")
    return [DuckRecord.from_json(item) for item in streams]


# ---------------------------------------------------------------------------
# The ducker
# ---------------------------------------------------------------------------


class StreamDucker:
    """Duck other apps' playback streams while active; restore them exactly afterwards."""

    def __init__(
        self,
        *,
        level_percent: int = 15,
        journal_path: Path,
        pactl_binary: str | None = None,
        runner: PactlRunner | None = None,
        own_pids_provider: OwnPidsProvider | None = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        hard_cap_s: float = HARD_RESTORE_CAP_S,
        pactl_timeout_s: float = 2.0,
        redact: Callable[[str], str] | None = None,
        on_error: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        start_thread: bool = True,
    ) -> None:
        if isinstance(level_percent, bool) or not isinstance(level_percent, int):
            raise ValueError("duck level must be an integer percentage.")
        if not 0 <= level_percent <= MAX_DUCK_LEVEL_PERCENT:
            raise ValueError(f"duck level must be between 0 and {MAX_DUCK_LEVEL_PERCENT}.")
        self._level = level_percent
        self._journal_path = journal_path
        self._pactl_binary = pactl_binary
        self._runner: PactlRunner = runner if runner is not None else _default_pactl_runner
        self._own_pids_provider: OwnPidsProvider = (
            own_pids_provider if own_pids_provider is not None else own_process_tree_pids
        )
        self._poll_interval_s = max(0.005, float(poll_interval_s))
        self._hard_cap_s = max(0.05, float(hard_cap_s))
        self._timeout_s = max(0.1, float(pactl_timeout_s))
        self._redact = redact
        self.on_error: Callable[[str], None] | None = on_error
        self._clock = clock
        self._start_thread = bool(start_thread)

        self._lock = threading.RLock()
        self._ducked: dict[int, DuckRecord] = {}
        self._recovery_pending = False
        self._active = False
        self._session = 0
        self._started_at = 0.0
        self._stop_event = threading.Event()
        self._first_poll_done = threading.Event()
        self._first_poll_done.set()
        self._thread: threading.Thread | None = None
        self._last_error: str | None = None
        self._reported_errors: set[str] = set()

    # -- introspection (lock-free reads; safe to call from status handlers) -----------------

    @property
    def active(self) -> bool:
        """True while a duck session is running (begin() called, not yet restored/expired)."""
        return self._active

    @property
    def level_percent(self) -> int:
        return self._level

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def journal_path(self) -> Path:
        return self._journal_path

    def ducked_indices(self) -> list[int]:
        with self._lock:
            return sorted(self._ducked)

    # -- pactl plumbing --------------------------------------------------------------------

    def _resolve_pactl(self) -> str:
        if self._pactl_binary:
            return self._pactl_binary
        found = shutil.which("pactl")
        if not found:
            raise DuckingUnavailableError("`pactl` binary not found in PATH.")
        return found

    def _run_pactl(self, args: list[str]) -> str:
        pactl = self._resolve_pactl()
        label = args[0] if not args[0].startswith("--") else " ".join(args[1:3])
        try:
            proc = self._runner([pactl, *args], _pactl_env(), self._timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            raise DuckingError(f"pactl {label} failed: {exc}") from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise DuckingError(f"pactl {label} failed (rc={proc.returncode}): {stderr}")
        return (proc.stdout or b"").decode("utf-8", errors="replace")

    def _list_streams(self) -> list[SinkInput]:
        streams = parse_sink_inputs(self._run_pactl(["--format=json", "list", "sink-inputs"]))
        if not any(not s.identity.pid or not s.identity.binary for s in streams):
            return streams
        try:
            clients = parse_client_processes(self._run_pactl(["--format=json", "list", "clients"]))
        except DuckingError:
            # Enrichment is best effort; own streams are still recognised by their app name.
            return streams
        enriched: list[SinkInput] = []
        for stream in streams:
            ident = stream.identity
            pid, binary = clients.get(ident.client, ("", ""))
            enriched.append(
                replace(
                    stream,
                    identity=replace(
                        ident,
                        pid=ident.pid or pid,
                        binary=ident.binary or binary,
                    ),
                )
            )
        return enriched

    def _set_volume(self, index: int, raw_volumes: Sequence[int]) -> None:
        self._run_pactl(["set-sink-input-volume", str(index), *(str(v) for v in raw_volumes)])

    # -- error reporting (fail open) -------------------------------------------------------

    def _report_error(self, exc: BaseException | str) -> None:
        message = str(exc)
        if self._redact is not None:
            try:
                message = self._redact(message)
            except Exception:
                message = "ducking error (message withheld: redaction failed)"
        self._last_error = message
        if message in self._reported_errors:
            return
        if len(self._reported_errors) > 32:
            self._reported_errors.clear()
        self._reported_errors.add(message)
        callback = self.on_error
        if callback is not None:
            try:
                callback(message)
            except Exception:
                pass

    # -- own-stream detection --------------------------------------------------------------

    def _is_own_stream(self, identity: StreamIdentity, own_pids: set[int] | None) -> bool:
        pid_text = identity.pid.strip()
        pid: int | None = None
        if pid_text.isdigit():
            pid = int(pid_text)
        if own_pids is not None and pid is not None:
            return pid in own_pids
        # PID approach unavailable (no /proc) or the stream carries no pid: only then fall back
        # to the name of Hushfin's own playback helpers (pw-play registers as app name `pw-play`).
        return (
            identity.binary in OWN_PLAYBACK_BINARIES or identity.app_name in OWN_PLAYBACK_BINARIES
        )

    def _current_own_pids(self) -> set[int] | None:
        try:
            return set(self._own_pids_provider())
        except Exception:
            return None

    # -- ducking ---------------------------------------------------------------------------

    def begin(self) -> bool:
        """Start a duck session (non-blocking). Streams are ducked by a small poller thread."""
        with self._lock:
            if self._active:
                return True
            self._active = True
            self._session += 1
            session = self._session
            self._started_at = self._clock()
            self._stop_event = threading.Event()
            stop = self._stop_event
            ready = threading.Event()
            if not self._start_thread:
                ready.set()
            self._first_poll_done = ready
            self._recovery_pending = bool(self._ducked) or journal_exists(self._journal_path)
            if not self._start_thread:
                return True
        try:
            thread = threading.Thread(
                target=self._run_loop,
                args=(session, stop, ready),
                name="hushfin-ducker",
                daemon=True,
            )
            with self._lock:
                if self._session != session or not self._active:
                    ready.set()
                    return False
                thread.start()
                self._thread = thread
        except RuntimeError as exc:  # pragma: no cover - thread start failure is exotic
            self._report_error(f"could not start ducking thread: {exc}")
            ready.set()
            with self._lock:
                if self._session == session:
                    self._active = False
            return False
        return True

    def wait_until_applied(
        self,
        timeout_s: float = DEFAULT_INITIAL_DUCK_WAIT_S,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Wait briefly for the active session's initial duck pass to finish.

        Lock-free with respect to `self._lock` so a slow `pactl` call can never stretch the wait
        beyond `timeout_s`. Returns True once the first poll pass completes (or when no poller
        thread is active), and False if `cancel_event` fired or the timeout elapsed first.
        """
        if cancel_event is not None and cancel_event.is_set():
            return False
        ready = self._first_poll_done
        if ready.is_set():
            return True
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while not ready.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return ready.is_set()
            ready.wait(timeout=min(0.01, remaining))
        return True

    def _run_loop(
        self,
        session: int,
        stop: threading.Event,
        ready: threading.Event,
    ) -> None:
        try:
            while not stop.is_set():
                try:
                    if not self.poll_once(session=session):
                        return
                except DuckingUnavailableError as exc:
                    self._report_error(exc)
                    with self._lock:
                        if self._session == session:
                            self._active = False
                    return
                except Exception as exc:
                    self._report_error(exc)
                finally:
                    ready.set()
                if stop.wait(self._poll_interval_s):
                    return
        finally:
            ready.set()

    def _recover_pending_locked(self) -> bool:
        """Attempt pending leftover/orphan recovery. True once nothing unrecovered remains."""
        if self._ducked:
            ok = self._restore_locked()
        elif journal_exists(self._journal_path):
            ok = self._recover_orphans_locked()
        else:
            ok = True
        if ok or (not self._ducked and not journal_exists(self._journal_path)):
            # Either recovery succeeded, or an untrusted/corrupt journal was dropped so nothing
            # remains to recover.
            self._recovery_pending = False
            return True
        self._recovery_pending = True
        return False

    def poll_once(self, *, session: int | None = None) -> bool:
        """Duck any new foreign playback streams once. Returns False when the session ended."""
        with self._lock:
            if not self._active or (session is not None and session != self._session):
                return False
            if self._clock() - self._started_at >= self._hard_cap_s:
                self._expire_locked()
                return False
            # Never snapshot/duck or overwrite the journal while prior recovery is incomplete.
            if self._recovery_pending or (
                not self._ducked and journal_exists(self._journal_path)
            ):
                if not self._recover_pending_locked():
                    return True
            streams = self._list_streams()
            own_pids = self._current_own_pids()
            live_indices = {s.identity.index for s in streams}
            # Forget records of streams that vanished (their restore would be a no-op anyway).
            pruned = False
            fresh: list[DuckRecord] = []
            for stream in streams:
                ident = stream.identity
                known = self._ducked.get(ident.index)
                if known is not None:
                    if known.identity.matches(ident):
                        continue
                    # Index reused by a different stream: never touch it based on the old record.
                    del self._ducked[ident.index]
                    pruned = True
                if self._is_own_stream(ident, own_pids) or not stream.writable:
                    continue
                target = compute_target_volumes(stream.volumes, self._level)
                if all(cur <= tgt for cur, tgt in zip(stream.volumes, target, strict=True)):
                    continue  # already at or below the target
                fresh.append(DuckRecord(identity=ident, original=stream.volumes, target=target))
            for idx in [i for i in self._ducked if i not in live_indices]:
                del self._ducked[idx]
                pruned = True
            if not fresh:
                if pruned:
                    self._finalize_journal(list(self._ducked.values()))
                return True

            # Journal FIRST (original + target + identity), then touch any volume.
            planned = {**self._ducked, **{rec.identity.index: rec for rec in fresh}}
            write_journal(self._journal_path, list(planned.values()))
            failed = False
            for rec in fresh:
                try:
                    self._set_volume(rec.identity.index, rec.target)
                except DuckingUnavailableError:
                    raise
                except DuckingError as exc:
                    failed = True
                    self._report_error(exc)
                    continue
                self._ducked[rec.identity.index] = rec
            if failed:
                self._finalize_journal(list(self._ducked.values()))
            return True

    def _expire_locked(self) -> None:
        self._report_error(
            f"ducking auto-restored after the {self._hard_cap_s:.0f}s safety cap"
        )
        self._active = False
        self._stop_event.set()
        self._restore_locked()

    # -- restoring -------------------------------------------------------------------------

    def restore(self) -> bool:
        """End the session and restore every still-matching ducked stream. Never raises."""
        thread: threading.Thread | None
        ok = True
        with self._lock:
            self._active = False
            self._stop_event.set()
            self._first_poll_done.set()
            thread = self._thread
            self._thread = None
            try:
                ok = self._restore_locked()
            except Exception as exc:
                self._report_error(exc)
                ok = False
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        return ok

    def close(self) -> None:
        """Alias of `restore()` for shutdown paths."""
        self.restore()

    def _restore_locked(self) -> bool:
        """Restore `self._ducked`; keep journal+records for anything that failed to restore."""
        if not self._ducked:
            if journal_exists(self._journal_path):
                return self._recover_orphans_locked()
            return True
        remaining = self._restore_records(list(self._ducked.values()))
        if remaining is None:
            return False  # could not even list streams: keep everything for a later retry
        self._ducked = {rec.identity.index: rec for rec in remaining}
        self._finalize_journal(remaining)
        return not remaining and not journal_exists(self._journal_path)

    def _finalize_journal(self, remaining: Sequence[DuckRecord]) -> None:
        try:
            if remaining:
                write_journal(self._journal_path, remaining)
            else:
                delete_journal(self._journal_path)
        except DuckingError as exc:
            self._report_error(exc)

    def _restore_records(self, records: Sequence[DuckRecord]) -> list[DuckRecord] | None:
        """Restore matching streams. Returns records to retry later, or None if pactl is down."""
        current: list[SinkInput] | None = None
        for attempt in range(2):
            try:
                current = self._list_streams()
                break
            except DuckingUnavailableError:
                raise
            except DuckingError as exc:
                self._report_error(exc)
                if attempt == 0:
                    time.sleep(0.1)
        if current is None:
            return None
        by_index = {s.identity.index: s for s in current}
        retry: list[DuckRecord] = []
        for rec in records:
            live = by_index.get(rec.identity.index)
            if live is None:
                continue  # stream is gone
            if not live.identity.matches(rec.identity):
                continue  # index now belongs to a different stream: never touch it
            if not volumes_match(live.volumes, rec.target):
                continue  # the user changed the volume meanwhile: leave it alone
            try:
                self._set_volume(rec.identity.index, rec.original)
            except DuckingUnavailableError:
                raise
            except DuckingError as exc:
                self._report_error(exc)
                retry.append(rec)
        return retry

    # -- orphan recovery -------------------------------------------------------------------

    def recover_orphans(self) -> int:
        """Restore streams from a journal left by a crashed/killed daemon, then delete it.

        Returns the number of journaled streams that were resolved (0 when there was no journal,
        it was corrupt/unsafe, or `pactl` was unavailable). Never raises; problems are reported
        through `on_error`/`last_error`.
        """
        with self._lock:
            try:
                recovered, _complete = self._recover_orphans_result_locked()
                return recovered
            except Exception as exc:
                self._report_error(exc)
                return 0

    def _recover_orphans_locked(self) -> bool:
        try:
            _recovered, complete = self._recover_orphans_result_locked()
            return complete
        except DuckingUnavailableError:
            raise
        except DuckingError as exc:
            self._report_error(exc)
            return False

    def _recover_orphans_result_locked(self) -> tuple[int, bool]:
        if not journal_exists(self._journal_path):
            return (0, True)
        try:
            records = read_journal(self._journal_path)
        except DuckingError as exc:
            # Unsafe or corrupt journal: it cannot be trusted. Drop it so it cannot block ducking.
            self._report_error(exc)
            try:
                delete_journal(self._journal_path)
            except DuckingError as del_exc:
                self._report_error(del_exc)
            return (0, False)
        if not records:
            self._finalize_journal([])
            return (0, not journal_exists(self._journal_path))
        remaining = self._restore_records(records)
        if remaining is None:
            return (0, False)  # pactl unavailable: keep the journal for the next attempt
        self._ducked = {rec.identity.index: rec for rec in remaining}
        self._finalize_journal(remaining)
        recovered = len(records) - len(remaining)
        complete = not remaining and not journal_exists(self._journal_path)
        return (recovered, complete)
