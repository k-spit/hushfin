"""Tests for opt-in background-audio ducking (`StreamDucker`) with a mocked `pactl` runner."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from hushfin.audio.ducking import (
    DUCK_STATE_FILENAME,
    DuckingError,
    DuckRecord,
    StreamDucker,
    StreamIdentity,
    compute_target_volumes,
    own_process_tree_pids,
    parse_sink_inputs,
    read_journal,
    volumes_match,
    write_journal,
)

OWN_PID = 4242
OWN_CHILD_PID = 4243
FIREFOX_PID = 13684
MPV_PID = 20001


@dataclass
class FakeStream:
    index: int
    volumes: list[int]
    binary: str = "firefox"
    pid: int | None = FIREFOX_PID
    client: str = "94"
    serial: str = ""
    app_name: str = "Firefox"
    channels: tuple[str, ...] = ("front-left", "front-right")
    media_name: str = "Some Song"
    writable: bool = True
    # Native PipeWire clients (pw-play) carry pid/binary on the client, not on the sink-input.
    hide_proc_props: bool = False

    def client_json(self) -> dict[str, object]:
        props: dict[str, object] = {
            "application.name": self.app_name,
            "application.process.binary": self.binary,
        }
        if self.pid is not None:
            props["application.process.id"] = str(self.pid)
            # Decoy: must NOT win over application.process.id (sandboxed clients differ).
            props["pipewire.sec.pid"] = "4162"
        return {"index": int(self.client), "driver": "PipeWire", "properties": props}

    def to_json(self) -> dict[str, object]:
        props: dict[str, object] = {
            "application.name": self.app_name,
            "media.name": self.media_name,
            "object.serial": self.serial or str(self.index),
        }
        if not self.hide_proc_props:
            props["application.process.binary"] = self.binary
            if self.pid is not None:
                props["application.process.id"] = str(self.pid)
        entry: dict[str, object] = {
            "index": self.index,
            "client": self.client,
            "sink": 51,
            "mute": False,
            "corked": False,
            "channel_map": ",".join(self.channels),
            "volume": {
                ch: {"value": v, "value_percent": f"{round(v / 655.36)}%", "db": "0.00 dB"}
                for ch, v in zip(self.channels, self.volumes, strict=True)
            },
            "properties": props,
        }
        if not self.writable:
            entry["volume_writable"] = False
        return entry


class FakePactl:
    """Mocked `pactl` backend with state, so tests can assert exact commands and volumes."""

    def __init__(self, streams: list[FakeStream] | None = None) -> None:
        self.streams: dict[int, FakeStream] = {s.index: s for s in (streams or [])}
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()
        self.list_error: str | None = None
        self.clients_error: str | None = None
        self.fail_set_for: set[int] = set()
        self.raise_oserror = False
        self.on_set: Callable[[int, list[int]], None] | None = None

    def __call__(
        self, args: list[str], env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del timeout
        assert env["LC_ALL"] == "C"
        with self.lock:
            self.calls.append(list(args))
            if self.raise_oserror:
                raise OSError("pactl exploded")
            rest = args[1:]
            if rest == ["--format=json", "list", "sink-inputs"]:
                if self.list_error is not None:
                    return subprocess.CompletedProcess(
                        args, 1, stdout=b"", stderr=self.list_error.encode()
                    )
                payload = json.dumps([s.to_json() for s in self.streams.values()])
                # pactl JSON may contain invalid UTF-8 in names: inject a raw 0xe2 byte.
                raw = payload.encode("utf-8").replace(b"Some Song", b"Some \xe2 Song")
                return subprocess.CompletedProcess(args, 0, stdout=raw, stderr=b"")
            if rest == ["--format=json", "list", "clients"]:
                if self.clients_error is not None:
                    return subprocess.CompletedProcess(
                        args, 1, stdout=b"", stderr=self.clients_error.encode()
                    )
                clients = [s.client_json() for s in self.streams.values()]
                return subprocess.CompletedProcess(
                    args, 0, stdout=json.dumps(clients).encode(), stderr=b""
                )
            if rest[0] == "set-sink-input-volume":
                index = int(rest[1])
                values = [int(v) for v in rest[2:]]
                if index in self.fail_set_for:
                    return subprocess.CompletedProcess(args, 1, stdout=b"", stderr=b"Failure")
                if index not in self.streams:
                    return subprocess.CompletedProcess(args, 1, stdout=b"", stderr=b"No such")
                assert len(values) == len(self.streams[index].volumes)
                if self.on_set is not None:
                    self.on_set(index, values)
                self.streams[index].volumes = values
                return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")
            raise AssertionError(f"ducker issued an unexpected pactl command: {args}")

    def set_calls(self) -> list[list[str]]:
        return [c for c in self.calls if c[1] == "set-sink-input-volume"]


def _make(
    tmp_path: Path,
    pactl: FakePactl,
    *,
    level: int = 15,
    own_pids: set[int] | Callable[[], set[int]] | None = None,
    **kwargs: object,
) -> StreamDucker:
    provider: Callable[[], set[int]]
    if callable(own_pids):
        provider = own_pids
    else:
        pids = own_pids if own_pids is not None else {OWN_PID, OWN_CHILD_PID}
        provider = lambda: set(pids)  # noqa: E731
    return StreamDucker(
        level_percent=level,
        journal_path=tmp_path / "hushfin" / DUCK_STATE_FILENAME,
        pactl_binary="/usr/bin/pactl",
        runner=pactl,
        own_pids_provider=provider,
        start_thread=False,
        **kwargs,  # type: ignore[arg-type]
    )


def _journal(tmp_path: Path) -> Path:
    return tmp_path / "hushfin" / DUCK_STATE_FILENAME


def _wait_for(predicate: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_compute_target_volumes_keeps_balance_and_edges() -> None:
    assert compute_target_volumes([65536, 32768], 15) == (9830, 4915)
    assert compute_target_volumes([65536, 65536], 0) == (0, 0)
    assert compute_target_volumes([65536, 1000], 90) == (58982, 900)
    assert compute_target_volumes([0, 7], 15) == (0, 1)
    assert volumes_match([9830, 4915], [9830, 4915])
    assert not volumes_match([9830, 4915], [9830, 5915])
    assert not volumes_match([9830], [9830, 4915])


def test_parse_sink_inputs_handles_invalid_utf8_and_channel_order() -> None:
    pactl = FakePactl([FakeStream(7, [100, 200])])
    proc = pactl(["pactl", "--format=json", "list", "sink-inputs"], {"LC_ALL": "C"}, 1.0)
    assert b"\xe2" in proc.stdout
    streams = parse_sink_inputs(proc.stdout.decode("utf-8", errors="replace"))
    assert len(streams) == 1
    assert streams[0].identity.index == 7
    assert streams[0].volumes == (100, 200)
    assert streams[0].identity.binary == "firefox"
    assert streams[0].identity.pid == str(FIREFOX_PID)
    with pytest.raises(DuckingError):
        parse_sink_inputs("not json")
    with pytest.raises(DuckingError):
        parse_sink_inputs('{"a": 1}')


def test_level_validation() -> None:
    for bad in (-1, 91, 100, True, 15.0, "15"):
        with pytest.raises(ValueError):
            StreamDucker(
                level_percent=bad,  # type: ignore[arg-type]
                journal_path=Path("/nonexistent/duck.json"),
            )


def test_own_process_tree_pids_includes_self_and_children() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        pids = own_process_tree_pids()
        assert os.getpid() in pids
        assert child.pid in pids
        # A sibling of the test process (our parent) is not part of our tree.
        assert os.getppid() not in pids
    finally:
        child.kill()
        child.wait()


# ---------------------------------------------------------------------------
# Duck / restore
# ---------------------------------------------------------------------------


def test_duck_restore_roundtrip_exact_per_channel_values_and_only_sink_inputs(
    tmp_path: Path,
) -> None:
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768], serial="900"),
            FakeStream(11, [50000, 50000], binary="mpv", pid=MPV_PID, app_name="mpv", client="95"),
        ]
    )
    ducker = _make(tmp_path, pactl)

    assert ducker.begin() is True
    assert ducker.active is True
    assert ducker.poll_once() is True
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert ducker.ducked_indices() == [10, 11]

    # A repeat poll does not re-duck or re-write already ducked streams.
    before = len(pactl.set_calls())
    assert ducker.poll_once() is True
    assert len(pactl.set_calls()) == before

    assert ducker.restore() is True
    assert ducker.active is False
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [50000, 50000]
    assert not _journal(tmp_path).exists()

    # Only `list sink-inputs` and `set-sink-input-volume` were ever issued: never sinks, sources,
    # mute, default devices or source volumes.
    for call in pactl.calls:
        assert call[1:] in (
            ["--format=json", "list", "sink-inputs"],
            ["--format=json", "list", "clients"],
        ) or (call[1] == "set-sink-input-volume")
        joined = " ".join(call)
        for forbidden in ("sink-volume", "source", "mute", "default", "suspend", "move"):
            assert forbidden not in joined.replace("sink-inputs", "").replace(
                "set-sink-input-volume", ""
            )


def test_set_commands_use_raw_per_channel_values(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 32768])])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.set_calls() == [["/usr/bin/pactl", "set-sink-input-volume", "10", "9830", "4915"]]
    ducker.restore()
    assert pactl.set_calls()[-1] == [
        "/usr/bin/pactl",
        "set-sink-input-volume",
        "10",
        "65536",
        "32768",
    ]


def test_mono_stream_and_level_edges(tmp_path: Path) -> None:
    mono = FakeStream(5, [40000], channels=("mono",))
    pactl = FakePactl([mono])
    ducker = _make(tmp_path, pactl, level=0)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[5].volumes == [0]  # silent, not muted
    assert pactl.set_calls() == [["/usr/bin/pactl", "set-sink-input-volume", "5", "0"]]
    assert ducker.restore() is True
    assert pactl.streams[5].volumes == [40000]

    pactl90 = FakePactl([FakeStream(6, [65536, 20000])])
    d90 = _make(tmp_path, pactl90, level=90)
    d90.begin()
    d90.poll_once()
    assert pactl90.streams[6].volumes == [58982, 18000]
    assert d90.restore() is True
    assert pactl90.streams[6].volumes == [65536, 20000]


def test_streams_already_at_or_below_target_are_skipped(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(1, [1, 1]),  # level 90: round(0.9) == 1 -> already at the target
            FakeStream(2, [0, 0], binary="mpv", pid=MPV_PID),  # already silent
            FakeStream(3, [1000, 1], binary="vlc", pid=MPV_PID + 1),  # one channel above target
        ]
    )
    ducker = _make(tmp_path, pactl, level=90)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[1].volumes == [1, 1]
    assert pactl.streams[2].volumes == [0, 0]
    assert pactl.streams[3].volumes == [900, 1]
    assert ducker.ducked_indices() == [3]
    assert {int(c[2]) for c in pactl.set_calls()} == {3}
    ducker.restore()
    assert pactl.streams[3].volumes == [1000, 1]
    assert pactl.streams[1].volumes == [1, 1]


def test_streams_without_writable_volume_are_skipped(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(1, [65536, 65536], writable=False)])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.set_calls() == []
    assert not _journal(tmp_path).exists()
    ducker.restore()


def test_own_streams_are_never_ducked_pid_tree(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(20, [65536, 65536], binary="pw-play", pid=OWN_CHILD_PID, app_name="pw-play"),
            FakeStream(21, [65536, 65536], binary="python3", pid=OWN_PID, app_name="hushfin"),
            # Someone else's pw-play is a foreign stream and must be ducked.
            FakeStream(22, [65536, 65536], binary="pw-play", pid=31337, app_name="pw-play"),
            FakeStream(23, [65536, 65536]),
        ]
    )
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[20].volumes == [65536, 65536]
    assert pactl.streams[21].volumes == [65536, 65536]
    assert pactl.streams[22].volumes == [9830, 9830]
    assert pactl.streams[23].volumes == [9830, 9830]
    assert ducker.ducked_indices() == [22, 23]
    ducker.restore()
    assert all(s.volumes == [65536, 65536] for s in pactl.streams.values())
    touched = {int(c[2]) for c in pactl.set_calls()}
    assert touched == {22, 23}


def test_own_streams_fall_back_to_pw_play_binary_when_pid_approach_unavailable(
    tmp_path: Path,
) -> None:
    def _no_proc() -> set[int]:
        raise OSError("/proc unavailable")

    pactl = FakePactl(
        [
            FakeStream(30, [65536, 65536], binary="pw-play", pid=31337),
            FakeStream(31, [65536, 65536], binary="pw-cat", pid=None),
            FakeStream(32, [65536, 65536], binary="firefox"),
        ]
    )
    ducker = _make(tmp_path, pactl, own_pids=_no_proc)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[30].volumes == [65536, 65536]
    assert pactl.streams[31].volumes == [65536, 65536]
    assert pactl.streams[32].volumes == [9830, 9830]
    ducker.restore()


def test_native_pw_play_stream_pid_comes_from_the_client_not_the_sink_input(
    tmp_path: Path,
) -> None:
    """Real pipewire-pulse: pw-play's sink-input has NO pid/binary; `list clients` has them."""
    pactl = FakePactl(
        [
            FakeStream(
                50,
                [65536, 65536],
                binary="pw-cat",
                pid=OWN_CHILD_PID,
                app_name="pw-play",
                client="2617",
                hide_proc_props=True,
            ),
            FakeStream(51, [65536, 65536], binary="firefox", pid=FIREFOX_PID, client="94"),
        ]
    )
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[50].volumes == [65536, 65536]  # own child of the daemon: skipped
    assert pactl.streams[51].volumes == [9830, 9830]
    assert ducker.ducked_indices() == [51]
    ducker.restore()
    assert pactl.streams[51].volumes == [65536, 65536]
    # The decoy pipewire.sec.pid (4162) never replaces the real application.process.id.
    ids = {r.identity.pid for r in parse_sink_inputs_enriched(pactl)}
    assert "4162" not in ids


def parse_sink_inputs_enriched(pactl: FakePactl) -> list[DuckRecord]:
    ducker = StreamDucker(
        level_percent=15,
        journal_path=Path("/nonexistent/duck.json"),
        pactl_binary="/usr/bin/pactl",
        runner=pactl,
        start_thread=False,
    )
    return [
        DuckRecord(identity=s.identity, original=s.volumes, target=s.volumes)
        for s in ducker._list_streams()
    ]


def test_pw_play_is_recognised_by_app_name_when_client_lookup_fails(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(
                50,
                [65536, 65536],
                binary="pw-cat",
                pid=31337,
                app_name="pw-play",
                client="2617",
                hide_proc_props=True,
            ),
            FakeStream(51, [65536, 65536]),
        ]
    )
    pactl.clients_error = "no clients"
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[50].volumes == [65536, 65536]
    assert pactl.streams[51].volumes == [9830, 9830]
    ducker.restore()
    assert pactl.streams[51].volumes == [65536, 65536]


def test_restore_is_tolerant_when_client_enrichment_is_missing_at_restore_time(
    tmp_path: Path,
) -> None:
    pactl = FakePactl(
        [FakeStream(60, [65536, 65536], client="94", hide_proc_props=True)]
    )
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[60].volumes == [9830, 9830]
    pactl.clients_error = "clients listing down"  # identity lacks pid/binary now
    assert ducker.restore() is True
    assert pactl.streams[60].volumes == [65536, 65536]


def test_stream_without_pid_but_pw_play_binary_is_treated_as_own(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(40, [65536, 65536], binary="pw-play", pid=None)])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    assert pactl.set_calls() == []
    ducker.restore()


def test_journal_written_before_first_change_with_private_mode(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    observed: list[dict[str, object]] = []

    def _on_set(index: int, values: list[int]) -> None:
        journal = _journal(tmp_path)
        assert journal.exists(), "journal must exist before the first volume change"
        st = journal.stat()
        assert stat.S_IMODE(st.st_mode) == 0o600
        assert stat.S_IMODE(journal.parent.stat().st_mode) == 0o700
        observed.append(json.loads(journal.read_text(encoding="utf-8")))
        assert index == 10 and values == [9830, 4915]

    pactl.on_set = _on_set
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()

    assert len(observed) == 1
    entry = observed[0]["streams"][0]  # type: ignore[index]
    assert entry["original"] == [65536, 32768]
    assert entry["target"] == [9830, 4915]
    assert entry["identity"]["index"] == 10
    assert entry["identity"]["binary"] == "firefox"
    assert entry["identity"]["serial"] == "900"
    assert stat.S_IMODE(_journal(tmp_path).stat().st_mode) == 0o600
    pactl.on_set = None
    # No leftover temp files next to the journal.
    assert [p.name for p in _journal(tmp_path).parent.iterdir()] == [DUCK_STATE_FILENAME]

    ducker.restore()
    assert not _journal(tmp_path).exists()


def test_journal_failure_means_no_volume_is_touched(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    errors: list[str] = []
    runtime = tmp_path / "hushfin"
    runtime.mkdir(mode=0o755)
    os.chmod(runtime, 0o755)  # group/other readable: not a private dir -> journal refused
    ducker = _make(tmp_path, pactl, on_error=errors.append)
    ducker.begin()
    with pytest.raises(DuckingError):
        ducker.poll_once()
    assert pactl.set_calls() == []
    ducker.restore()


def test_journal_is_not_written_through_a_symlink(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("do not touch", encoding="utf-8")
    runtime = tmp_path / "hushfin"
    runtime.mkdir(mode=0o700)
    (runtime / DUCK_STATE_FILENAME).symlink_to(victim)
    write_journal(
        runtime / DUCK_STATE_FILENAME,
        [
            DuckRecord(
                identity=StreamIdentity(1, "c", "b", "1", "1", "a"),
                original=(100,),
                target=(15,),
            )
        ],
    )
    assert victim.read_text(encoding="utf-8") == "do not touch"
    assert not (runtime / DUCK_STATE_FILENAME).is_symlink()
    assert stat.S_IMODE((runtime / DUCK_STATE_FILENAME).stat().st_mode) == 0o600


def test_new_stream_appearing_mid_capture_is_ducked_on_next_poll(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    pactl.streams[12] = FakeStream(12, [65536, 65536], binary="chromium", pid=555, client="97")
    ducker.poll_once()
    assert pactl.streams[12].volumes == [9830, 9830]
    ducker.restore()
    assert pactl.streams[12].volumes == [65536, 65536]
    assert pactl.streams[10].volumes == [65536, 65536]


def test_poller_thread_ducks_existing_and_new_streams_and_stops_on_restore(
    tmp_path: Path,
) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    ducker = _make(tmp_path, pactl, poll_interval_s=0.01)
    ducker._start_thread = True
    assert ducker.begin() is True
    assert _wait_for(lambda: pactl.streams[10].volumes == [9830, 9830])
    pactl.streams[13] = FakeStream(13, [30000, 30000], binary="spotify", pid=777, client="98")
    assert _wait_for(lambda: pactl.streams[13].volumes == [4500, 4500])

    assert ducker.restore() is True
    assert pactl.streams[10].volumes == [65536, 65536]
    assert pactl.streams[13].volumes == [30000, 30000]
    calls_after = len(pactl.calls)
    time.sleep(0.08)
    assert len(pactl.calls) == calls_after, "poller must stop after restore"
    assert not any(t.name == "hushfin-ducker" and t.is_alive() for t in threading.enumerate())


def test_stream_that_disappeared_is_ignored_and_others_still_restore(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536]), FakeStream(11, [65536, 65536], pid=9)])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    del pactl.streams[10]
    assert ducker.restore() is True
    assert pactl.streams[11].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()
    assert all(int(c[2]) != 10 or c[3:] == ["9830", "9830"] for c in pactl.set_calls())


def test_user_changed_volume_meanwhile_is_not_overwritten(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536]), FakeStream(11, [65536, 65536], pid=9)])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    pactl.streams[10].volumes = [30000, 30000]  # the user moved the slider
    assert ducker.restore() is True
    assert pactl.streams[10].volumes == [30000, 30000]  # left alone
    assert pactl.streams[11].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()


def test_restore_tolerates_tiny_roundtrip_drift_but_not_real_changes(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    pactl.streams[10].volumes = [9831, 9829]  # pipewire float round-trip noise
    ducker.restore()
    assert pactl.streams[10].volumes == [65536, 65536]


def test_restore_refuses_stream_whose_index_was_reused_by_another_app(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    # The ducked stream ends; another app gets the same index with the same ducked-looking volume.
    pactl.streams[10] = FakeStream(
        10, [9830, 9830], binary="vlc", pid=999, app_name="VLC", client="120", serial="5555"
    )
    sets_before = len(pactl.set_calls())
    assert ducker.restore() is True
    assert len(pactl.set_calls()) == sets_before
    assert pactl.streams[10].volumes == [9830, 9830]


def test_one_failing_stream_does_not_stop_the_others(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 65536]),
            FakeStream(11, [65536, 65536], pid=9),
            FakeStream(12, [65536, 65536], pid=10),
        ]
    )
    errors: list[str] = []
    ducker = _make(tmp_path, pactl, on_error=errors.append)
    ducker.begin()
    ducker.poll_once()

    pactl.fail_set_for = {11}
    assert ducker.restore() is False  # not everything could be restored
    assert pactl.streams[10].volumes == [65536, 65536]
    assert pactl.streams[12].volumes == [65536, 65536]
    assert pactl.streams[11].volumes == [9830, 9830]
    assert errors  # reported
    # The failed one stays journaled so a later recovery can retry it.
    journal = read_journal(_journal(tmp_path))
    assert journal is not None and [r.identity.index for r in journal] == [11]

    pactl.fail_set_for = set()
    ducker.recover_orphans()
    assert pactl.streams[11].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()


def test_failure_while_ducking_one_stream_does_not_block_the_rest(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536]), FakeStream(11, [65536, 65536], pid=9)])
    pactl.fail_set_for = {10}
    errors: list[str] = []
    ducker = _make(tmp_path, pactl, on_error=errors.append)
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[11].volumes == [9830, 9830]
    assert ducker.ducked_indices() == [11]
    assert errors
    ducker.restore()
    assert pactl.streams[11].volumes == [65536, 65536]


def test_hard_cap_auto_restores(tmp_path: Path) -> None:
    now = [100.0]
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    errors: list[str] = []
    ducker = _make(
        tmp_path, pactl, hard_cap_s=300.0, clock=lambda: now[0], on_error=errors.append
    )
    ducker.begin()
    ducker.poll_once()
    assert pactl.streams[10].volumes == [9830, 9830]

    now[0] += 299.0
    assert ducker.poll_once() is True
    assert pactl.streams[10].volumes == [9830, 9830]

    now[0] += 2.0
    assert ducker.poll_once() is False
    assert pactl.streams[10].volumes == [65536, 65536]
    assert ducker.active is False
    assert not _journal(tmp_path).exists()
    assert any("safety cap" in e for e in errors)
    # A new stream after expiry is never ducked again within the dead session.
    pactl.streams[20] = FakeStream(20, [65536, 65536], pid=5)
    assert ducker.poll_once() is False
    assert pactl.streams[20].volumes == [65536, 65536]


def test_hard_cap_also_fires_from_the_poller_thread(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    ducker = _make(tmp_path, pactl, hard_cap_s=0.2, poll_interval_s=0.01)
    ducker._start_thread = True
    ducker.begin()
    assert _wait_for(lambda: pactl.streams[10].volumes == [9830, 9830])
    assert _wait_for(lambda: pactl.streams[10].volumes == [65536, 65536], timeout=3.0)
    assert ducker.active is False


# ---------------------------------------------------------------------------
# Fail open
# ---------------------------------------------------------------------------


def test_pactl_failure_is_fail_open_and_reported_once(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    pactl.list_error = "Connection refused"
    errors: list[str] = []
    ducker = _make(
        tmp_path,
        pactl,
        on_error=errors.append,
        redact=lambda text: text.replace("Connection refused", "[REDACTED]"),
        poll_interval_s=0.01,
    )
    ducker._start_thread = True
    assert ducker.begin() is True  # never raises, never blocks
    assert _wait_for(lambda: bool(errors))
    time.sleep(0.1)
    assert len(errors) == 1, "repeated identical failures are reported once"
    assert "[REDACTED]" in errors[0] and "Connection refused" not in errors[0]
    assert ducker.last_error == errors[0]
    assert pactl.streams[10].volumes == [65536, 65536]
    assert ducker.restore() is True  # nothing was ducked; restore is a no-op and never raises
    assert ducker.active is False


def test_missing_pactl_is_fail_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    errors: list[str] = []
    ducker = StreamDucker(
        level_percent=15,
        journal_path=_journal(tmp_path),
        poll_interval_s=0.01,
        on_error=errors.append,
    )
    assert ducker.begin() is True
    assert _wait_for(lambda: bool(errors))
    assert "pactl" in errors[0]
    assert _wait_for(lambda: ducker.active is False)  # gives up instead of spinning
    assert ducker.restore() is True


def test_runner_exceptions_never_escape(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    pactl.raise_oserror = True
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    with pytest.raises(DuckingError):
        ducker.poll_once()  # direct call surfaces the error; the thread loop swallows it
    assert ducker.restore() is True


# ---------------------------------------------------------------------------
# Orphan recovery
# ---------------------------------------------------------------------------


def _leftover_journal(tmp_path: Path, pactl: FakePactl) -> None:
    ducker = _make(tmp_path, pactl)
    ducker.begin()
    ducker.poll_once()
    # Simulate a crash: the process dies without calling restore(); journal stays behind.
    assert _journal(tmp_path).exists()


def test_orphan_recovery_restores_from_leftover_journal_and_deletes_it(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 32768]), FakeStream(11, [65536, 65536], pid=9)])
    _leftover_journal(tmp_path, pactl)
    assert pactl.streams[10].volumes == [9830, 4915]

    fresh = _make(tmp_path, pactl)  # a new daemon process
    assert fresh.recover_orphans() == 2
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()
    assert fresh.recover_orphans() == 0


def test_orphan_recovery_with_identity_mismatch_does_not_touch_other_stream(
    tmp_path: Path,
) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536], serial="900")])
    _leftover_journal(tmp_path, pactl)
    # After the crash the old stream is gone and a different app reuses index 10 (still looking
    # ducked, because the new app happens to run at exactly the same volume).
    pactl.streams[10] = FakeStream(
        10, [9830, 9830], binary="vlc", pid=999, app_name="VLC", client="120", serial="5555"
    )
    sets_before = len(pactl.set_calls())
    fresh = _make(tmp_path, pactl)
    assert fresh.recover_orphans() == 1
    assert len(pactl.set_calls()) == sets_before
    assert pactl.streams[10].volumes == [9830, 9830]
    assert not _journal(tmp_path).exists()


def test_orphan_recovery_leaves_user_changed_and_gone_streams_alone(tmp_path: Path) -> None:
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 65536]),
            FakeStream(11, [65536, 65536], pid=9),
            FakeStream(12, [65536, 65536], pid=10),
        ]
    )
    _leftover_journal(tmp_path, pactl)
    pactl.streams[10].volumes = [40000, 40000]
    del pactl.streams[11]
    fresh = _make(tmp_path, pactl)
    fresh.recover_orphans()
    assert pactl.streams[10].volumes == [40000, 40000]
    assert pactl.streams[12].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()


def test_orphan_recovery_keeps_journal_when_pactl_is_down(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    _leftover_journal(tmp_path, pactl)
    pactl.list_error = "down"
    fresh = _make(tmp_path, pactl)
    assert fresh.recover_orphans() == 0
    assert _journal(tmp_path).exists()
    assert pactl.streams[10].volumes == [9830, 9830]
    pactl.list_error = None
    assert fresh.recover_orphans() == 1
    assert pactl.streams[10].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()


def test_corrupt_or_unsafe_journals_are_dropped_without_touching_volumes(
    tmp_path: Path,
) -> None:
    pactl = FakePactl([FakeStream(10, [9830, 9830])])
    runtime = tmp_path / "hushfin"
    runtime.mkdir(mode=0o700)
    journal = runtime / DUCK_STATE_FILENAME

    journal.write_text("{ definitely not json", encoding="utf-8")
    os.chmod(journal, 0o600)
    errors: list[str] = []
    ducker = _make(tmp_path, pactl, on_error=errors.append)
    assert ducker.recover_orphans() == 0
    assert not journal.exists() and errors

    # World-readable journal: untrusted.
    journal.write_text('{"version":1,"streams":[]}', encoding="utf-8")
    os.chmod(journal, 0o644)
    assert ducker.recover_orphans() == 0
    assert not journal.exists()

    # Symlink journal: never followed; the link itself is removed, the target is untouched.
    victim = tmp_path / "victim.json"
    victim.write_text('{"version":1,"streams":[]}', encoding="utf-8")
    journal.symlink_to(victim)
    assert ducker.recover_orphans() == 0
    assert not journal.is_symlink() and not journal.exists()
    assert victim.exists()
    assert pactl.set_calls() == []


def test_journal_roundtrip_read_write(tmp_path: Path) -> None:
    path = _journal(tmp_path)
    rec = DuckRecord(
        identity=StreamIdentity(3, "9", "firefox", "123", "77", "Firefox"),
        original=(65536, 60000),
        target=(9830, 9000),
    )
    write_journal(path, [rec])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert read_journal(path) == [rec]
    assert read_journal(tmp_path / "hushfin" / "absent.json") is None


def test_begin_recovers_leftover_journal_before_ducking(tmp_path: Path) -> None:
    pactl = FakePactl([FakeStream(10, [65536, 65536])])
    _leftover_journal(tmp_path, pactl)
    fresh = _make(tmp_path, pactl, poll_interval_s=0.01)
    fresh._start_thread = True
    fresh.begin()
    # The old ducking is undone first, then the stream is ducked afresh for this session.
    def _restored_then_reducked() -> bool:
        calls = [c[3:] for c in pactl.set_calls()]
        # [0] is the crashed session's duck; then recovery restores; then this session re-ducks.
        expected = [["9830", "9830"], ["65536", "65536"], ["9830", "9830"]]
        return calls[:3] == expected and fresh.active

    # The old ducking is restored first, and only then is the stream ducked for this session.
    assert _wait_for(lambda: _restored_then_reducked())
    fresh.restore()
    assert pactl.streams[10].volumes == [65536, 65536]
    assert not _journal(tmp_path).exists()


def test_unrecovered_orphan_journal_survives_pactl_outage_across_startup_begin_and_ticks(
    tmp_path: Path,
) -> None:
    """Blocker 1: transient pactl outage never clobbers orphan journal or double-ducks."""
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768], serial="900"),
            FakeStream(11, [50000, 50000], binary="mpv", pid=MPV_PID, client="95", serial="901"),
        ]
    )
    _leftover_journal(tmp_path, pactl)
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]
    # Another stream starts while the previous daemon is dead.
    pactl.streams[12] = FakeStream(12, [40000, 40000], binary="vlc", pid=MPV_PID + 1, client="96")

    pactl.list_error = "Connection refused"
    errors: list[str] = []
    fresh = _make(tmp_path, pactl, on_error=errors.append)

    # Startup recovery fails: returns 0 and preserves exact original volumes in the journal.
    assert fresh.recover_orphans() == 0
    journal_before = read_journal(_journal(tmp_path))
    assert journal_before is not None
    assert {r.identity.index: r.original for r in journal_before} == {
        10: (65536, 32768),
        11: (50000, 50000),
    }

    # Session starts while pactl is still unavailable: multiple ticks keep retrying without
    # modifying audio streams or overwriting the journal.
    sets_before = len(pactl.set_calls())
    assert fresh.begin() is True
    assert fresh.poll_once() is True
    assert fresh.poll_once() is True
    assert fresh.active is True
    assert len(pactl.set_calls()) == sets_before
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert pactl.streams[12].volumes == [40000, 40000]
    assert read_journal(_journal(tmp_path)) == journal_before

    # pactl recovers: next tick recovers orphans FIRST, then snapshots true originals and ducks.
    pactl.list_error = None
    assert fresh.poll_once() is True
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert pactl.streams[12].volumes == [6000, 6000]

    # Verify ordering: original volumes restored BEFORE any new ducking set-volume calls.
    new_sets = [c[2:] for c in pactl.set_calls()[sets_before:]]
    assert new_sets[:2] == [["10", "65536", "32768"], ["11", "50000", "50000"]]
    assert new_sets[2:] == [
        ["10", "9830", "4915"],
        ["11", "7500", "7500"],
        ["12", "6000", "6000"],
    ]

    # Journal holds true original volumes, never already-ducked or double-ducked levels.
    journal_active = read_journal(_journal(tmp_path))
    assert journal_active is not None
    assert {r.identity.index: r.original for r in journal_active} == {
        10: (65536, 32768),
        11: (50000, 50000),
        12: (40000, 40000),
    }

    assert fresh.restore() is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [50000, 50000]
    assert pactl.streams[12].volumes == [40000, 40000]
    assert not _journal(tmp_path).exists()
    assert errors


def test_partial_orphan_restoration_preserves_remaining_journal_and_retries_across_ticks(
    tmp_path: Path,
) -> None:
    """Partial orphan recovery keeps remaining entries intact and defers new ducking until done."""
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768], serial="900"),
            FakeStream(11, [50000, 50000], binary="mpv", pid=MPV_PID, client="95", serial="901"),
        ]
    )
    _leftover_journal(tmp_path, pactl)
    pactl.streams[12] = FakeStream(12, [40000, 40000], binary="vlc", pid=MPV_PID + 1, client="96")

    # Stream 10 can restore, stream 11 fails set-sink-input-volume.
    pactl.fail_set_for = {11}
    fresh = _make(tmp_path, pactl)
    assert fresh.recover_orphans() == 1
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert pactl.streams[12].volumes == [40000, 40000]
    remaining_journal = read_journal(_journal(tmp_path))
    assert remaining_journal is not None
    assert [(r.identity.index, r.original, r.target) for r in remaining_journal] == [
        (11, (50000, 50000), (7500, 7500))
    ]

    # Begin session while stream 11 still cannot restore: poll ticks keep retrying recovery
    # without ducking streams 10 or 12 or overwriting stream 11's original volume.
    assert fresh.begin() is True
    assert fresh.poll_once() is True
    assert fresh.poll_once() is True
    assert fresh.active is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert pactl.streams[12].volumes == [40000, 40000]
    assert read_journal(_journal(tmp_path)) == remaining_journal

    # Transient list outage mid-retry also preserves remaining state cleanly.
    pactl.list_error = "transient outage"
    assert fresh.poll_once() is True
    assert read_journal(_journal(tmp_path)) == remaining_journal
    pactl.list_error = None

    # Stream 11 becomes restorable: next tick restores 11 to exact original first, then ducks all.
    sets_before_recovery = len(pactl.set_calls())
    pactl.fail_set_for = set()
    assert fresh.poll_once() is True
    new_sets = [c[2:] for c in pactl.set_calls()[sets_before_recovery:]]
    assert new_sets[0] == ["11", "50000", "50000"]
    assert new_sets[1:] == [
        ["10", "9830", "4915"],
        ["11", "7500", "7500"],
        ["12", "6000", "6000"],
    ]
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]
    assert pactl.streams[12].volumes == [6000, 6000]

    assert fresh.restore() is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [50000, 50000]
    assert pactl.streams[12].volumes == [40000, 40000]
    assert not _journal(tmp_path).exists()


def test_recovery_and_restore_report_false_when_orphan_recovery_is_incomplete(
    tmp_path: Path,
) -> None:
    """restore() and internal orphan recovery return False on outage or partial failure."""
    pactl = FakePactl(
        [
            FakeStream(10, [65536, 32768], serial="900"),
            FakeStream(11, [50000, 50000], binary="mpv", pid=MPV_PID, client="95", serial="901"),
        ]
    )
    _leftover_journal(tmp_path, pactl)

    # Full outage: recover_orphans returns 0 and restore returns False while preserving journal.
    pactl.list_error = "down"
    fresh = _make(tmp_path, pactl)
    assert fresh.recover_orphans() == 0
    assert fresh.restore() is False
    assert _journal(tmp_path).exists()
    assert pactl.streams[10].volumes == [9830, 4915]
    assert pactl.streams[11].volumes == [7500, 7500]

    # Partial failure: stream 10 restores, 11 fails -> restore returns False, journal keeps 11.
    pactl.list_error = None
    pactl.fail_set_for = {11}
    assert fresh.restore() is False
    assert pactl.streams[10].volumes == [65536, 32768]
    assert pactl.streams[11].volumes == [7500, 7500]
    remaining = read_journal(_journal(tmp_path))
    assert remaining is not None and [r.identity.index for r in remaining] == [11]

    # Once stream 11 recovers, restore() returns True and cleans up the journal.
    pactl.fail_set_for = set()
    assert fresh.restore() is True
    assert pactl.streams[11].volumes == [50000, 50000]
    assert not _journal(tmp_path).exists()


def test_poller_thread_retries_orphan_recovery_across_ticks_then_ducks_and_restores(
    tmp_path: Path,
) -> None:
    """Real poller thread retries while pactl is down, then recovers, ducks, and restores."""
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    _leftover_journal(tmp_path, pactl)
    assert pactl.streams[10].volumes == [9830, 4915]

    pactl.list_error = "temporary pulse outage"
    fresh = _make(tmp_path, pactl, poll_interval_s=0.01)
    fresh._start_thread = True
    assert fresh.begin() is True

    # Wait for multiple failed recovery poll attempts (each failed attempt calls list twice).
    assert _wait_for(lambda: len(pactl.calls) >= 6, timeout=3.0)
    assert fresh.active is True
    assert pactl.streams[10].volumes == [9830, 4915]
    journal_during = read_journal(_journal(tmp_path))
    assert journal_during is not None and journal_during[0].original == (65536, 32768)

    # Bring pactl back while the poller thread is still running.
    sets_before = len(pactl.set_calls())
    pactl.list_error = None

    def _recovered_and_ducked() -> bool:
        new_sets = [c[2:] for c in pactl.set_calls()[sets_before:]]
        return new_sets[:2] == [["10", "65536", "32768"], ["10", "9830", "4915"]]

    assert _wait_for(_recovered_and_ducked, timeout=3.0)
    assert fresh.active is True
    assert fresh.restore() is True
    assert pactl.streams[10].volumes == [65536, 32768]
    assert not _journal(tmp_path).exists()


def test_wait_until_applied_waits_for_initial_duck_and_respects_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Normal poller thread: wait_until_applied blocks until the first poll applies attenuation.
    pactl = FakePactl([FakeStream(10, [65536, 32768], serial="900")])
    pactl.on_set = lambda _idx, _vals: time.sleep(0.05)
    ducker = _make(tmp_path, pactl, poll_interval_s=0.01)
    ducker._start_thread = True
    assert ducker.begin() is True
    assert ducker.wait_until_applied(timeout_s=1.0) is True
    assert pactl.streams[10].volumes == [9830, 4915]
    assert ducker.restore() is True
    assert pactl.streams[10].volumes == [65536, 32768]

    # 2. Slow/wedged pactl: wait_until_applied returns False after bounded timeout (no lock stall).
    unblock = threading.Event()

    def _slow_runner(
        args: list[str], env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        del env, timeout
        unblock.wait(timeout=2.0)
        return subprocess.CompletedProcess(args, 0, stdout=b"[]", stderr=b"")

    slow_ducker = StreamDucker(
        level_percent=15,
        journal_path=tmp_path / "slow" / DUCK_STATE_FILENAME,
        pactl_binary="/usr/bin/pactl",
        runner=_slow_runner,
        own_pids_provider=lambda: {OWN_PID},
        poll_interval_s=0.05,
        start_thread=True,
    )
    assert slow_ducker.begin() is True
    t0 = time.monotonic()
    assert slow_ducker.wait_until_applied(timeout_s=0.08) is False
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35

    # Cooperative cancel aborts immediately even with a large timeout.
    cancel_ev = threading.Event()
    threading.Timer(0.03, cancel_ev.set).start()
    t1 = time.monotonic()
    assert slow_ducker.wait_until_applied(timeout_s=2.0, cancel_event=cancel_ev) is False
    assert (time.monotonic() - t1) < 0.35
    unblock.set()
    assert slow_ducker.restore() is True

    # 3. Missing pactl unblocks promptly and remains fail-open.
    monkeypatch.setenv("PATH", str(tmp_path / "no_pactl"))
    missing_ducker = StreamDucker(
        level_percent=15,
        journal_path=tmp_path / "missing" / DUCK_STATE_FILENAME,
        poll_interval_s=0.05,
        start_thread=True,
    )
    assert missing_ducker.begin() is True
    t2 = time.monotonic()
    assert missing_ducker.wait_until_applied(timeout_s=1.0) is True
    assert (time.monotonic() - t2) < 0.35
    assert missing_ducker.restore() is True

    # 4. start_thread=False returns True immediately.
    manual = _make(tmp_path, pactl)
    assert manual.begin() is True
    assert manual.wait_until_applied(timeout_s=0.01) is True
    assert manual.restore() is True
