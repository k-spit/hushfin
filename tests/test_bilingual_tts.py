"""Comprehensive tests for bilingual DE/EN TTS routing, detection, config, doctor, and daemon."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import hushfin.cli as cli_mod
from hushfin.audio.pipewire import PLAYBACK_MEDIA_ROLE, PipeWireAudioIO, PipeWireDiscovery
from hushfin.cli import _build_tts_provider, build_parser, run_doctor
from hushfin.config import HushfinConfig, load_config, resolve_piper_voice_model_path
from hushfin.control.socket import ControlSocketServer, send_control_command
from hushfin.daemon import DryRunOrcaReadAdapter, HushfinDaemon
from hushfin.interfaces import (
    AudioDevice,
    AudioHealth,
    DaemonState,
    LanguageCode,
    PcmChunk,
    TtsProvider,
)
from hushfin.orca.bridge import BridgeReply, OrcaVoiceBridge
from hushfin.security.audit import AuditLogger
from hushfin.security.redaction import HushfinRedactor, is_mcp_cordon_available
from hushfin.turn.manager import TurnManager
from hushfin.voice.lang import detect_spoken_language, score_de_en
from hushfin.voice.stt import MockStt
from hushfin.voice.tts import (
    BilingualTtsRouter,
    KartoffelTinyVocaTts,
    LocalOnnxTts,
    MockTts,
    SynthToneTts,
)


def _require_cordon() -> bool:
    return os.environ.get("HUSHFIN_REQUIRE_CORDON", "").strip().lower() in ("1", "true", "yes")


def _write_valid_piper_model(directory: Path, stem: str = "en_US-lessac-medium") -> Path:
    """Create a dummy `.onnx` file paired with a valid Piper `.onnx.json` sidecar."""
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{stem}.onnx"
    model_path.write_bytes(b"fake-onnx")
    sidecar_path = directory / f"{stem}.onnx.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "audio": {"sample_rate": 22050, "quality": "medium"},
                "num_symbols": 256,
                "num_speakers": 1,
                "phoneme_id_map": {"_": [0], "a": [1]},
            }
        ),
        encoding="utf-8",
    )
    return model_path


class _NamedSpyTts:
    """Configurable test TtsProvider with distinct name, sample rate, preload, and failure hooks."""

    def __init__(
        self,
        *,
        name: str,
        sample_rate: int,
        preload_error: Exception | None = None,
        synth_error: Exception | None = None,
        synth_error_after_first: Exception | None = None,
        chunks_per_utterance: int = 3,
        chunk_delay_ms: float = 0.0,
    ) -> None:
        self._name = name
        self._sample_rate = sample_rate
        self._preload_error = preload_error
        self._synth_error = synth_error
        self._synth_error_after_first = synth_error_after_first
        self._chunks_per_utterance = max(1, chunks_per_utterance)
        self._chunk_delay_s = max(0.0, chunk_delay_ms / 1000.0)
        self.preload_calls = 0
        self.utterances: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def preload(self) -> None:
        self.preload_calls += 1
        if self._preload_error is not None:
            raise self._preload_error

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[PcmChunk]:
        self.utterances.append(text)
        if self._synth_error is not None:
            raise self._synth_error
        for idx in range(self._chunks_per_utterance):
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._chunk_delay_s > 0.0 and cancel_event is not None:
                if cancel_event.wait(self._chunk_delay_s):
                    return
            yield PcmChunk(
                data=b"\x01\x02" * 240,
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
                text_segment=text if idx == 0 else "",
            )
            if idx == 0 and self._synth_error_after_first is not None:
                raise self._synth_error_after_first


class _RecordingAudioIO:
    """In-memory AudioIO recording every played chunk's sample rate."""

    def __init__(self, *, play_delay_s: float = 0.0) -> None:
        self.play_delay_s = play_delay_s
        self.played_rates: list[int] = []
        self.capture_started = threading.Event()
        self.tts_play_started = threading.Event()
        self.flush_calls = 0
        self._lock = threading.Lock()
        self._flush_event = threading.Event()
        self._flush_seq = 0

    def target_nodes(self) -> tuple[str | None, str | None]:
        return ("test-in", "test-out")

    def check_health(self) -> AudioHealth:
        return AudioHealth(
            ok=True,
            input_device=AudioDevice(1, "test-in", "Test In", "source", False, "RUNNING"),
            output_device=AudioDevice(2, "test-out", "Test Out", "sink", False, "RUNNING"),
        )

    def capture_16k(
        self,
        stop_event: threading.Event,
        *,
        max_seconds: float = 120.0,
    ) -> bytearray:
        self.capture_started.set()
        stop_event.wait(timeout=min(1.0, max_seconds))
        return bytearray(b"\x10\x20" * 400)

    def play_stream(
        self,
        chunks: Iterator[PcmChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._flush_event.clear()
            start_seq = self._flush_seq
        for idx, chunk in enumerate(chunks):
            if idx == 0:
                self.tts_play_started.set()
            with self._lock:
                flushed = self._flush_event.is_set() or self._flush_seq != start_seq
            if flushed or (cancel_event is not None and cancel_event.is_set()):
                break
            self.played_rates.append(chunk.sample_rate)
            if self.play_delay_s > 0.0 and cancel_event is not None:
                if cancel_event.wait(self.play_delay_s):
                    break
        return (time.perf_counter() - t0) * 1000.0

    def flush(self) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self.flush_calls += 1
            self._flush_seq += 1
            self._flush_event.set()
        return (time.perf_counter() - t0) * 1000.0


class _ScriptedBridge(OrcaVoiceBridge):
    """Test bridge returning a sequence of scripted replies."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(enabled=True)
        self._replies = list(replies)
        self._index = 0
        self.calls: list[tuple[str, LanguageCode]] = []

    def send_prompt(
        self,
        prompt_text: str,
        *,
        language: LanguageCode = "en",
        cancel_event: threading.Event | None = None,
        on_prompt_sent: Callable[[], None] | None = None,
    ) -> BridgeReply:
        del cancel_event
        self.calls.append((prompt_text, language))
        if on_prompt_sent is not None:
            on_prompt_sent()
        reply = self._replies[self._index % len(self._replies)]
        self._index += 1
        return BridgeReply(
            run_id="run_bilingual",
            raw_reply=reply,
            spoken_text=reply,
            latency_ms=2.0,
            redacted=False,
        )


# ---------------------------------------------------------------------------
# 1. Deterministic DE/EN Language Classification & Mixed-Jargon Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "NEXUS hat keine offenen Elemente. Derzeit sind keine Worker aktiv.",
        (
            "Der Pull Request auf GitHub ist bereit zum Merge und die CI Checks "
            "im Docker Container sind grün."
        ),
        "Bitte mache noch einen Commit für die API und pushe den Branch nach GitHub.",
        "CI ist grün, Docker Build und API Tests sind durch.",
        "GitHub Merge Commit für den Pull Request erstellt.",
        "Der Worker hat das Docker Image gebaut und den Pull Request auf GitHub aktualisiert.",
        "Ich habe die API Tests gestartet und warte noch auf das CI Ergebnis.",
        "Alle Checks sind erfolgreich durchgelaufen, wir können jetzt mergen.",
        "Fertig.",
        "Erledigt!",
        "Hat geklappt.",
        "Alles klar, kein Problem.",
        "Passt, ich starte den Build sofort.",
        "I/O Fehler.",
        "A/B Test fehlgeschlagen.",
    ],
)
def test_language_detector_classifies_german_and_german_with_english_tech_jargon(
    text: str,
) -> None:
    # Even if prompt_language was English, German spoken reply MUST route to German.
    det = detect_spoken_language(text, prompt_language="en")
    assert det.language == "de", f"Expected 'de' for {text!r}, got {det}"
    assert det.source == "reply_text"
    assert det.ambiguous is False


@pytest.mark.parametrize(
    "text",
    [
        "NEXUS has no items waiting on you. No agents are actively working right now.",
        (
            "The pull request for the API service passed CI in Berlin, "
            "and Lukas merged the commit."
        ),
        "Your Bäckerei order near Hauptbahnhof is ready to review.",
        "Send the Rechnung invoice to Anna in München please.",
        "The meeting in Hamburg about the Rathaus renovation starts at nine.",
        "Please check the Bahnhofstraße address in Berlin before sending the letter.",
        "I've pushed the commit to GitHub and all Docker checks passed.",
        "It's ready to merge and won't break the API pipeline.",
        "Yes, everything looks good and the tests are passing.",
        "No problem, I'll check the logs right away.",
        "Sorry, that branch doesn't exist yet.",
    ],
)
def test_language_detector_classifies_english_and_english_with_german_names(
    text: str,
) -> None:
    # Even if prompt_language was German, English spoken reply MUST route to English.
    det = detect_spoken_language(text, prompt_language="de")
    assert det.language == "en", f"Expected 'en' for {text!r}, got {det}"
    assert det.source == "reply_text"
    assert det.ambiguous is False


@pytest.mark.parametrize("short_reply", ["OK", "OK.", "Okay", "Done", "Done.", "42", "GitHub CI"])
def test_language_detector_uses_prompt_tiebreaker_for_short_ambiguous_replies(
    short_reply: str,
) -> None:
    det_de = detect_spoken_language(short_reply, prompt_language="de")
    assert det_de.language == "de"
    assert det_de.source == "prompt_language"
    assert det_de.ambiguous is True

    det_en = detect_spoken_language(short_reply, prompt_language="en")
    assert det_en.language == "en"
    assert det_en.source == "prompt_language"
    assert det_en.ambiguous is True

    # When prompt_language is "auto", classify prompt_text as tie-breaker.
    det_prompt_de = detect_spoken_language(
        short_reply,
        prompt_language="auto",
        prompt_text="Bitte starte den Docker Build für das API Projekt.",
    )
    assert det_prompt_de.language == "de"
    assert det_prompt_de.source == "prompt_text"
    assert det_prompt_de.ambiguous is True

    det_prompt_en = detect_spoken_language(
        short_reply,
        prompt_language="auto",
        prompt_text="Please start the Docker build for the API service.",
    )
    assert det_prompt_en.language == "en"
    assert det_prompt_en.source == "prompt_text"
    assert det_prompt_en.ambiguous is True

    # Decisive prompt_text also overrides a static configured prompt_language hint.
    det_override = detect_spoken_language(
        short_reply,
        prompt_language="de",
        prompt_text="Please start the Docker build for the API service.",
    )
    assert det_override.language == "en"
    assert det_override.source == "prompt_text"
    assert det_override.ambiguous is True


def test_language_detector_ignores_urls_paths_versions_and_hashes() -> None:
    de_text = (
        "Der Commit d732690a in /srv/work/src/main.py für v0.2.0a1 auf "
        "https://example.org/the/and/for/with ist fertig."
    )
    det_de = detect_spoken_language(de_text)
    assert det_de.language == "de"

    en_text = (
        "The commit d732690a in /srv/der/die/das/und.py for v0.2.0a1 at "
        "https://example.org/der/und/ist is ready for review."
    )
    det_en = detect_spoken_language(en_text)
    assert det_en.language == "en"

    assert score_de_en("12345 /tmp/foo https://example.org") == (0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. BilingualTtsRouter, Preloading, Fallback & Sample Rate Preservation
# ---------------------------------------------------------------------------


def test_bilingual_router_routes_alternating_turns_and_preserves_sample_rates() -> None:
    de_tts = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    en_tts = _NamedSpyTts(name="piper-onnx", sample_rate=22050)
    router = BilingualTtsRouter(de_tts=de_tts, en_tts=en_tts, default_language="de")
    assert isinstance(router, TtsProvider)
    assert router.name == "bilingual(kartoffel-tinyvoca+piper-onnx)"

    router.preload()
    assert de_tts.preload_calls == 1
    assert en_tts.preload_calls == 1
    snap = router.status_snapshot()
    assert snap["de_preloaded"] is True
    assert snap["en_preloaded"] is True
    assert snap["en_ready"] is True
    assert snap["fallback_active"] is False

    de_chunks = list(
        router.synthesize_stream(
            "Der Pull Request auf GitHub ist bereit zum Merge.",
            prompt_language="en",
        )
    )
    assert de_chunks and all(c.sample_rate == 24000 for c in de_chunks)
    assert len(de_tts.utterances) == 1
    assert len(en_tts.utterances) == 0
    assert router.status_snapshot()["last_language"] == "de"
    assert router.status_snapshot()["last_backend"] == "kartoffel-tinyvoca"
    assert router.status_snapshot()["last_sample_rate"] == 24000

    en_chunks = list(
        router.synthesize_stream(
            "Your Bäckerei order near Hauptbahnhof is ready to review.",
            prompt_language="de",
        )
    )
    assert en_chunks and all(c.sample_rate == 22050 for c in en_chunks)
    assert len(de_tts.utterances) == 1
    assert len(en_tts.utterances) == 1
    assert router.status_snapshot()["last_language"] == "en"
    assert router.status_snapshot()["last_backend"] == "piper-onnx"
    assert router.status_snapshot()["last_sample_rate"] == 22050


def test_bilingual_router_graceful_fallback_on_preload_and_runtime_failure() -> None:
    # 1. Preload failure on English backend falls back cleanly without raising.
    de_tts = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    broken_en = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        preload_error=ImportError("No module named 'piper_tts'"),
    )
    router = BilingualTtsRouter(de_tts=de_tts, en_tts=broken_en)
    router.preload()
    assert de_tts.preload_calls == 1
    assert broken_en.preload_calls == 1
    assert router.en_ready is False
    assert router.name == "bilingual(kartoffel-tinyvoca+fallback)"
    assert router.en_fallback_reason is not None and "piper_tts" in router.en_fallback_reason

    chunks = list(router.synthesize_stream("All checks passed on GitHub."))
    assert chunks and all(c.sample_rate == 24000 for c in chunks)
    assert len(de_tts.utterances) == 1
    assert broken_en.utterances == []
    snap = router.status_snapshot()
    assert snap["last_language"] == "en"
    assert snap["last_backend"] == "kartoffel-tinyvoca"
    assert snap["last_fallback_used"] is True
    assert snap["fallback_active"] is True

    # 2. Runtime pre-first-chunk failure (e.g. --no-preload and missing .onnx model) falls back.
    de_tts2 = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    missing_model_en = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        synth_error=FileNotFoundError("en_US-lessac-medium.onnx not found"),
    )
    router2 = BilingualTtsRouter(de_tts=de_tts2, en_tts=missing_model_en)
    chunks2 = list(router2.synthesize_stream("The build succeeded without errors."))
    assert chunks2 and all(c.sample_rate == 24000 for c in chunks2)
    assert len(de_tts2.utterances) == 1
    assert router2.en_ready is False
    assert router2.status_snapshot()["last_fallback_used"] is True

    # 3. Mid-stream error AFTER first chunk propagates (never replays from the beginning).
    de_tts3 = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    mid_fail_en = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        synth_error_after_first=RuntimeError("mid-stream decode crash"),
    )
    router3 = BilingualTtsRouter(de_tts=de_tts3, en_tts=mid_fail_en)
    with pytest.raises(RuntimeError, match="mid-stream decode crash"):
        list(router3.synthesize_stream("The build succeeded without errors."))
    assert de_tts3.utterances == []


def test_bilingual_router_catches_onnxruntime_and_keyerror_exceptions_gracefully() -> None:
    """Direct Exception subclasses (e.g. onnxruntime InvalidProtobuf) and KeyError fall back."""

    class _FakeOnnxInvalidProtobuf(Exception):
        """Mimics onnxruntime.capi.onnxruntime_pybind11_state.InvalidProtobuf."""

    # 1. Corrupt .onnx raising direct Exception subclass during preload() falls back cleanly.
    de_tts1 = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    corrupt_en = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        preload_error=_FakeOnnxInvalidProtobuf("Protobuf parsing failed"),
    )
    router1 = BilingualTtsRouter(de_tts=de_tts1, en_tts=corrupt_en)
    router1.preload()
    assert router1.en_ready is False
    assert router1.en_fallback_reason is not None
    assert "Protobuf parsing failed" in router1.en_fallback_reason
    chunks1 = list(router1.synthesize_stream("All checks passed and ready to deploy."))
    assert chunks1 and all(c.sample_rate == 24000 for c in chunks1)
    assert len(de_tts1.utterances) == 1

    # 2. Malformed .onnx.json raising KeyError('num_symbols') during preload() falls back cleanly.
    de_tts2 = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
    bad_cfg_en = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        preload_error=KeyError("num_symbols"),
    )
    router2 = BilingualTtsRouter(de_tts=de_tts2, en_tts=bad_cfg_en)
    router2.preload()
    assert router2.en_ready is False
    assert router2.en_fallback_reason is not None
    assert "num_symbols" in router2.en_fallback_reason

    # 3. Runtime synthesis (--no-preload) raising direct Exception subclass or KeyError falls back.
    for exc in (_FakeOnnxInvalidProtobuf("corrupt onnx"), KeyError("num_symbols")):
        de_rt = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000)
        en_rt = _NamedSpyTts(name="piper-onnx", sample_rate=22050, synth_error=exc)
        router_rt = BilingualTtsRouter(de_tts=de_rt, en_tts=en_rt)
        chunks_rt = list(router_rt.synthesize_stream("All checks passed on GitHub."))
        assert chunks_rt and all(c.sample_rate == 24000 for c in chunks_rt)
        assert len(de_rt.utterances) == 1
        assert router_rt.en_ready is False
        assert router_rt.status_snapshot()["last_fallback_used"] is True


def test_bilingual_router_preserves_exact_rates_and_assistant_role_in_pw_play() -> None:
    """Verify PipeWireAudioIO spawns pw-play with exact per-backend --rate and media.role."""
    spawned_cmds: list[list[str]] = []

    class _FakeStdin:
        def write(self, data: Any) -> int:
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd
            self.stdin = _FakeStdin()
            self.stdout = None
            self.stderr = None

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> Any:
        spawned_cmds.append(list(cmd))
        return _FakeProc(cmd)

    class _FakeDiscovery(PipeWireDiscovery):
        def find_output_device(self) -> AudioDevice:
            return AudioDevice(
                index=7,
                name="alsa_output.usb-Test_Headset-00.analog-stereo",
                description="Test Headset",
                kind="sink",
                mute=False,
                state="RUNNING",
            )

    audio = PipeWireAudioIO(
        discovery=_FakeDiscovery(),
        pw_play_binary="/usr/bin/pw-play",
        popen_factory=_fake_popen,
    )
    router = BilingualTtsRouter(
        de_tts=_NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000),
        en_tts=_NamedSpyTts(name="piper-onnx", sample_rate=22050),
    )

    audio.play_stream(router.synthesize_stream("Der Docker Build auf GitHub ist fertig."))
    audio.play_stream(router.synthesize_stream("The Docker build on GitHub is finished."))

    assert len(spawned_cmds) == 2
    de_cmd, en_cmd = spawned_cmds
    assert "--rate" in de_cmd and de_cmd[de_cmd.index("--rate") + 1] == "24000"
    assert "--rate" in en_cmd and en_cmd[en_cmd.index("--rate") + 1] == "22050"
    assert "--media-role" in de_cmd
    assert de_cmd[de_cmd.index("--media-role") + 1] == PLAYBACK_MEDIA_ROLE
    assert en_cmd[en_cmd.index("--media-role") + 1] == PLAYBACK_MEDIA_ROLE


# ---------------------------------------------------------------------------
# 3. Config Backwards Compatibility, Validation & CLI Builder / Doctor
# ---------------------------------------------------------------------------


def test_bilingual_config_defaults_toml_loading_and_validation(tmp_path: Path) -> None:
    cfg_home = tmp_path / "cfg"
    data_home = tmp_path / "data"
    env = {
        "XDG_CONFIG_HOME": str(cfg_home),
        "XDG_DATA_HOME": str(data_home),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }

    defaults = load_config(env=env)
    assert defaults.tts_bilingual is False
    assert defaults.tts_en_provider == "auto"
    assert defaults.tts_en_voice == "en_US-lessac-medium"
    assert defaults.tts_en_model_path is None
    assert defaults.tts_voices_dir == data_home / "hushfin" / "voices"
    assert resolve_piper_voice_model_path(
        defaults.tts_en_voice,
        voices_dir=defaults.tts_voices_dir,
    ) == (data_home / "hushfin" / "voices" / "en_US-lessac-medium.onnx")

    # Existing single-provider config stays single-provider (backwards compatible).
    toml_path = cfg_home / "hushfin" / "config.toml"
    toml_path.parent.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(
        '[hushfin]\ntts_provider = "kartoffel"\ntts_voice = "m07"\n',
        encoding="utf-8",
    )
    single_cfg = load_config(env=env)
    assert single_cfg.tts_bilingual is False
    single_provider = _build_tts_provider(single_cfg)
    assert isinstance(single_provider, KartoffelTinyVocaTts)
    assert single_provider._voice == "m07"

    # Full bilingual TOML config loads cleanly.
    custom_en = tmp_path / "custom" / "en_US-amy-medium.onnx"
    toml_path.write_text(
        "[hushfin]\n"
        'tts_provider = "kartoffel"\n'
        'tts_voice = "m07"\n'
        "tts_bilingual = true\n"
        'tts_en_provider = "piper"\n'
        'tts_en_voice = "en_US-lessac-medium"\n'
        f'tts_en_model_path = "{custom_en}"\n',
        encoding="utf-8",
    )
    bi_cfg = load_config(env=env)
    assert bi_cfg.tts_bilingual is True
    assert bi_cfg.tts_en_provider == "piper"
    assert bi_cfg.tts_en_voice == "en_US-lessac-medium"
    assert bi_cfg.tts_en_model_path == custom_en

    # Validation rejects bad types, unknown providers, and path-traversal voice names.
    invalid_tomls = [
        'tts_bilingual = "yes"\n',
        'tts_en_provider = "bogus"\n',
        'tts_en_voice = ""\n',
        'tts_en_voice = "../escape"\n',
        'tts_en_voice = "sub/voice"\n',
        'tts_en_voice = ".hidden"\n',
    ]
    for bad in invalid_tomls:
        toml_path.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(env=env)


def test_cli_build_bilingual_tts_provider_fallback_and_parser_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    voices_dir = tmp_path / "voices"
    en_onnx = _write_valid_piper_model(voices_dir, "en_US-lessac-medium")

    # 1. Both German (Kartoffel) and English (Piper) available -> BilingualTtsRouter ready.
    monkeypatch.setattr(cli_mod, "is_local_tts_available", lambda: True)
    monkeypatch.setattr(cli_mod, "is_kartoffel_tts_available", lambda: True)
    cfg_ready = HushfinConfig(
        tts_provider="kartoffel",
        tts_voice="m07",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-lessac-medium",
        tts_voices_dir=voices_dir,
    )
    provider = _build_tts_provider(cfg_ready)
    assert isinstance(provider, BilingualTtsRouter)
    assert isinstance(provider.de_tts, KartoffelTinyVocaTts)
    assert isinstance(provider.en_tts, LocalOnnxTts)
    assert provider.en_ready is True

    # 2. Missing piper-tts -> BilingualTtsRouter still created with graceful fallback!
    monkeypatch.setattr(cli_mod, "is_local_tts_available", lambda: False)
    provider_no_piper = _build_tts_provider(cfg_ready)
    assert isinstance(provider_no_piper, BilingualTtsRouter)
    assert provider_no_piper.en_ready is False
    assert provider_no_piper.en_fallback_reason is not None
    assert "piper-tts" in provider_no_piper.en_fallback_reason

    # 3. Missing English .onnx file -> graceful fallback!
    monkeypatch.setattr(cli_mod, "is_local_tts_available", lambda: True)
    cfg_missing_model = HushfinConfig(
        tts_provider="synth",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-missing-voice",
        tts_voices_dir=voices_dir,
    )
    provider_missing = _build_tts_provider(cfg_missing_model)
    assert isinstance(provider_missing, BilingualTtsRouter)
    assert isinstance(provider_missing.de_tts, SynthToneTts)
    assert provider_missing.en_ready is False
    assert provider_missing.en_fallback_reason is not None
    assert "not found" in provider_missing.en_fallback_reason

    # 3b. Present `.onnx` without `.onnx.json` sidecar -> graceful fallback!
    no_sidecar_onnx = voices_dir / "en_US-nosidecar.onnx"
    no_sidecar_onnx.write_bytes(b"fake-onnx")
    cfg_no_sidecar = HushfinConfig(
        tts_provider="synth",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-nosidecar",
        tts_voices_dir=voices_dir,
    )
    provider_no_sidecar = _build_tts_provider(cfg_no_sidecar)
    assert isinstance(provider_no_sidecar, BilingualTtsRouter)
    assert provider_no_sidecar.en_ready is False
    assert provider_no_sidecar.en_fallback_reason is not None
    assert "sidecar not found" in provider_no_sidecar.en_fallback_reason

    # 3c. Present `.onnx` with malformed/incomplete `.onnx.json` -> graceful fallback!
    bad_json_onnx = voices_dir / "en_US-badjson.onnx"
    bad_json_onnx.write_bytes(b"fake-onnx")
    (voices_dir / "en_US-badjson.onnx.json").write_text("{not-json", encoding="utf-8")
    cfg_bad_json = HushfinConfig(
        tts_provider="synth",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-badjson",
        tts_voices_dir=voices_dir,
    )
    provider_bad_json = _build_tts_provider(cfg_bad_json)
    assert isinstance(provider_bad_json, BilingualTtsRouter)
    assert provider_bad_json.en_ready is False
    assert provider_bad_json.en_fallback_reason is not None
    assert "invalid JSON" in provider_bad_json.en_fallback_reason

    empty_obj_onnx = voices_dir / "en_US-emptyobj.onnx"
    empty_obj_onnx.write_bytes(b"fake-onnx")
    (voices_dir / "en_US-emptyobj.onnx.json").write_text("{}", encoding="utf-8")
    cfg_empty_obj = HushfinConfig(
        tts_provider="synth",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-emptyobj",
        tts_voices_dir=voices_dir,
    )
    provider_empty_obj = _build_tts_provider(cfg_empty_obj)
    assert isinstance(provider_empty_obj, BilingualTtsRouter)
    assert provider_empty_obj.en_ready is False
    assert provider_empty_obj.en_fallback_reason is not None
    assert "missing required Piper metadata" in provider_empty_obj.en_fallback_reason

    # 4. Parser supports bilingual flags on daemon, listen, and status.
    parser = build_parser()
    for subcmd in ("daemon", "listen", "status"):
        args = parser.parse_args(
            [
                subcmd,
                "--tts-bilingual",
                "--tts-en-provider",
                "piper",
                "--tts-en-voice",
                "en_US-lessac-medium",
                "--tts-en-model",
                str(en_onnx),
            ]
        )
        assert args.tts_bilingual is True
        assert args.tts_en_provider == "piper"
        assert args.tts_en_voice == "en_US-lessac-medium"
        assert args.tts_en_model == en_onnx

    no_bi = parser.parse_args(["daemon", "--no-tts-bilingual"])
    assert no_bi.tts_bilingual is False


def test_doctor_json_surfaces_bilingual_readiness_redaction_and_live_daemon_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    if _require_cordon():
        assert is_mcp_cordon_available() is True

    voices_dir = tmp_path / "secret-proj" / "voices"
    _write_valid_piper_model(voices_dir, "en_US-lessac-medium")

    monkeypatch.setattr(cli_mod, "is_local_tts_available", lambda: True)
    monkeypatch.setattr(cli_mod, "is_kartoffel_tts_available", lambda: True)

    sock_path = short_sock_dir / "bi" / "c.sock"
    with ControlSocketServer(
        sock_path,
        on_stop=lambda: 0.0,
        on_status=lambda: {
            "state": "IDLE",
            "tts_provider": "bilingual(kartoffel-tinyvoca+piper-onnx)",
            "tts_bilingual": True,
            "tts_active_language": None,
            "tts_active_backend": None,
            "tts_last_language": "en",
            "tts_last_backend": "piper-onnx",
            "tts_last_sample_rate": 22050,
        },
        install_sigusr1=False,
    ):
        cfg = HushfinConfig(
            tts_provider="kartoffel",
            tts_voice="m07",
            tts_bilingual=True,
            tts_en_provider="piper",
            tts_en_voice="en_US-lessac-medium",
            tts_voices_dir=voices_dir,
            exclude_projects=("secret-proj",),
            audit_dir=tmp_path / "audit",
            control_socket_path=sock_path,
        )
        report = run_doctor(cfg)

    bi = report["bilingual_tts"]
    assert bi["enabled"] is True
    assert bi["ready"] is True
    assert bi["de_provider"] == "kartoffel"
    assert bi["de_voice"] == "m07"
    assert bi["de_ready"] is True
    assert bi["en_provider"] == "piper"
    assert bi["en_voice"] == "en_US-lessac-medium"
    assert bi["en_model_exists"] is True
    assert bi["en_config_exists"] is True
    assert bi["en_config_valid"] is True
    assert bi["en_ready"] is True
    assert bi["fallback_active"] is False
    # Excluded project name in path must be redacted!
    assert "secret-proj" not in str(bi["en_model_path"])
    assert "[REDACTED:excluded_project]" in str(bi["en_model_path"])
    # Live daemon status surfaced!
    assert bi["active_daemon_tts_provider"] == "bilingual(kartoffel-tinyvoca+piper-onnx)"
    assert bi["active_daemon_tts_bilingual"] is True
    assert bi["active_daemon_tts_language"] == "en"
    assert bi["active_daemon_tts_backend"] == "piper-onnx"
    assert bi["active_daemon_tts_sample_rate"] == 22050


def test_doctor_json_flags_missing_and_malformed_piper_sidecar_and_auto_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    monkeypatch.setattr(cli_mod, "is_local_tts_available", lambda: True)
    monkeypatch.setattr(cli_mod, "is_kartoffel_tts_available", lambda: True)

    voices_dir = tmp_path / "secret-proj" / "voices"
    voices_dir.mkdir(parents=True)
    # 1. Missing `.onnx.json` sidecar -> must NOT report false-green en_ready!
    (voices_dir / "en_US-lessac-medium.onnx").write_bytes(b"fake-onnx")
    cfg_missing_sidecar = HushfinConfig(
        tts_provider="kartoffel",
        tts_voice="m07",
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-lessac-medium",
        tts_voices_dir=voices_dir,
        exclude_projects=("secret-proj",),
        audit_dir=tmp_path / "audit",
        control_socket_path=short_sock_dir / "no.sock",
    )
    rep1 = run_doctor(cfg_missing_sidecar)["bilingual_tts"]
    assert rep1["en_model_exists"] is True
    assert rep1["en_config_exists"] is False
    assert rep1["en_config_valid"] is False
    assert rep1["en_ready"] is False
    assert rep1["ready"] is False
    assert rep1["fallback_active"] is True
    assert "sidecar not found" in str(rep1["fallback_reason"])
    assert "secret-proj" not in str(rep1["fallback_reason"])

    # 2. Malformed `{}` `.onnx.json` sidecar -> en_config_exists=True, en_config_valid=False.
    (voices_dir / "en_US-lessac-medium.onnx.json").write_text("{}", encoding="utf-8")
    rep2 = run_doctor(cfg_missing_sidecar)["bilingual_tts"]
    assert rep2["en_model_exists"] is True
    assert rep2["en_config_exists"] is True
    assert rep2["en_config_valid"] is False
    assert rep2["en_ready"] is False
    assert rep2["ready"] is False
    assert rep2["fallback_active"] is True
    assert "missing required Piper metadata" in str(rep2["fallback_reason"])

    # 3. `tts_provider="auto"` + explicit `tts_model_path` aligns doctor with `_build_tts_provider`.
    de_onnx = _write_valid_piper_model(voices_dir, "de_DE-thorsten-medium")
    _write_valid_piper_model(voices_dir, "en_US-lessac-medium")
    cfg_auto_piper = HushfinConfig(
        tts_provider="auto",
        tts_model_path=de_onnx,
        tts_bilingual=True,
        tts_en_provider="piper",
        tts_en_voice="en_US-lessac-medium",
        tts_voices_dir=voices_dir,
        audit_dir=tmp_path / "audit",
        control_socket_path=short_sock_dir / "no.sock",
    )
    rep3 = run_doctor(cfg_auto_piper)["bilingual_tts"]
    built = _build_tts_provider(cfg_auto_piper)
    assert isinstance(built, BilingualTtsRouter)
    assert isinstance(built.de_tts, LocalOnnxTts)
    assert rep3["de_provider"] == "piper"
    assert rep3["de_ready"] is True
    assert rep3["ready"] is True


# ---------------------------------------------------------------------------
# 4. HushfinDaemon End-to-End Bilingual Routing, Status Socket, Audit & Barge-In
# ---------------------------------------------------------------------------


def test_daemon_bilingual_turns_status_socket_and_redacted_audit(
    tmp_path: Path,
    short_sock_dir: Path,
) -> None:
    if _require_cordon():
        assert is_mcp_cordon_available() is True

    secret = "ghp_" + "B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9"
    redactor = HushfinRedactor(exclude_projects=("secret-proj",))
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)

    audio = _RecordingAudioIO()
    stt = MockStt(
        (
            "Bitte prüfe den Pull Request auf GitHub.",
            "Please review the Bäckerei order near Hauptbahnhof.",
            "Ist der Docker Build durch?",
        )
    )
    de_tts = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000, chunks_per_utterance=2)
    en_tts = _NamedSpyTts(name="piper-onnx", sample_rate=22050, chunks_per_utterance=2)
    router = BilingualTtsRouter(de_tts=de_tts, en_tts=en_tts, default_language="de")
    bridge = _ScriptedBridge(
        [
            f"Der Pull Request auf GitHub für secret-proj mit Token {secret} ist bereit zum Merge.",
            "Your Bäckerei order near Hauptbahnhof passed review and is ready to pick up.",
            "OK",
        ]
    )

    sock_path = short_sock_dir / "d_bi" / "c.sock"
    daemon = HushfinDaemon(
        audio=audio,
        stt=stt,
        tts=router,
        redactor=redactor,
        audit_logger=audit,
        orca_read=DryRunOrcaReadAdapter(),
        orca_bridge=bridge,
        orca_prompt_bridge=True,
        socket_path=sock_path,
        language="auto",
        audio_cues=False,
        preload=True,
        install_sigusr1=False,
    )

    assert daemon.preload_models() is True
    assert de_tts.preload_calls == 1
    assert en_tts.preload_calls == 1

    with daemon.start_server():
        # Turn 1: German reply with English tech terms + secret -> Kartoffel (24000 Hz)
        assert daemon.handle_toggle("nexus").ok is True
        assert audio.capture_started.wait(timeout=1.0) is True
        assert daemon.handle_toggle("nexus").ok is True
        assert daemon.wait_for_idle(timeout=2.0) is True

        st1 = send_control_command(sock_path, "STATUS", timeout=1.0)
        assert st1.ok is True
        assert st1.extra["tts_bilingual"] is True
        assert st1.extra["tts_last_language"] == "de"
        assert st1.extra["tts_last_backend"] == "kartoffel-tinyvoca"
        assert st1.extra["tts_last_sample_rate"] == 24000
        assert st1.extra["tts_bilingual_status"]["en_ready"] is True

        # Turn 2: English reply with German proper nouns -> Piper (22050 Hz)
        audio.capture_started.clear()
        assert daemon.handle_toggle("nexus").ok is True
        assert audio.capture_started.wait(timeout=1.0) is True
        assert daemon.handle_toggle("nexus").ok is True
        assert daemon.wait_for_idle(timeout=2.0) is True

        st2 = send_control_command(sock_path, "STATUS", timeout=1.0)
        assert st2.ok is True
        assert st2.extra["tts_last_language"] == "en"
        assert st2.extra["tts_last_backend"] == "piper-onnx"
        assert st2.extra["tts_last_sample_rate"] == 22050

        # Turn 3: Short ambiguous "OK" reply after German prompt -> tie-breaker DE (24000 Hz)
        audio.capture_started.clear()
        assert daemon.handle_toggle("nexus").ok is True
        assert audio.capture_started.wait(timeout=1.0) is True
        assert daemon.handle_toggle("nexus").ok is True
        assert daemon.wait_for_idle(timeout=2.0) is True

        st3 = send_control_command(sock_path, "STATUS", timeout=1.0)
        assert st3.extra["tts_last_language"] == "de"
        assert st3.extra["tts_last_backend"] == "kartoffel-tinyvoca"
        assert st3.extra["tts_bilingual_status"]["last_detection_source"] == "prompt_text"

    daemon.shutdown()

    assert len(de_tts.utterances) == 2
    assert len(en_tts.utterances) == 1
    assert secret not in de_tts.utterances[0]
    assert "secret-proj" not in de_tts.utterances[0]
    assert audio.played_rates == [24000, 24000, 22050, 22050, 24000, 24000]

    raw_audit = audit.log_path.read_text(encoding="utf-8")
    assert secret not in raw_audit
    assert "secret-proj" not in raw_audit
    events = [
        json.loads(line)
        for line in raw_audit.splitlines()
        if line.strip() and json.loads(line)["event_type"] == "daemon_nexus_turn"
    ]
    assert len(events) == 3
    assert events[0]["payload"]["tts_language"] == "de"
    assert events[0]["payload"]["tts_backend"] == "kartoffel-tinyvoca"
    assert events[0]["payload"]["tts_sample_rate"] == 24000
    assert events[0]["payload"]["tts_fallback_used"] is False
    assert events[1]["payload"]["tts_language"] == "en"
    assert events[1]["payload"]["tts_backend"] == "piper-onnx"
    assert events[1]["payload"]["tts_sample_rate"] == 22050
    assert events[2]["payload"]["tts_language"] == "de"
    assert events[2]["payload"]["tts_detection_source"] == "prompt_text"


def test_daemon_bilingual_preload_fallback_audit_redacted_and_barge_in_fast(
    tmp_path: Path,
) -> None:
    redactor = HushfinRedactor(exclude_projects=("secret-proj",))
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)

    audio = _RecordingAudioIO(play_delay_s=0.25)
    de_tts = _NamedSpyTts(
        name="kartoffel-tinyvoca",
        sample_rate=24000,
        chunks_per_utterance=8,
        chunk_delay_ms=25.0,
    )
    en_tts = _NamedSpyTts(
        name="piper-onnx",
        sample_rate=22050,
        preload_error=FileNotFoundError("/srv/secret-proj/en_US-lessac-medium.onnx missing"),
    )
    router = BilingualTtsRouter(de_tts=de_tts, en_tts=en_tts)
    bridge = _ScriptedBridge(["All checks passed on GitHub and the build is ready to deploy."])

    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("How is the build doing?",)),
        tts=router,
        redactor=redactor,
        audit_logger=audit,
        orca_read=DryRunOrcaReadAdapter(),
        orca_bridge=bridge,
        orca_prompt_bridge=True,
        audio_cues=False,
        preload=True,
    )

    # Preload succeeds gracefully despite EN failure and logs redacted fallback event.
    assert daemon.preload_models() is True
    assert daemon.preloaded is True
    st = daemon.status_dict()
    assert st["tts_bilingual_status"]["fallback_active"] is True
    assert "secret-proj" not in str(st["tts_bilingual_status"]["fallback_reason"])

    raw_audit = audit.log_path.read_text(encoding="utf-8")
    assert "secret-proj" not in raw_audit
    fallback_events = [
        json.loads(line)
        for line in raw_audit.splitlines()
        if line.strip() and json.loads(line)["event_type"] == "daemon_tts_fallback"
    ]
    assert len(fallback_events) == 1
    assert fallback_events[0]["payload"]["phase"] == "preload"
    assert "[REDACTED:excluded_project]" in fallback_events[0]["payload"]["reason"]

    # Barge-in during bilingual speaking still flushes in < 50 ms.
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.tts_play_started.wait(timeout=1.0) is True
    assert daemon.state is DaemonState.SPEAKING

    barge = daemon.handle_toggle("nexus")
    assert barge.ok is True
    assert barge.state == DaemonState.IDLE.value
    assert barge.flush_latency_ms is not None and barge.flush_latency_ms < 50.0
    assert daemon.wait_for_idle(timeout=1.0) is True
    assert audio.flush_calls >= 1


def test_daemon_single_provider_backwards_compatibility() -> None:
    audio = _RecordingAudioIO()
    tts = MockTts(chunks_per_utterance=2)
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("What is NEXUS waiting on?",)),
        tts=tts,
        orca_read=DryRunOrcaReadAdapter(),
        audio_cues=False,
    )
    st_before = daemon.status_dict()
    assert st_before["tts_bilingual"] is False
    assert st_before["tts_bilingual_status"] == {"enabled": False}
    assert st_before["tts_provider"] == "mock-tts"

    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True

    st_after = daemon.status_dict()
    assert st_after["tts_last_backend"] == "mock-tts"
    assert st_after["tts_last_sample_rate"] == 24000
    assert st_after["tts_active_backend"] is None
    assert st_after["tts_active_language"] is None


def test_daemon_bilingual_local_status_queries_switch_de_and_en() -> None:
    audio = _RecordingAudioIO()
    de_tts = _NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000, chunks_per_utterance=1)
    en_tts = _NamedSpyTts(name="piper-onnx", sample_rate=22050, chunks_per_utterance=1)
    router = BilingualTtsRouter(de_tts=de_tts, en_tts=en_tts, default_language="de")
    daemon = HushfinDaemon(
        audio=audio,
        stt=MockStt(("Wie ist der Status?", "What is NEXUS waiting on?")),
        tts=router,
        orca_read=DryRunOrcaReadAdapter(),
        orca_prompt_bridge=False,
        language="auto",
        audio_cues=False,
    )

    # Turn 1: German status query -> German status summary -> Kartoffel (24000 Hz)
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert daemon.status_dict()["tts_last_language"] == "de"
    assert daemon.status_dict()["tts_last_backend"] == "kartoffel-tinyvoca"

    # Turn 2: English status query -> English status summary -> Piper (22050 Hz)
    audio.capture_started.clear()
    assert daemon.handle_toggle("nexus").ok is True
    assert audio.capture_started.wait(timeout=1.0) is True
    assert daemon.handle_toggle("nexus").ok is True
    assert daemon.wait_for_idle(timeout=2.0) is True
    assert daemon.status_dict()["tts_last_language"] == "en"
    assert daemon.status_dict()["tts_last_backend"] == "piper-onnx"
    assert audio.played_rates == [24000, 22050]


def test_turn_manager_unspoken_turn_omits_stale_bilingual_audit_fields(tmp_path: Path) -> None:
    redactor = HushfinRedactor(force_fallback=True)
    audit = AuditLogger(tmp_path / "audit", redactor=redactor)
    audio = _RecordingAudioIO()
    router = BilingualTtsRouter(
        de_tts=_NamedSpyTts(name="kartoffel-tinyvoca", sample_rate=24000, chunks_per_utterance=1),
        en_tts=_NamedSpyTts(name="piper-onnx", sample_rate=22050, chunks_per_utterance=1),
    )
    manager = TurnManager(
        audio=audio,
        stt=MockStt(("What is NEXUS waiting on?", "Silent turn")),
        tts=router,
        redactor=redactor,
        audit_logger=audit,
        orca_read=DryRunOrcaReadAdapter(),
        language="auto",
    )

    stop1 = threading.Event()
    stop1.set()
    manager.run_ptt_turn(stop_capture_event=stop1, speak_response=True)

    stop2 = threading.Event()
    stop2.set()
    manager.run_ptt_turn(stop_capture_event=stop2, speak_response=False)

    events = [
        json.loads(line)
        for line in audit.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events) == 2
    assert events[0]["payload"]["tts_language"] == "en"
    assert events[0]["payload"]["tts_backend"] == "piper-onnx"
    assert "tts_language" not in events[1]["payload"]
    assert "tts_backend" not in events[1]["payload"]
