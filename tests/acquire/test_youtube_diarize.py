"""YouTube videos are diarized by default: the ASR path, the manual-caption exception, and the rerun of a video made
undiarized, with a fake yt-dlp, ASR worker, diarization worker and LLM."""

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from acquire_fixture import Diarizer, FakeYtDlp, SessionKit
from click.testing import CliRunner
from pipeline_fixture import FakeLLM

from anyverbatim import atomic, config
from anyverbatim.acquire import audio, session
from anyverbatim.acquire.metadata import info_path
from anyverbatim.acquire.session import BatchReport
from anyverbatim.asr import capacity, registry
from anyverbatim.asr import runner as asr_runner
from anyverbatim.asr.models import (
    FINGERPRINT_FILE,
    HYPOTHESES_FILE,
    METRICS_FILE,
    ChunkHypothesis,
    RunMetrics,
    WorkerRequest,
)
from anyverbatim.asr.runner import WorkerResult
from anyverbatim.cli import main
from anyverbatim.contract import ContextDocument, Word, load_document
from anyverbatim.diarize import registry as diarize_registry
from anyverbatim.diarize import runner as diarize_runner
from anyverbatim.errors import DependencyError
from anyverbatim.llm.protocol import LLMClient
from anyverbatim.pipeline import ProgressEvent, VideoResult, process_many

VIDEO = "pubVideo001"
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
# Whisper-style, unpunctuated, one phrase per YouTube chapter of the fake extraction (0-50 s and 50-100 s).
PHRASES = ((("markets", "rose", "today"), 5.0), (("then", "they", "fell", "sharply"), 60.0))
WORDS = tuple(
    Word(text=f" {word}", start=start + 0.5 * index, end=start + 0.5 * index + 0.4)
    for words, start in PHRASES
    for index, word in enumerate(words)
)
# "markets rose today" is one voice, "then they fell sharply" another.
TWO_VOICES = [(0, 2, 0), (3, 6, 1)]
MANUAL = {
    "events": [
        {"tStartMs": 5000, "dDurationMs": 3000, "segs": [{"utf8": "Markets rose today."}]},
        {"tStartMs": 60000, "dDurationMs": 3000, "segs": [{"utf8": "Then they fell sharply."}]},
    ]
}


@dataclass
class Worker:
    """Stands in for the ASR worker, leaving the finished folder a rerun reuses without decoding again."""

    calls: list[WorkerRequest] = field(default_factory=list[WorkerRequest])

    def __call__(self, request: WorkerRequest, *, python: str | None = None) -> WorkerResult:
        self.calls.append(request)
        out = Path(request.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        row = ChunkHypothesis(
            hypothesis=request.engine.spec.id,
            file=request.files[0].id,
            chunk=0,
            start=0.0,
            end=100.0,
            text="".join(word.text for word in WORDS),
            language="en",
            words=WORDS,
        )
        (out / HYPOTHESES_FILE).write_text(row.model_dump_json() + "\n", encoding="utf-8")
        metrics = RunMetrics(
            hypothesis=request.engine.spec.id,
            files=1,
            chunks_decoded=1,
            chunks_skipped=0,
            load_s=0.0,
            decode_s=0.0,
            audio_s=100.0,
            peak_memory_bytes=None,
            max_rss_bytes=0,
        )
        atomic.write_json(out / FINGERPRINT_FILE, request.fingerprint())
        atomic.write_json(out / METRICS_FILE, metrics.model_dump(mode="json"))
        return WorkerResult(out / HYPOTHESES_FILE, metrics, 0, 0.0)


def installed(_name: str) -> object:
    return object()


def missing(_name: str) -> None:
    return None


@pytest.fixture(autouse=True)
def engines_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "find_spec", installed)
    monkeypatch.setattr(diarize_registry, "find_spec", installed)


@pytest.fixture(autouse=True)
def no_real_diarizer(monkeypatch: pytest.MonkeyPatch) -> None:
    # Set before a test's own `diarizer` fixture, which replaces it, so a test that forgets to request one fails
    # instead of loading the model.
    def refuse(request: object, *, python: str | None = None) -> object:
        raise AssertionError("the real diarization worker was called")

    monkeypatch.setattr(diarize_runner, "run_worker", refuse)


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> Worker:
    fake = Worker()
    monkeypatch.setattr(asr_runner, "run_worker", fake)
    return fake


@pytest.fixture
def diarizer(monkeypatch: pytest.MonkeyPatch) -> Diarizer:
    fake = Diarizer([(word.start, word.end) for word in WORDS], 100.0)
    monkeypatch.setattr(diarize_runner, "run_worker", fake)
    return fake


def run(
    kit: SessionKit,
    yt: FakeYtDlp,
    options: config.Options | None = None,
    *,
    llm: LLMClient | None = None,
    targets: Sequence[str] = (VIDEO,),
) -> tuple[BatchReport, list[VideoResult], list[ProgressEvent]]:
    results: list[VideoResult] = []
    events: list[ProgressEvent] = []
    report = process_many(
        targets,
        options,
        llm=llm,
        out=kit.out,
        runner_factory=lambda _sleep: yt,
        sleep=kit.slept.append,
        clock=lambda: NOW,
        progress=events.append,
        on_video=results.append,
    )
    return report, results, events


def document(results: list[VideoResult]) -> ContextDocument:
    (result,) = results
    assert result.document is not None, result.outcome
    return result.document


def outputs(kit: SessionKit) -> tuple[bytes, bytes]:
    vdir = kit.out / VIDEO
    return (vdir / "context.md").read_bytes(), (vdir / "transcript.md").read_bytes()


def options(**overrides: Mapping[str, object]) -> config.Options:
    return config.load_options(overrides=overrides)


def age_the_extraction(kit: SessionKit) -> None:
    stale = time.time() - 2 * audio.INFO_MAX_AGE_S
    os.utime(info_path(kit.out / VIDEO), (stale, stale))


def test_a_video_transcribed_with_asr_is_diarized_by_default(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    diarizer.turns = TWO_VOICES
    _, results, events = run(session_kit, session_kit.yt())

    doc = document(results)
    stages = [event.stage for event in events]
    assert stages.index("asr") < stages.index("diarize") < stages.index("normalize")
    (request,) = diarizer.calls
    assert request.diarizer.spec.id == "d-nemotron-8bit"
    assert [s.id for s in doc.speakers] == ["S1", "S2"]
    assert doc.transcript.diarization is not None
    assert [(s.text, s.speaker) for s in doc.segments] == [
        ("markets rose today", "S1"),
        ("then they fell sharply", "S2"),
    ]
    context_md, transcript_md = (text.decode("utf-8") for text in outputs(session_kit))
    assert "**Speaker 1:** markets rose today" in context_md
    assert "**Speaker 2:** then they fell sharply" in context_md
    assert "**Speaker 1:** markets rose today" in transcript_md
    assert "**Speaker 2:** then they fell sharply" in transcript_md
    assert not (session_kit.out / VIDEO / "audio.wav").exists(), "the WAV goes once both workers' outputs are stored"


def test_off_and_no_diarize_keep_a_video_undiarized(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, results, events = run(session_kit, session_kit.yt(), options(diarize={"mode": "off"}))
    assert document(results).speakers == ()
    assert "diarize" not in [event.stage for event in events]

    yt = session_kit.yt()
    monkeypatch.setattr(session, "SubprocessRunner", lambda *, sleep_args=(): yt)
    other = "pubVideo002"
    result = CliRunner().invoke(main, ["run", "--out", str(session_kit.out), "--no-diarize", other])
    assert result.exit_code == 0, result.output
    assert load_document(session_kit.out / other / "context.json").speakers == ()
    assert diarizer.calls == []


def test_a_video_read_from_its_captions_never_looks_for_the_speech_model(
    session_kit: SessionKit, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def asked(_definition: object, _cap: int | None) -> str:
        raise AssertionError("looked for the model")

    monkeypatch.setattr(capacity, "why_not", asked)
    yt = session_kit.yt()
    yt.language[VIDEO] = None
    yt.tracks[VIDEO] = {"en": json.dumps(MANUAL)}
    _, results, _ = run(session_kit, yt, options(asr={"source": "captions", "language": None}))

    assert document(results).transcript.runs[0].kind == "caption_manual"
    assert worker.calls == []


def test_a_manual_caption_track_is_never_diarized(session_kit: SessionKit, worker: Worker, diarizer: Diarizer) -> None:
    yt = session_kit.yt()
    yt.tracks[VIDEO] = {"en": json.dumps(MANUAL)}
    _, results, events = run(session_kit, yt, options(asr={"source": "captions"}))

    doc = document(results)
    assert doc.transcript.runs[0].kind == "caption_manual"
    assert doc.speakers == ()
    assert doc.transcript.diarization is None
    assert diarizer.calls == []
    assert worker.calls == []
    assert yt.labels("audio") == []
    assert "diarize" not in [event.stage for event in events]


def test_a_manual_caption_document_made_undiarized_is_rebuilt_with_no_request_worker_or_llm_call(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    yt = session_kit.yt()
    yt.tracks[VIDEO] = {"en": json.dumps(MANUAL)}
    run(session_kit, yt, options(asr={"source": "captions"}, diarize={"mode": "off"}), llm=FakeLLM())
    before = outputs(session_kit)
    age_the_extraction(session_kit)
    yt_calls = len(yt.calls)

    llm = FakeLLM()
    _, results, events = run(session_kit, yt, options(asr={"source": "captions"}), llm=llm)

    assert "skip" not in [event.stage for event in events], "the run key changed with the default diarizer"
    assert document(results).speakers == ()
    assert len(yt.calls) == yt_calls
    assert (worker.calls, diarizer.calls, llm.requests) == ([], [], [])
    assert outputs(session_kit) == before


def test_the_asr_fallback_of_captions_mode_is_diarized(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    diarizer.turns = TWO_VOICES
    _, results, _ = run(session_kit, session_kit.yt(), options(asr={"source": "captions"}))

    doc = document(results)
    assert doc.transcript.runs[0].kind == "asr"
    assert [s.id for s in doc.speakers] == ["S1", "S2"]
    assert len(diarizer.calls) == 1


def test_a_one_voice_video_made_undiarized_is_rediarized_with_no_request_and_no_llm_call(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    yt = session_kit.yt()
    first = FakeLLM()
    run(session_kit, yt, options(diarize={"mode": "off"}), llm=first)
    assert first.requests, "the first run punctuates and corrects with the LLM"
    before = outputs(session_kit)
    age_the_extraction(session_kit)
    yt_calls = len(yt.calls)

    again = FakeLLM()
    report, results, _ = run(session_kit, yt, llm=again)

    assert report.exit_code == 0
    doc = document(results)
    assert [s.id for s in doc.speakers] == ["S1"]
    assert doc.transcript.diarization is not None
    assert again.requests == [], "the prompts carry no speaker, so the stored replies answer them"
    assert len(yt.calls) == yt_calls, "the WAV is remade from the kept audio"
    assert len(worker.calls) == 1, "the stored decode is reused"
    assert len(diarizer.calls) == 1
    assert outputs(session_kit) == before


def test_a_two_voice_video_made_undiarized_asks_the_llm_again_with_speaker_ids(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    yt = session_kit.yt()
    run(session_kit, yt, options(diarize={"mode": "off"}), llm=FakeLLM())
    age_the_extraction(session_kit)
    yt_calls = len(yt.calls)

    diarizer.turns = TWO_VOICES
    again = FakeLLM()
    run(session_kit, yt, llm=again)

    corrections = [r for r in again.requests if "SEGMENTS:" in r.user and '"items"' not in r.user]
    assert corrections, "correction is asked again"
    assert all('"speaker": "S' in request.user for request in corrections)
    assert all("turns of a conversation" in request.system for request in corrections)
    assert len(yt.calls) == yt_calls
    assert len(worker.calls) == 1


def test_naming_a_videos_speakers_rewrites_both_outputs_and_the_next_run_skips_it(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    diarizer.turns = TWO_VOICES
    yt = session_kit.yt()
    run(session_kit, yt, llm=FakeLLM())

    named = CliRunner().invoke(main, ["speakers", "--out", str(session_kit.out), VIDEO, "S1=Host", "S2=Guest"])
    assert named.exit_code == 0, named.output
    context_md, transcript_md = (text.decode("utf-8") for text in outputs(session_kit))
    for markdown in (context_md, transcript_md):
        assert "**Host:**" in markdown
        assert "**Guest:**" in markdown

    llm = FakeLLM()
    _, _, events = run(session_kit, yt, llm=llm)
    assert [event.stage for event in events if event.stage == "skip"] == ["skip"]
    assert (len(worker.calls), len(diarizer.calls), llm.requests) == (1, 1, [])


def test_a_missing_diarizer_library_fails_before_any_request_and_names_the_way_out(
    session_kit: SessionKit, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(diarize_registry, "find_spec", missing)
    yt = session_kit.yt()
    with pytest.raises(
        DependencyError,
        match=r'install anyverbatim\[asr\].*--no-diarize, \[diarize\] mode = "off", or DiarizeOptions\(mode="off"\)',
    ):
        run(session_kit, yt)
    assert yt.calls == []
    run(session_kit, yt, options(diarize={"mode": "off"}))
    assert len(worker.calls) == 1


def test_a_video_without_a_declared_language_is_decoded_again_under_the_default_and_keeps_its_diarization(
    session_kit: SessionKit, worker: Worker, diarizer: Diarizer
) -> None:
    yt = session_kit.yt()
    yt.language[VIDEO] = None
    run(session_kit, yt, options(asr={"languages": ()}))
    assert [call.engine.spec.id for call in worker.calls] == ["w-prod"]

    report, _, events = run(session_kit, yt)
    assert report.exit_code == 0
    assert "asr" in [event.stage for event in events]
    assert [call.engine.spec.id for call in worker.calls] == ["w-prod", "c-lid"]
    assert len(diarizer.calls) == 1, "diarization is keyed by the diarizer and the source alone"
