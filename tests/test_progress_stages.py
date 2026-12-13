"""`STAGES` and `LLM_STAGES` describe what a real run does: the stages it reaches and the ones that call the LLM."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from unittest import mock

import pytest
from pipeline_fixture import CAPTIONED, MIXED, NOW, FakeLLM, FakeWorker, FakeYtDlp, _fake_proc, isolated, options

from anyverbatim import LLM_STAGES, STAGES, proc
from anyverbatim.asr import runner as asr_runner
from anyverbatim.llm.protocol import LLMRequest, LLMResponse, Usage
from anyverbatim.pipeline import ProgressEvent, VideoResult, process_many


@dataclass
class StageRecordingLLM:
    """Answers as the fixture's LLM does, echoes every paragraph it is asked to edit, and notes the progress stage each
    request was made in."""

    events: list[ProgressEvent]
    inner: FakeLLM = field(default_factory=FakeLLM)
    stages: list[str] = field(default_factory=list[str])

    @property
    def id(self) -> str:
        return self.inner.id

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.stages.append(self.events[-1].stage)
        if "PARAGRAPHS:" in request.user:
            items = json.loads(request.user.split("PARAGRAPHS:\n", 1)[1])["paragraphs"]
            reply = {"paragraphs": [{"i": item["i"], "text": item["text"]} for item in items]}
            return LLMResponse(text=json.dumps(reply, ensure_ascii=False), usage=Usage(100, 20), elapsed_s=0.0)
        return self.inner.complete(request)


def run_video(video_id: str, out: Path) -> tuple[list[ProgressEvent], StageRecordingLLM]:
    """Run `video_id` with the options its fixture was made with, plus the edit, so every stage can be reached."""
    events: list[ProgressEvent] = []
    llm = StageRecordingLLM(events)
    made = options(video_id)
    results: list[VideoResult] = []
    process_many(
        [video_id],
        replace(made, text=replace(made.text, edited=True)),
        llm=llm,
        out=out,
        runner_factory=lambda _sleep: FakeYtDlp(),
        sleep=lambda _s: None,
        clock=lambda: NOW,
        on_video=results.append,
        progress=events.append,
    )
    (result,) = results
    assert result.document is not None, result.outcome
    assert result.edited is not None
    return events, llm


@pytest.fixture
def offline(tmp_path: Path) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    with (
        isolated(home),
        mock.patch.object(proc, "run", _fake_proc),
        mock.patch.object(asr_runner, "run_worker", FakeWorker()),
    ):
        yield tmp_path / "out"


def test_the_stages_that_call_the_llm_are_the_declared_ones(offline: Path) -> None:
    # MIXED is unpunctuated, corrected, and has a number the captions and the second opinion dispute.
    _, llm = run_video(MIXED, offline)
    assert set(llm.stages) == LLM_STAGES


@pytest.mark.parametrize("video_id", [MIXED, CAPTIONED])
def test_a_run_reaches_declared_stages_in_the_declared_order(offline: Path, video_id: str) -> None:
    events, llm = run_video(video_id, offline)
    stages = [event.stage for event in events]
    assert set(stages) <= set(STAGES)
    assert [STAGES.index(stage) for stage in stages] == sorted(STAGES.index(stage) for stage in stages)
    assert set(llm.stages) <= LLM_STAGES
