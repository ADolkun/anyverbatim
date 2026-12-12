"""`TextOptions.edited` through `process_many`, `process_files`, `process`, `run` and `speakers`: `edited.md`, stored
outside the run key, kept in line with the document, and never changing the verbatim files."""

# The fixtures are imported from the sibling modules, so every test argument that names one looks like a redefinition.
# ruff: noqa: F811

import errno
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from acquire_fixture import FakeYtDlp, SessionKit
from click.testing import CliRunner
from click.testing import Result as CliResult
from pydantic import JsonValue
from test_pipeline_files import (  # noqa: F401
    Diarizer,
    Media,
    Worker,
    diarizer,
    engine_installed,
    media,
    rec_id,
    speakers_cli,
    two_voices,
    worker,
)

from anyverbatim import config, edited, pipeline
from anyverbatim.acquire import session
from anyverbatim.acquire.session import BatchReport
from anyverbatim.cli import main
from anyverbatim.contract import load_document
from anyverbatim.errors import AnyverbatimError, ConfigError, LLMError, LLMUnavailableError
from anyverbatim.index import INDEX_MD
from anyverbatim.llm.protocol import LLMClient, LLMRequest, LLMResponse, Usage
from anyverbatim.llm.retry import RetryingClient
from anyverbatim.pipeline import ProgressEvent, VideoResult, process, process_files, process_many
from anyverbatim.render import EDITED_MD, render_edited, units
from anyverbatim.store import input_hash
from anyverbatim.text import edit
from anyverbatim.ytdlp.types import Signal

VIDEO = "pubVideo001"
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
VERBATIM = ("context.json", "context.md", "transcript.md")
ACME = " We sold Acme shares."
REMOVED = "edited.md removed: the transcript changed; run with --edited to edit it again"


@dataclass
class EditLLM:
    """Punctuates by capitalising and adding a full stop, corrects nothing, and edits each paragraph.

    `mode` "edit" ends each paragraph with "!" instead of ".", which the fidelity check accepts; "bad" adds a sentence
    it rejects. `error` is raised by every edit request.
    """

    model: str = "fake:editor_1"
    mode: Literal["edit", "bad"] = "edit"
    error: LLMError | None = None
    requests: list[LLMRequest] = field(default_factory=list[LLMRequest])

    @property
    def id(self) -> str:
        return self.model

    @property
    def edits(self) -> list[LLMRequest]:
        return [request for request in self.requests if "PARAGRAPHS:" in request.user]

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        reply: object
        if "PARAGRAPHS:" in request.user:
            if self.error is not None:
                raise self.error
            items = json.loads(request.user.split("PARAGRAPHS:\n", 1)[1])["paragraphs"]
            reply = {"paragraphs": [{"i": item["i"], "text": self._edit(item["text"])} for item in items]}
        elif '"items"' in request.user:
            items = json.loads(request.user.split("SEGMENTS:\n", 1)[1])
            reply = {"items": [{"i": it["i"], "text": it["text"][:1].upper() + it["text"][1:] + "."} for it in items]}
        elif "SEGMENTS:" in request.user:
            reply = {"fixed": list[object]()}
        else:
            items = json.loads(request.user.split("ITEMS:\n", 1)[1])
            reply = {
                "verdicts": [
                    {"id": it["id"], "value": it["readings"][-1], "confidence": "high", "reason": "context"}
                    for it in items
                ]
            }
        return LLMResponse(text=json.dumps(reply, ensure_ascii=False), usage=Usage(10, 2), elapsed_s=0.0)

    def _edit(self, text: str) -> str:
        return text + ACME if self.mode == "bad" else text.removesuffix(".") + "!"


@dataclass
class Run:
    report: BatchReport
    result: VideoResult
    events: list[ProgressEvent]

    @property
    def stages(self) -> list[str]:
        return [event.stage for event in self.events if not event.retry]


def options(*, edited_on: bool = True, **text: object) -> config.Options:
    # YouTube undiarized: the diarization fake times the recordings' words, not a video's.
    return config.load_options(overrides={"diarize": {"mode": "off"}, "text": {"edited": edited_on, **text}})


def youtube(
    kit: SessionKit,
    yt: FakeYtDlp,
    llm: LLMClient | None,
    *,
    out: Path | None = None,
    force: bool = False,
    edited_on: bool = True,
    **text: object,
) -> Run:
    results: list[VideoResult] = []
    events: list[ProgressEvent] = []
    report = process_many(
        [VIDEO],
        options(edited_on=edited_on, **text),
        llm=llm,
        out=out or kit.out,
        runner_factory=lambda _sleep: yt,
        sleep=kit.slept.append,
        clock=lambda: NOW,
        progress=events.append,
        on_video=results.append,
        force=force,
    )
    (result,) = results
    return Run(report, result, events)


def recording(
    kit: SessionKit, path: Path, llm: LLMClient | None, *, force: bool = False, edited_on: bool = True, **text: object
) -> Run:
    results: list[VideoResult] = []
    events: list[ProgressEvent] = []
    report = process_files(
        [path],
        config.load_options(overrides={"text": {"edited": edited_on, **text}}),
        llm=llm,
        out=kit.out,
        force=force,
        progress=events.append,
        on_video=results.append,
        clock=lambda: NOW,
    )
    (result,) = results
    return Run(report, result, events)


def files(directory: Path, names: tuple[str, ...] = VERBATIM) -> dict[str, bytes]:
    return {name: (directory / name).read_bytes() for name in names}


def text(directory: Path, name: str = EDITED_MD) -> str:
    return (directory / name).read_text(encoding="utf-8")


@pytest.fixture
def vdir(session_kit: SessionKit) -> Path:
    return session_kit.out / VIDEO


@pytest.fixture
def meeting(media: Media, tmp_path: Path) -> Path:
    return media.add(tmp_path / "in" / "meeting.m4a")


@pytest.fixture
def scripted_cli(monkeypatch: pytest.MonkeyPatch) -> EditLLM:
    """`run` with `--llm claude-cli:...` answered by an `EditLLM`, with no CLI or sign-in looked for."""
    llm = EditLLM()

    def ready(_options: config.LLMOptions, *, interactive: bool = False) -> None:
        return None

    def client(_options: config.LLMOptions, *, interactive: bool = False) -> LLMClient:
        return llm

    monkeypatch.setattr(pipeline, "check_ready", ready)
    monkeypatch.setattr(pipeline, "client_from_options", client)
    return llm


def run_cli(kit: SessionKit, yt: FakeYtDlp, monkeypatch: pytest.MonkeyPatch, *args: str) -> CliResult:
    monkeypatch.setattr(session, "SubprocessRunner", lambda *, sleep_args=(): yt)
    command = ["run", "--out", str(kit.out), "--llm", "claude-cli:fake-model", "--no-diarize", *args]
    return CliRunner().invoke(main, command)


@pytest.mark.parametrize("language", [None, "en"])
def test_the_option_never_reaches_the_run_key_or_the_stage_versions(
    session_kit: SessionKit, language: str | None
) -> None:
    def key(*, on: bool) -> str:
        settings = pipeline._settings(
            options(edited_on=on),
            EditLLM(),
            session_kit.out,
            kind="youtube",
            force=False,
            captions=True,
            emit=lambda _e: None,
            clock=lambda: NOW,
        )
        return settings.run_key(language)

    assert key(on=True) == key(on=False)
    assert "edit" not in pipeline.stage_versions()
    assert edited.VERSION not in pipeline.stage_versions().values()


def test_the_option_without_an_llm_is_refused_before_any_request(session_kit: SessionKit, worker: Worker) -> None:
    yt = session_kit.yt()
    with pytest.raises(ConfigError, match=r"edited\.md.*--no-edited"):
        youtube(session_kit, yt, None)
    assert yt.calls == []
    assert worker.calls == []


def test_a_default_run_makes_no_edit(session_kit: SessionKit, worker: Worker, vdir: Path) -> None:
    llm = EditLLM()
    run = youtube(session_kit, session_kit.yt(), llm, edited_on=False)

    assert run.result.document is not None
    assert "edit" not in run.stages
    assert not (vdir / EDITED_MD).exists()
    assert not (vdir / ".stages" / "edit.json").exists()
    assert llm.edits == []
    assert run.result.edited is None


def test_a_video_gets_edited_md_after_write_and_the_verbatim_files_are_unchanged(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    plain = youtube(session_kit, session_kit.yt(), EditLLM(), out=session_kit.out / "plain", edited_on=False)
    assert plain.result.document is not None
    llm = EditLLM()
    run = youtube(session_kit, session_kit.yt(), llm)

    assert run.stages.index("write") < run.stages.index("edit") == len(run.stages) - 1
    assert files(vdir) == files(session_kit.out / "plain" / VIDEO)
    document = load_document(vdir / "context.json")
    assert document == plain.result.document
    made = run.result.edited
    assert made is not None
    assert not made.reused
    assert made.text == text(vdir)
    assert made.text == render_edited(document, ["We met 5 people today and then we left!"], edited.note(llm.id, 0, 1))
    assert "\n\nEdited for reading by fake:editor_1: hesitations" in made.text
    assert "Not verbatim: quote transcript.md or context.md." in made.text
    assert "as transcribed" not in made.text
    (usage,) = made.usage
    assert (usage.stage, usage.client, usage.calls) == ("edit", llm.id, 1)
    assert all(u.stage != "edit" for u in document.llm_usage), "the verbatim record carries no edit cost"
    assert run.result.notices == ()

    raw = json.loads((vdir / ".stages" / "edit.json").read_text(encoding="utf-8"))
    transcript = document.transcript
    inputs: dict[str, JsonValue] = {
        "units": edited._digest(units(document)),
        "language": transcript.language,
        "languages": list(transcript.languages),
        "llm": llm.id,
    }
    assert raw["stage_version"] == edited.VERSION
    assert raw["input_hash"] == input_hash("edit", edited.VERSION, inputs)
    assert list((vdir / ".stages" / "edit").iterdir()), "each reply is checkpointed"


def test_a_recording_gets_edited_md_and_its_verbatim_files_are_unchanged(
    session_kit: SessionKit, media: Media, worker: Worker, meeting: Path, tmp_path: Path
) -> None:
    rdir = session_kit.out / rec_id()
    run = recording(session_kit, meeting, EditLLM())

    assert run.stages.index("write") < run.stages.index("edit")
    assert run.result.edited is not None
    assert text(rdir) == run.result.edited.text
    verbatim = files(rdir)
    other = media.add(tmp_path / "in2" / "meeting.m4a")
    plain_root = session_kit.out / "plain"
    process_files([other], config.load_options(), llm=EditLLM(), out=plain_root, clock=lambda: NOW)
    assert verbatim == files(plain_root / rec_id())
    assert f"[edited]({rec_id()}/{EDITED_MD})" in text(session_kit.out, INDEX_MD)


def test_a_rerun_asks_nothing_and_a_deleted_file_comes_back_from_the_record(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    yt = session_kit.yt()
    first = youtube(session_kit, yt, EditLLM()).result.edited
    assert first is not None
    written = text(vdir)
    calls = (len(yt.calls), len(worker.calls))

    llm = EditLLM()
    again = youtube(session_kit, yt, llm)
    assert llm.requests == []
    assert (len(yt.calls), len(worker.calls)) == calls
    assert again.stages == ["skip"]
    assert again.result.edited is not None
    assert again.result.edited.reused
    assert (again.result.edited.usage, again.result.edited.text) == (first.usage, written)
    assert [(t.stage, t.reused) for t in again.result.timings] == [("edit", True)]

    (vdir / EDITED_MD).unlink()
    youtube(session_kit, yt, llm, edited_on=False)
    assert text(vdir) == written
    assert llm.requests == []


@dataclass
class FailsOnce:
    """`inner`, whose first edit request raises `failure` instead of answering."""

    inner: EditLLM
    failure: LLMError
    failed: bool = False

    @property
    def id(self) -> str:
        return self.inner.id

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.failed and "PARAGRAPHS:" in request.user:
            self.failed = True
            raise self.failure
        return self.inner.complete(request)


def _no_sleep(_seconds: float) -> None:
    pass


def test_a_billed_attempt_a_retry_replaced_is_counted_in_the_edit_usage(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    document = youtube(session_kit, session_kit.yt(), EditLLM(), edited_on=False).result.document
    assert document is not None
    llm = EditLLM()
    failure = LLMUnavailableError("overloaded", transient=True, responded=True, usage=Usage(7, 3))
    started: list[None] = []

    made = edited.make(
        vdir, document, RetryingClient(FailsOnce(llm, failure), sleep=_no_sleep), started=lambda: started.append(None)
    )

    assert len(llm.edits) == 1
    (usage,) = made.usage
    assert (usage.client, usage.calls, usage.input_tokens, usage.output_tokens) == (llm.id, 2, 7 + 10, 3 + 2)
    assert (len(started), made.reused) == (1, False), "announced once, before the first attempt"


def test_a_current_document_is_edited_with_edit_requests_only_even_in_a_cooldown(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    yt = session_kit.yt()
    youtube(session_kit, yt, EditLLM(), edited_on=False)
    verbatim = files(vdir)
    session.start_cooldown(Signal.RATE_LIMITED, NOW)
    calls = (len(yt.calls), len(worker.calls))

    llm = EditLLM()
    run = youtube(session_kit, yt, llm)

    assert run.report.exit_code == 0
    assert run.result.outcome.reused == ("context",)
    assert run.stages == ["skip", "edit"]
    assert llm.requests == llm.edits != []
    assert (len(yt.calls), len(worker.calls)) == calls
    assert files(vdir) == verbatim
    assert (vdir / EDITED_MD).is_file()


def test_the_ok_line_of_a_current_document_shows_the_edit_time_not_already_done(
    session_kit: SessionKit, worker: Worker, monkeypatch: pytest.MonkeyPatch, scripted_cli: EditLLM
) -> None:
    yt = session_kit.yt()
    run_cli(session_kit, yt, monkeypatch, VIDEO)

    edited_run = run_cli(session_kit, yt, monkeypatch, VIDEO, "--edited")
    assert edited_run.exit_code == 0, edited_run.output
    ok = next(line for line in edited_run.output.splitlines() if line.startswith("✓"))
    assert "already done" not in ok
    assert "    stages: edit " in edited_run.output
    assert "    edited text LLM tokens: edit 1 call(s), 10 in / 2 out" in edited_run.output

    again = run_cli(session_kit, yt, monkeypatch, VIDEO, "--edited")
    assert "already done" in again.output
    assert "    stages: edit stored" in again.output


def test_without_a_stored_edit_refresh_touches_nothing(session_kit: SessionKit, worker: Worker, vdir: Path) -> None:
    run = youtube(session_kit, session_kit.yt(), EditLLM(), edited_on=False)
    assert run.result.document is not None

    assert edited.refresh(vdir, run.result.document) is False
    assert not (vdir / EDITED_MD).exists()
    assert run.result.notices == ()


def test_an_edited_md_with_no_readable_stored_edit_is_removed(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    run = youtube(session_kit, session_kit.yt(), EditLLM(), edited_on=False)
    assert run.result.document is not None
    (vdir / EDITED_MD).write_text("left over from an older version\n", encoding="utf-8")

    assert edited.refresh(vdir, run.result.document) is True
    assert not (vdir / EDITED_MD).exists()


def test_a_rename_renders_the_stored_edit_under_the_new_names_and_a_merge_keeps_it(
    session_kit: SessionKit, media: Media, worker: Worker, diarizer: Diarizer, meeting: Path
) -> None:
    two_voices(diarizer)
    llm = EditLLM()
    recording(session_kit, meeting, llm)
    rdir = session_kit.out / rec_id()
    asked = len(llm.requests)
    assert "**Speaker 1:** We met 5 people today!" in text(rdir)

    named = speakers_cli(session_kit, rec_id(), "S1=Alice", "S2=Bob")
    assert named.exit_code == 0, named.output
    assert "**Alice:** We met 5 people today!" in text(rdir)
    assert "**Bob:** And then we left!" in text(rdir)
    assert text(rdir) == render_edited(
        load_document(rdir / "context.json"),
        ["We met 5 people today!", "And then we left!"],
        edited.note(llm.id, 0, 2),
    )

    merged = speakers_cli(session_kit, rec_id(), "S2=Alice")
    assert merged.exit_code == 0, merged.output
    assert "We met 5 people today! And then we left!" in text(rdir)
    assert "**" not in text(rdir).split("\n\n", 3)[3], "one person needs no labels"
    assert len(llm.requests) == asked

    again = recording(session_kit, meeting, llm)
    assert again.result.outcome.reused == ("context",)
    assert again.result.edited is not None
    assert again.result.edited.reused
    assert len(llm.requests) == asked


def test_a_text_change_without_the_option_removes_the_file_with_a_notice(
    session_kit: SessionKit, media: Media, worker: Worker, meeting: Path
) -> None:
    worker.spoken = ("um", *worker.spoken)
    recording(session_kit, meeting, EditLLM())
    rdir = session_kit.out / rec_id()

    run = recording(session_kit, meeting, EditLLM(), edited_on=False, fillers="keep")

    assert not (rdir / EDITED_MD).exists()
    assert REMOVED in run.result.notices
    assert REMOVED not in load_document(rdir / "context.json").quality.warnings
    assert f"[edited]({rec_id()}/{EDITED_MD})" not in text(session_kit.out, INDEX_MD)
    assert (rdir / ".stages" / "edit.json").is_file(), "the stored edit stays for a return to the old text"

    llm = EditLLM()
    back = recording(session_kit, meeting, llm, edited_on=False)
    assert (rdir / EDITED_MD).is_file(), "the old text's stored edit is rendered again"
    assert REMOVED not in back.result.notices
    assert llm.edits == []


def test_a_current_document_with_a_stored_edit_of_other_paragraphs_loses_the_file_with_a_notice(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    yt = session_kit.yt()
    youtube(session_kit, yt, EditLLM())
    record = vdir / ".stages" / "edit.json"
    raw = json.loads(record.read_text(encoding="utf-8"))
    raw["output"]["units"] = "0" * 64
    record.write_text(json.dumps(raw), encoding="utf-8")

    run = youtube(session_kit, yt, EditLLM(), edited_on=False)

    assert run.result.outcome.reused == ("context",)
    assert run.result.notices == (REMOVED,)
    assert not (vdir / EDITED_MD).exists()


def test_a_text_change_with_the_option_remakes_the_file_without_a_removal_notice(
    session_kit: SessionKit, media: Media, worker: Worker, meeting: Path
) -> None:
    worker.spoken = ("um", *worker.spoken)
    recording(session_kit, meeting, EditLLM())
    rdir = session_kit.out / rec_id()
    before = text(rdir)

    llm = EditLLM()
    run = recording(session_kit, meeting, llm, fillers="keep")

    assert REMOVED not in run.result.notices
    assert llm.edits != []
    assert text(rdir) != before
    assert "Um" in text(rdir)


def test_a_text_change_after_the_file_was_deleted_says_nothing(
    session_kit: SessionKit, media: Media, worker: Worker, meeting: Path
) -> None:
    worker.spoken = ("um", *worker.spoken)
    recording(session_kit, meeting, EditLLM())
    rdir = session_kit.out / rec_id()
    (rdir / EDITED_MD).unlink()

    run = recording(session_kit, meeting, EditLLM(), edited_on=False, fillers="keep")

    assert REMOVED not in run.result.notices
    assert not (rdir / EDITED_MD).exists()


def test_force_removes_the_edit_and_force_with_the_option_makes_it_again(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    yt = session_kit.yt()
    youtube(session_kit, yt, EditLLM())

    youtube(session_kit, yt, EditLLM(), force=True, edited_on=False)
    assert not (vdir / EDITED_MD).exists()
    assert not (vdir / ".stages" / "edit.json").exists()
    assert not (vdir / ".stages" / "edit").exists()

    youtube(session_kit, yt, EditLLM())
    llm = EditLLM()
    youtube(session_kit, yt, llm, force=True)
    assert len(llm.edits) == 1, "--force asks again instead of reading the stored replies"
    assert (vdir / EDITED_MD).is_file()


def test_a_failed_edit_fails_the_source_and_leaves_the_document_current(
    session_kit: SessionKit, worker: Worker, vdir: Path
) -> None:
    yt = session_kit.yt()
    llm = EditLLM(error=LLMError("synthetic failure"))
    run = youtube(session_kit, yt, llm)

    assert run.report.exit_code == 1
    assert run.result.document is None
    error = run.result.error
    assert isinstance(error, LLMError)
    assert error.stage == "edit"
    assert "run again with --edited to finish edited.md" in run.result.outcome.fix
    assert "transcript.md" in run.result.outcome.fix
    assert not (vdir / EDITED_MD).exists()
    verbatim = files(vdir)

    later = youtube(session_kit, yt, EditLLM(), edited_on=False)
    assert later.result.outcome.reused == ("context",)
    assert files(vdir) == verbatim


def test_a_failed_edit_keeps_the_fix_the_llm_error_had(session_kit: SessionKit, worker: Worker) -> None:
    failure = LLMError("signed out")
    failure.fix = "run `anyverbatim login`"
    run = youtube(session_kit, session_kit.yt(), EditLLM(error=failure))

    assert run.result.outcome.fix.startswith("run `anyverbatim login`; the verbatim text is in transcript.md")


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        pytest.param(OSError(errno.ENOSPC, "No space left on device"), "os_error", id="full-disk"),
        pytest.param(ValueError("synthetic failure"), "invalid_value", id="value-error"),
    ],
)
def test_an_edit_failure_that_is_no_llm_error_keeps_the_stage_the_fix_and_its_kind(
    session_kit: SessionKit,
    worker: Worker,
    vdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    kind: str,
) -> None:
    def fail(*_args: object) -> None:
        raise failure

    monkeypatch.setattr(edit._Run, "_save", fail)
    yt = session_kit.yt()
    run = youtube(session_kit, yt, EditLLM())

    assert run.report.exit_code == 1
    error = run.result.error
    assert isinstance(error, AnyverbatimError)
    assert error.stage == "edit"
    assert error.__cause__ is failure
    assert run.result.outcome.error == kind, "the kind a failure outside the edit would have"
    assert run.result.outcome.detail == f"{type(failure).__name__}: {failure}"
    assert run.result.outcome.fix == (
        "the verbatim text is in transcript.md; run again with --edited to finish edited.md (finished batches are kept)"
    )
    later = youtube(session_kit, yt, EditLLM(), edited_on=False)
    assert later.result.outcome.reused == ("context",)


def test_a_recomputed_edit_its_checkpoints_answer_asks_nothing_and_is_already_done(
    session_kit: SessionKit, worker: Worker, vdir: Path, monkeypatch: pytest.MonkeyPatch, scripted_cli: EditLLM
) -> None:
    yt = session_kit.yt()
    first = run_cli(session_kit, yt, monkeypatch, VIDEO, "--edited")
    assert first.exit_code == 0, first.output
    assert f"… {VIDEO}  edit" in first.output
    asked = len(scripted_cli.requests)
    written = text(vdir)
    # What a version bump of the checks does: the stored edit no longer answers, every checkpoint still does.
    record = vdir / ".stages" / "edit.json"
    raw = json.loads(record.read_text(encoding="utf-8"))
    raw["stage_version"] = "an older version"
    record.write_text(json.dumps(raw), encoding="utf-8")

    again = run_cli(session_kit, yt, monkeypatch, VIDEO, "--edited")

    assert again.exit_code == 0, again.output
    assert len(scripted_cli.requests) == asked
    assert json.loads(record.read_text(encoding="utf-8"))["stage_version"] == edited.VERSION
    assert text(vdir) == written
    assert f"… {VIDEO}  edit" not in again.output
    ok = next(line for line in again.output.splitlines() if line.startswith("✓"))
    assert "already done" in ok
    assert "    stages: edit stored" in again.output


def test_the_cli_reports_a_failed_edit_on_stderr_with_nothing_on_stdout(
    session_kit: SessionKit, worker: Worker, monkeypatch: pytest.MonkeyPatch, scripted_cli: EditLLM
) -> None:
    scripted_cli.error = LLMError("synthetic failure")
    result = run_cli(session_kit, session_kit.yt(), monkeypatch, VIDEO, "--edited", "--stdout")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "✗ " in result.stderr
    assert "run again with --edited to finish edited.md (finished batches are kept)" in result.stderr


def test_paragraphs_that_fail_the_check_twice_are_kept_and_counted(
    session_kit: SessionKit, media: Media, worker: Worker, diarizer: Diarizer, meeting: Path
) -> None:
    two_voices(diarizer)
    llm = EditLLM(mode="bad")

    result = process(meeting, config.load_options(overrides={"text": {"edited": True}}), llm=llm, out=session_kit.out)

    rdir = session_kit.out / rec_id()
    notice = "edited.md: 2 of 2 passages are as transcribed: their edit failed a fidelity check twice"
    assert notice in result.notices
    assert notice not in result.document.quality.warnings
    assert "2 of 2 passages are as transcribed: their edit failed a fidelity check." in text(rdir)
    assert ACME.strip() not in text(rdir)
    assert len(llm.edits) == 2, "one request, then one retry of the failing paragraphs"
    raw = json.loads((rdir / ".stages" / "edit.json").read_text(encoding="utf-8"))
    assert raw["output"]["kept"] == [0, 1]


def test_the_note_escapes_a_model_id_markdown_would_read_as_markup() -> None:
    assert edited.note("acme:*fast*_model", 0, 1).startswith(r"Edited for reading by acme:\*fast\*\_model: ")


def test_one_kept_paragraph_reads_in_the_singular() -> None:
    assert edited.note("m", 1, 3).endswith("1 of 3 passages is as transcribed: its edit failed a fidelity check.")
    made = edited.Edited(text="", passages=3, kept=1, usage=(), reused=True, texts=("", "", ""), kept_units=(1,))
    assert made.notices == ("edited.md: 1 of 3 passages is as transcribed: its edit failed a fidelity check twice",)


def test_a_blank_unit_is_not_a_passage() -> None:
    assert edited._passages(["One.", "", "  ", "Two."]) == 2
