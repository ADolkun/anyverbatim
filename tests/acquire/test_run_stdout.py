"""`run --stdout`: only transcript text on stdout, every other line on stderr, for YouTube and local targets."""

# The fixtures are imported from the sibling modules, so every test argument that names one looks like a redefinition.
# ruff: noqa: F811

from pathlib import Path

import pytest

# Autouse: every run here, YouTube or local, is undiarized, and none can start the real diarization worker.
from acquire_fixture import SessionKit, undiarized_youtube  # noqa: F401
from click.testing import CliRunner
from click.testing import Result as CliResult
from test_pipeline_files import (  # noqa: F401
    Media,
    Worker,
    cli,
    engine_installed,
    media,
    rec_id,
)
from test_pipeline_run import NOW, PUBLIC, FakeWorker, invoke
from test_run_memos import library, memo_row

from anyverbatim.acquire import session
from anyverbatim.asr import runner as asr_runner
from anyverbatim.cli import main
from anyverbatim.contract import load_document
from anyverbatim.render import render_transcript
from anyverbatim.store import lock as video_lock
from anyverbatim.ytdlp.types import Signal

OTHER = "pubVideo002"


@pytest.fixture
def youtube_worker(monkeypatch: pytest.MonkeyPatch) -> FakeWorker:
    fake = FakeWorker()
    monkeypatch.setattr(asr_runner, "run_worker", fake)
    return fake


@pytest.fixture
def local_worker(monkeypatch: pytest.MonkeyPatch) -> Worker:
    fake = Worker()
    monkeypatch.setattr(asr_runner, "run_worker", fake)
    return fake


def transcript(kit: SessionKit, source_id: str) -> str:
    return render_transcript(load_document(kit.out / source_id / "context.json"))


def only_text(result: CliResult, expected: str) -> None:
    assert result.exit_code == 0, result.stderr
    assert result.stdout == expected
    assert "✓" not in result.stdout
    assert "ok, 0 failed" not in result.stdout


def test_a_video_prints_its_transcript_on_stdout_and_its_progress_on_stderr(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = invoke(session_kit, session_kit.yt(), monkeypatch, PUBLIC, "--stdout")

    only_text(result, transcript(session_kit, PUBLIC))
    assert result.stdout.startswith("# ")
    assert "[00:" not in result.stdout
    lines = result.stderr.splitlines()
    assert any(line.startswith("… ") for line in lines)
    assert any(line.startswith("✓ ") and "context.md" in line for line in lines)
    assert "1 ok, 0 failed" in result.stderr


def test_a_recording_prints_its_transcript_on_stdout_and_the_rest_on_stderr(
    session_kit: SessionKit, media: Media, local_worker: Worker, tmp_path: Path
) -> None:
    path = media.add(tmp_path / "in" / "meeting.m4a")
    result = cli(session_kit, "--stdout", str(path))

    only_text(result, transcript(session_kit, rec_id()))
    assert any(line.startswith("✓ meeting.m4a") for line in result.stderr.splitlines())
    assert "1 ok, 0 failed" in result.stderr
    assert f"index: {session_kit.out / 'index.md'}" in result.stderr
    assert "index:" not in result.stdout


def test_two_documents_are_separated_by_one_empty_line(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = invoke(session_kit, session_kit.yt(), monkeypatch, PUBLIC, OTHER, "--stdout")

    only_text(result, f"{transcript(session_kit, PUBLIC)}\n{transcript(session_kit, OTHER)}")
    assert result.stdout.count("\n# ") == 1
    assert "\n\n\n" not in result.stdout


def test_a_failure_prints_nothing_on_stdout_and_exits_one(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    yt = session_kit.yt()
    yt.failures[("metadata", False)] = [session_kit.fail(Signal.GEO)]

    result = invoke(session_kit, yt, monkeypatch, PUBLIC, "--stdout")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert any(line.startswith("✗ ") for line in result.stderr.splitlines())
    assert "0 ok, 1 failed" in result.stderr


def test_a_failed_video_does_not_stop_the_documents_of_the_others(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    yt = session_kit.yt()
    yt.failures[("metadata", False)] = [session_kit.fail(Signal.GEO)]

    result = invoke(session_kit, yt, monkeypatch, PUBLIC, OTHER, "--stdout")

    assert result.exit_code == 1
    assert result.stdout == transcript(session_kit, OTHER)
    assert "1 ok, 1 failed" in result.stderr


def test_a_current_document_prints_with_no_worker_call(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    yt = session_kit.yt()
    first = invoke(session_kit, yt, monkeypatch, PUBLIC, "--stdout")
    calls = (len(youtube_worker.calls), len(yt.calls))

    again = invoke(session_kit, yt, monkeypatch, PUBLIC, "--stdout")

    only_text(again, first.stdout)
    assert "already done" in again.stderr
    assert (len(youtube_worker.calls), len(yt.calls)) == calls


def test_a_current_video_prints_during_a_cooldown_with_no_request(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    yt = session_kit.yt()
    first = invoke(session_kit, yt, monkeypatch, PUBLIC, "--stdout")
    session.start_cooldown(Signal.RATE_LIMITED, NOW)
    calls = len(yt.calls)

    again = invoke(session_kit, yt, monkeypatch, PUBLIC, "--stdout")

    only_text(again, first.stdout)
    assert len(yt.calls) == calls


def test_a_stopped_batch_sends_its_message_to_stderr_and_keeps_its_exit_code(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.start_cooldown(Signal.RATE_LIMITED, NOW)

    result = invoke(session_kit, session_kit.yt(), monkeypatch, PUBLIC, "--stdout")

    assert result.exit_code == 3
    assert result.stdout == ""
    assert "--ignore-cooldown" in result.stderr


def test_a_youtube_run_still_refuses_quiet(
    session_kit: SessionKit, youtube_worker: FakeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = invoke(session_kit, session_kit.yt(), monkeypatch, PUBLIC, "--stdout", "--quiet")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "--quiet only applies to local and Voice Memos targets" in result.stderr


def test_a_current_recording_prints_with_no_worker_call(
    session_kit: SessionKit, media: Media, local_worker: Worker, tmp_path: Path
) -> None:
    path = media.add(tmp_path / "in" / "meeting.m4a")
    first = cli(session_kit, "--stdout", str(path))
    calls = (len(local_worker.calls), media.converted.copy())

    again = cli(session_kit, "--stdout", str(path))

    only_text(again, first.stdout)
    assert (len(local_worker.calls), media.converted) == calls


def test_a_duplicate_prints_one_document(
    session_kit: SessionKit, media: Media, local_worker: Worker, tmp_path: Path
) -> None:
    first = media.add(tmp_path / "in" / "a.m4a", "alpha")
    second = media.add(tmp_path / "in" / "b.m4a", "alpha")

    result = cli(session_kit, "--stdout", str(first), str(second))

    only_text(result, transcript(session_kit, rec_id()))
    assert any(line.startswith("= ") for line in result.stderr.splitlines())


def test_quiet_with_stdout_prints_nothing_when_there_is_nothing_to_do(
    session_kit: SessionKit, media: Media, local_worker: Worker, tmp_path: Path
) -> None:
    path = media.add(tmp_path / "in" / "meeting.m4a")
    cli(session_kit, str(path))

    with video_lock(session_kit.out / rec_id()):
        result = cli(session_kit, "--quiet", "--stdout", str(path))

    assert (result.exit_code, result.stdout, result.stderr) == (0, "", "")


def test_memos_print_their_text_and_the_no_new_memos_line_goes_to_stderr(
    session_kit: SessionKit, media: Media, local_worker: Worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library(tmp_path, monkeypatch, [memo_row("AAAA1111", "alpha")], media)

    first = cli(session_kit, "--stdout", "memos:new")
    only_text(first, transcript(session_kit, rec_id("alpha")))

    idle = cli(session_kit, "--stdout", "memos:new")
    assert (idle.exit_code, idle.stdout) == (0, "")
    assert "no new memos to transcribe" in idle.stderr

    quiet = cli(session_kit, "--quiet", "--stdout", "memos:new")
    assert (quiet.exit_code, quiet.stdout, quiet.stderr) == (0, "", "")


def test_stdout_is_listed_in_the_help() -> None:
    help_text = CliRunner().invoke(main, ["run", "--help"]).output
    assert "--stdout" in help_text
    assert "transcript.md" in help_text
