"""`anyverbatim run`: transcribe, refine the text and write `context.json`, `context.md` and `transcript.md` per source.

Stages, per video under its directory lock: metadata, captions and audio (the fetch session's) → asr (the worker
subprocess, which also plans the VAD chunks, then the diarization worker when the source is diarized; the stage turns
both into speaker-aware stretches) or manual captions → normalize → punctuate → correct → numeric → numerals
(Mandarin only) → segment, chapters and assemble (`stages.build_document`) → render. Every stage from asr to numerals
is checkpointed in the video's `StageStore`, keyed by what it read, so a rerun with changed options recomputes only
the stages those options reach, and an interrupted run resumes where it stopped. The 16 kHz WAV is deleted once the
outputs of every worker that reads it are stored; the compressed audio stays.

With `TextOptions.edited`, the edit (`anyverbatim.edited`) follows, on a document just written or one already current:
it writes `edited.md` and is stored outside the run key, so it never makes the document stale, and its failure
fails the source but leaves the written document as it is.

`_YouTubeRun` is the YouTube adapter: it fetches, then hands a `_Prepared` source to `_Transcription`, which runs
everything from asr to the written files and knows nothing of where the source came from. `_FileRun` is the adapter
for a local recording, whose id is the hash of its audio (`acquire.local`). Both run inside `_run_source`, which
holds the source's lock, skips a current document and records a failure as the source's outcome. YouTube batches are
the fetch session's, with cooldowns; local files get the plain loop in `process_files`.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from anyverbatim import atomic, config, edited, ids, index, legacy, mlx_worker, paths, speakers, stages, store
from anyverbatim.acquire import local
from anyverbatim.acquire.audio import WAV_NAME
from anyverbatim.acquire.captions import CaptionKind, CaptionTrack
from anyverbatim.acquire.metadata import VideoMetadata, info_path, load_metadata
from anyverbatim.acquire.session import (
    REPORT_FILE,
    BatchReport,
    FetchOptions,
    FetchSession,
    PlannedVideo,
    VideoOutcome,
    VideoStatus,
    default_runner,
    explain,
    fetch,
    in_stage,
    saved_captions,
)
from anyverbatim.acquire.video import ready_video
from anyverbatim.asr import capacity, registry
from anyverbatim.asr import runner as asr_runner
from anyverbatim.asr.models import METRICS_FILE, ChunkHypothesis, FileJob, WorkerRequest
from anyverbatim.asr.protocol import EngineDef
from anyverbatim.auth.cooldown import utcnow
from anyverbatim.auth.source import CookieSource, resolve_source
from anyverbatim.contract import (
    Access,
    ContextDocument,
    LLMUsage,
    RecordingSource,
    YouTubeSource,
    dump_document,
    load_document,
)
from anyverbatim.diarize import protocol as diarize_protocol
from anyverbatim.diarize import registry as diarize_registry
from anyverbatim.diarize import runner as diarize_runner
from anyverbatim.diarize.protocol import DiarizerDef, DiarizeRequest
from anyverbatim.edited import Edited
from anyverbatim.errors import (
    AnyverbatimError,
    BatchStopError,
    BusyError,
    ConfigError,
    ContractError,
    DependencyError,
    EngineError,
    EngineMemoryError,
    LLMError,
    MediaValidationError,
    ProcTimeout,
    YtDlpError,
)
from anyverbatim.llm import check_ready, client_from_options
from anyverbatim.llm.protocol import LLMClient
from anyverbatim.llm.retry import RetryingClient
from anyverbatim.mlx_worker import without_wav
from anyverbatim.render import EDITED_MD, TRANSCRIPT_MD, render_markdown, render_transcript
from anyverbatim.stages import (
    SourceInfo,
    Stretch,
    Transcribed,
    build_document,
    stretch_flag,
    with_results,
)
from anyverbatim.store import Record, StageStore, input_hash
from anyverbatim.store import lock as video_lock
from anyverbatim.targets import classify as classify_target
from anyverbatim.text import clean, guards, numbers, numerals, numeric
from anyverbatim.text import correct as correct_module
from anyverbatim.text import punctuate as punctuate_module
from anyverbatim.text import segment as seg
from anyverbatim.text.align import TimedText
from anyverbatim.text.correct import CorrectionContext, correct_segments
from anyverbatim.text.punctuate import pending, punctuate
from anyverbatim.ytdlp.runner import redact
from anyverbatim.ytdlp.types import YtDlpRunner

log = logging.getLogger(__name__)

CONTEXT_JSON = "context.json"
CONTEXT_MD = "context.md"

# The pipeline's own part of each stage's version: bump it when this module changes what a stage outputs for the same
# input. The text modules' versions are folded in by `stage_versions`, so a prompt, tokenizer, guard or rule change
# there redoes that stage, everything after it, and the context record. LLM checkpoints are keyed by the request alone
# (`PROMPT_VERSION`, client, prompt), so a `numbers` or `guards` bump re-applies the new rules to the stored replies
# and re-asks only where a request changes (a numeric batch whose spans the tokenizer added, split or joined, or a
# different second correction pass). Worker folders are keyed by the decode request alone, so an `asr` or
# `second_opinion` bump re-reads the decoded rows they keep instead of decoding the audio again.
_PIPELINE_VERSIONS: dict[str, int] = {
    "asr": 3,
    "captions": 1,
    "second_opinion": 1,
    "normalize": 1,
    "punctuate": 3,
    "correct": 1,
    "numeric": 1,
    "numerals": 1,
    "context": 4,
}
_GLOSSARY_MAX_TERMS = 20


def stage_versions() -> dict[str, str]:
    """Each stored stage's version: the pipeline's own, plus the versions of the modules it runs."""
    modules = {
        "asr": [stages.VERSION],
        "captions": [stages.VERSION],
        "second_opinion": [numeric.PROMPT_VERSION, numbers.VERSION],
        "normalize": [clean.VERSION, stages.VERSION],
        "punctuate": [punctuate_module.PROMPT_VERSION, punctuate_module.SELECTION_VERSION, stages.VERSION],
        "correct": [correct_module.PROMPT_VERSION, stages.VERSION, numbers.VERSION, guards.VERSION],
        "numeric": [numeric.PROMPT_VERSION, stages.VERSION, numbers.VERSION, guards.VERSION],
        "numerals": [numerals.VERSION, numbers.VERSION, stages.VERSION],
        "context": [stages.VERSION],
    }
    return {stage: "+".join([str(version), *modules[stage]]) for stage, version in _PIPELINE_VERSIONS.items()}


__all__ = [
    "CONTEXT_JSON",
    "CONTEXT_MD",
    "LLM_STAGES",
    "STAGES",
    "TRANSCRIPT_MD",
    "ProgressEvent",
    "ProgressStage",
    "Result",
    "StageTiming",
    "VideoResult",
    "check_dependencies",
    "process",
    "process_files",
    "process_many",
    "video_lock",
]

SourceKind = Literal["youtube", "recording"]
# The `reused` mark of a file whose audio already ran in the same batch under another name.
DUPLICATE = "duplicate"
# The `reused` mark of a file whose source another run holds the lock of: it is skipped, not failed.
BUSY = "busy"
_SOURCES: tuple[str, ...] = get_args(SourceKind)
# Chosen by E1: as accurate as the bf16 weights on public meetings, at half the size.
_DIARIZER = "d-nemotron-8bit"
# The diarization request's file id; its folder already belongs to one source, whose id may not be a valid file id.
_DIARIZE_FILE = "audio"
_WHISPER_FACTORY = "anyverbatim.asr.engines.whisper_mlx."
# The default for a source whose language is unknown, and the one for a Mac that cannot run it.
_MIXED_ENGINE = "c-lid"
_WHISPER_RUNS = "w-runs-lid"
_COHERE_LANGUAGES = frozenset(("zh", "en"))


ProgressStage = Literal[
    "fetch",
    "skip",
    "captions",
    "asr",
    "diarize",
    "second_opinion",
    "normalize",
    "punctuate",
    "correct",
    "numeric",
    "numerals",
    "write",
    "edit",
]
# The stage names in the order a run reaches them. A source gets `captions` or `asr`, never both, and `edit` only with
# `TextOptions.edited`.
STAGES: Final[tuple[ProgressStage, ...]] = get_args(ProgressStage)
# The stages that may call the `LLMClient`; `numeric` only does when a number is disputed.
LLM_STAGES: Final[frozenset[ProgressStage]] = frozenset({"punctuate", "correct", "numeric", "edit"})


@dataclass(frozen=True)
class ProgressEvent:
    """One step of a source's run: `id` is the video or recording id, and `stage` is one of `STAGES`.

    `retry` marks a notice that the stage's LLM call failed transiently and will be repeated, not a stage starting;
    `detail` then says why and when.
    """

    id: str
    stage: ProgressStage
    detail: str = ""
    retry: bool = False


@dataclass(frozen=True)
class StageTiming:
    stage: str
    seconds: float
    reused: bool


@dataclass(frozen=True)
class VideoResult:
    outcome: VideoOutcome
    document: ContextDocument | None = None
    markdown: Path | None = None
    elapsed_s: float = 0.0
    # The exception behind a failed outcome when the pipeline caught one, so `process` can raise it unchanged.
    error: Exception | None = None
    # Stages that could not run as asked (no LLM for punctuation, no manual captions); also in `quality.warnings`.
    notices: tuple[str, ...] = ()
    timings: tuple[StageTiming, ...] = ()
    # A local recording's file name, which says more to a reader than its id; None for a video.
    name: str | None = None
    # The exact `context.json` that `document` was read from, taken under the source's lock; None without a document.
    json_bytes: bytes | None = None
    # The validated `video.mp4`, probed under the same lock; None unless the video track was requested.
    video_path: Path | None = None
    # The `edited.md` written under the same lock; None unless the edit was asked for.
    edited: Edited | None = None


@dataclass(frozen=True)
class Result:
    """What `process` made of one video or recording.

    `json_bytes` is the exact `context.json` on disk, read while the source's lock was held, so it is the file
    `document` was loaded from even when another process rewrites it a moment later. `video_path` is the validated
    `video.mp4`, set only when the video track was requested (`ytdlp.video`). `reused` names what an earlier run
    already had (`context` when the whole document was current, and `info`, `captions`, `audio`, `wav` or `video`
    for the fetched parts); `notices` say which stages could not run as asked.
    """

    id: str
    kind: SourceKind
    document: ContextDocument
    json_bytes: bytes
    directory: Path
    markdown_path: Path
    video_path: Path | None
    reused: tuple[str, ...]
    notices: tuple[str, ...]

    @property
    def transcript_path(self) -> Path:
        return self.directory / TRANSCRIPT_MD


def process(
    target: str | os.PathLike[str],
    options: config.Options | None = None,
    *,
    llm: LLMClient | None = None,
    out: Path | None = None,
    auth: str | None = None,
    captions: bool | None = None,
    force: bool = False,
    cookies_first: bool | None = None,
    interactive: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> Result:
    """Produce the context document for one video or local file, reusing it when nothing it depends on has changed.

    `target` is a YouTube video URL or id, or a local audio or video file (a path object is always a file).
    `llm` is the client for punctuation, correction and numeric verdicts; without it the configured `[llm]`
    provider applies, and with none configured those stages degrade as `quality.warnings` records. Raises the
    source's own error (`AuthError`, `EngineError`, `LLMError`, `ContractError`, `MediaValidationError`, ...), or
    `BatchStopError` when YouTube asked us to back off before the video was done. Every such error has its `fix` set
    (empty when there is no specific remedy) and, for a failure inside a stage, its `stage`. `interactive` lets the
    configured chatgpt LLM open a browser to sign in again when its sign-in is missing or lapses; off by default,
    because a library must not open a browser on its own.

    YouTube only, and a `ValueError` when given for a file: `auth` is an auth spec as for `--auth`; without it the
    configured source applies. `captions` (default on) downloads the caption tracks. `cookies_first` sends the video's
    first request with cookies, for a video known to need a login such as one from a members playlist; without it the
    first request is anonymous and cookies follow only when YouTube asks for them.
    """
    found = classify_target(target)
    if isinstance(found, Path):
        youtube_only = {"auth": auth, "captions": captions, "cookies_first": cookies_first}
        given = [name for name, value in youtube_only.items() if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} only apply to YouTube videos, not to the local file {found.name}")
        if found.is_dir():
            raise ValueError(f"process takes one file, not the folder {found.name}; call it once per file")
        return _process_file(found, options, llm=llm, out=out, force=force, interactive=interactive, progress=progress)
    if not isinstance(found, ids.YouTubeRef) or found.kind is not ids.RefKind.VIDEO:
        raise ValueError(
            f"process takes one YouTube video or local file, not {target!r}; use process_many for playlists and "
            "channels"
        )
    options = options or config.load_options()
    source: CookieSource | None = None
    try:
        source = resolve_source(auth)
        results: list[VideoResult] = []
        report = process_many(
            [found.url],
            options,
            llm=llm,
            out=out,
            source=source,
            captions=True if captions is None else captions,
            force=force,
            cookies_first=bool(cookies_first),
            interactive=interactive,
            progress=progress,
            on_video=results.append,
            # Looked up on every call, so a test can swap the yt-dlp runner without a parameter on the public API.
            runner_factory=default_runner,
        )
        (result,) = results
        if result.document is not None:
            if report.stopped is not None:
                # The cooldown file is already written, so later runs wait; this video itself finished.
                log.warning("%s is done, but YouTube asked to back off: %s", found.id, report.stopped)
            return _finished(result, "youtube", out)
        if report.stopped is not None:
            raise report.stopped
        raise _failure(result)
    except AnyverbatimError as exc:
        explain(exc, source)
        raise


def _process_file(
    path: Path,
    options: config.Options | None,
    *,
    llm: LLMClient | None,
    out: Path | None,
    force: bool,
    interactive: bool,
    progress: Callable[[ProgressEvent], None] | None,
) -> Result:
    results: list[VideoResult] = []
    process_files(
        [path],
        options,
        llm=llm,
        out=out,
        force=force,
        interactive=interactive,
        progress=progress,
        on_video=results.append,
    )
    (result,) = results
    if result.document is not None:
        return _finished(result, "recording", out)
    raise _failure(result)


def _finished(result: VideoResult, kind: SourceKind, out: Path | None) -> Result:
    if result.document is None or result.json_bytes is None:
        raise AnyverbatimError(f"{result.outcome.video_id} finished without a document")
    source_id = result.outcome.video_id
    directory = paths.source_dir(source_id, out)
    return Result(
        id=source_id,
        kind=kind,
        document=result.document,
        json_bytes=result.json_bytes,
        directory=directory,
        markdown_path=directory / CONTEXT_MD,
        video_path=result.video_path,
        reused=result.outcome.reused,
        notices=result.notices,
    )


def _engine_id(asr: config.AsrOptions, *, known: bool) -> str:
    """Return the engine for a source whose language is `known` (forced, or declared by YouTube) or not."""
    if asr.engine:
        return asr.engine
    # A known language is decoded whole in it, the path the engine evaluation chose. Per-chunk detection among all
    # languages labelled 12% of an English meeting Welsh (E2), so with no allowed set an unknown language falls back to
    # w-prod's single whole-file detection.
    if known or not asr.languages:
        return "w-prod"
    # c-lid was measured on Mandarin and English only, and its Whisper chunks get no speaker lag, so a set with any other
    # language keeps whole Whisper runs.
    codes = {_primary(code) for code in asr.languages}
    return _MIXED_ENGINE if codes <= _COHERE_LANGUAGES else _WHISPER_RUNS


def check_dependencies(options: config.Options | None = None, *, source: SourceKind = "youtube") -> None:
    """Raise `DependencyError` naming the extra to install when an engine a run of this source needs is missing.

    Checks every ASR engine `options` can select for `source`: `[asr] engine` when set; else `w-prod` for a source
    whose language is known (`[asr] language`, or the language a YouTube video declares) and `c-lid` for one whose
    language is not, unless `[asr] languages` is empty. A recording's language is known only when forced, while a
    video's declared language is known only after its metadata is fetched, so YouTube is checked for both. It also
    checks the diarizer unless `[diarize] mode` is `off` (YouTube in captions mode too, since a video without a manual
    track falls back to ASR), and the numeric second-opinion engine when one is on. Each names the extra its library
    comes from (`whisper` or `asr`), so the default options need both. Nothing is imported or downloaded. An unknown
    engine is a `ConfigError`, an unknown `source` a `ValueError`. `process` runs the same check before any request.
    """
    if source not in _SOURCES:
        raise ValueError(f"source must be one of {', '.join(_SOURCES)}, not {source!r}")
    options = options or config.load_options()
    if options.asr.language is not None:
        known: tuple[bool, ...] = (True,)
    elif source == "recording":
        known = (False,)
    else:
        known = (False, True)
    for each in known:
        registry.check_dependencies(registry.get(_engine_id(options.asr, known=each)))
    diarizer = _diarizer(options.diarize)
    if diarizer is not None:
        diarize_registry.check_dependencies(diarizer)
    if options.text.numeric_second_opinion != "off":
        registry.check_dependencies(registry.get(options.text.numeric_second_opinion))


def _diarizer(options: config.DiarizeOptions) -> DiarizerDef | None:
    return None if options.mode == "off" else diarize_registry.get(_DIARIZER)


def _failure(result: VideoResult) -> Exception:
    return result.error if result.error is not None else _error_for(result.outcome)


def process_many(  # noqa: PLR0913 -- one keyword per batch option and test seam
    targets: Sequence[str],
    options: config.Options | None = None,
    *,
    llm: LLMClient | None = None,
    out: Path | None = None,
    source: CookieSource | None = None,
    captions: bool = True,
    force: bool = False,
    ignore_cooldown: bool = False,
    cookies_first: bool = False,
    interactive: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    on_video: Callable[[VideoResult], None] | None = None,
    runner_factory: Callable[[Sequence[str]], YtDlpRunner] = default_runner,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = utcnow,
) -> BatchReport:
    """Run every video behind `targets` into `<out>/<id>/` and write `<out>/batch_report.json`.

    Raises `ConfigError` for options that cannot run (an unknown engine, correction without an LLM),
    `DependencyError` when an engine's extra is missing, and refuses a cooldown (`BatchStopError`), all before any
    request; the batch itself is `fetch`'s, with this pipeline as its per-video hook. Per-video failures land in the
    report; a batch stop mid-run ends the batch and is recorded as well. An ASR worker killed by the memory watch
    raises `EngineMemoryError`, after the report of the videos before it is written: every later video would run the
    same engine into the same limit. `interactive` is as for `process`.
    """
    options = options or config.load_options()
    out = out if out is not None else paths.default_output_root()
    captions = captions or options.asr.source == "captions"
    settings = _settings(
        options,
        llm,
        out,
        kind="youtube",
        force=force,
        captions=captions,
        interactive=interactive,
        emit=progress or _no_progress,
        clock=clock,
    )
    fetch_options = FetchOptions(
        policy=options.auth.policy,
        captions=captions,
        cookie_channels=options.auth.cookie_channels,
        max_videos=options.ytdlp.max_videos_per_run,
        ignore_cooldown=ignore_cooldown,
        cookies_first=cookies_first,
        creator_note=options.ytdlp.creator_note,
        video=options.ytdlp.video,
    )
    hook = _RunHook(settings)

    def emit(outcome: VideoOutcome) -> None:
        result = hook.results.pop(outcome.video_id, None)
        if on_video is not None:
            on_video(result if result is not None else VideoResult(outcome))

    return fetch(
        targets,
        source=source,
        out=out,
        options=fetch_options,
        runner_factory=runner_factory,
        sleep=sleep,
        clock=clock,
        on_video=emit,
        hook=hook,
    )


def process_files(
    files: Sequence[Path],
    options: config.Options | None = None,
    *,
    llm: LLMClient | None = None,
    out: Path | None = None,
    force: bool = False,
    interactive: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    on_video: Callable[[VideoResult], None] | None = None,
    clock: Callable[[], datetime] = utcnow,
    provenance: Mapping[Path, local.Provenance] | None = None,
) -> BatchReport:
    """Run every local audio or video file into `<out>/<rec-id>/`; write `<out>/batch_report.json` and `index.md`.

    A recording's id is the hash of its audio, so the same audio under two names, or in another container, runs once.
    Option errors are raised before any file is read, as for `process_many`; a file that cannot be read or
    transcribed is an error in the report, keyed by its file name until it has an id. `EngineMemoryError` ends the
    batch after the report is written.
    """
    options = options or config.load_options()
    out = out if out is not None else paths.recordings_root()
    settings = _settings(
        options,
        llm,
        out,
        kind="recording",
        force=force,
        captions=False,
        interactive=interactive,
        emit=progress or _no_progress,
        clock=clock,
    )
    started = clock()
    outcomes: list[VideoOutcome] = []
    seen: dict[str, str] = {}
    listed = index.Index.scan(out)
    try:
        for path in files:
            result = _run_file(path, settings, seen, (provenance or {}).get(path))
            outcomes.append(result.outcome)
            if result.document is not None and "context" not in result.outcome.reused:
                listed.add(result.document)
                listed.write()
            if on_video is not None:
                on_video(result)
    finally:
        report = BatchReport(tuple(outcomes), started_at=started, finished_at=clock())
        out.mkdir(parents=True, exist_ok=True)
        atomic.write_json(out / REPORT_FILE, report.to_json())
    index.write_index(out)
    return report


def _run_file(
    path: Path, settings: _Settings, seen: dict[str, str], provenance: local.Provenance | None
) -> VideoResult:
    """Run one file; a file whose audio already ran in this batch under another name is reported as a duplicate."""
    began = time.monotonic()
    try:
        recording = local.open_recording(path, provenance)
    except DependencyError, EngineMemoryError:
        # A missing ffprobe or ffmpeg would fail every file the same way.
        raise
    except (AnyverbatimError, ValueError, OSError) as exc:
        return replace(_failed(path.name, exc), name=path.name)
    if recording.id in seen:
        detail = f"same audio as {seen[recording.id]}"
        settings.emit(ProgressEvent(recording.id, "skip", detail))
        outcome = VideoOutcome(recording.id, VideoStatus.OK, reused=(DUPLICATE,), detail=detail)
        return VideoResult(outcome, name=recording.file_name)
    seen[recording.id] = recording.file_name
    sdir = paths.source_dir(recording.id, settings.out)
    adapter = _FileRun(recording, sdir, settings)

    def current(document: ContextDocument) -> bool:
        # Caller-given metadata changes (a renamed memo) must reach the document; a plain file keeps the first run's.
        return provenance is None or _same_record(document.source, recording.source(settings.language))

    result = _run_source(recording.id, sdir, settings, reuse=adapter.reuse, run=adapter.run, current=current)
    if isinstance(result.error, BusyError):
        outcome = VideoOutcome(recording.id, VideoStatus.OK, reused=(BUSY,), detail="being transcribed by another run")
        return VideoResult(outcome, name=recording.file_name)
    return replace(result, elapsed_s=time.monotonic() - began, name=recording.file_name)


def _same_record(stored: object, wanted: RecordingSource) -> bool:
    return isinstance(stored, RecordingSource) and (
        stored.title,
        stored.recorded_at,
        stored.origin,
        stored.file_name,
    ) == (wanted.title, wanted.recorded_at, wanted.origin, wanted.file_name)


def _no_progress(_event: ProgressEvent) -> None:
    return None


@dataclass(frozen=True)
class _Settings:
    """One batch's settings; a batch runs one kind of source, and each source's engine follows its known language."""

    kind: SourceKind
    text: config.TextOptions
    source: Literal["asr", "captions"]
    # The engine for a source whose language is known (forced, or declared by YouTube), and for one whose is not.
    known: EngineDef
    unknown: EngineDef
    second_opinion: EngineDef | None
    llm: LLMClient | None
    memory_cap_bytes: int | None
    out: Path
    force: bool
    captions: bool
    creator_note: bool
    video: bool
    emit: Callable[[ProgressEvent], None]
    clock: Callable[[], datetime]
    # The language forced on every source, else None.
    language: str | None = None
    # The allowed set handed to `unknown`; empty when it does not detect languages.
    languages: tuple[str, ...] = ()
    # The diarizer every ASR transcript of the batch is attributed with, else None.
    diarizer: DiarizerDef | None = None
    # False once `[asr] engine` names one: an engine asked for by name is never swapped for another.
    automatic: bool = True

    @property
    def llm_id(self) -> str | None:
        return self.llm.id if self.llm is not None else None

    @cached_property
    def _undeclared(self) -> tuple[EngineDef, str | None]:
        """The engine for a source of unknown language, with what to say when it is not the one asked for.

        Asked only once a source needs it, so a batch of videos that declare their language downloads nothing.
        """
        if not self.automatic or self.unknown.spec.id != _MIXED_ENGINE:
            return self.unknown, None
        reason = capacity.why_not(self.unknown, self.memory_cap_bytes)
        if reason is None:
            return self.unknown, None
        notice = (
            f"transcribed with {_WHISPER_RUNS}, not {_MIXED_ENGINE}: {reason}. Where Mandarin and English are mixed, "
            "some speech may be written as a translation"
        )
        return registry.get(_WHISPER_RUNS), notice

    def preferred(self, language: str | None) -> tuple[EngineDef, tuple[str, ...]]:
        """Return the engine and allowed set asked for, whether or not the engine can run here."""
        return (self.known, ()) if language is not None else (self.unknown, self.languages)

    def engine(self, language: str | None) -> tuple[EngineDef, tuple[str, ...]]:
        """Return the engine and allowed set for a source whose known language is `language`, None when unknown."""
        if language is not None:
            return self.known, ()
        return self._undeclared[0], self.languages

    def engine_notice(self, language: str | None) -> str | None:
        return None if language is not None else self._undeclared[1]

    def is_current(self, key: str, language: str | None) -> bool:
        """Whether a finished document stored under `key` needs no rerun.

        One made with the preferred engine stays current where that engine can no longer run, and is found so
        without asking whether it can.
        """
        if language is None:
            if key == self.run_key(language, self.preferred(language)):
                return True
            # Only a document the fallback made depends on whether the preferred engine can run now.
            if key != self.run_key(language, (registry.get(_WHISPER_RUNS), self.languages)):
                return False
        return key == self.run_key(language)

    def run_key(self, language: str | None, engine: tuple[EngineDef, tuple[str, ...]] | None = None) -> str:
        """Everything a finished document depends on besides the source itself; a change means a rerun.

        `language` is the source's known language, which picks its engine and whether the allowed set applies.
        """
        definition, languages = engine or self.engine(language)
        versions = stage_versions()
        inputs: dict[str, JsonValue] = {
            "versions": dict[str, JsonValue](versions),
            "engine": _engine_key(definition),
            "second_opinion": _engine_key(self.second_opinion) if self.second_opinion else None,
            "text": _text_key_options(self.text),
            "llm": self.llm_id,
        }
        if self.kind == "youtube":
            inputs |= {"source": self.source, "captions": self.captions}
        # Each added only when set, so the keys of documents made before the option existed stay valid.
        if self.creator_note:
            inputs["creator_note"] = True
        if self.language is not None:
            inputs["language"] = self.language
        if languages:
            inputs["languages"] = list(languages)
        if self.diarizer is not None:
            # The attribution rules ride along, so a rule change rebuilds a finished document from its stored stages.
            inputs["diarizer"] = stages.diarization_run(self.diarizer).model_dump(mode="json")
        return input_hash("context", versions["context"], inputs)


def _settings(
    options: config.Options,
    llm: LLMClient | None,
    out: Path,
    *,
    kind: SourceKind,
    force: bool,
    captions: bool,
    emit: Callable[[ProgressEvent], None],
    clock: Callable[[], datetime],
    interactive: bool = False,
) -> _Settings:
    check_dependencies(options, source=kind)
    known = registry.get(_engine_id(options.asr, known=True))
    unknown = registry.get(_engine_id(options.asr, known=False))
    languages = _allowed_languages(options.asr.languages, unknown)
    second: EngineDef | None = None
    if options.text.numeric_second_opinion != "off":
        second = registry.get(options.text.numeric_second_opinion)
        if second.spec.max_chunk_s is None:
            raise ConfigError(
                f"text.numeric_second_opinion = {second.spec.id!r} decodes whole files; it needs a chunked engine "
                "that can re-decode just the numeric spans"
            )
        if second.decodes_runs():
            raise ConfigError(
                f"text.numeric_second_opinion = {second.spec.id!r} merges same-language spans into runs, so it would "
                "decode the audio between the numeric spans too; choose a chunk-by-chunk engine such as w-vad"
            )
    if llm is None and options.llm.provider != "none":
        # A missing `claude` CLI or base URL, or a chatgpt model family that cannot be resolved, must fail now, not
        # after an hour of ASR.
        check_ready(options.llm, interactive=interactive)
        llm = client_from_options(options.llm, interactive=interactive)
    if options.text.correct and llm is None:
        raise ConfigError("correction needs an LLM; pass --llm PROVIDER:MODEL or set [llm], or use --no-correct")
    if options.text.edited and llm is None:
        raise ConfigError(
            f"the edited text ({EDITED_MD}) needs an LLM; pass --llm PROVIDER:MODEL or set [llm], or use --no-edited"
        )
    text = replace(
        options.text,
        correct=llm is not None if options.text.correct is None else options.text.correct,
        glossary=_glossary(options.text.glossary),
    )
    memory_cap = asr_runner.memory_cap_bytes(options.asr.memory_cap_gib)
    youtube = kind == "youtube"
    return _Settings(
        kind=kind,
        text=text,
        source=options.asr.source,
        known=known,
        unknown=unknown,
        second_opinion=second,
        llm=llm,
        memory_cap_bytes=memory_cap,
        out=out,
        force=force,
        captions=captions,
        creator_note=youtube and options.ytdlp.creator_note,
        video=youtube and options.ytdlp.video,
        emit=emit,
        clock=clock,
        language=_forced_language(options.asr.language, known),
        languages=languages,
        diarizer=_diarizer(options.diarize),
        automatic=not options.asr.engine,
    )


def _primary(code: str) -> str:
    return re.split(r"[-_]", code.strip(), maxsplit=1)[0].lower()


def _forced_language(code: str | None, definition: EngineDef) -> str | None:
    """Return the forced language as the primary code the engines take, or raise for one the engine cannot take.

    The Whisper adapter quietly auto-detects an unknown code, so a mistyped `--language` would go unnoticed.
    """
    if code is None:
        return None
    primary = _primary(code)
    whisper = definition.factory.startswith(_WHISPER_FACTORY)
    if not re.fullmatch(r"[a-z]{2,3}", primary) or (whisper and primary not in registry.WHISPER_LANGUAGES):
        raise ConfigError(f"asr.language = {code!r} is not a language code {definition.spec.id} knows (zh, en, ...)")
    return primary


def _allowed_languages(languages: tuple[str, ...], definition: EngineDef) -> tuple[str, ...]:
    """Return the allowed set as the worker takes it; an engine that does not detect languages has no use for one."""
    if not languages or definition.language_policy() != "detect":
        return ()
    try:
        job = FileJob(id="check", wav="", languages=languages)
        WorkerRequest(engine=definition, out_dir="", files=(job,))
    except ValidationError as exc:
        raise ConfigError(f"asr.languages = {list(languages)} cannot run with {definition.spec.id}:\n{exc}") from exc
    return job.languages


def _text_key_options(text: config.TextOptions) -> JsonValue:
    # `edited` adds a file beside the document and never changes it, so it is left out: turning it on must not make a
    # finished document stale. The glossary is left out while empty, so the keys of documents made before the option
    # existed stay valid.
    return _plain(
        {
            name: value
            for name, value in asdict(text).items()
            if name != "edited" and (name != "glossary" or text.glossary)
        }
    )


def _glossary(terms: Sequence[str]) -> tuple[str, ...]:
    glossary = tuple(dict.fromkeys(term.strip() for term in terms if term.strip()))
    if len(glossary) > _GLOSSARY_MAX_TERMS:
        raise ConfigError(
            f"the glossary has {len(glossary)} terms; the correction prompt takes at most {_GLOSSARY_MAX_TERMS}: "
            "shorten [text] glossary or --glossary"
        )
    return glossary


def _engine_key(definition: EngineDef) -> JsonValue:
    return _plain(asdict(replace(definition, factory=legacy.fingerprint_factory(definition.factory))))


def _plain(value: object) -> JsonValue:
    return json.loads(json.dumps(value))


class _ContextMark(BaseModel):
    """Written after `context.json`: the document there was made with these settings and is this exact file."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    sha256: str
    # Both left out when None, so the record of a source without speakers is as it was before they existed.
    # The `Transcribed.assignment` the document was built from: what a rename binds names to.
    assignment: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # `speakers.digest` when the document was written; the names file changing since then means one rebuild.
    names: str | None = Field(default=None, exclude_if=lambda value: value is None)


@dataclass
class _RunHook:
    """`fetch`'s per-video hook for `run`; keeps each video's full result for `process_many`'s `on_video`."""

    settings: _Settings
    results: dict[str, VideoResult] = field(default_factory=dict[str, VideoResult])

    def done(self, video_id: str) -> bool:
        try:
            vdir = paths.video_dir(video_id, self.settings.out)
            if _reusable(vdir, self.settings) is None:
                return False
            return not self.settings.video or ready_video(vdir) is not None
        except OSError, AnyverbatimError:
            # A failed probe must not abort the batch from its pre-check; the video's own run records it.
            return False

    def __call__(self, session: FetchSession, planned: PlannedVideo) -> VideoOutcome:
        began = time.monotonic()
        result = _run_video(session, planned, self.settings)
        self.results[planned.video_id] = replace(result, elapsed_s=time.monotonic() - began)
        return result.outcome


def _reusable(vdir: Path, settings: _Settings) -> ContextDocument | None:
    """Return the finished document, unless `--force` is set or it was made with other settings."""
    context = vdir / CONTEXT_JSON
    if settings.force or not context.is_file():
        return None
    record = StageStore(vdir).record("context", _ContextMark)
    if record is None or record.version != stage_versions()["context"] or record.output.names != speakers.digest(vdir):
        return None
    data = context.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.output.sha256:
        return None
    try:
        document = load_document(data.decode("utf-8"))
    except ContractError:
        # A document this reader can no longer load (a contract change) is rebuilt from the stored stages.
        return None
    return document if settings.is_current(record.key, _built_language(settings, document)) else None


def _built_language(settings: _Settings, document: ContextDocument) -> str | None:
    """Return the known language a finished document's run key was computed with.

    A forced language comes from the settings, which the key also holds. A video's declared language comes from the
    document, not from the saved metadata: yt-dlp may report a language later (a re-extraction for `--video`), and a
    document must be redone only when its settings change.
    """
    if settings.language is not None:
        return settings.language
    return document.source.language if isinstance(document.source, YouTubeSource) else None


def _run_source(
    source_id: str,
    sdir: Path,
    settings: _Settings,
    *,
    reuse: Callable[[ContextDocument], VideoResult],
    run: Callable[[_Trace], VideoResult],
    current: Callable[[ContextDocument], bool] | None = None,
) -> VideoResult:
    """Run one source of any kind under its directory lock, and record its own failure as its outcome.

    A current document is reused, its Markdown renderings written again when missing, and handed to `reuse`;
    otherwise `run` makes it, from a cleared stage store under `--force`. `current` can reject a reusable document
    whose source record is out of date: `run` then rebuilds it from the stored stages. With `TextOptions.edited` the
    document, made or reused, is then edited. Only what ends the batch is raised.
    """
    trace = _Trace(source_id, settings.emit)
    try:
        with video_lock(sdir):
            document = _reusable(sdir, settings)
            if document is not None and current is not None and not current(document):
                document = None
            if document is not None:
                settings.emit(ProgressEvent(source_id, "skip", f"{CONTEXT_JSON} exists"))
                if not (sdir / CONTEXT_MD).is_file():
                    atomic.write_text(sdir / CONTEXT_MD, render_markdown(document))
                if not (sdir / TRANSCRIPT_MD).is_file():
                    atomic.write_text(sdir / TRANSCRIPT_MD, render_transcript(document))
                removed = edited.refresh(sdir, document)
                result = reuse(document)
                if removed and not settings.text.edited:
                    result = replace(result, notices=(*result.notices, _EDITED_REMOVED))
            else:
                if settings.force:
                    StageStore(sdir).clear()
                    # Its stored edit went with the store, so the file would vouch for nothing.
                    (sdir / EDITED_MD).unlink(missing_ok=True)
                result = run(trace)
            if result.document is None:
                return result
            if settings.text.edited:
                result = _with_edit(sdir, result, settings, trace)
            return replace(
                result, json_bytes=(sdir / CONTEXT_JSON).read_bytes(), video_path=_requested_video(sdir, settings)
            )
    except AnyverbatimError as exc:
        if exc.stage is None:
            exc.stage = trace.stage
        if isinstance(exc, BatchStopError | DependencyError | EngineMemoryError):
            raise
        return _failed(source_id, exc)
    except (ValueError, OSError) as exc:
        return _failed(source_id, exc)


_EDITED_REMOVED = f"{EDITED_MD} removed: the transcript changed; run with --edited to edit it again"
_EDIT_FIX = (
    f"the verbatim text is in {TRANSCRIPT_MD}; run again with --edited to finish {EDITED_MD} "
    "(finished batches are kept)"
)


class _EditError(AnyverbatimError):
    """A `ValueError` or `OSError` of the edit, which keeps its own error kind in the outcome."""

    def __init__(self, cause: ValueError | OSError) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause
        self.stage = "edit"
        self.fix = _EDIT_FIX


def _with_edit(sdir: Path, result: VideoResult, settings: _Settings, trace: _Trace) -> VideoResult:
    """Write `edited.md` for the finished document of `result`; a failed edit leaves the document as it is."""
    document, llm = result.document, settings.llm
    if document is None or llm is None:
        # `_settings` refuses the edit without an LLM, and the caller passes only a finished result.
        raise RuntimeError("the edit ran without a document or an LLM")
    began = time.monotonic()
    client = RetryingClient(llm, notify=lambda message: trace.emit("edit", message, retry=True))
    try:
        made = edited.make(sdir, document, client, started=lambda: trace.emit("edit", llm.id))
    except AnyverbatimError as exc:
        exc.stage = "edit"
        exc.fix = f"{exc.fix}; {_EDIT_FIX}" if exc.fix else _EDIT_FIX
        raise
    except (ValueError, OSError) as exc:
        # Only an AnyverbatimError carries a stage and a fix, and a caller needs both after a full disk as after a
        # failed call: the document is written and a rerun with --edited finishes the file.
        raise _EditError(exc) from exc
    timing = StageTiming("edit", time.monotonic() - began, reused=made.reused)
    return replace(result, edited=made, notices=(*result.notices, *made.notices), timings=(*result.timings, timing))


def _requested_video(sdir: Path, settings: _Settings) -> Path | None:
    """Return the validated video file when the video track was requested; a missing or unprobeable one is an error."""
    if not settings.video:
        return None
    try:
        path = ready_video(sdir)
    except ProcTimeout as exc:
        error = MediaValidationError(f"the video file of {sdir.name} could not be probed: {exc}")
        error.stage = "video"
        raise error from exc
    if path is None:
        error = MediaValidationError(f"{sdir.name} finished with the video track requested but no valid video file")
        error.stage = "video"
        raise error
    return path


def _failed(source_id: str, exc: AnyverbatimError | ValueError | OSError) -> VideoResult:
    detail = str(exc) if isinstance(exc, AnyverbatimError) else f"{type(exc).__name__}: {exc}"
    outcome = VideoOutcome(
        source_id, VideoStatus.ERROR, error=_error_kind(exc), detail=redact(detail), fix=getattr(exc, "fix", "")
    )
    return VideoResult(outcome, error=exc)


def _run_video(session: FetchSession, planned: PlannedVideo, settings: _Settings) -> VideoResult:
    vdir = paths.video_dir(planned.video_id, settings.out)

    def reuse(document: ContextDocument) -> VideoResult:
        return _reused_video(session, planned, vdir, settings, document)

    def run(trace: _Trace) -> VideoResult:
        return _YouTubeRun(session, planned, vdir, settings, trace).run()

    return _run_source(planned.video_id, vdir, settings, reuse=reuse, run=run)


def _reused_video(
    session: FetchSession, planned: PlannedVideo, vdir: Path, settings: _Settings, document: ContextDocument
) -> VideoResult:
    video_id = planned.video_id
    access = document.source.access if isinstance(document.source, YouTubeSource) else None
    chapters = len(document.chapters)
    outcome = VideoOutcome(video_id, VideoStatus.OK, access=access, chapters=chapters, reused=("context",))
    timings: tuple[StageTiming, ...] = ()
    if settings.video and ready_video(vdir) is None:
        # The video is not part of the run key, so a current document says nothing about it. The saved info is
        # usually too old to reuse, so the earlier auth decision spares a refused anonymous try.
        settings.emit(ProgressEvent(video_id, "fetch"))
        began = time.monotonic()
        cookies_first = planned.cookies_first or (access is not None and access.cookies_used)
        fetched = session.fetch_video(video_id, cookies_first=cookies_first, audio=False, captions=False)
        if fetched.status is not VideoStatus.OK:
            if fetched.cause is not None:
                # Whatever of this fetch failed, the video is what the caller was waiting for.
                fetched.cause.stage = "video"
            return VideoResult(fetched)
        outcome = replace(outcome, reused=("context", *fetched.reused))
        timings = (StageTiming("fetch", time.monotonic() - began, reused=False),)
    return VideoResult(outcome, document, vdir / CONTEXT_MD, timings=timings)


def _error_kind(exc: Exception) -> str:
    match exc:
        case _EditError():
            return _error_kind(exc.cause)
        case BusyError():
            return "busy"
        case EngineError():
            return "engine"
        case LLMError():
            return "llm"
        case ContractError():
            return "contract"
        case MediaValidationError():
            return "media_invalid"
        case ConfigError():
            return "config"
        case OSError():
            return "os_error"
        case ValueError():
            return "invalid_value"
        case _:
            return "error"


def _error_for(outcome: VideoOutcome) -> AnyverbatimError:
    """Return the error of a failure the fetch session recorded as an outcome, as raised and with its fix."""
    error = outcome.cause or AnyverbatimError(
        f"{outcome.video_id}: {outcome.error}: {outcome.detail or outcome.error or 'failed'}"
    )
    error.fix = outcome.fix or error.fix
    return error


class _Stretches(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stretches: tuple[Stretch, ...]


class _TextResult(BaseModel):
    """One text stage's output; `notices` say what the stage could not do (and are also quality warnings).

    `usage` is what producing this output cost, batches reused from checkpoints included.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    stretches: tuple[Stretch, ...]
    usage: tuple[LLMUsage, ...] = ()
    notices: tuple[str, ...] = ()
    llm_punctuated: bool = False


class _Opinion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    opinion: numeric.SecondOpinion | None


class _UnavailableError(Exception):
    """The source could not give the audio a stage still needs; `outcome` is the adapter's record of why."""

    def __init__(self, outcome: VideoOutcome) -> None:
        super().__init__(outcome.video_id)
        self.outcome = outcome


@dataclass
class _Trace:
    """One source's progress events and stage timings, shared by its adapter and its transcription."""

    source_id: str
    emit_event: Callable[[ProgressEvent], None]
    timings: list[StageTiming] = field(default_factory=list[StageTiming])
    # The text or ASR stage that last started, named on an error that escapes it. "fetch" is left out: the fetch
    # session names its own finer stages (`info`, `audio`, ...) on the errors it records.
    stage: str | None = None

    def emit(self, stage: ProgressStage, detail: str = "", *, retry: bool = False) -> None:
        if stage != "fetch":
            self.stage = stage
        self.emit_event(ProgressEvent(self.source_id, stage, detail, retry))


@dataclass(frozen=True)
class _Prepared:
    """A source ready to transcribe, whatever it came from.

    `ensure_wav` puts the 16 kHz WAV at `dir / WAV_NAME`, or raises an error its adapter handles; it is called only when
    a stage still has audio to decode, so a rerun over stored stages needs no audio at all. `correction` is read only
    when correction runs, after any `ensure_wav`, since getting the audio may refresh what the context is made from.
    `captions` is None for a source that never has captions, so nothing reports them missing.
    """

    info: SourceInfo
    dir: Path
    language: str | None
    captions: tuple[CaptionTrack, ...] | None
    correction: Callable[[], CorrectionContext]
    ensure_wav: Callable[[], None]

    @property
    def id(self) -> str:
        return self.info.id


def _key(stage: str, inputs: dict[str, JsonValue]) -> str:
    return input_hash(stage, stage_versions()[stage], inputs)


@dataclass(frozen=True)
class _Decoding:
    """The worker requests a source's audio would be decoded with, and whether their output is stored already.

    Separate from `_Transcription`, because an adapter asks `needs_audio` before it has prepared the source: the YouTube
    adapter then fetches the audio in the same request as the metadata.
    """

    settings: _Settings
    source_id: str
    dir: Path
    language: str | None

    @property
    def store(self) -> StageStore:
        return StageStore(self.dir)

    def placed(self, stage: str, request: WorkerRequest) -> WorkerRequest:
        """Point `request` at its worker folder in `stage`'s working directory.

        The folder is keyed by what the decode depends on and never by a stage version: a change to what the pipeline
        makes of the rows must not decode the audio again. The worker refuses a folder holding another request's
        output, and an interrupted run of the same request resumes in the same folder.
        """
        decode = without_wav(request.fingerprint())
        out_dir = self.store.work_dir(stage) / request.engine.spec.id / store.digest(decode)[:16]
        _adopt(out_dir, decode)
        placed = request.model_copy(update={"out_dir": str(out_dir)})
        asr_runner.follow_moved_audio(placed)
        return placed

    @cached_property
    def engine(self) -> tuple[EngineDef, tuple[str, ...]]:
        """The engine and allowed set this source is decoded with.

        A stored decode by the preferred engine is used where that engine can no longer run, so that a changed text
        option never trades it for a weaker one, and nothing is downloaded when nothing needs decoding.
        """
        definition, languages = preferred = self.settings.preferred(self.language)
        if self.settings.automatic and definition.spec.id == _MIXED_ENGINE:
            request = self._request(definition, languages)
            key = self.asr_key(request, self.diarize_request())
            stored = self.store.load("asr", stage_versions()["asr"], key, Transcribed)
            if stored is not None or asr_runner.finished(request) is not None:
                return preferred
        return self.settings.engine(self.language)

    def asr_request(self) -> WorkerRequest:
        return self._request(*self.engine)

    def _request(self, definition: EngineDef, languages: tuple[str, ...]) -> WorkerRequest:
        request = WorkerRequest(
            engine=definition,
            out_dir=str(self.store.work_dir("asr")),
            files=(
                FileJob(
                    id=self.source_id,
                    wav=str(self.dir / WAV_NAME),
                    language=self.language,
                    languages=languages,
                ),
            ),
            memory_cap_bytes=self.settings.memory_cap_bytes,
        )
        return self.placed("asr", request)

    def diarize_request(self) -> DiarizeRequest | None:
        """Return the diarization request in its worker folder, keyed like a decode; None for an undiarized source."""
        definition = self.settings.diarizer
        if definition is None:
            return None
        root = self.store.work_dir("diarize")
        request = DiarizeRequest(
            diarizer=definition,
            out_dir=str(root),
            files=(diarize_protocol.FileJob(id=_DIARIZE_FILE, wav=str(self.dir / WAV_NAME)),),
            memory_cap_bytes=self.settings.memory_cap_bytes,
        )
        out_dir = root / definition.spec.id / store.digest(without_wav(request.fingerprint()))[:16]
        placed = request.model_copy(update={"out_dir": str(out_dir)})
        mlx_worker.follow_moved_audio(placed)
        return placed

    def asr_key(self, request: WorkerRequest, diarize: DiarizeRequest | None) -> str:
        # The worker's own fingerprint, minus the WAV path: the source id already names the audio.
        inputs: dict[str, JsonValue] = {"request": without_wav(request.fingerprint())}
        if diarize is not None:
            # Added only when diarized, so an undiarized source keeps the key it always had.
            run = stages.diarization_run(diarize.diarizer).model_dump(mode="json")
            inputs["diarization"] = store.digest({"request": without_wav(diarize.fingerprint()), "run": run})
        if self.stretch_languages and request.engine.spec.max_chunk_s is not None:
            # A chunked engine's rows can differ in language, which their stretches keep; a whole-file decode has one
            # language, so it keeps the key it always had.
            inputs["stretch_languages"] = True
        return _key("asr", inputs)

    @property
    def stretch_languages(self) -> bool:
        """Whether stretches keep the language their row was decoded in.

        A recording always does. A video does when its language is unknown and its engine detects one per stretch;
        otherwise it reads by the document's language, and keeps the keys it had before videos were read per stretch.
        """
        if self.settings.kind == "recording":
            return True
        # The fallback for the preferred engine detects per stretch too, so asking which one runs is not needed.
        return self.language is None and self.settings.preferred(None)[0].language_policy() == "detect"

    def transcribed(self, hypotheses: Path, diarize: DiarizeRequest | None) -> Transcribed:
        rows = _read_rows(hypotheses, self.source_id)
        diarized = None
        if diarize is not None:
            definition = diarize.diarizer
            stored = diarize_protocol.load(Path(diarize.out_dir), _DIARIZE_FILE, definition.spec.id)
            diarized = stages.Diarized(definition, stored)
        return stages.from_asr_rows(
            rows,
            self.engine[0],
            self.language,
            diarized,
            stretch_languages=self.stretch_languages,
        )

    def needs_audio(self) -> bool:
        """Whether a worker stage still has audio to read; stored stages and finished worker folders need none."""
        request = self.asr_request()
        diarize = self.diarize_request()
        source = self.store.load("asr", stage_versions()["asr"], self.asr_key(request, diarize), Transcribed)
        if source is None:
            hypotheses = asr_runner.finished(request)
            if hypotheses is None or (diarize is not None and diarize_runner.finished(diarize) is None):
                return True
            if self.settings.second_opinion is None:
                return False
            source = self.transcribed(hypotheses, diarize)
        if self.settings.second_opinion is None:
            return False
        key = _key("second_opinion", self.second_inputs(source))
        if self.store.load("second_opinion", stage_versions()["second_opinion"], key, _Opinion) is not None:
            return False
        second = self.second_request(source)
        return second is not None and asr_runner.finished(second) is None

    def second_inputs(self, source: Transcribed) -> dict[str, JsonValue]:
        second = self.settings.second_opinion
        return {
            "source": store.digest(source),
            "engine": _engine_key(second) if second else None,
            "language": self.language,
        }

    def second_request(self, source: Transcribed) -> WorkerRequest | None:
        second = self.settings.second_opinion
        if second is None:
            return None
        request = numeric.second_opinion_request(
            _timed(source.stretches),
            engine=second,
            file_id=self.source_id,
            wav=self.dir / WAV_NAME,
            out_dir=self.store.work_dir("second_opinion"),
            language=self.language,
            words=[word for stretch in source.stretches for word in stretch.words],
        )
        if request is None:
            return None
        request = request.model_copy(update={"memory_cap_bytes": self.settings.memory_cap_bytes})
        return self.placed("second_opinion", request)


@dataclass
class _YouTubeRun:
    """One video's run: fetch its metadata, captions and audio, then hand the prepared video to `_Transcription`."""

    session: FetchSession
    planned: PlannedVideo
    vdir: Path
    settings: _Settings
    trace: _Trace
    # The latest successful fetch: the document records its access, and the run's outcome is it.
    fetched: tuple[VideoOutcome, Access] | None = None
    # Read again after a fetch, which may have refreshed the saved extraction they come from.
    tags: tuple[str, ...] = ()

    @property
    def video_id(self) -> str:
        return self.planned.video_id

    def run(self) -> VideoResult:
        settings = self.settings
        cached = self._local_metadata()
        need_audio = settings.source == "asr" and (
            cached is None
            or _Decoding(settings, self.video_id, self.vdir, settings.language or cached.language).needs_audio()
        )
        outcome = self._fetch(audio=need_audio)
        if not self._accept(outcome):
            return VideoResult(outcome)
        metadata = load_metadata(self.vdir)
        if not settings.creator_note:
            # A note saved while the option was on must not reach the document or the correction prompt once it is off.
            metadata = replace(metadata, creator_note=None)

        def describe(stretches: Sequence[Stretch]) -> YouTubeSource:
            return stages.youtube_source(metadata, self.tags, self._latest()[1], stretches)

        prepared = _Prepared(
            info=SourceInfo(id=self.video_id, chapters=metadata.chapters, describe=describe),
            dir=self.vdir,
            language=settings.language or metadata.language,
            captions=saved_captions(self.vdir),
            correction=lambda: correction_context(metadata, self.tags, settings.text.glossary),
            ensure_wav=self._ensure_wav,
        )
        transcription = _Transcription(prepared, settings, self.trace)
        try:
            document = transcription.run()
        except _UnavailableError as exc:
            return VideoResult(exc.outcome)
        return VideoResult(
            self._latest()[0],
            document,
            self.vdir / CONTEXT_MD,
            notices=tuple(transcription.notices),
            timings=tuple(self.trace.timings),
        )

    def _accept(self, outcome: VideoOutcome) -> bool:
        if outcome.status is not VideoStatus.OK or outcome.access is None:
            return False
        self.fetched = (outcome, outcome.access)
        self.tags = _tags(self.vdir)
        return True

    def _latest(self) -> tuple[VideoOutcome, Access]:
        # `run` prepares the source only after accepting a fetch, and a failed later fetch never clears it.
        if self.fetched is None:
            raise RuntimeError("the source was prepared before any fetch was accepted")
        return self.fetched

    def _ensure_wav(self) -> None:
        if (self.vdir / WAV_NAME).is_file():
            return
        outcome = self._fetch(audio=True)
        if not self._accept(outcome):
            raise _UnavailableError(outcome)

    def _fetch(self, *, audio: bool) -> VideoOutcome:
        self.trace.emit("fetch")
        began = time.monotonic()
        outcome = self.session.fetch_video(self.video_id, cookies_first=self.planned.cookies_first, audio=audio)
        self.trace.timings.append(StageTiming("fetch", time.monotonic() - began, reused=False))
        return outcome

    def _local_metadata(self) -> VideoMetadata | None:
        try:
            return load_metadata(self.vdir)
        except OSError, ValueError, YtDlpError:
            return None


@dataclass(frozen=True)
class _FileRun:
    """One local recording's run: its audio comes from the file, and nothing else is fetched."""

    recording: local.LocalRecording
    dir: Path
    settings: _Settings

    def outcome(self, *, reused: tuple[str, ...] = ()) -> VideoOutcome:
        return VideoOutcome(self.recording.id, VideoStatus.OK, audio_s=self.recording.duration_s, reused=reused)

    def reuse(self, document: ContextDocument) -> VideoResult:
        return VideoResult(self.outcome(reused=("context",)), document, self.dir / CONTEXT_MD)

    def run(self, trace: _Trace) -> VideoResult:
        recording = self.recording
        language = self.settings.language

        def describe(_stretches: Sequence[Stretch]) -> RecordingSource:
            return recording.source(language)

        def ensure_wav() -> None:
            wav = self.dir / WAV_NAME
            if wav.is_file():
                return
            trace.emit("fetch")
            began = time.monotonic()
            with in_stage("audio"):
                local.to_wav(recording, wav)
            trace.timings.append(StageTiming("fetch", time.monotonic() - began, reused=False))

        prepared = _Prepared(
            info=SourceInfo(id=recording.id, chapters=(), describe=describe),
            dir=self.dir,
            language=language,
            captions=None,
            correction=lambda: CorrectionContext(glossary=self.settings.text.glossary),
            ensure_wav=ensure_wav,
        )
        transcription = _Transcription(prepared, self.settings, trace)
        try:
            document = transcription.run()
        except BaseException:
            # The source stays where it is and the WAV is quick to make again, so no copy of its audio is left.
            (self.dir / WAV_NAME).unlink(missing_ok=True)
            raise
        return VideoResult(
            self.outcome(),
            document,
            self.dir / CONTEXT_MD,
            notices=tuple(transcription.notices),
            timings=tuple(trace.timings),
        )


@dataclass
class _Transcription:
    """The source-agnostic part of a run, audio or manual captions to `context.json`, `context.md`, `transcript.md`.

    asr (or manual captions) → second opinion → normalize → punctuate → correct → numeric → numerals → build → write.
    """

    prepared: _Prepared
    settings: _Settings
    trace: _Trace
    notices: list[str] = field(default_factory=list[str])

    @property
    def store(self) -> StageStore:
        return StageStore(self.prepared.dir)

    @cached_property
    def decoding(self) -> _Decoding:
        return _Decoding(self.settings, self.prepared.id, self.prepared.dir, self.prepared.language)

    def run(self) -> ContextDocument:
        settings = self.settings
        prepared = self.prepared
        source: Transcribed | None = None
        if settings.source == "captions" and prepared.captions is not None:
            source = self._from_captions(prepared.captions)
        if source is None:
            if self.decoding.needs_audio():
                prepared.ensure_wav()
            source = self._asr()
        second = self._second_opinion(source) if source.run.kind == "asr" else None
        preferred = settings.preferred(prepared.language)
        ran = self.decoding.engine if source.run.kind == "asr" else preferred
        if ran != preferred and (notice := settings.engine_notice(prepared.language)):
            self.notices.append(notice)
        (prepared.dir / WAV_NAME).unlink(missing_ok=True)

        language = source.language
        normalized = self._normalize(source)
        punctuated = self._punctuate(normalized, language)
        corrected, correction_llm = self._correct(punctuated, language)
        verified = self._numeric(corrected, source, second)
        displayed = self._numerals(verified.stretches, language)
        self.notices += [*punctuated.notices, *verified.notices]
        names = speakers.bound(prepared.dir, source.assignment)
        if names.stale:
            self.notices.append(speakers.STALE_WARNING)

        self.trace.emit("write")
        began = time.monotonic()
        document = build_document(
            info=prepared.info,
            source=stages.simplified_gaps(source) if settings.text.script == "zh-Hans" else source,
            stretches=displayed,
            chapters=settings.text.chapters != "none",
            created_at=settings.clock(),
            correction_llm=correction_llm,
            llm_punctuated=punctuated.llm_punctuated,
            warnings=self.notices,
            llm_usage=(*punctuated.usage, *corrected.usage, *verified.usage),
            speaker_names=names.names,
        )
        run_key = settings.run_key(prepared.language, ran)
        removed = _write_context(prepared.dir, document, stage_versions()["context"], run_key, source.assignment)
        if removed and not settings.text.edited:
            # Under --edited the edit step makes the file again at once, so nothing is lost to report.
            self.notices.append(_EDITED_REMOVED)
        self.trace.timings.append(StageTiming("write", time.monotonic() - began, reused=False))
        return document

    def _stage[M: BaseModel](
        self,
        stage: ProgressStage,
        key: str,
        model: type[M],
        compute: Callable[[], M],
        detail: str = "",
        *,
        keep: Path | None = None,
    ) -> M:
        """Run or reuse one stage; `keep` is its worker folder, and the stage's other folders go once it is stored."""
        began = time.monotonic()

        def announced() -> M:
            self.trace.emit(stage, detail)
            return compute()

        output, reused = self.store.run(stage, stage_versions()[stage], key, model, announced)
        if keep is not None and not reused:
            _prune(self.store.work_dir(stage), keep)
        self.trace.timings.append(StageTiming(stage, time.monotonic() - began, reused))
        return output

    def _asr(self) -> Transcribed:
        decoding = self.decoding
        request = decoding.asr_request()
        diarize = decoding.diarize_request()

        diarized_s = 0.0

        def compute() -> Transcribed:
            nonlocal diarized_s
            hypotheses = asr_runner.finished(request) or asr_runner.run_worker(request).hypotheses
            if diarize is not None:
                diarized_s = self._diarize(diarize)
                self.trace.stage = "asr"
            return decoding.transcribed(hypotheses, diarize)

        key = decoding.asr_key(request, diarize)
        engine = request.engine.spec.id
        source = self._stage("asr", key, Transcribed, compute, engine, keep=Path(request.out_dir))
        if diarized_s:
            # The diarize stage reports its own time; the asr stage's is what is left.
            asr = self.trace.timings[-1]
            self.trace.timings[-1] = replace(asr, seconds=max(asr.seconds - diarized_s, 0.0))
        return source

    def _diarize(self, request: DiarizeRequest) -> float:
        """Run the diarization worker after the decode, never beside it, and return the seconds it took.

        A finished folder of the request is reused.
        """
        began = time.monotonic()
        self.trace.emit("diarize", request.diarizer.spec.id)
        reused = diarize_runner.finished(request) is not None
        if not reused:
            diarize_runner.run_worker(request)
        _prune(self.store.work_dir("diarize"), Path(request.out_dir))
        elapsed = time.monotonic() - began
        self.trace.timings.append(StageTiming("diarize", elapsed, reused))
        return elapsed

    def _from_captions(self, captions: Sequence[CaptionTrack]) -> Transcribed | None:
        language = self.prepared.language
        track, missing = _manual_track(captions, language)
        if track is None:
            self.notices.append(f"{missing}; transcribed with ASR instead")
            return None
        key = _key("captions", {"track": _track_key(track), "language": language})
        return self._stage("captions", key, Transcribed, lambda: stages.from_captions(track, language), track.language)

    def _second_opinion(self, source: Transcribed) -> numeric.SecondOpinion | None:
        second = self.settings.second_opinion
        if second is None:
            return None
        decoding = self.decoding
        key = _key("second_opinion", decoding.second_inputs(source))
        request = decoding.second_request(source)

        def compute() -> _Opinion:
            if request is None:
                # Nothing to re-decode, so no folder of this engine can be resumed again.
                _remove(self.store.work_dir("second_opinion") / second.spec.id)
                return _Opinion(opinion=None)
            hypotheses = asr_runner.finished(request) or asr_runner.run_worker(request).hypotheses
            rows = _read_rows(hypotheses, self.prepared.id)
            return _Opinion(opinion=numeric.SecondOpinion.from_hypotheses(rows))

        keep = Path(request.out_dir) if request is not None else None
        return self._stage("second_opinion", key, _Opinion, compute, second.spec.id, keep=keep).opinion

    def _normalize(self, source: Transcribed) -> _Stretches:
        text = self.settings.text
        key = _key("normalize", {"source": store.digest(source), "script": text.script, "fillers": text.fillers})

        def compute() -> _Stretches:
            normalized = stages.normalize(source.stretches, source.language, script=text.script, fillers=text.fillers)
            return _Stretches(stretches=normalized)

        return self._stage("normalize", key, _Stretches, compute)

    def _llm(self, stage: ProgressStage) -> LLMClient | None:
        """Return the configured client, retrying transient server failures and reporting each retry as progress."""
        llm = self.settings.llm
        if llm is None:
            return None
        return RetryingClient(llm, notify=lambda message: self.trace.emit(stage, message, retry=True))

    def _punctuate(self, previous: _Stretches, language: str) -> _TextResult:
        llm = self._llm("punctuate")
        inputs: dict[str, JsonValue] = {"text": _text_key(previous.stretches), "llm": self.settings.llm_id}
        _mark_conversation(inputs, previous.stretches)
        key = _key("punctuate", inputs)
        speakers = _conversation_speakers(previous.stretches)

        def compute() -> _TextResult:
            stretches = previous.stretches
            texts = [stretch.text for stretch in stretches]
            # Per stretch: Whisper often leaves only the opening minute unpunctuated in an otherwise punctuated video.
            if not pending(texts, language, [stretch.language for stretch in stretches]):
                return _TextResult(stretches=stretches)
            if llm is None:
                notice = (
                    "punctuation not restored: some stretches need punctuation or casing and no LLM is configured "
                    "(correction is skipped without one too)"
                )
                return _TextResult(stretches=stretches, notices=(notice,))
            result = punctuate(
                texts,
                language=language,
                client=llm,
                checkpoint_dir=self.store.work_dir("punctuate"),
                languages=[stretch.language for stretch in stretches],
                speakers=speakers,
            )
            failed = set(result.failed)
            note = "the LLM's punctuation changed the words twice, so this stretch was kept as transcribed"
            flags = [
                [stretch_flag(stretch, "punctuation_failed", note)] if index in failed else []
                for index, stretch in enumerate(stretches)
            ]
            return _TextResult(
                stretches=with_results(stretches, result.texts, result.edits, flags, record=False),
                usage=result.usage,
                llm_punctuated=any(result.edits),
            )

        return self._stage("punctuate", key, _TextResult, compute, self.settings.llm_id or "")

    def _correct(self, previous: _TextResult, language: str) -> tuple[_TextResult, str | None]:
        llm = self._llm("correct") if self.settings.text.correct else None
        if llm is None:
            return _TextResult(stretches=previous.stretches), None
        context = self.prepared.correction()
        inputs: dict[str, JsonValue] = {
            "text": _text_key(previous.stretches),
            "llm": self.settings.llm_id,
            "glossary": list(context.glossary),
            "creator_note": context.creator_note,
            "title": context.title,
            "description": context.description,
        }
        _mark_conversation(inputs, previous.stretches)
        speakers = _conversation_speakers(previous.stretches)

        def compute() -> _TextResult:
            stretches = previous.stretches
            result = correct_segments(
                [stretch.text for stretch in stretches],
                client=llm,
                language=language,
                context=context,
                checkpoint_dir=self.store.work_dir("correct"),
                confidence=stages.word_confidence(stretches),
                languages=[stretch.language for stretch in stretches],
                speakers=speakers,
            )
            return _TextResult(
                stretches=with_results(stretches, result.texts, result.edits, result.flags), usage=result.usage
            )

        return self._stage("correct", _key("correct", inputs), _TextResult, compute, llm.id), llm.id

    def _numeric(self, previous: _TextResult, source: Transcribed, second: numeric.SecondOpinion | None) -> _TextResult:
        llm = self._llm("numeric")
        captions = self.prepared.captions
        evidence_tracks = _evidence_tracks(captions or (), source)
        inputs: dict[str, JsonValue] = {
            "text": _text_key(previous.stretches),
            "captions": [_track_key(track) for track in evidence_tracks],
            "second_opinion": store.digest(_Opinion(opinion=second)),
            "llm": self.settings.llm_id,
        }

        def compute() -> _TextResult:
            stretches = previous.stretches
            primary = source.run.id if source.run.kind == "asr" else stages.CAPTION_MANUAL
            evidence = numeric.Evidence(
                primary=primary,
                words=tuple(word for stretch in stretches for word in stretch.words),
                captions=tuple(evidence_tracks),
                second_opinion=second,
            )
            result = numeric.verify_numbers(
                _timed(stretches),
                language=source.language,
                evidence=evidence,
                client=llm,
                checkpoint_dir=self.store.work_dir("numeric"),
                languages=[stretch.language for stretch in stretches],
            )
            notices: list[str] = []
            if not evidence_tracks and second is None and result.stats.single_source:
                # `captions` is None only for a source that never has captions: a recording.
                missing = (
                    f"no captions in {source.language} and no second opinion"
                    if captions is not None
                    else "recordings have no captions"
                )
                notices.append(
                    f"numbers not cross-checked: {missing}; "
                    f"{result.stats.single_source} number(s) rest on the transcript alone"
                )
            if llm is None and result.stats.disputed:
                notices.append(
                    f"{result.stats.disputed} disputed number(s) left as transcribed and flagged: "
                    "no LLM is configured to choose among the readings"
                )
            return _TextResult(
                stretches=with_results(stretches, result.texts, result.edits, result.flags),
                usage=result.usage,
                notices=tuple(notices),
            )

        return self._stage("numeric", _key("numeric", inputs), _TextResult, compute, self.settings.llm_id or "")

    def _numerals(self, previous: Sequence[Stretch], language: str) -> tuple[Stretch, ...]:
        # Display only: the stages before it read the text as recognized, so a rule change never repeats an LLM call.
        style = self.settings.text.numerals
        if style == "keep" or not any(seg.is_zh(stretch.language_or(language)) for stretch in previous):
            return tuple(previous)
        inputs: dict[str, JsonValue] = {"text": _text_key(previous), "numerals": style}
        # Named only where it applies, so every other source keeps its stored result: the stage's version is part of
        # the run key, and a bump would rebuild them all.
        if stages.cut_figures(previous):
            inputs["cut_figures"] = "as-said"
        key = _key("numerals", inputs)

        def compute() -> _Stretches:
            return _Stretches(stretches=stages.numerals(previous, language))

        return self._stage("numerals", key, _Stretches, compute).stretches


def _write_context(directory: Path, document: ContextDocument, version: str, key: str, assignment: str | None) -> bool:
    """Write the document and its renderings, and bring `edited.md` in line; True when that removed the file."""
    dumped = dump_document(document)
    checkpoints = StageStore(directory)
    # The record goes first and comes back last, so it never vouches for half-written files.
    checkpoints.discard("context")
    atomic.write_text(directory / CONTEXT_MD, render_markdown(document))
    atomic.write_text(directory / TRANSCRIPT_MD, render_transcript(document))
    atomic.write_text(directory / CONTEXT_JSON, dumped)
    removed = edited.refresh(directory, document)
    sha = hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    mark = _ContextMark(sha256=sha, assignment=assignment, names=speakers.digest(directory))
    checkpoints.save("context", version, key, mark)
    return removed


@dataclass(frozen=True)
class SavedContext:
    """A finished source's document and the record that vouches for it, as `load_context` found them."""

    document: ContextDocument
    record: Record[_ContextMark]

    @property
    def assignment(self) -> str | None:
        """The speaker attribution the document was built from; None when it was not diarized."""
        return self.record.output.assignment


def load_context(directory: Path) -> SavedContext:
    """Return a finished source's document and its record, whatever settings made it; the caller holds its lock.

    Raises `ContractError` when there is no record or it does not vouch for `context.json` as it is.
    """
    record = StageStore(directory).record("context", _ContextMark)
    try:
        data = (directory / CONTEXT_JSON).read_bytes()
    except FileNotFoundError:
        data = None
    if record is None or data is None or hashlib.sha256(data).hexdigest() != record.output.sha256:
        error = ContractError(f"{directory.name}/{CONTEXT_JSON} is not the finished document its run recorded")
        error.fix = "an earlier run or rename was interrupted; run `anyverbatim run` on it"
        raise error
    return SavedContext(load_document(data.decode("utf-8")), record)


def save_context(directory: Path, saved: SavedContext, document: ContextDocument) -> None:
    """Replace `saved`'s document with `document`, a change no stage reads, such as speaker names.

    The record keeps the settings `saved` was made with, so a `run` with those settings skips the source afterwards
    and one with other settings rebuilds it as before; no worker runs and no LLM is called. `edited.md`, when there is
    one, is rendered again under the new names. Write `speakers.json` first: the record takes its digest. The caller
    holds the source's lock.
    """
    record = saved.record
    # A change no stage reads leaves the paragraphs the stored edit is keyed by as they were, so nothing is removed.
    _write_context(directory, document, record.version, record.key, saved.assignment)


def _adopt(out_dir: Path, decode: JsonValue) -> None:
    """Move a folder holding this request's output, left under another name, to `out_dir`.

    Folders were once keyed by the stage version, so a version bump would otherwise decode the audio again. That
    scheme can leave a complete folder and an interrupted one of the same request; the complete one is taken, since
    the other is pruned once the stage is stored.
    """
    if out_dir.exists() or not out_dir.parent.is_dir():
        return
    matches = [
        entry
        for entry in out_dir.parent.iterdir()
        if (stored := asr_runner.stored_fingerprint(entry)) is not None and without_wav(stored) == decode
    ]
    if matches:
        min(matches, key=lambda entry: (not (entry / METRICS_FILE).is_file(), entry.name)).rename(out_dir)


def _prune(root: Path, keep: Path) -> None:
    """Remove the stale requests of `keep`'s engine; its other entries can never be resumed again.

    Other engines' folders stay: switching back to one resumes its finished chunks instead of decoding again.
    """
    for entry in keep.parent.iterdir():
        if entry != keep:
            _remove(entry)
    for entry in root.iterdir():
        if not entry.is_dir():
            _remove(entry)


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _mark_conversation(inputs: dict[str, JsonValue], stretches: Sequence[Stretch]) -> None:
    # Prompts with speaker ids say the text is a conversation, so a stage stored before they did is not reused. Added
    # only then, so an undiarized document keeps its key.
    if _conversation_speakers(stretches):
        inputs["conversation"] = True


def _conversation_speakers(stretches: Sequence[Stretch]) -> list[str | None]:
    """Each stretch's speaker for the LLM prompts when two or more people speak, else nothing.

    Ids tell people apart and say nothing more, so a one-speaker document's prompts stay byte-identical to its
    undiarized ones and the stored replies answer them. Documents built before this rule share its run key by design;
    see docs/library.md.
    """
    if len({stretch.speaker for stretch in stretches} - {None}) <= 1:
        return []
    return [stretch.speaker for stretch in stretches]


def _text_key(stretches: Sequence[Stretch]) -> str:
    # Only the text a stage reads; what the previous stage cost or noticed does not change this stage's output.
    return store.digest(_Stretches(stretches=tuple(stretches)))


def _timed(stretches: Sequence[Stretch]) -> list[TimedText]:
    return [TimedText(stretch.text, stretch.start, stretch.end) for stretch in stretches]


def _manual_track(tracks: Sequence[CaptionTrack], language: str | None) -> tuple[CaptionTrack | None, str]:
    """Pick the manual track to transcribe from; without one, say why there is none."""
    manual = [track for track in tracks if track.kind is CaptionKind.MANUAL]
    if language is None:
        if len(manual) == 1:
            return manual[0], ""
        if manual:
            return None, f"{len(manual)} manual caption tracks and no declared video language to choose one"
        return None, "no manual caption track"
    track = next((track for track in manual if _base(track.language) == _base(language)), None)
    return track, "" if track is not None else f"no manual caption track in {language}"


def _evidence_tracks(tracks: Sequence[CaptionTrack], source: Transcribed) -> list[CaptionTrack]:
    """Caption tracks that are independent readings of the transcript's numbers."""
    # A track in another language is a translation; it would only make every number look unheard. The manual track a
    # captions-mode transcript was built from is the transcript itself.
    return [
        track
        for track in tracks
        if _base(track.language) == _base(source.language)
        and not (source.run.kind != "asr" and track.kind is CaptionKind.MANUAL)
    ]


def _base(code: str) -> str:
    return code.split("-", maxsplit=1)[0].lower()


def _track_key(track: CaptionTrack) -> str:
    return store.digest(_plain(asdict(track)))


def _read_rows(path: Path, video_id: str) -> list[ChunkHypothesis]:
    rows: list[ChunkHypothesis] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(ChunkHypothesis.model_validate_json(line))
        except ValidationError as exc:
            raise ContractError(f"{path.name} line {number} is not a valid hypothesis row:\n{exc}") from exc
    return sorted((row for row in rows if row.file == video_id), key=lambda row: row.chunk)


def correction_context(metadata: VideoMetadata, tags: Sequence[str], glossary: Sequence[str] = ()) -> CorrectionContext:
    """Steer correction by the title, description and creator note, the configured glossary and the video's tags."""
    note = metadata.creator_note.text if metadata.creator_note is not None else None
    terms = (*glossary, *(tag for tag in tags if tag not in glossary))
    return CorrectionContext(
        glossary=terms[:_GLOSSARY_MAX_TERMS],
        creator_note=note,
        title=metadata.title or None,
        description=metadata.description or None,
    )


def info_tags(raw: object) -> tuple[str, ...]:
    tags = raw.get("tags") if isinstance(raw, dict) else None
    return tuple(tag for tag in tags if isinstance(tag, str)) if isinstance(tags, list) else ()


def _tags(vdir: Path) -> tuple[str, ...]:
    # VideoMetadata does not keep tags, but the raw extraction does.
    try:
        raw: object = json.loads(info_path(vdir).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return ()
    return info_tags(raw)
