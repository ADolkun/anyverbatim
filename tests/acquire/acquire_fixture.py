import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from anyverbatim import atomic, paths, proc
from anyverbatim.auth.snapshot import Snapshot, SnapshotSummary
from anyverbatim.config import LLMOptions
from anyverbatim.diarize import protocol as diarize_protocol
from anyverbatim.diarize import registry as diarize_registry
from anyverbatim.diarize import runner as diarize_runner
from anyverbatim.diarize.protocol import DiarizeRequest, FileDiarization, Turn
from anyverbatim.diarize.runner import DiarizeResult
from anyverbatim.errors import EngineError, YtDlpError
from anyverbatim.ytdlp.types import Signal, YtDlpResult

Handler = Callable[[list[str], str], YtDlpResult]


@dataclass(frozen=True)
class RunnerCall:
    args: list[str]
    cookies: Path | None
    timeout_s: float
    label: str


@dataclass
class FakeRunner:
    handler: Handler
    calls: list[RunnerCall] = field(default_factory=list)

    def run(self, args: Sequence[str], *, cookies: Path | None, timeout_s: float, label: str) -> YtDlpResult:
        self.calls.append(RunnerCall(list(args), cookies, timeout_s, label))
        return self.handler(list(args), label)


class Fakes:
    """Constructors for the doubles, handed to tests by the `fakes` fixture."""

    @staticmethod
    def runner(handler: Handler) -> FakeRunner:
        return FakeRunner(handler)

    @staticmethod
    def ok(
        stdout: str = "",
        *,
        primary: Signal | None = None,
        secondary: tuple[Signal, ...] = (),
        warnings: tuple[str, ...] = (),
    ) -> YtDlpResult:
        return YtDlpResult(0, stdout, "", primary, secondary, warnings)

    @staticmethod
    def fail(primary: Signal | None, *secondary: Signal) -> YtDlpError:
        return YtDlpError(primary, secondary, "synthetic failure", 1)

    @staticmethod
    def raises(error: YtDlpError) -> Handler:
        def handler(_args: list[str], _label: str) -> YtDlpResult:
            raise error

        return handler


class FakeProc:
    """Stands in for `proc.run`; responses are keyed by executable name."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.cwds: list[object] = []
        self.responses: dict[str, Callable[[list[str]], proc.ProcResult]] = {}

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float,
        env: object = None,
        cwd: object = None,
        stdin: str | None = None,
    ) -> proc.ProcResult:
        args = list(argv)
        self.calls.append(args)
        self.cwds.append(cwd)
        return self.responses[Path(args[0]).name](args)

    def probe_returns(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.responses["ffprobe"] = lambda _argv: proc.ProcResult(returncode, stdout, stderr, 0.0)


INFO_DURATION = 100.0
FIXTURES = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class YtCall:
    args: list[str]
    cookies: Path | None
    label: str

    @property
    def video_id(self) -> str:
        return self.args[-1].rsplit("=", 1)[-1]


@dataclass
class FakeYtDlp:
    """A scripted yt-dlp: metadata, captions, audio, video and expansion succeed unless a failure is queued.

    `failures[(label, cookied)]` holds errors raised in order by matching calls; `availability` and
    `secondary` shape a video's successful `-J`.
    """

    availability: dict[str, str] = field(default_factory=dict)
    secondary: dict[tuple[str, bool], tuple[Signal, ...]] = field(default_factory=dict)
    failures: dict[tuple[str, bool], list[YtDlpError]] = field(default_factory=dict)
    stderr: dict[tuple[str, bool], str] = field(default_factory=dict)
    playlist: list[str] = field(default_factory=list)
    no_captions: set[str] = field(default_factory=set)
    # Per video: its declared language, and its caption files by track code (an "-orig" code is the auto track).
    language: dict[str, str | None] = field(default_factory=dict)
    tracks: dict[str, dict[str, str]] = field(default_factory=dict)
    # Per video: the comments a `--get-comments` extraction returns, and a live status its `-J` reports.
    comments: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    live_status: dict[str, str] = field(default_factory=dict)
    calls: list[YtCall] = field(default_factory=list)

    def run(self, args: Sequence[str], *, cookies: Path | None, timeout_s: float, label: str) -> YtDlpResult:
        call = YtCall(list(args), cookies, label)
        self.calls.append(call)
        key = (label, cookies is not None)
        queued = self.failures.get(key)
        if queued:
            raise queued.pop(0)
        secondary = self.secondary.get(key, ())
        stderr = self.stderr.get(key, "")
        if label == "metadata":
            return self._ok(json.dumps(self._info(call.video_id, "--get-comments" in args)), secondary, stderr)
        if label == "captions":
            target = args[args.index("-o") + 1].removeprefix("subtitle:").replace("%(ext)s", "")
            files = self.tracks.get(Path(target).parent.parent.name)
            if files is None:
                files = {"en-orig": (FIXTURES / "auto_en_orig.json3").read_text("utf-8")}
            for code, content in files.items():
                Path(f"{target}{code}.json3").write_text(content, "utf-8")
        elif label == "audio":
            Path(args[args.index("-o") + 1].replace("%(ext)s", "webm")).write_bytes(b"fake audio")
        elif label == "video":
            Path(args[args.index("-o") + 1].replace("%(ext)s", "mp4")).write_bytes(b"fake video")
        elif label == "expand":
            return self._ok("\n".join(self.playlist) + "\n", secondary, stderr)
        return self._ok("", secondary, stderr)

    def _info(self, video_id: str, with_comments: bool = False) -> dict[str, object]:
        info: dict[str, object] = {
            "id": video_id,
            "title": "Synthetic title",
            "channel": "Synthetic channel",
            "channel_id": "UCxxxxxxxxxxxxxxxxxxxxxx",
            "duration": INFO_DURATION,
            "language": self.language.get(video_id, "en"),
            "availability": self.availability.get(video_id, "public"),
            "chapters": [{"start_time": 0, "end_time": 50, "title": "One"}, {"start_time": 50, "end_time": 100}],
            "automatic_captions": self._auto(video_id),
            "subtitles": {code: [] for code in self.tracks.get(video_id, {}) if not code.endswith("-orig")},
        }
        if video_id in self.live_status:
            info["live_status"] = self.live_status[video_id]
        if with_comments:
            # As yt-dlp: the key exists only when comments were asked for, even if there are none.
            info["comments"] = self.comments.get(video_id, [])
        return info

    def _auto(self, video_id: str) -> dict[str, list[object]]:
        if video_id in self.no_captions:
            return {}
        if video_id in self.tracks:
            return {code: [] for code in self.tracks[video_id] if code.endswith("-orig")}
        return {"en-orig": [], "en": [], "fr": []}

    @staticmethod
    def _ok(stdout: str, secondary: tuple[Signal, ...], stderr: str) -> YtDlpResult:
        return YtDlpResult(0, stdout, stderr, None, secondary, ())

    def labels(self, label: str, *, cookied: bool | None = None) -> list[YtCall]:
        return [c for c in self.calls if c.label == label and (cookied is None or (c.cookies is not None) == cookied)]


@dataclass
class FakeCookieSnapshot:
    """Writes a real placeholder file per snapshot so tests can check reuse and deletion."""

    taken: list[Path] = field(default_factory=list)

    @contextmanager
    def __call__(self, src: object, **_: object) -> Generator[Snapshot]:
        path = paths.snapshots_dir() / f"fake-{len(self.taken)}.txt"
        path.write_text("placeholder snapshot\n", encoding="utf-8")
        self.taken.append(path)
        try:
            yield Snapshot(path, SnapshotSummary({"youtube.com": 3, "google.com": 4}, 0, True, ()))
        finally:
            path.unlink(missing_ok=True)


@dataclass
class SessionKit:
    home: Path
    out: Path
    snapshots: FakeCookieSnapshot
    proc: FakeProc
    slept: list[float] = field(default_factory=list[float])
    sleep_args: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])

    @property
    def config_file(self) -> Path:
        return self.home / ".config" / "anyverbatim" / "config.toml"

    @staticmethod
    def yt() -> FakeYtDlp:
        return FakeYtDlp()

    @staticmethod
    def fail(primary: Signal | None, *secondary: Signal, preview: str = "ERROR: synthetic failure") -> YtDlpError:
        return YtDlpError(primary, secondary, preview, 1)


def llm_ready(_options: LLMOptions, *, interactive: bool = False) -> None:
    """Stands in for `llm.check_ready`, which would look for a real sign-in or CLI."""


FRAME_S = 0.01


@dataclass
class Diarizer:
    """Stands in for the diarization worker over words timed `spans` (start, end): `turns` are (first word, last word,
    channel), with the channel active from the first word's start to the last word's end, and one voice over every
    word when unset. Leaves what a finished worker leaves."""

    spans: Sequence[tuple[float, float]]
    duration_s: float
    turns: list[tuple[int, int, int]] | None = None
    calls: list[DiarizeRequest] = field(default_factory=list[DiarizeRequest])
    error: EngineError | None = None
    # Leaves a probabilities file that disagrees with its turns file.
    truncated: bool = False

    def __call__(self, request: DiarizeRequest, *, python: str | None = None) -> DiarizeResult:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        out = Path(request.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        spec = request.diarizer.spec
        frames = round(self.duration_s / FRAME_S)
        probs = np.zeros((frames, spec.max_speakers), dtype=np.float32)
        turns: list[Turn] = []
        for first, last, channel in self.turns or [(0, len(self.spans) - 1, 0)]:
            start, end = self.spans[first][0], self.spans[last][1]
            probs[round(start / FRAME_S) : round(end / FRAME_S), channel] = 0.9
            turns.append(Turn(start=start, end=end, speaker=channel))
        (job,) = request.files
        atomic.write_bytes(diarize_protocol.probs_path(out, job.id), probs.astype("<f2").tobytes())
        stored = FileDiarization(
            diarizer=spec.id,
            file=job.id,
            duration_s=self.duration_s,
            threshold=request.diarizer.threshold(),
            frame_s=FRAME_S,
            frames=frames,
            channels=spec.max_speakers,
            num_speakers=len({turn.speaker for turn in turns}),
            turns=tuple(turns),
        )
        atomic.write_json(diarize_protocol.turns_path(out, job.id), stored.model_dump(mode="json"))
        atomic.write_json(out / diarize_protocol.FINGERPRINT_FILE, request.fingerprint())
        metrics = diarize_protocol.RunMetrics(
            diarizer=spec.id,
            files=1,
            files_diarized=1,
            files_skipped=0,
            load_s=0.0,
            diarize_s=0.0,
            audio_s=self.duration_s,
            peak_memory_bytes=None,
            max_rss_bytes=0,
        )
        atomic.write_json(out / diarize_protocol.METRICS_FILE, metrics.model_dump(mode="json"))
        if self.truncated:
            atomic.write_bytes(diarize_protocol.probs_path(out, job.id), b"\x00\x00")
        return DiarizeResult(out, metrics, 0, 0.0)


def _installed(_name: str) -> object:
    return object()


def _never_diarize(_request: DiarizeRequest, *, python: str | None = None) -> DiarizeResult:
    raise AssertionError("diarization started")


@pytest.fixture(autouse=True)
def undiarized_youtube(session_kit: SessionKit, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the undiarized YouTube path for a module that imports this.

    The session config turns diarization off; the diarizer's library reads as installed, so CI, which has no extras,
    raises no `DependencyError` ahead of the error a test expects; and the real worker can never start, even where
    mlx_audio is installed. A test that diarizes on purpose swaps in a `Diarizer`.
    """
    with session_kit.config_file.open("a", encoding="utf-8") as config_file:
        config_file.write('\n[diarize]\nmode = "off"\n')
    monkeypatch.setattr(diarize_registry, "find_spec", _installed)
    monkeypatch.setattr(diarize_runner, "run_worker", _never_diarize)
