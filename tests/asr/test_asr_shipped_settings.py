"""What the docs promise of an engine, run with the settings the registry ships for it.

The tests of each promise's rules build their own settings, so they stay green when a shipped one is switched off.
Here the models are stubs that hear made-up speech; the settings, the worker, the adapter and the stages are real.
"""

import sys
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from anyverbatim import mlx_worker
from anyverbatim.asr import registry, worker
from anyverbatim.asr.chunks import Region
from anyverbatim.asr.engines import firered, mimo, qwen3, whisper_mlx
from anyverbatim.asr.models import HYPOTHESES_FILE, ChunkHypothesis, FileJob, WorkerRequest
from anyverbatim.asr.protocol import RawChunk
from anyverbatim.contract import Word
from anyverbatim.diarize import registry as diarize_registry
from anyverbatim.diarize.protocol import Diarization
from anyverbatim.errors import DependencyError
from anyverbatim.stages import Diarized, Transcribed, from_asr_rows

RATE = 16_000
README = Path(__file__).parents[2] / "README.md"


@dataclass(frozen=True)
class Said:
    text: str
    start: float
    end: float
    sounds: str = "en"
    # Gets no words unless its audio is handed over on its own.
    lost: bool = False
    # Missed by the voice detector.
    faint: bool = False


OPENING = Said("we open the shop at nine", 0, 3)


def seconds_of(audio: NDArray[np.float32]) -> tuple[float, float]:
    """Where a slice was cut from the recording, whose every sample holds the second it belongs to."""
    start = float(audio[0]) * 32768
    return start, start + len(audio) / RATE


@dataclass
class Output:
    text: str
    segments: list[dict[str, object]]
    unaligned_words: None = None
    generation_tokens: int = 7


@dataclass
class Models:
    """Cohere and Whisper: each writes what was said within the audio it is handed, whatever language that was in."""

    said: Sequence[Said]
    loaded: list[str] = field(default_factory=list[str])

    def words(self, audio: NDArray[np.float32]) -> list[Word]:
        start, end = seconds_of(audio)
        inside = [s for s in self.said if start <= s.start and s.end <= end]
        words: list[Word] = []
        for said in inside:
            if said.lost and len(inside) > 1:
                continue
            pieces = said.text.split()
            step, at = (said.end - said.start) / len(pieces), said.start - start
            words += [Word(text=piece, start=at + i * step, end=at + (i + 1) * step) for i, piece in enumerate(pieces)]
        return words

    def generate(self, audio: NDArray[np.float32], **_: object) -> Output:
        # The real model takes 35 s; mlx-audio cuts anything longer where our chunk plan would not.
        assert len(audio) <= 30 * RATE, "Cohere gets one chunk at a time"
        words = self.words(audio)
        timed = [{"word": word.text, "start": word.start, "end": word.end} for word in words]
        return Output(" ".join(word.text for word in words), [{"words": timed}])

    def load(self) -> None:
        pass

    def detect_language(self, audio: NDArray[np.float32]) -> dict[str, float]:
        start, end = seconds_of(audio)
        sounds = [s.sounds for s in self.said if s.start < end and s.end > start]
        # A stretch that holds two languages leaves the detector unsure, as it does on real speech.
        return {code: sounds.count(code) / len(sounds) for code in ("en", "zh", "de")}

    def transcribe(self, audio: NDArray[np.float32], *, language: str | None, **_: object) -> RawChunk:
        words = tuple(self.words(audio))
        return RawChunk(text=" ".join(word.text for word in words), language=language, words=words)


def install(monkeypatch: pytest.MonkeyPatch, models: Models) -> None:
    utils = ModuleType("mlx_audio.stt.utils")

    def cohere(repo: str, **_: object) -> Models:
        models.loaded.append(repo)
        return models

    def whisper(*_: object) -> Models:
        return models

    def speech(_audio: object) -> list[Region]:
        return [Region(s.start, s.end) for s in models.said if not s.faint]

    vars(utils)["load"] = cohere
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", utils)
    monkeypatch.setattr(whisper_mlx, "create", whisper)
    monkeypatch.setattr(worker, "speech_regions", speech)
    # The worker's only reading that needs a Mac.
    monkeypatch.setattr(mlx_worker, "peak_footprint_bytes", lambda: None)


def transcribed(folder: Path, monkeypatch: pytest.MonkeyPatch, engine: str, *said: Said) -> Transcribed:
    install(monkeypatch, Models(said))
    with wave.open(str(folder / "made-up.wav"), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        writer.writeframes(np.repeat(np.arange(said[-1].end + 1, dtype="<i2"), RATE).tobytes())
    definition = registry.get(engine)
    job = FileJob(id="f1", wav=str(folder / "made-up.wav"), languages=("zh", "en"))
    request = WorkerRequest(engine=definition, out_dir=str(folder / "out"), files=(job,))
    worker.run_request(request, guard=worker.default_guard(request))
    lines = (folder / "out" / HYPOTHESES_FILE).read_text(encoding="utf-8").splitlines()
    return from_asr_rows([ChunkHypothesis.model_validate_json(line) for line in lines], definition, None)


def test_c_lid_loads_the_cohere_model_the_readme_links(monkeypatch: pytest.MonkeyPatch) -> None:
    models = Models(())
    install(monkeypatch, models)

    registry.build_engine(registry.get("c-lid")).load()

    (repo,) = models.loaded
    assert f"(https://huggingface.co/{repo})" in README.read_text(encoding="utf-8")


def test_c_lid_labels_speech_in_a_language_that_was_not_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fluent = "the lamp is under the green table"
    foreign = [Said(fluent, start, start + 3, sounds="de") for start in (5, 10, 15)]

    source = transcribed(tmp_path, monkeypatch, "c-lid", OPENING, *foreign)

    assert [(s.text, s.maybe_other_language) for s in source.stretches] == [
        (OPENING.text, False),
        *[(fluent, True)] * 3,
    ]


def test_c_lid_marks_speech_without_words_and_shows_what_could_be_read_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lost = Said("the red van comes on monday", 5, 26, lost=True)

    source = transcribed(tmp_path, monkeypatch, "c-lid", OPENING, lost, Said("then we go home", 28, 30))

    assert [(gap.start, gap.end, gap.unclear) for gap in source.untranscribed] == [(5, 26, lost.text)]


def test_c_lid_decodes_in_chunks_that_hold_what_the_voice_detector_missed_in_a_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    faint = Said("bring the blue key", 23, 25, faint=True)
    around = Said("we start", 0, 20), faint, Said("then we go home", 28, 45)

    source = transcribed(tmp_path, monkeypatch, "c-lid", *around)

    assert " ".join(s.text for s in source.stretches) == " ".join(s.text for s in around)


@pytest.mark.parametrize(
    ("engine", "adapter"),
    [
        ("q-base", qwen3.Qwen3Engine),
        ("q-ctx", qwen3.Qwen3Engine),
        ("f-aed", firered.FireRedEngine),
        ("m-4bit", mimo.MimoEngine),
    ],
)
def test_an_engine_that_can_be_chosen_starts_with_the_adapter_for_its_model(engine: str, adapter: type) -> None:
    assert isinstance(registry.build_engine(registry.get(engine)), adapter)


@pytest.mark.parametrize("engine", registry.HYPOTHESES)
def test_only_a_whisper_word_is_also_read_later_for_its_speaker(engine: str) -> None:
    probs = np.zeros((400, 8), dtype="<f2")
    probs[:200, 0] = probs[210:, 1] = 0.9
    turns = Diarization(turns=(), threshold=0.5, frame_s=0.01, frames=400, channels=8, probs=probs.tobytes())
    # "yes" lies in the first speaker's last moment, just before the second one starts.
    timed = (("are", 0.5, 1.0), ("you", 1.2, 1.6), ("yes", 1.85, 2.05), ("I", 2.3, 2.8), ("am", 2.9, 3.4))
    words = tuple(Word(text=f" {text}", start=start, end=end) for text, start, end in timed)
    text = "".join(word.text for word in words)
    row = ChunkHypothesis(hypothesis=engine, file="f1", chunk=0, start=0, end=4, text=text, language="en", words=words)

    diarized = Diarized(diarize_registry.get("d-nemotron-8bit"), turns)
    source = from_asr_rows([row], registry.get(engine), None, diarized)

    whisper = engine.startswith("w-")
    assert [s.text for s in source.stretches] == (["are you", "yes I am"] if whisper else ["are you yes", "I am"])


@pytest.mark.parametrize("engine", ["w-vad-lid", "w-runs-lid", "c-lid"])
def test_an_allowed_language_the_detector_does_not_know_is_refused_before_any_work(engine: str) -> None:
    job = FileJob(id="f1", wav="/a.wav", languages=("zh", "xx"))

    with pytest.raises(ValidationError, match=r"cannot detect the allowed languages \['xx'\]"):
        WorkerRequest(engine=registry.get(engine), out_dir="/out", files=(job,))


@pytest.mark.parametrize(
    ("engine", "extras"),
    [
        ("w-prod", "whisper"),
        *[(engine, "whisper,asr") for engine in ("w-vad", "w-vad-lid", "w-runs-lid", "c-lid")],
        *[(engine, "asr") for engine in ("q-base", "q-ctx", "f-aed", "m-4bit")],
    ],
)
def test_an_engine_without_its_libraries_names_every_extra_to_install(
    engine: str, extras: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_name: str) -> None:
        return None

    monkeypatch.setattr(registry, "find_spec", missing)

    with pytest.raises(DependencyError, match=rf"install anyverbatim\[{extras}\]"):
        registry.check_dependencies(registry.get(engine))
