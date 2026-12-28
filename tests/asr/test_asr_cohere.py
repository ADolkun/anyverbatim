"""The Cohere adapter with a stubbed mlx-audio model and a stubbed Whisper fallback."""

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest

from anyverbatim.asr.engines import cohere_mlx
from anyverbatim.asr.protocol import AsrContext, EngineSpec, RawChunk
from anyverbatim.contract.models import Word
from anyverbatim.errors import ConfigError

if TYPE_CHECKING:
    from numpy.typing import NDArray

SPEC = EngineSpec(
    id="c-lid",
    family="cohere-transcribe",
    repo="org/cohere",
    revision="abc",
    max_chunk_s=30.0,
    native_timestamps=True,
    emits_punctuation=True,
    supports_context=False,
    sample_rate=16_000,
)
AUDIO = np.zeros(16_000 * 4, dtype=np.float32)
LOOP = "我们就，我们就，我们就，我们就。"


@dataclass
class Output:
    text: str
    segments: list[dict[str, object]]
    unaligned_words: list[object] | None = None
    generation_tokens: int = 7


def output(text: str, *words: str, unaligned: list[object] | None = None) -> Output:
    timed = [{"word": word, "start": float(i), "end": i + 0.5} for i, word in enumerate(words)]
    return Output(text, [{"words": timed}], unaligned)


@dataclass
class Model:
    reply: Output
    calls: list[Mapping[str, object]] = field(default_factory=list)

    def generate(self, _audio: object, **kwargs: object) -> Output:
        self.calls.append(kwargs)
        return self.reply


@dataclass
class Fallback:
    text: str = "whisper heard this"
    calls: list[str | None] = field(default_factory=list)

    def load(self) -> None:
        pass

    def detect_language(self, audio: NDArray[np.float32]) -> dict[str, float]:
        assert audio.size
        return {"zh": 0.9}

    def transcribe(self, audio: NDArray[np.float32], *, language: str | None, context: AsrContext | None) -> RawChunk:
        assert audio.size
        assert context is None
        self.calls.append(language)
        return RawChunk(text=self.text, language=language, words=(Word(text=self.text, start=0, end=1),))


def engine(monkeypatch: pytest.MonkeyPatch, model: Model, fallback: Fallback) -> cohere_mlx.CohereEngine:
    class Utils:
        @staticmethod
        def load(repo: str, *, revision: str) -> Model:
            assert (repo, revision) == ("org/cohere", "abc")
            return model

    def import_utils(name: str) -> type[Utils]:
        assert name == "mlx_audio.stt.utils"
        return Utils

    monkeypatch.setattr(importlib, "import_module", import_utils)
    built = cohere_mlx.CohereEngine(SPEC, fallback)
    built.load()
    return built


def decode(built: cohere_mlx.CohereEngine, language: str | None) -> RawChunk:
    return built.transcribe(AUDIO, language=language, context=None)


def test_cohere_decodes_in_the_chunks_language(monkeypatch: pytest.MonkeyPatch) -> None:
    model, fallback = Model(output("你好，world.", "你好", "world")), Fallback()
    raw = decode(engine(monkeypatch, model, fallback), "zh")

    assert (raw.text, raw.language, raw.flags) == ("你好，world.", "zh", ())
    assert [(w.text, w.start, w.end) for w in raw.words] == [("你好，", 0.0, 0.5), ("world.", 1.0, 1.5)]
    assert (model.calls[0]["language"], model.calls[0]["word_timestamps"]) == ("zh", True)
    assert not fallback.calls


@pytest.mark.parametrize("language", ["ja", None])
def test_another_language_goes_to_whisper_unflagged(monkeypatch: pytest.MonkeyPatch, language: str | None) -> None:
    model, fallback = Model(output("x", "x")), Fallback()
    raw = decode(engine(monkeypatch, model, fallback), language)

    assert (raw.text, raw.flags, fallback.calls, model.calls) == ("whisper heard this", (), [language], [])


@pytest.mark.parametrize(
    "reply",
    [
        output("hello there", "hello", unaligned=[{"word": "there"}]),
        output("hello there", "goodbye"),
        output("hello there"),
        output(LOOP, "我们就", "我们就", "我们就", "我们就"),
    ],
    ids=["unaligned", "word not in text", "no words", "loop"],
)
def test_what_cohere_cannot_do_is_decoded_by_whisper(monkeypatch: pytest.MonkeyPatch, reply: Output) -> None:
    fallback = Fallback()
    raw = decode(engine(monkeypatch, Model(reply), fallback), "zh")

    assert (raw.text, raw.flags, fallback.calls) == ("whisper heard this", ("redecoded",), ["zh"])


def test_a_repeat_both_engines_hear_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = output(LOOP, "我们就", "我们就", "我们就", "我们就")
    raw = decode(engine(monkeypatch, Model(reply), Fallback(text=LOOP)), "zh")

    assert (raw.text, raw.flags) == (LOOP, ())


def test_silence_is_no_words(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = Fallback()
    raw = decode(engine(monkeypatch, Model(output("")), fallback), "en")

    assert (raw.text, raw.words, fallback.calls) == ("", (), [])


def test_word_times_stay_inside_the_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = Output("late", [{"words": [{"word": "late", "start": 9.0, "end": 8.0}]}])
    raw = decode(engine(monkeypatch, Model(reply), Fallback()), "en")

    assert [(w.start, w.end) for w in raw.words] == [(4.0, 4.0)]


def test_language_detection_is_whispers(monkeypatch: pytest.MonkeyPatch) -> None:
    built = engine(monkeypatch, Model(output("")), Fallback())

    assert built.detect_language(AUDIO) == {"zh": 0.9}


@pytest.mark.parametrize(
    ("text", "timed", "words"),
    [
        # Subword pieces of one Latin word, as the aligner returns them inside Mandarin.
        ("学computer science。", ["学", "com", "put", "er", "science"], ["学", "computer", " science。"]),
        ("about $27 (maybe) 3.5 go-down", ["about", "27", "maybe", "3", "5", "go", "down"], None),
        ("I don't, U.S. ok", ["I", "don", "t", "U", "S", "ok"], ["I", " don't,", " U.", "S.", " ok"]),
    ],
)
def test_words_concatenate_to_the_text(text: str, timed: list[str], words: list[str] | None) -> None:
    cut = cohere_mlx.words_from_text(text, [(word, i, i + 1) for i, word in enumerate(timed)])

    assert cut is not None
    assert "".join(w.text for w in cut) == text
    expected = words or ["about", " $27", " (maybe)", " 3.5", " go-down"]
    assert [w.text for w in cut] == expected


def test_a_variant_without_the_fallback_model_is_refused() -> None:
    with pytest.raises(ConfigError, match="fallback_repo"):
        cohere_mlx.create(SPEC, {})

    built = cohere_mlx.create(SPEC, {"fallback_repo": "org/whisper", "fallback_revision": "def"})
    assert isinstance(built, cohere_mlx.CohereEngine)
