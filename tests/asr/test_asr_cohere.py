"""The Cohere adapter with a stubbed mlx-audio model and a stubbed Whisper fallback."""

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest

from anyverbatim.asr.chunks import Region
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
LOOP = "蓝气球，" * 20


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
    as_mandarin: Output | None = None
    # What it reads when handed less than the whole chunk, the `en` token's reading being the same unless given.
    alone: Output | None = None
    alone_english: Output | None = None
    calls: list[Mapping[str, object]] = field(default_factory=list)

    def generate(self, audio: NDArray[np.float32], **kwargs: object) -> Output:
        self.calls.append(kwargs)
        if len(audio) < len(AUDIO) and self.alone is not None:
            return self.alone_english or self.alone if kwargs["language"] == "en" else self.alone
        if kwargs["language"] == "zh" and self.as_mandarin is not None:
            return self.as_mandarin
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


def engine(
    monkeypatch: pytest.MonkeyPatch, model: Model, fallback: Fallback, speech: Sequence[Region] = ()
) -> cohere_mlx.CohereEngine:
    class Utils:
        @staticmethod
        def load(repo: str, *, revision: str) -> Model:
            assert (repo, revision) == ("org/cohere", "abc")
            return model

    def import_utils(name: str) -> type[Utils]:
        assert name == "mlx_audio.stt.utils"
        return Utils

    monkeypatch.setattr(importlib, "import_module", import_utils)

    def detect(_samples: NDArray[np.float32]) -> list[Region]:
        return list(speech)

    def load_detector() -> Callable[[NDArray[np.float32]], list[Region]]:
        return detect

    monkeypatch.setattr(cohere_mlx, "load_detector", load_detector)
    built = cohere_mlx.CohereEngine(SPEC, fallback)
    built.load()
    return built


def decode(built: cohere_mlx.CohereEngine, language: str | None) -> RawChunk:
    return built.transcribe(AUDIO, language=language, context=None)


def test_cohere_decodes_in_the_chunks_language(monkeypatch: pytest.MonkeyPatch) -> None:
    model, fallback = Model(output("你好，world.", "你", "好", "world")), Fallback()
    raw = decode(engine(monkeypatch, model, fallback), "zh")

    assert (raw.text, raw.language, raw.flags) == ("你好，world.", "zh", ())
    assert [(w.text, w.start, w.end) for w in raw.words] == [("你", 0.0, 0.5), ("好，", 1.0, 1.5), ("world.", 2.0, 2.5)]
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
        output(LOOP, *["蓝气球"] * 20),
    ],
    ids=["unaligned", "word not in text", "no words", "loop"],
)
def test_what_cohere_cannot_do_is_decoded_by_whisper(monkeypatch: pytest.MonkeyPatch, reply: Output) -> None:
    fallback = Fallback()
    raw = decode(engine(monkeypatch, Model(reply), fallback), "zh")

    assert (raw.text, raw.flags, fallback.calls) == ("whisper heard this", ("redecoded",), ["zh"])


def test_a_repeat_both_engines_hear_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = output(LOOP, *["蓝气球"] * 20)
    raw = decode(engine(monkeypatch, Model(reply), Fallback(text=LOOP)), "zh")

    assert (raw.text, raw.flags) == (LOOP, ())


def said(text: str, *, unaligned: list[object] | None = None) -> Output:
    words = text.replace("。", " ").replace("，", " ").replace(".", " ").replace(",", " ").split()
    return output(text, *words, unaligned=unaligned)


ENGLISH = "so we will talk later."
MIXED = "so we 蓝色气球飞走了 later."


@pytest.mark.parametrize(
    ("english", "mandarin", "kept"),
    [
        pytest.param(said(ENGLISH), said(MIXED), MIXED, id="mandarin dropped"),
        pytest.param(said(LOOP), said(MIXED), MIXED, id="english loops"),
        pytest.param(said(ENGLISH, unaligned=[{}]), said(MIXED), MIXED, id="english untimed"),
        pytest.param(said(ENGLISH), said("蓝色的气球慢慢飞走了。"), ENGLISH, id="english translated"),
        pytest.param(said(ENGLISH), said("so we will 好的 later."), ENGLISH, id="a stray word"),
        pytest.param(said(ENGLISH), said("嗯, so we 呃 will 嗯 talk 啊 later."), ENGLISH, id="hesitations"),
        pytest.param(said(ENGLISH), said(MIXED, unaligned=[{}]), ENGLISH, id="mandarin untimed"),
        pytest.param(said(MIXED.replace("so we ", "")), said(MIXED), MIXED, id="both hold it"),
        pytest.param(said(ENGLISH), said(f"so we {LOOP} later."), ENGLISH, id="mandarin loops"),
    ],
)
def test_an_english_chunk_keeps_the_mandarin_said_in_it(
    monkeypatch: pytest.MonkeyPatch, english: Output, mandarin: Output, kept: str
) -> None:
    model, fallback = Model(english, as_mandarin=mandarin), Fallback()
    raw = decode(engine(monkeypatch, model, fallback), "en")

    assert (raw.text, raw.language, fallback.calls) == (kept, "zh" if kept != ENGLISH else "en", [])


@pytest.mark.parametrize(
    "english",
    [said("no, no, no, no, we should wait."), said(ENGLISH, unaligned=[{}])],
    ids=["a spoken repeat", "untimed"],
)
def test_an_english_reading_with_a_repeat_or_an_untimed_word_is_not_swapped_for_a_translation(
    monkeypatch: pytest.MonkeyPatch, english: Output
) -> None:
    model = Model(english, as_mandarin=said("不，我们应该等到明天再决定。"))
    raw = decode(engine(monkeypatch, model, Fallback()), "en")

    assert raw.text in {english.text, "whisper heard this"}
    assert raw.language == "en"


def test_a_mandarin_chunk_is_decoded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(said(MIXED))
    decode(engine(monkeypatch, model, Fallback()), "zh")

    assert [call["language"] for call in model.calls] == ["zh"]


def test_silence_is_no_words(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = Fallback()
    raw = decode(engine(monkeypatch, Model(output("")), fallback), "en")

    assert (raw.text, raw.words, fallback.calls) == ("", (), [])


def test_word_times_stay_inside_the_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = Output("late", [{"words": [{"word": "late", "start": 9.0, "end": 8.0}]}])
    raw = decode(engine(monkeypatch, Model(reply), Fallback()), "en")

    assert [(w.start, w.end) for w in raw.words] == [(4.0, 4.0)]


def test_mandarin_the_english_aligner_left_whole_is_timed_by_character(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = Output(
        "好的吧, ok",
        [{"words": [{"word": "好的吧,", "start": 0.0, "end": 3.0}, {"word": "ok", "start": 3.0, "end": 3.5}]}],
    )
    raw = decode(engine(monkeypatch, Model(reply, as_mandarin=output("x", "y")), Fallback()), "en")

    assert [(w.text, w.start, w.end) for w in raw.words] == [
        ("好", 0.0, 1.0),
        ("的", 1.0, 2.0),
        ("吧,", 2.0, 3.0),
        (" ok", 3.0, 3.5),
    ]


def test_language_detection_is_whispers(monkeypatch: pytest.MonkeyPatch) -> None:
    built = engine(monkeypatch, Model(output("")), Fallback())

    assert built.detect_language(AUDIO) == {"zh": 0.9}


@pytest.mark.parametrize(
    ("text", "timed", "words"),
    [
        # Subword pieces of one Latin word, as the aligner returns them inside Mandarin.
        ("学computer science。", ["学", "com", "put", "er", "science"], ["学", "computer", " science。"]),
        (
            "about $27 (maybe) 3.5 go-down",
            ["about", "27", "maybe", "3", "5", "go", "down"],
            ["about", " $27", " (maybe)", " 3.5", " go-down"],
        ),
        ("I don't, U.S. ok", ["I", "don", "t", "U", "S", "ok"], ["I", " don't,", " U.", "S.", " ok"]),
    ],
)
def test_words_concatenate_to_the_text(text: str, timed: list[str], words: list[str]) -> None:
    cut = cohere_mlx.words_from_text(text, [(word, i, i + 1) for i, word in enumerate(timed)])

    assert cut is not None
    assert "".join(w.text for w in cut) == text
    assert [w.text for w in cut] == words


def test_a_variant_without_the_fallback_model_is_refused() -> None:
    with pytest.raises(ConfigError, match="fallback_repo"):
        cohere_mlx.create(SPEC, {})

    built = cohere_mlx.create(SPEC, {"fallback_repo": "org/whisper", "fallback_revision": "def"})
    assert isinstance(built, cohere_mlx.CohereEngine)


# The chunk's words lie in its first second and a half; speech goes on to its end.
UNHEARD = [Region(0.0, 4.0)]


@pytest.mark.parametrize(
    ("first", "alone", "text"),
    [
        pytest.param("so we", output("好的。", "好的"), "so we 好的。", id="another language"),
        pytest.param("so we", output("and later.", "and", "later"), "so we and later.", id="the same language"),
        pytest.param("我们 走", output("好的。", "好的"), "我们 走好的。", id="no space inside Chinese"),
    ],
)
def test_speech_the_chunk_has_no_words_for_is_decoded_alone(
    monkeypatch: pytest.MonkeyPatch, first: str, alone: Output, text: str
) -> None:
    model = Model(said(first), alone=alone)
    raw = decode(engine(monkeypatch, model, Fallback(), UNHEARD), "zh")

    assert (raw.text, "".join(w.text for w in raw.words)) == (text, text)
    assert 1.5 <= raw.words[-1].start <= raw.words[-1].end <= 4.0
    assert [call["language"] for call in model.calls] == ["zh", "zh", "en"]


@pytest.mark.parametrize(
    ("speech", "alone"),
    [
        pytest.param([], output("好的。", "好的"), id="no speech there"),
        pytest.param(UNHEARD, output("嗯, 啊", "嗯", "啊"), id="hesitations only"),
        pytest.param(UNHEARD, output(LOOP, *["蓝气球"] * 20), id="a loop"),
        pytest.param(UNHEARD, output("好的。", "好的", unaligned=[{}]), id="untimed"),
    ],
)
def test_nothing_is_added_that_was_not_heard(
    monkeypatch: pytest.MonkeyPatch, speech: list[Region], alone: Output
) -> None:
    raw = decode(engine(monkeypatch, Model(said("so we"), alone=alone), Fallback(), speech), "zh")

    assert raw.text == "so we"


@pytest.mark.parametrize(
    ("allowed", "chunk", "calls"),
    [
        pytest.param((), "zh", ["zh", "zh", "en"], id="both languages"),
        pytest.param(("zh", "en"), "en", ["en", "zh", "zh", "en"], id="both named"),
        pytest.param(("zh",), "zh", ["zh"], id="only Mandarin allowed"),
        pytest.param(("en",), "en", ["en"], id="only English allowed"),
    ],
)
def test_a_stretch_is_only_read_again_where_both_languages_are_allowed(
    monkeypatch: pytest.MonkeyPatch, allowed: tuple[str, ...], chunk: str, calls: list[str]
) -> None:
    model = Model(said("so we"), alone=said("and later."))
    built = engine(monkeypatch, model, Fallback(), UNHEARD)
    built.limit_languages(allowed)
    decode(built, chunk)

    assert [call["language"] for call in model.calls] == calls


@pytest.mark.parametrize(
    ("mandarin", "english", "whisper", "text"),
    [
        pytest.param("好的好的。", "好的, 好的.", "something else", "so we 好的好的。", id="the tokens agree"),
        pytest.param("好的好的。", "no idea what", "好的好的", "so we 好的好的。", id="whisper agrees with zh"),
        pytest.param(
            "一二三四", "and then later.", "And then, later", "so we and then later.", id="whisper agrees with en"
        ),
        pytest.param("看起来不容易", "I do not know how.", "tchau", "so we", id="made up"),
        pytest.param("谢谢咯", "yes", "", "so we", id="one word against another"),
    ],
)
def test_a_stretch_read_alone_needs_a_second_reading(
    monkeypatch: pytest.MonkeyPatch, mandarin: str, english: str, whisper: str, text: str
) -> None:
    model = Model(said("so we"), alone=spread(mandarin), alone_english=spread(english))
    raw = decode(engine(monkeypatch, model, Fallback(text=whisper), UNHEARD), "zh")

    assert (raw.text, "".join(w.text for w in raw.words)) == (text, text)


def spread(text: str) -> Output:
    """`text` with its words timed within a second, so that a short stretch holds them all."""
    words = text.replace("。", " ").replace(",", " ").replace(".", " ").split()
    timed = [{"word": word, "start": i / len(words), "end": (i + 1) / len(words)} for i, word in enumerate(words)]
    return Output(text, [{"words": timed}])


@pytest.mark.parametrize(
    ("speech", "starts", "text"),
    [
        pytest.param([Region(0.0, 2.5)], [5.0, 6.0], "好的。 so we", id="at the start"),
        pytest.param([Region(1.5, 4.0)], [0.0, 6.0], "so 好的。 we", id="in the middle"),
        pytest.param([Region(1.5, 4.0), Region(7.5, 10.0)], [0.0, 6.0], "so 好的。 we 好的。", id="two stretches"),
    ],
)
def test_added_speech_goes_in_at_its_time(
    monkeypatch: pytest.MonkeyPatch, speech: list[Region], starts: list[float], text: str
) -> None:
    timed = [
        {"word": word, "start": start, "end": start + 0.5} for word, start in zip(("so", "we"), starts, strict=True)
    ]
    model = Model(Output("so we", [{"words": timed}]), alone=said("好的。"))
    built = engine(monkeypatch, model, Fallback(), speech)
    raw = built.transcribe(np.zeros(16_000 * 10, dtype=np.float32), language="zh", context=None)

    assert (raw.text, "".join(w.text for w in raw.words)) == (text, text)


def test_a_stretched_word_ends_where_the_added_speech_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    stretched = Output(
        "so we", [{"words": [{"word": "so", "start": 0.0, "end": 4.0}, {"word": "we", "start": 0.2, "end": 0.4}]}]
    )
    model = Model(stretched, alone=said("好的。"))
    raw = decode(engine(monkeypatch, model, Fallback(), UNHEARD), "zh")

    first, _, added, *_ = raw.words
    assert added.text.strip().startswith("好")
    assert first.end <= added.start
