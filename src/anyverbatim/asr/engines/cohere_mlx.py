"""Cohere Transcribe through mlx-audio, with Whisper for what it cannot do.

Whisper large-v3 writes some mixed Mandarin and English speech as a translation; Cohere keeps what was said. Cohere
has no language detection worth using and no temperature fallback, so Whisper names each chunk's language, and decodes
the chunk instead when the language is one Cohere was not evaluated on here, when a word got no time, or when Cohere
repeats itself and Whisper does not. Told a chunk is English, Cohere can drop or translate the Mandarin in it, so such
a chunk is decoded as Mandarin too.

``mlx_audio`` is untyped and heavy, so it is imported on ``load()`` and never leaks past this module.
"""

import importlib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast, override

from pydantic import JsonValue

from anyverbatim.asr.engines import whisper_mlx
from anyverbatim.asr.protocol import AsrContext, Engine, EngineSpec, LanguageDetector, RawChunk
from anyverbatim.asr.quality import HESITATIONS, is_looping, readings_agree
from anyverbatim.contract.models import Word
from anyverbatim.errors import ConfigError, DependencyError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

SAMPLE_RATE = 16_000
LANGUAGES = frozenset(("zh", "en"))
# The adapter's own per-call budget, spelled out so that an mlx-audio upgrade cannot shift results.
_MAX_TOKENS = 1024
# Told a chunk of English speech is Mandarin, Cohere sometimes translates it: the English words go and Han appears.
# A decode counts as holding Mandarin the English one lost only if it also keeps some of the English.
_MIN_HAN = 4
_KEPT_ENGLISH = 0.3
_HAN = re.compile("[\u3400-\u9fff]")
_ENGLISH_WORD = re.compile("[A-Za-z']+")
# A Han character, or a run of anything else, within one timed word.
_TIMED_UNIT = re.compile("[\u3400-\u9fff]|[^\u3400-\u9fff]+")


class _Output(Protocol):
    text: str
    segments: list[dict[str, object]]
    unaligned_words: list[object] | None
    generation_tokens: int


class _Model(Protocol):
    def generate(self, audio: object, **kwargs: object) -> _Output: ...


class _Loader(Protocol):
    def load(self, model_path: str, **kwargs: object) -> _Model: ...


class _Fallback(Engine, LanguageDetector, Protocol): ...


class CohereEngine(Engine):
    def __init__(self, spec: EngineSpec, fallback: _Fallback) -> None:
        self._spec = spec
        self._fallback = fallback
        self._model: _Model | None = None
        self._allowed = LANGUAGES

    @override
    def load(self) -> None:
        self._fallback.load()
        try:
            utils = importlib.import_module("mlx_audio.stt.utils")
        except ImportError as exc:
            raise DependencyError("install anyverbatim[asr]") from exc
        # The download honors HF_HUB_CACHE, which the worker exports before anything imports huggingface_hub.
        self._model = cast("_Loader", utils).load(self._spec.repo, revision=self._spec.revision)

    def detect_language(self, audio: NDArray[np.float32]) -> Mapping[str, float]:
        return self._fallback.detect_language(audio)

    def limit_languages(self, languages: Sequence[str]) -> None:
        self._allowed = LANGUAGES & set(languages) if languages else LANGUAGES

    def reread(self, audio: NDArray[np.float32]) -> str | None:
        """Return Cohere's reading of `audio` when Whisper, reading it too, holds the same words."""
        probabilities = self._fallback.detect_language(audio)
        language = max(probabilities, key=lambda code: probabilities[code], default="")
        # Read in a configured language, speech that sounds most like another one could only mislead.
        if language not in self._allowed:
            return None
        text, _ = self._decode(audio, language)
        if not text:
            return None
        other = self._fallback.transcribe(audio, language=language, context=None)
        return text if readings_agree(text, other.text) else None

    @override
    def transcribe(self, audio: NDArray[np.float32], *, language: str | None, context: AsrContext | None) -> RawChunk:
        if self._model is None:
            raise RuntimeError("CohereEngine.transcribe called before load()")
        if language is None or language not in LANGUAGES:
            return self._fallback.transcribe(audio, language=language, context=context)
        text, decoded = self._decode(audio, language)
        if language == "en" and "zh" in self._allowed:
            _, mandarin = self._decode(audio, "zh")
            if mandarin is not None and _holds_more_mandarin(mandarin, text):
                decoded = mandarin
        if decoded is not None and not is_looping(decoded.text):
            return decoded
        other = self._fallback.transcribe(audio, language=language, context=context)
        # Speech that really repeats is repeated by both engines.
        if decoded is not None and is_looping(other.text):
            return decoded
        return replace(other, flags=(*other.flags, "redecoded"))

    def _decode(self, audio: NDArray[np.float32], language: str) -> tuple[str, RawChunk | None]:
        """Return the text Cohere read in `language`, and the chunk unless a word of it got no time."""
        if self._model is None:
            raise RuntimeError("CohereEngine.transcribe called before load()")
        output = self._model.generate(
            audio, sample_rate=SAMPLE_RATE, language=language, word_timestamps=True, max_tokens=_MAX_TOKENS
        )
        text = output.text.strip()
        words = None if output.unaligned_words else words_from_text(text, _timed(output, len(audio) / SAMPLE_RATE))
        if words is None:
            return text, None
        return text, RawChunk(
            text=text, language=language, generated_tokens=output.generation_tokens, max_tokens=_MAX_TOKENS, words=words
        )


def _holds_more_mandarin(mandarin: RawChunk, english: str) -> bool:
    han = _mandarin(mandarin.text)
    if han < _MIN_HAN or is_looping(mandarin.text):
        return False
    # A looping reading is no record of the English said.
    if is_looping(english):
        return True
    kept = len(_ENGLISH_WORD.findall(mandarin.text))
    return han >= _mandarin(english) and kept >= _KEPT_ENGLISH * len(_ENGLISH_WORD.findall(english))


def _timed(output: _Output, seconds: float) -> list[tuple[str, float, float]]:
    words = [w for segment in output.segments for w in cast("Sequence[Mapping[str, object]]", segment.get("words", ()))]
    timed: list[tuple[str, float, float]] = []
    for word in words:
        start = min(max(float(cast("float", word["start"])), 0.0), seconds)
        end = min(max(float(cast("float", word["end"])), start), seconds)
        timed.extend(_split(str(word["word"]).strip(), start, end))
    return timed


def _split(word: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """Return `word` as one timed piece per Han character, sharing its time out evenly.

    Under the English token the aligner splits at spaces only, so a whole stretch of Mandarin is one word.
    """
    units = [u.strip() for u in _TIMED_UNIT.findall(word) if any(c.isalnum() for c in u)]
    if len(units) < 2 or not _HAN.search(word):
        return [(word, start, end)] if word else []
    step = (end - start) / len(units)
    return [(unit, start + i * step, start + (i + 1) * step) for i, unit in enumerate(units)]


def words_from_text(text: str, timed: Sequence[tuple[str, float, float]]) -> tuple[Word, ...] | None:
    """Return `text` cut into timed words that concatenate to it, or None when a timed word is not in it.

    Cohere's aligner returns subword pieces for Latin words inside Mandarin and leaves punctuation out, while the
    pipeline expects words as Whisper gives them: whole, with their spaces and punctuation.
    """
    groups: list[tuple[int, float, float]] = []
    cursor = 0
    for word, start, end in timed:
        at = text.find(word, cursor)
        if at < 0:
            return None
        cursor = at + len(word)
        if groups and _inside_word(text, at):
            first, begun, _ = groups[-1]
            groups[-1] = (first, begun, end)
        else:
            groups.append((at, start, end))
    if not groups:
        return None if any(character.isalnum() for character in text) else ()
    cuts = [0, *(_opening(text, at) for at, _, _ in groups[1:]), len(text)]
    return tuple(
        Word(text=text[cuts[i] : cuts[i + 1]], start=start, end=end) for i, (_, start, end) in enumerate(groups)
    )


def _inside_word(text: str, at: int) -> bool:
    """Whether the Latin letter or digit at `at` continues the word before it."""
    if at == 0 or not _latin(text[at]):
        return False
    before = text[at - 1]
    if before in "'’-":
        return at > 1 and _latin(text[at - 2])
    if before in ".,":
        return at > 1 and text[at - 2].isdigit() and text[at].isdigit()
    return _latin(before)


def _latin(character: str) -> bool:
    return character.isdigit() or unicodedata.name(character, "").startswith(("LATIN ", "FULLWIDTH LATIN "))


def _opening(text: str, at: int) -> int:
    """Return where the word at `at` begins once the space, opening bracket or currency sign before it is its own."""
    while at and (text[at - 1].isspace() or unicodedata.category(text[at - 1]) in {"Ps", "Pi", "Sc"}):
        at -= 1
    return at


def _mandarin(text: str) -> int:
    return sum(character not in HESITATIONS for character in _HAN.findall(text))


def create(spec: EngineSpec, variant: Mapping[str, JsonValue]) -> CohereEngine:
    repo, revision = variant.get("fallback_repo"), variant.get("fallback_revision")
    if not isinstance(repo, str) or not isinstance(revision, str):
        raise ConfigError(f"{spec.id} needs `fallback_repo` and `fallback_revision`, got {repo!r} and {revision!r}")
    whisper = replace(spec, id=f"{spec.id}-fallback", family="whisper", repo=repo, revision=revision)
    fallback = whisper_mlx.create(whisper, {"mode": "chunk", "zh_prompt": False})
    return CohereEngine(spec, fallback)
