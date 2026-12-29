"""Cohere Transcribe through mlx-audio, with Whisper for what it cannot do.

Whisper large-v3 writes some mixed Mandarin and English speech as a translation; Cohere keeps what was said. Cohere
has no language detection worth using and no temperature fallback, so Whisper names each chunk's language, and decodes
the chunk instead when the language is one Cohere was not evaluated on here, when a word got no time, or when Cohere
loops and Whisper does not. Told a chunk is English, Cohere can drop or translate the Mandarin in it, so such a chunk
is decoded as Mandarin too. A chunk holding both languages can still come out with one of them only, so each stretch of
speech that got no words is decoded again on its own. Handed a short stretch, either engine can make up a sentence, so
what comes out is kept only when a second reading agrees.

``mlx_audio`` is untyped and heavy, so it is imported on ``load()`` and never leaks past this module.
"""

import importlib
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast, override

from pydantic import JsonValue
from rapidfuzz.distance import Levenshtein

from anyverbatim.asr.chunks import unheard
from anyverbatim.asr.engines import whisper_mlx
from anyverbatim.asr.protocol import AsrContext, Engine, EngineSpec, LanguageDetector, RawChunk
from anyverbatim.asr.quality import is_looping
from anyverbatim.asr.vad import load_detector
from anyverbatim.contract.models import Word
from anyverbatim.errors import ConfigError, DependencyError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from anyverbatim.asr.chunks import Region

SAMPLE_RATE = 16_000
LANGUAGES = frozenset(("zh", "en"))
# The adapter's own per-call budget, spelled out so that an mlx-audio upgrade cannot shift results.
_MAX_TOKENS = 1024
# Told a chunk of English speech is Mandarin, Cohere sometimes translates it: the English words go and Han appears.
# A decode counts as holding Mandarin the English one lost only if it also keeps some of the English.
_MIN_HAN = 4
_KEPT_ENGLISH = 0.3
# Fewer units than this from a stretch decoded alone is more often noise than speech.
_MIN_UNHEARD_UNITS = 2
# How alike two readings of such a stretch are for either to count as heard: in the measured stretches, made-up text
# was mostly unlike every other reading.
_AGREEMENT = 0.6
_HAN = re.compile("[\u3400-\u9fff]")
# "um" and "uh" come out as these from the Chinese token on English speech, so they say nothing about Mandarin.
_HESITATIONS = frozenset("嗯啊呃哦诶唉哎哇呀噢欸")
_ENGLISH_WORD = re.compile("[A-Za-z']+")
_UNIT = re.compile("[\u3400-\u9fff]|[a-z']+")
_NON_WORDS = _HESITATIONS | {"um", "uh", "mm", "hmm"}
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
        self._speech: Callable[[NDArray[np.float32]], list[Region]] | None = None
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
        self._speech = load_detector()

    def detect_language(self, audio: NDArray[np.float32]) -> Mapping[str, float]:
        return self._fallback.detect_language(audio)

    def limit_languages(self, languages: Sequence[str]) -> None:
        self._allowed = LANGUAGES & set(languages) if languages else LANGUAGES

    @override
    def transcribe(self, audio: NDArray[np.float32], *, language: str | None, context: AsrContext | None) -> RawChunk:
        read = self._read(audio, language=language, context=context)
        # With one language allowed there is no other for a chunk to have left out.
        if language is None or language not in LANGUAGES or self._allowed != LANGUAGES:
            return read
        return self._with_unheard(audio, read)

    def _with_unheard(self, audio: NDArray[np.float32], read: RawChunk) -> RawChunk:
        """Return `read` with the words of each stretch of speech it has none for, decoded alone."""
        if self._speech is None:
            raise RuntimeError("CohereEngine.transcribe called before load()")
        words = list(read.words)
        spoken = [(word.start, word.end) for word in read.words]
        for gap in unheard(spoken, self._speech(audio), seconds=len(audio) / SAMPLE_RATE):
            heard = self._heard_alone(audio[round(gap.start * SAMPLE_RATE) : round(gap.end * SAMPLE_RATE)])
            if heard is None:
                continue
            run = [w.model_copy(update={"start": w.start + gap.start, "end": w.end + gap.start}) for w in heard.words]
            words = _inserted(words, run)
        if len(words) == len(read.words):
            return read
        return replace(read, text="".join(word.text for word in words), words=tuple(words))

    def _heard_alone(self, piece: NDArray[np.float32]) -> RawChunk | None:
        """Return Cohere's reading of a stretch on its own that a second reading agrees with, or None."""
        readings = [self._decode(piece, code)[1] for code in ("zh", "en")]
        usable = [
            reading
            for reading in readings
            if reading is not None and not is_looping(reading.text) and len(_units(reading.text)) >= _MIN_UNHEARD_UNITS
        ]
        if not usable:
            return None
        witness = self._fallback.transcribe(piece, language=None, context=None).text
        best = max(usable, key=lambda reading: _alike(witness, reading.text))
        if _alike(witness, best.text) >= _AGREEMENT:
            return best
        if len(usable) == len(readings) and _alike(usable[0].text, usable[1].text) >= _AGREEMENT:
            mandarin, english = usable
            return mandarin if 2 * _mandarin(mandarin.text) >= len(_units(mandarin.text)) else english
        return None

    def _read(self, audio: NDArray[np.float32], *, language: str | None, context: AsrContext | None) -> RawChunk:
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


def _inserted(words: Sequence[Word], run: Sequence[Word]) -> list[Word]:
    """Return `words` with `run` put in at its time, the text of both still reading as words apart."""
    at = next((i for i, word in enumerate(words) if word.start >= run[0].start), len(words))
    # A word stretched over the added speech ends where it starts, so speakers are not given by the stretch.
    before = [word.model_copy(update={"end": min(word.end, max(word.start, run[0].start))}) for word in words[:at]]
    merged = [*before, *run, *words[at:]]
    for seam in (at, at + len(run)):
        if 0 < seam < len(merged):
            text = merged[seam].text.lstrip()
            # Chinese is written without spaces.
            apart = "" if not (merged[seam - 1].text[-1:].isascii() or text[:1].isascii()) else " "
            merged[seam] = merged[seam].model_copy(update={"text": apart + text})
    merged[0] = merged[0].model_copy(update={"text": merged[0].text.lstrip()})
    return merged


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


def _units(text: str) -> list[str]:
    return [unit for unit in _UNIT.findall(text.replace("\u2019", "'").casefold()) if unit not in _NON_WORDS]


def _alike(first: str, second: str) -> float:
    one, other = _units(first), _units(second)
    return Levenshtein.normalized_similarity(one, other) if one and other else 0.0


def _mandarin(text: str) -> int:
    return sum(character not in _HESITATIONS for character in _HAN.findall(text))


def create(spec: EngineSpec, variant: Mapping[str, JsonValue]) -> CohereEngine:
    repo, revision = variant.get("fallback_repo"), variant.get("fallback_revision")
    if not isinstance(repo, str) or not isinstance(revision, str):
        raise ConfigError(f"{spec.id} needs `fallback_repo` and `fallback_revision`, got {repo!r} and {revision!r}")
    whisper = replace(spec, id=f"{spec.id}-fallback", family="whisper", repo=repo, revision=revision)
    fallback = whisper_mlx.create(whisper, {"mode": "chunk", "zh_prompt": False})
    return CohereEngine(spec, fallback)
