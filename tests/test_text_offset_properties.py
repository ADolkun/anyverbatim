"""What holds for any text as it is aligned with engine words, cut into sentences and punctuated."""

import json
import re
import tempfile
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from anyverbatim.llm.protocol import LLMRequest, LLMResponse, Usage
from anyverbatim.text import align
from anyverbatim.text import segment as seg
from anyverbatim.text.clean import normalize
from anyverbatim.text.numbers import quantity_tokens
from anyverbatim.text.punctuate import punctuate

_LANGUAGE = st.sampled_from(("zh", "en"))
_WORDS = (
    "我们",
    "今天",
    "聊聊",
    "估值",
    "公司",
    "的",
    "三万",
    "五百",
    "market",
    "the",
    "Fed",
    "rose",
    "XLP",
    "ETF",
    "S&P",
    "AT&T",
    "it's",
    "U.S.",
    "Dr.",
    "10-K",
    "171.6",
    "1,000",
    "150",
    "3.5",
)
_GLUE = ("", "", "", " ", " ", "，", "。", ", ", ". ", "? ", "！", "“", "”", "（", "）", "…")
_TEXTS = st.lists(st.tuples(st.sampled_from(_WORDS), st.sampled_from(_GLUE)), min_size=1, max_size=12).map(
    lambda parts: "".join(word + glue for word, glue in parts).strip()
)
_RUN = re.compile(r"[A-Za-z0-9]+")
_TIDIED = re.compile(r"^\s*,|,{2}|\.{4}")


@dataclass(frozen=True)
class _Word:
    text: str
    start: float
    end: float
    conf: float | None = 0.9


@st.composite
def _heard(draw: st.DrawFn) -> tuple[str, list[_Word]]:
    """Write a text and the engine's words for it: the text cut anywhere, inside words too, with rising times."""
    text = draw(_TEXTS)
    cuts = sorted(draw(st.sets(st.integers(1, max(len(text) - 1, 1)), max_size=10)))
    edges = [0, *(cut for cut in cuts if cut < len(text)), len(text)]
    words = [_Word(text[a:b], float(i), float(i) + 0.8) for i, (a, b) in enumerate(pairwise(edges))]
    return text, words


def _assert_in_order(tokens: list[seg.Token], start: float, end: float) -> None:
    assert all(start <= token.start <= token.end <= end for token in tokens)
    assert all(left.start <= right.start for left, right in pairwise(tokens))


def _cuts_a_run(texts: list[str]) -> bool:
    return any(
        left[-1:].isascii() and left[-1:].isalnum() and right[:1].isascii() and right[:1].isalnum()
        for left, right in pairwise(texts)
    )


@given(_heard(), _LANGUAGE)
def test_words_that_spell_the_text_time_all_of_it(heard: tuple[str, list[_Word]], language: str) -> None:
    text, words = heard
    tokens, complete = seg.aligned_tokens(text, words, 0.0, float(len(words)), language=language)
    assert "".join(token.text for token in tokens) == text
    _assert_in_order(tokens, 0.0, float(len(words)))
    assert not _cuts_a_run([token.text for token in tokens])
    if any(char.isalnum() for char in text):
        assert complete
        for run in _RUN.finditer(text):
            position, holder = 0, None
            for token in tokens:
                position += len(token.text)
                if position >= run.end():
                    holder = token
                    break
            assert holder is not None
            # Timed from the first piece the engine heard of the run to its last.
            pieces = [w for i, w in enumerate(words) if _overlaps(words, i, run.start(), run.end())]
            assert holder.start <= pieces[0].start
            assert holder.end >= pieces[-1].end


def _overlaps(words: list[_Word], index: int, start: int, end: int) -> bool:
    before = sum(len(word.text) for word in words[:index])
    return before < end and before + len(words[index].text) > start


@st.composite
def _misheard(draw: st.DrawFn) -> tuple[str, list[_Word]]:
    """Return a text and words that only partly agree with it: lost, garbled, respaced, with times out of range."""
    text, words = draw(_heard())
    said: list[str] = []
    for word in words:
        fate = draw(st.sampled_from(("kept", "kept", "lost", "garbled", "unspaced")))
        if fate == "lost":
            continue
        heard = {"kept": word.text, "garbled": draw(st.sampled_from(_WORDS)), "unspaced": word.text.replace(" ", "")}
        said.append(heard[fate])
    # An engine's words come in time order, but not always inside the window its text does.
    starts = sorted(draw(st.lists(st.floats(-2.0, 12.0), min_size=len(said), max_size=len(said))))
    return text, [_Word(word, start, start + 0.8) for word, start in zip(said, starts, strict=True)]


@given(_misheard(), _LANGUAGE)
def test_words_that_disagree_never_lose_or_reorder_the_text(heard: tuple[str, list[_Word]], language: str) -> None:
    text, words = heard
    tokens, _ = seg.aligned_tokens(text, words, 1.0, 8.0, language=language)
    assert "".join(token.text for token in tokens) == text
    _assert_in_order(tokens, 1.0, 8.0)
    assert not _cuts_a_run([token.text for token in tokens])


@given(
    st.lists(st.tuples(_TEXTS, st.floats(0.0, 3.0), st.sampled_from((None, "S1", "S2"))), min_size=1, max_size=6),
    _LANGUAGE,
)
def test_sentences_keep_every_token_in_order(chunks: list[tuple[str, float, str | None]], language: str) -> None:
    tokens: list[seg.Token] = []
    clock = 0.0
    for origin, (text, pause, speaker) in enumerate(chunks):
        clock += pause
        end = clock + len(text) / 4
        piece = seg.pseudo_tokens(text, clock, end, language=language, origin=origin)
        assert "".join(token.text for token in piece) == text
        _assert_in_order(piece, clock, end)
        tokens += [seg.Token(t.text, t.start, t.end, origin=origin, speaker=speaker) for t in piece]
        clock = end
    sentences = seg.segment_tokens(tokens, language)
    assert [t.text for s in sentences for t in s.tokens] == [t.text for t in tokens if t.text.strip()]
    for s in sentences:
        assert 0.0 <= s.start == s.tokens[0].start <= s.end == max(t.end for t in s.tokens) <= clock
    assert all(left.start <= right.start for left, right in pairwise(sentences))
    for sentence in sentences:
        assert len({t.speaker for t in sentence.tokens if any(c.isalnum() for c in t.text)}) <= 1
        for index, token in enumerate(sentence.tokens):
            assert sentence.text[sentence.offsets[index] :].lstrip().startswith(token.text.strip())


@given(st.lists(_TEXTS, min_size=2, max_size=5), st.floats(0.5, 3.0))
def test_each_caption_cue_keeps_its_own_words(cues: list[str], length: float) -> None:
    pieces = [(text, i * length, (i + 1) * length, None) for i, text in enumerate(cues)]
    heard = align.timeline("caption_manual", pieces, cues=True)
    # A range or a time can join across cues, so only the plain words and characters are compared.
    alone = [unit.key for text in cues for unit in align.units(align.clean(text)[0]) if unit.token is None]
    assert [unit.key for unit in heard.units if unit.token is None] == alone
    assert all(start <= end for start, end in zip(heard.starts, heard.ends, strict=True))
    assert all(left <= right for left, right in pairwise(heard.starts))


@given(
    st.lists(
        st.sampled_from(
            ("so", "Well", "the", "1,000", "3.5", "U.S.", " ", " ", ".", "...", "…", "……", ",", "?", "!", ";")
        ),
        max_size=10,
    )
    .map("".join)
    # A leading comma, a doubled one and a run of four dots are tidied on purpose (`clean._PUNCTUATION_RULES`).
    .filter(lambda text: _TIDIED.search(text) is None),
    st.sampled_from(("en", "zh", "ja")),
)
def test_cleaning_leaves_text_without_han_characters_alone(text: str, language: str) -> None:
    assert normalize(text, language, script="zh-Hans", fillers="keep").text == (text.strip() or text)


class _Editor:
    """A punctuating model that makes a drawn set of insertions, respacings and case changes."""

    id = "fake:punctuator"

    def __init__(self, edits: list[tuple[int, str]]) -> None:
        self.edits = edits

    def complete(self, request: LLMRequest) -> LLMResponse:
        items = json.loads(request.user.split("SEGMENTS:\n", 1)[1])
        replies = [{"i": item["i"], "text": self._edit(item["text"])} for item in items]
        return LLMResponse(text=json.dumps({"items": replies}), usage=Usage(1, 1), elapsed_s=0.0)

    def _edit(self, text: str) -> str:
        for position, mark in self.edits:
            at = position % (len(text) + 1)
            if mark == "upper":
                text = text[:at] + text[at : at + 1].upper() + text[at + 1 :]
            elif mark == "lower":
                text = text[:at] + text[at : at + 1].lower() + text[at + 1 :]
            elif mark == "drop":
                text = text[:at] + text[at + 1 :]
            else:
                text = text[:at] + mark + text[at:]
        return text


_EDITS = st.lists(
    st.tuples(
        st.integers(0, 200), st.sampled_from((".", ",", "。", "，", " ", "?", "-", "'", "upper", "lower", "drop"))
    ),
    max_size=5,
)
# Long and bare enough that every one of them is sent to be punctuated.
_BARE = st.lists(
    st.sampled_from(
        ("so", "the", "market", "rose", "Fed", "i", "15000", "3.5", "1,000", "10-K", "我们", "收购", "XLP")
    ),
    min_size=12,
    max_size=24,
).map(" ".join)


@given(st.lists(_BARE, min_size=1, max_size=3), _EDITS, _LANGUAGE)
def test_punctuation_never_changes_a_letter_or_a_number(
    texts: list[str], edits: list[tuple[int, str]], language: str
) -> None:
    with tempfile.TemporaryDirectory() as checkpoints:
        result = punctuate(texts, language=language, client=_Editor(edits), checkpoint_dir=Path(checkpoints))
    for before, after in zip(texts, result.texts, strict=True):
        assert [c.lower() for c in after if c.isalnum()] == [c.lower() for c in before if c.isalnum()]
        assert all(
            new.isupper() or not old.isupper() for old, new in zip(_letters(before), _letters(after), strict=True)
        )
        assert [t.value_itn for t in quantity_tokens(after)] == [t.value_itn for t in quantity_tokens(before)]


def _letters(text: str) -> list[str]:
    return [c for c in text if c.isalpha()]
