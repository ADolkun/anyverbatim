"""Speaker errors on the words around a change of speaker.

WDER scores only words whose time lies inside one reference speaker, so a word the engine stretched into the pause or
into the other speaker's turn drops out of it: the very word at risk. Here reference and hypothesis are aligned by
their text, so a word counts wherever its time put it.

The reference is cut into turns (utterances of one speaker with nobody else between them). Each aligned reference token
(a CJK character, or a Latin or digit run) falls in one group:

- ``boundary``: the first two tokens of a turn and the last two of the turn before it, where the speaker changes and
  neither side's utterance overlaps another speaker's;
- ``short``: every token of a turn of at most two tokens ("Yeah.", "对。");
- ``inner``: every other token of an utterance nobody talks over;
- ``overlap``: tokens of an utterance another speaker talks over.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jiwer

from evals.normalize import canonical, split_units

if TYPE_CHECKING:
    from anyverbatim.contract.models import Word
    from evals.recordings_data import RefUtterance

Group = Literal["boundary", "short", "inner", "overlap"]
GROUPS: tuple[Group, ...] = ("boundary", "short", "inner", "overlap")
EDGE_TOKENS = 2
SHORT_TOKENS = 2
# How far from its utterance a matched word may lie: more than a stretched word strays, less than the next repeat of
# a common word.
TIME_SLACK_S = 3.0


@dataclass(frozen=True, slots=True)
class Token:
    """One reference token and the hypothesis word holding it."""

    group: Group
    speaker: str
    word: int


@dataclass(frozen=True, slots=True)
class _Ref:
    text: str
    utterance: RefUtterance
    turn: int


def _units(text: str) -> list[str]:
    return [unit.casefold() for unit in split_units(canonical(text, "zh"))]


def _overlapped(utterances: Sequence[RefUtterance]) -> list[bool]:
    flags = [False] * len(utterances)
    for i, first in enumerate(utterances):
        for j in range(i + 1, len(utterances)):
            other = utterances[j]
            if other.start >= first.end:
                break
            if other.speaker != first.speaker:
                flags[i] = flags[j] = True
    return flags


def _grouped(utterances: Sequence[RefUtterance]) -> tuple[list[_Ref], list[Group]]:
    ordered = sorted((u for u in utterances if _units(u.text)), key=lambda u: (u.start, u.end))
    overlapped = dict(zip(ordered, _overlapped(ordered), strict=True))
    turns = [list(run) for _, run in itertools.groupby(ordered, key=lambda u: u.speaker)]
    refs = [_Ref(unit, u, number) for number, turn in enumerate(turns) for u in turn for unit in _units(u.text)]
    groups: list[Group] = ["overlap" if overlapped[r.utterance] else "inner" for r in refs]
    spans: list[range] = []
    for _, run in itertools.groupby(range(len(refs)), key=lambda i: refs[i].turn):
        indexes = list(run)
        spans.append(range(indexes[0], indexes[-1] + 1))
    short = [len(span) <= SHORT_TOKENS for span in spans]
    for number, span in enumerate(spans):
        if short[number]:
            for i in span:
                if groups[i] != "overlap":
                    groups[i] = "short"
    for before, after in itertools.pairwise(range(len(spans))):
        if overlapped[turns[before][-1]] or overlapped[turns[after][0]]:
            continue
        if not short[before]:
            for i in spans[before][-EDGE_TOKENS:]:
                groups[i] = "boundary"
        if not short[after]:
            for i in spans[after][:EDGE_TOKENS]:
                groups[i] = "boundary"
    return refs, groups


def align(utterances: Sequence[RefUtterance], words: Sequence[Word]) -> list[Token]:
    """Every reference token whose text a hypothesis word near it in time also holds."""
    refs, groups = _grouped(utterances)
    owners: list[int] = []
    units: list[str] = []
    for index, word in enumerate(words):
        for unit in _units(word.text):
            units.append(unit)
            owners.append(index)
    if not refs or not units:
        return []
    output = jiwer.process_words(" ".join(r.text for r in refs), " ".join(units))
    tokens: list[Token] = []
    for chunk in output.alignments[0]:
        if chunk.type != "equal":
            continue
        for ref_index, unit_index in zip(
            range(chunk.ref_start_idx, chunk.ref_end_idx),
            range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            strict=True,
        ):
            ref, word = refs[ref_index], words[owners[unit_index]]
            if word.end < ref.utterance.start - TIME_SLACK_S or word.start > ref.utterance.end + TIME_SLACK_S:
                continue
            tokens.append(Token(groups[ref_index], ref.utterance.speaker, owners[unit_index]))
    return tokens


def label_mapping(tokens: Sequence[Token], assigned: Sequence[str | None]) -> dict[str, str]:
    """One-to-one map from system labels to reference speakers that keeps the most tokens nobody talks over."""
    shared: Counter[tuple[str, str]] = Counter()
    for token in tokens:
        label = assigned[token.word]
        if label is not None and token.group != "overlap":
            shared[label, token.speaker] += 1
    labels = sorted({label for label, _ in shared})
    speakers = sorted({speaker for _, speaker in shared})
    # Exhaustive: labels are at most the diarizer's eight channels, and a session has few speakers.
    padded = speakers + [""] * max(len(labels) - len(speakers), 0)
    best = max(
        itertools.permutations(padded, len(labels)),
        key=lambda choice: sum(shared[label, speaker] for label, speaker in zip(labels, choice, strict=True)),
    )
    return {label: speaker for label, speaker in zip(labels, best, strict=True) if speaker}


@dataclass(frozen=True, slots=True)
class GroupScore:
    errors: int
    tokens: int

    @property
    def rate(self) -> float:
        return self.errors / self.tokens if self.tokens else float("nan")


def score(tokens: Sequence[Token], assigned: Sequence[str | None]) -> dict[Group, GroupScore]:
    """Count the tokens of each group whose word went to another speaker than the reference's."""
    mapping = label_mapping(tokens, assigned)
    totals: Counter[Group] = Counter(token.group for token in tokens)
    errors: Counter[Group] = Counter(
        token.group for token in tokens if mapping.get(assigned[token.word] or "") != token.speaker
    )
    return {group: GroupScore(errors[group], totals[group]) for group in GROUPS}
