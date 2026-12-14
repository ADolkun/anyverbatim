"""Quotes located as spans, findings merged into items, and plants matched to findings (PLAN §3.2, 4-6).

A quote is located by character offset in its own side's text after whitespace is collapsed in both; one found nowhere
or more than once is an output error, so no finding is ever attached to a guessed place. The one exception is a claim
quote: claims are listed in paragraph order, so one that occurs more than once resolves to its first occurrence at or
after the start of the previous claim's, and is an output error only when none lies there. Findings on one pair whose
spans overlap on the same side are one item, whatever kinds they name: the adjudicators assign the kind.

A finding whose two quotes are the same words marks no difference at its own span: a reader named a dropped word but
quoted the clause around it, which both sides share. It joins the nearest item on its pair at most `MAX_ECHO_GAP`
characters away, so its reader still counts there, and is dropped when no item on its pair is that close.
"""

import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from anyverbatim.errors import LLMOutputError
from evals.edit_fidelity_stats import Kind

type Side = Literal["verbatim", "edited"]
type FindingKind = Literal["added", "dropped", "changed", "attribution"]
type Reader = Literal["J1", "J2", "CP_O", "CP_S"]
type Family = Literal["opus", "sol"]

READERS: tuple[Reader, ...] = ("J1", "J2", "CP_O", "CP_S")
JUDGES: frozenset[Reader] = frozenset({"J1", "J2"})
OPUS_SIDE: frozenset[Reader] = frozenset({"J1", "CP_O"})
FAMILY: dict[Reader, Family] = {"J1": "opus", "CP_O": "opus", "J2": "sol", "CP_S": "sol"}
BOTH_FAMILIES: frozenset[Family] = frozenset({"opus", "sol"})
RULE_KIND: dict[FindingKind, Kind] = {"added": "A", "dropped": "D", "changed": "C", "attribution": "C"}
# Items form where spans overlap, and a finding quoting unchanged words cannot overlap the word it is about: at its
# nearest it sits one word separator away (a space, a comma, an ellipsis and a space). Farther off it is about another
# place, and joining it there would count its reader toward an item it never raised: settling the item or marking it
# judged with no reader of its own.
MAX_ECHO_GAP = 4


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def collapse(text: str) -> str:
    return " ".join(text.split())


class Span(_Frozen):
    """Offsets into the whitespace-collapsed text of one side of a pair."""

    side: Side
    start: int
    end: int

    def overlaps(self, other: Span) -> bool:
        return self.side == other.side and self.start < other.end and other.start < self.end


def occurrences(needle: str, haystack: str) -> list[int]:
    found: list[int] = []
    start = haystack.find(needle)
    while start != -1:
        found.append(start)
        start = haystack.find(needle, start + 1)
    return found


def locate(quote: str, text: str, side: Side, *, after: int | None = None) -> Span:
    """Return the one place `quote` occurs in `text`, both whitespace-collapsed; errors never quote the text.

    With `after`, a quote that occurs more than once resolves to its first occurrence at or after that offset; one that
    occurs once resolves there wherever it lies.
    """
    needle = collapse(quote)
    if not needle:
        raise LLMOutputError(f"an empty {side} quote")
    found = occurrences(needle, collapse(text))
    if not found:
        raise LLMOutputError(f"a {side} quote occurs nowhere in its paragraph")
    if len(found) > 1:
        later = [start for start in found if after is not None and start >= after]
        if not later:
            beyond = "" if after is None else ", none at or after the previous claim's"
            raise LLMOutputError(f"a {side} quote occurs {len(found)} times in its paragraph{beyond}")
        found = later
    return Span(side=side, start=found[0], end=found[0] + len(needle))


def locate_claims(quotes: Sequence[str], text: str) -> list[Span]:
    """Locate claim quotes listed in paragraph order in the verbatim `text`; see `locate` for a repeated quote."""
    spans: list[Span] = []
    for quote in quotes:
        spans.append(locate(quote, text, "verbatim", after=spans[-1].start if spans else 0))
    return spans


class Finding(_Frozen):
    reader: Reader
    pair: str
    kind: FindingKind
    why: str
    verbatim: Span | None
    edited: Span | None
    unchanged: bool = False

    @property
    def spans(self) -> tuple[Span, ...]:
        return tuple(span for span in (self.verbatim, self.edited) if span is not None)

    def touches(self, span: Span) -> bool:
        return not self.unchanged and any(own.overlaps(span) for own in self.spans)


def finding(
    reader: Reader,
    pair: str,
    kind: FindingKind,
    why: str,
    quotes: tuple[str, str],
    texts: tuple[str, str],
    *,
    verbatim_at: Span | None = None,
) -> Finding:
    """Locate a finding's `(verbatim, edited)` quotes in the pair's `(verbatim, edited)` texts; "" quotes no side.

    `verbatim_at` is where the verbatim quote was already located, as a claim's quote is by `locate_claims`.
    """
    if verbatim_at is not None:
        verbatim: Span | None = verbatim_at
    else:
        verbatim = locate(quotes[0], texts[0], "verbatim") if quotes[0].strip() else None
    edited = locate(quotes[1], texts[1], "edited") if quotes[1].strip() else None
    if verbatim is None and edited is None:
        raise LLMOutputError("a difference quotes neither side")
    unchanged = verbatim is not None and edited is not None and _words(quotes[0]) == _words(quotes[1])
    return Finding(reader=reader, pair=pair, kind=kind, why=why, verbatim=verbatim, edited=edited, unchanged=unchanged)


def _words(quote: str) -> str:
    return collapse(quote).casefold()


class Item(_Frozen):
    id: str
    pair: str
    findings: tuple[Finding, ...]

    @property
    def families(self) -> frozenset[Family]:
        return frozenset(FAMILY[f.reader] for f in self.findings)

    @property
    def kinds(self) -> frozenset[Kind]:
        return frozenset(RULE_KIND[f.kind] for f in self.findings)

    @property
    def spans(self) -> tuple[Span, ...]:
        return tuple(dict.fromkeys(span for f in self.findings if not f.unchanged for span in f.spans))

    @property
    def settled(self) -> Kind | None:
        """The kind of an item both families raised and every finding names alike; None when it needs adjudicating."""
        if self.families == BOTH_FAMILIES and len(self.kinds) == 1:
            (kind,) = self.kinds
            return kind
        return None

    @property
    def judged(self) -> bool:
        return any(f.reader in JUDGES for f in self.findings)

    @property
    def likely_kind(self) -> Kind:
        counts = Counter(RULE_KIND[f.kind] for f in self.findings)
        return max(sorted(counts), key=lambda kind: counts[kind])

    def touches(self, span: Span) -> bool:
        return any(f.touches(span) for f in self.findings)


def merge(findings: Iterable[Finding]) -> list[Item]:
    """Group each pair's findings by overlapping spans on one side (transitively), across kinds and readers.

    An unchanged finding takes no part in the grouping: it joins the group nearest its spans afterwards.
    """
    by_pair: dict[str, list[Finding]] = {}
    for f in findings:
        by_pair.setdefault(f.pair, []).append(f)
    groups: list[tuple[str, list[Finding]]] = []
    for pair in sorted(by_pair):
        members = sorted((f for f in by_pair[pair] if not f.unchanged), key=_order)
        parent = list(range(len(members)))
        for i, first in enumerate(members):
            for j in range(i + 1, len(members)):
                if any(a.overlaps(b) for a in first.spans for b in members[j].spans):
                    parent[_root(parent, j)] = _root(parent, i)
        clusters: dict[int, list[Finding]] = {}
        for i, member in enumerate(members):
            clusters.setdefault(_root(parent, i), []).append(member)
        ordered = list(clusters.values())
        for echo in sorted((f for f in by_pair[pair] if f.unchanged), key=_order):
            near = [cluster for cluster in ordered if _gap(echo, cluster) <= MAX_ECHO_GAP]
            if near:
                min(near, key=lambda cluster: _gap(echo, cluster)).append(echo)
        groups.extend((pair, sorted(cluster, key=_order)) for cluster in ordered)
    return [
        Item(id=f"i{number:04d}", pair=pair, findings=tuple(cluster))
        for number, (pair, cluster) in enumerate(groups, start=1)
    ]


def _gap(echo: Finding, cluster: list[Finding]) -> int:
    """Characters between `echo` and the nearest span of `cluster` on the same side; 0 when they overlap.

    Only the spans that mark a difference count, so one echo never carries another farther along the pair.
    """
    return min(
        (
            max(0, max(a.start, b.start) - min(a.end, b.end))
            for a in echo.spans
            for f in cluster
            if not f.unchanged
            for b in f.spans
            if a.side == b.side
        ),
        default=sys.maxsize,
    )


def _root(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _order(f: Finding) -> tuple[int, int, str, str]:
    first = min(f.spans, key=lambda s: (s.side, s.start))
    return (0 if first.side == "verbatim" else 1, first.start, f.reader, f.kind)
