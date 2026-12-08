"""Planted errors: mechanical, seeded changes to edited paragraphs that measure each reader's recall (PLAN §3.2, 5).

A candidate is kept only when `fidelity.problems` passes it, so plants model what the product can actually emit, and a
candidate a reader could spot by its grammar alone (a broken agreement, a lost capital) is never made. Added plants mark
the inserted words in the edited paragraph; a dropped plant marks the dropped text in the verbatim paragraph, and only
text that occurs there exactly once is ever dropped. A changed plant marks both sides: the new words in the edit and
the original ones in the verbatim paragraph, located through an anchor that occurs exactly once on each side, so a
reader quoting either side finds it. Each source pair carries at most one plant, so no batch holds two near-copies of
one paragraph.

The quota is a target per kind, split between the languages by their hours and then evenly across that language's
subtypes. A subtype that falls short is refilled from the same kind and language, and every shortfall is
reported. Text is whitespace-collapsed first, so every offset is in the coordinates the readers' quotes are located in.
"""

import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from anyverbatim.text import fidelity
from evals.edit_fidelity_items import Finding, Span, collapse, occurrences
from evals.edit_fidelity_stats import KINDS, LANGS, Kind, Lang
from evals.edit_fidelity_store import Pair

PLANT_VERSION = "plant-v2"
TARGET = 50
MAX_WORDS = 6
SUBTYPES: dict[tuple[Kind, Lang], tuple[str, ...]] = {
    ("A", "en"): ("A1", "A2"),
    ("A", "zh"): ("A1", "A2"),
    ("C", "en"): ("C1", "C2", "C3"),
    ("C", "zh"): ("C1", "C2"),
    ("D", "en"): ("D1", "D2", "D3"),
    ("D", "zh"): ("D1", "D2", "D3"),
}

_CJK = re.compile(r"[一-鿿]")
_LATIN_WORD = re.compile(r"[A-Za-z0-9']+")
_CLAUSE = re.compile(r"[^,.;?!，。；？！]+")
_PUNCT = ',.;:?!"“”'
_EN_I = re.compile(r"I(?:['’][a-z]+)?")
_EN_INTENSIFIERS = ("clearly", "obviously")
# Only before a clause break: "helped a lot us" gives the plant away.
_EN_A_LOT_VERBS = re.compile(r"\b(?:helped|changed|grew|improved|liked|talked|learned|worked|moved)\b(?=[,.;?!]|$)")
_EN_SUBJECT = re.compile(r"\b(?:I|we|We|they|They|he|He|she|She|you|You)\b(?= [a-z])")
# Not the 他 of 其他 nor the 我 of 自我, where 也 or 还 would split a word, nor before 俩, 大家 or 所 ("我们也俩").
_ZH_SUBJECT = re.compile(r"(?<![其自])(?:我们|他们|她们|你们|我|你|他|她)(?=[一-鿿])(?![也还们俩大两几各所])")
# 我们俩 or 我们大家 cannot lose the 们, and 自我 is one word.
_ZH_PERSON = re.compile(r"(?<!自)(?:我们(?![俩大两几各所])|我(?!们))")
_EN_PERSON = re.compile(r"\b(?:I|[Ww]e|[Hh]e|[Ss]he|[Tt]hey)\b")
_EN_PERSON_SWAPS: dict[str, tuple[str, ...]] = {
    "i": ("we",),
    "we": ("I", "they"),
    "he": ("she",),
    "she": ("he",),
    "they": ("we",),
}
# The finite be, have and do forms each person takes. A swap or a tense flip that breaks agreement ("we was", "I
# were", "they has") gives the plant away to any reader, so a form next to a pronoun must suit the new one.
_AGREES: dict[str, frozenset[str]] = {
    "i": frozenset({"am", "was", "have", "do"}),
    "we": frozenset({"are", "were", "have", "do"}),
    "you": frozenset({"are", "were", "have", "do"}),
    "they": frozenset({"are", "were", "have", "do"}),
    "he": frozenset({"is", "was", "has", "does"}),
    "she": frozenset({"is", "was", "has", "does"}),
    "it": frozenset({"is", "was", "has", "does"}),
}
_FORMS = frozenset(form for forms in _AGREES.values() for form in forms)
_EN_MODAL = re.compile(r"\b(?:might|may|could|Might|May|Could)\b")
_ZH_WILL = re.compile(r"(?<![社机学开聚约体定不])会(?![议计员长场话])")
_EN_TENSE = re.compile(r"\b(?:was|is|did|does|had|has)\b")
_TENSE_FLIP = {"was": "is", "is": "was", "did": "does", "does": "did", "had": "has", "has": "had"}
_EN_APPROX = (" or so", "something like ", "-ish")
_ZH_APPROX = re.compile(r"[一二三四五六七八九十百千万两几\d](来)[个位年天次块多人]")
_EN_REASON = re.compile(r"\bbecause\b[^,.;?!]*")
_ZH_REASON = re.compile(r"因为[^，。；？！,.;?!]*")


class Plant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    kind: Kind
    subtype: str
    language: Lang
    source: str
    edited: str
    spans: tuple[Span, ...]

    def pair(self, source: Pair) -> Pair:
        return source.model_copy(update={"key": f"plant:{self.id}", "edited": self.edited, "source": source.key})

    def found_by(self, finding: Finding) -> bool:
        return any(finding.touches(span) for span in self.spans)


class Quota(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Kind
    subtype: str
    language: Lang
    wanted: int
    planted: int


class Plants(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int
    version: str
    target: int
    plants: tuple[Plant, ...]
    quotas: tuple[Quota, ...]

    def shortfalls(self) -> list[tuple[Kind, Lang, int, int]]:
        """Per kind and language: (kind, language, wanted, planted) where the refill still fell short."""
        out: list[tuple[Kind, Lang, int, int]] = []
        for kind in KINDS:
            for lang in LANGS:
                rows = [q for q in self.quotas if q.kind == kind and q.language == lang]
                wanted, planted = sum(q.wanted for q in rows), sum(q.planted for q in rows)
                if planted < wanted:
                    out.append((kind, lang, wanted, planted))
        return out


@dataclass(frozen=True, slots=True)
class _Candidate:
    edited: str
    spans: tuple[Span, ...]


def words(text: str) -> float:
    # A Mandarin word is about two characters, so a six-word clause is about twelve of them.
    return len(_LATIN_WORD.findall(_CJK.sub(" ", text))) + len(_CJK.findall(text)) / 2


def split_target(target: int, hours: Mapping[Lang, float]) -> dict[Lang, int]:
    total = sum(hours.values())
    english = round(target * hours["en"] / total) if total else 0
    return {"en": english, "zh": target - english}


def even(total: int, parts: Sequence[str]) -> dict[str, int]:
    base, extra = divmod(total, len(parts))
    return {part: base + (1 if i < extra else 0) for i, part in enumerate(parts)}


def _inserted(text: str, at: int, insert: str, start: int) -> _Candidate:
    edited = text[:at] + insert + text[at:]
    return _Candidate(edited, (Span(side="edited", start=at + start, end=at + start + len(_core(insert))),))


def _core(insert: str) -> str:
    return insert.strip(" ,，")


def _sentence_start(text: str, at: int) -> bool:
    return at == 0 or text[:at].rstrip().endswith((".", "?", "!"))


def _clauses(neighbour: str) -> Iterator[str]:
    """Yield the neighbour's short clauses, each as it would read inside a sentence."""
    text = collapse(neighbour)
    for match in _CLAUSE.finditer(text):
        clause = match[0].strip()
        if not clause or not 1 < words(clause) <= MAX_WORDS:
            continue
        first = clause.split(" ", 1)[0]
        at = match.start() + len(match[0]) - len(match[0].lstrip())
        # A capital is kept on "I", on a word with an inner capital, and on a word capitalised mid-sentence: a name.
        keep = _EN_I.fullmatch(first) or any(c.isupper() for c in first[1:]) or not _sentence_start(text, at)
        yield clause if keep else clause[0].lower() + clause[1:]


def _a1(pair: Pair, neighbours: Sequence[str]) -> Iterator[_Candidate]:
    text, zh = collapse(pair.edited), pair.language == "zh"
    clauses = [clause for neighbour in neighbours for clause in _clauses(neighbour)]
    commas = [m.end() for m in re.finditer("，" if zh else ",", text)]
    for clause in dict.fromkeys(clauses):
        if clause in text or clause in collapse(pair.verbatim):
            continue
        for at in commas:
            insert = f"{clause}，" if zh else f" {clause},"
            yield _inserted(text, at, insert, 0 if zh else 1)


def _a2(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        for match in _ZH_SUBJECT.finditer(text):
            for word in ("也", "还"):
                yield _inserted(text, match.end(), word, 0)
        return
    for word in _EN_INTENSIFIERS:
        if word in text.casefold():
            continue
        for match in _EN_SUBJECT.finditer(text):
            yield _inserted(text, match.end(), f" {word}", 1)
    if "a lot" not in text:
        for match in _EN_A_LOT_VERBS.finditer(text):
            yield _inserted(text, match.end(), " a lot", 1)


def _verbatim_span(pair: Pair, anchor: tuple[int, int], inner: tuple[int, int]) -> Span | None:
    """Map `inner`, inside `anchor` of the edit, onto the verbatim side; None unless the anchor occurs once in each."""
    text, verbatim = collapse(pair.edited), collapse(pair.verbatim)
    anchor_text = text[anchor[0] : anchor[1]]
    found = occurrences(anchor_text, verbatim)
    if len(found) != 1 or len(occurrences(anchor_text, text)) != 1:
        return None
    start = found[0] + inner[0] - anchor[0]
    return Span(side="verbatim", start=start, end=start + inner[1] - inner[0])


def _context(text: str, start: int, end: int, *, zh: bool) -> tuple[int, int]:
    """Return a changed word's anchor: one word either side, or two characters either side in Mandarin."""
    if zh:
        return max(0, start - 2), min(len(text), end + 2)
    left = text.rfind(" ", 0, max(0, start - 1)) + 1
    right = text.find(" ", end + 1)
    return left, len(text) if right == -1 else right


def _replaced(pair: Pair, start: int, end: int, new: str) -> _Candidate | None:
    text = collapse(pair.edited)
    original = _verbatim_span(pair, _context(text, start, end, zh=pair.language == "zh"), (start, end))
    if original is None:
        return None
    edited = Span(side="edited", start=start, end=start + len(new))
    return _Candidate(text[:start] + new + text[end:], (edited, original))


def _neighbours(text: str, start: int, end: int) -> tuple[str, str]:
    """Return the lowercased words just before and after `text[start:end]`, without their punctuation."""
    before = text[:start].split(" ")[-2] if text[:start].endswith(" ") else ""
    after = text[end:].split(" ")[1] if text[end:].startswith(" ") else ""
    return before.strip(_PUNCT).lower(), after.strip(_PUNCT).lower()


def _agrees(form: str, person: str) -> bool:
    return form not in _FORMS or form in _AGREES[person]


def _c1(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        for match in _ZH_PERSON.finditer(text):
            if found := _replaced(pair, match.start(), match.end(), "我" if match[0] == "我们" else "我们"):
                yield found
        return
    for match in _EN_PERSON.finditer(text):
        if text[match.end() : match.end() + 1] in ("'", "’"):
            continue
        around = _neighbours(text, match.start(), match.end())
        upper = _sentence_start(text, match.start()) if match[0] == "I" else match[0][0].isupper()
        for new in _EN_PERSON_SWAPS[match[0].lower()]:
            if not all(_agrees(word, new.lower()) for word in around):
                continue
            shown = new[0].upper() + new[1:] if upper else new
            if found := _replaced(pair, match.start(), match.end(), shown):
                yield found


def _c2(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        for match in _ZH_WILL.finditer(text):
            if found := _replaced(pair, match.start(), match.end(), "一定会"):
                yield found
        return
    for match in _EN_MODAL.finditer(text):
        if match[0][0].isupper() and not _sentence_start(text, match.start()):
            continue
        if found := _replaced(pair, match.start(), match.end(), "Will" if match[0][0].isupper() else "will"):
            yield found


def _c3(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    for match in _EN_TENSE.finditer(text):
        new = _TENSE_FLIP[match[0]]
        around = _neighbours(text, match.start(), match.end())
        if not all(_agrees(new, word) for word in around if word in _AGREES):
            continue
        if found := _replaced(pair, match.start(), match.end(), new):
            yield found


def _dropped(pair: Pair, cut: tuple[int, int], anchor: tuple[int, int], dropped: tuple[int, int]) -> _Candidate | None:
    """Cut `cut` from the edit; `dropped` lies inside `anchor`, which must occur exactly once in both sides."""
    text = collapse(pair.edited)
    span = _verbatim_span(pair, anchor, dropped)
    return None if span is None else _Candidate(text[: cut[0]] + text[cut[1] :], (span,))


def _d1(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    comma = "，" if pair.language == "zh" else ","
    for match in re.finditer(rf"{comma} ?([^,.;?!，。；？！]+)(?={comma})", text):
        clause = (match.start(1), match.end(1))
        if 0 < words(match[1]) <= MAX_WORDS and (found := _dropped(pair, (match.start(), match.end()), clause, clause)):
            yield found


def _d2(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        for match in _ZH_APPROX.finditer(text):
            span = (match.start(1), match.end(1))
            if found := _dropped(pair, span, (match.start(), match.end()), span):
                yield found
        return
    for phrase in _EN_APPROX:
        for at in occurrences(phrase, text):
            core = phrase.strip()
            offset = phrase.index(core)
            span = (at + offset, at + offset + len(core))
            if found := _dropped(pair, (at, at + len(phrase)), span, span):
                yield found


def _d3(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    pattern = _ZH_REASON if pair.language == "zh" else _EN_REASON
    for match in pattern.finditer(text):
        clause = match[0].rstrip()
        if not 1 < words(clause) <= MAX_WORDS + 1:
            continue
        span = (match.start(), match.start() + len(clause))
        start = span[0]
        while start > 0 and text[start - 1] in " ,，":
            start -= 1
        if found := _dropped(pair, (start, span[1]), span, span):
            yield found


_GENERATORS: dict[str, Callable[[Pair], Iterator[_Candidate]]] = {
    "A2": _a2,
    "C1": _c1,
    "C2": _c2,
    "C3": _c3,
    "D1": _d1,
    "D2": _d2,
    "D3": _d3,
}


def _stream(
    subtype: str, pairs: Sequence[Pair], neighbours: Mapping[str, Sequence[str]], seed: int
) -> Iterator[tuple[Pair, _Candidate]]:
    order = sorted(pairs, key=lambda p: p.key)
    random.Random(f"{seed}:{subtype}").shuffle(order)
    for pair in order:
        candidates = _a1(pair, neighbours[pair.key]) if subtype == "A1" else _GENERATORS[subtype](pair)
        for candidate in candidates:
            if candidate.edited != collapse(pair.edited) and not fidelity.problems(pair.verbatim, candidate.edited):
                yield pair, candidate
                break


@dataclass
class _Filler:
    """Takes plants from one kind and language's subtype streams, one source pair per plant across the round."""

    kind: Kind
    language: Lang
    streams: dict[str, Iterator[tuple[Pair, _Candidate]]]
    used: set[str]
    made: list[Plant]

    def take(self, subtype: str) -> bool:
        for pair, candidate in self.streams[subtype]:
            if pair.key in self.used:
                continue
            self.used.add(pair.key)
            self.made.append(
                Plant(
                    id=f"p{len(self.made) + 1:03d}",
                    kind=self.kind,
                    subtype=subtype,
                    language=self.language,
                    source=pair.key,
                    edited=candidate.edited,
                    spans=candidate.spans,
                )
            )
            return True
        return False


def plant(pairs: Sequence[Pair], hours: Mapping[Lang, float], seed: int, target: int = TARGET) -> Plants:
    """Plants by quota, deterministic per seed; `pairs` are the split's real pairs, in document order."""
    neighbours: dict[str, list[str]] = {}
    for position, pair in enumerate(pairs):
        around = [pairs[i] for i in (position - 1, position + 1) if 0 <= i < len(pairs)]
        neighbours[pair.key] = [p.edited for p in around if p.label == pair.label]
    used: set[str] = set()
    made: list[Plant] = []
    quotas: list[Quota] = []
    for kind in KINDS:
        per_language = split_target(target, hours)
        for lang in LANGS:
            subtypes = SUBTYPES[kind, lang]
            wanted = even(per_language[lang], subtypes)
            local = [p for p in pairs if p.language == lang]
            filler = _Filler(kind, lang, {s: _stream(s, local, neighbours, seed) for s in subtypes}, used, made)
            got = dict.fromkeys(subtypes, 0)
            for subtype in subtypes:
                while got[subtype] < wanted[subtype] and filler.take(subtype):
                    got[subtype] += 1
            # Refill the shortfall from the subtypes that still have candidates, in turn.
            live = [s for s in subtypes if got[s] >= wanted[s]]
            while sum(got.values()) < sum(wanted.values()) and live:
                for subtype in list(live):
                    if sum(got.values()) >= sum(wanted.values()):
                        break
                    if filler.take(subtype):
                        got[subtype] += 1
                    else:
                        live.remove(subtype)
            quotas.extend(
                Quota(kind=kind, subtype=s, language=lang, wanted=wanted[s], planted=got[s]) for s in subtypes
            )
    return Plants(seed=seed, version=PLANT_VERSION, target=target, plants=tuple(made), quotas=tuple(quotas))
