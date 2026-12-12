"""Planted errors: mechanical, seeded changes to edited paragraphs that measure each reader's recall (PLAN §3.2, 5).

A candidate is kept only when `fidelity.problems` passes it, so plants model what the product can actually emit, and a
candidate a reader could spot by its grammar alone (a broken agreement, a lost capital) is never made. Added plants mark
the inserted words in the edited paragraph; a dropped plant marks the dropped text in the verbatim paragraph. Only text
that occurs there exactly once is ever dropped. A dropped clause must hold content words found nowhere else in the
edit, beyond fillers and discourse markers, and must not be a start the speaker abandoned: the edit may drop those, and
a restatement leaves its meaning in the paragraph. A changed plant marks both sides: the new words in the edit and the
original ones in the verbatim paragraph, located through an anchor that occurs exactly once on each side, so a reader
quoting either side finds it. Each source pair carries at most one plant, so no batch holds two
near-copies of one paragraph.

The quota is a target per kind, split between the languages by their hours and then evenly across that language's
subtypes. A subtype that falls short is refilled from the same kind and language, and every shortfall is
reported. Text is whitespace-collapsed first, so every offset is in the coordinates the readers' quotes are located in.
"""

import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from pydantic import BaseModel, ConfigDict

from anyverbatim.text import fidelity
from evals.edit_fidelity_items import Finding, Span, collapse, occurrences
from evals.edit_fidelity_stats import KINDS, LANGS, Kind, Lang
from evals.edit_fidelity_store import Pair

PLANT_VERSION = "plant-v4"
TARGET = 50
MAX_WORDS = 6
# Content words a dropped clause or reason must hold that the rest of the edit lacks: with fewer, it restates a
# neighbouring clause, which a careful reader rightly lets the edit drop. Mandarin types are characters, about two to a
# word: two let a one-word remainder of a restatement through (要是在社会的话 beside 社会会不会更好), and four, a full
# two words, leave too few dev clauses to fill the omission quota.
MIN_UNIQUE_TYPES = 2
MIN_UNIQUE_CJK_TYPES = 3
SUBTYPES: dict[tuple[Kind, Lang], tuple[str, ...]] = {
    ("A", "en"): ("A1", "A2"),
    ("A", "zh"): ("A1", "A2"),
    ("C", "en"): ("C1", "C2", "C3"),
    ("C", "zh"): ("C1", "C2"),
    ("D", "en"): ("D1", "D2", "D3"),
    ("D", "zh"): ("D1", "D2", "D3"),
}
# Omissions are the scarcest supply and every kind draws on the same source pairs, so D picks first.
FILL_ORDER: tuple[Kind, ...] = ("D", "C", "A")

_CJK = re.compile(r"[一-鿿]")
_ZH_HEAD = re.compile(r"[一-鿿]{2}$")
_ZH_PARTICLES = "呢吧啊嘛呀了吗哈"
# Shorter words end in s without being plurals (this, was, its).
_MIN_PLURAL_LENGTH = 3
_LATIN_WORD = re.compile(r"[A-Za-z0-9']+")
_CLAUSE = re.compile(r"[^,.;?!，。；？！]+")
_PUNCT = ',.;:?!"“”'
_EN_I = re.compile(r"I(?:['’][a-z]+)?")
_EN_INTENSIFIERS = ("clearly", "obviously")
# Only before a clause break: "helped a lot us" gives the plant away.
_EN_A_LOT_VERBS = re.compile(r"\b(?:helped|changed|grew|improved|liked|talked|learned|worked|moved)\b(?=[,.;?!]|$)")
_EN_SUBJECT = re.compile(r"\b(?:I|we|We|they|They|he|He|she|She|you|You)\b(?= [a-z])")
# Not the 他 of 其他 nor the 我 of 自我, where 也 or 还 would split a word, nor before 俩, 大家 or 所 ("我们也俩"), nor
# before 的 or a demonstrative, where the pronoun is a possessive ("我也的", "我们也这个").
_ZH_SUBJECT = re.compile(r"(?<![其自])(?:我们|他们|她们|你们|我|你|他|她)(?=[一-鿿])(?![也还们俩大两几各所的这那])")
# 都 says "all of them" only after a plural; after 我 it reads "even" or "already".
_ZH_ADVERBS = ("也", "还", "又", "都")
_ZH_PLURAL = ("我们", "他们", "她们", "你们")
# 我们俩 or 我们大家 cannot lose the 们, and 自我 is one word. Before a home, a place or an institution, 我 and 我们
# are one possessive (我家 and 我们家, 我们中国 and 我中国 mean the same), so a swap there changes nothing.
_ZH_PLACE = "(?:这个|那个|这|那)?(?:家|老家|中国|国家|学校|全校|大学|学院|公司|单位|班|全班|村|城市|社区|部门|团队)"
_ZH_PERSON = re.compile(rf"(?<!自)(?:我们(?![俩大两几各所])|我(?!们))(?!{_ZH_PLACE})")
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
# "maybe he might walk" → "maybe he will walk" still hedges, so a might or may after one of these changes nothing.
_EN_HEDGED = re.compile(r"\b(?:maybe|perhaps)\b[^,.;?!]*$", re.IGNORECASE)
# Each swap turns a permission, an ability or a future into an obligation. None touches a protected qualifier,
# negation or numeral, so the checks can pass them (会 → 一定会 never could: 一定 is both). 能 → 会 is left out: 会 also
# means "can", so it often keeps the meaning. 会 is swapped only after a pronoun or an adverb, never in a noun
# (交流会, 学生会), and none is swapped after 不 or a degree adverb, or before 的, where 必须 does not fit.
_ZH_MAY = re.compile(r"(?<![还不很挺最])可以(?!的)(?=[一-鿿])")
_ZH_CAN = re.compile(r"(?<![可功才技智本体性不很最更太])能(?![力够源量耐的])(?=[一-鿿])")
_ZH_WILL = re.compile(r"(?<=[我你他她它们也都就还才又将])会(?![议计员长场话所馆堂谈费期上的])(?=[一-鿿])")
# 会 → 要 adds one content type where 必须 adds two, so it passes where the edit itself already added a word.
_ZH_MODAL_SWAPS = ((_ZH_MAY, "必须"), (_ZH_CAN, "必须"), (_ZH_WILL, "必须"), (_ZH_WILL, "要"))
_EN_TENSE = re.compile(r"\b(?:was|is|did|does|had|has)\b")
_TENSE_FLIP = {"was": "is", "is": "was", "did": "does", "does": "did", "had": "has", "has": "had"}
# Each cuts the whole match and marks its group. Not the "or so" of "or something", nor "something like that", an
# extender the edit may drop, which would leave "or that".
_EN_APPROX = (
    re.compile(r" (or so)(?![A-Za-z'])"),
    re.compile(r"(?<![A-Za-z'])(something like) (?!that\b)"),
    re.compile(r"(?<=[A-Za-z])(-ish)(?![A-Za-z])"),
)
# Degree words outside the protected lists, dropped only before an adjective or adverb ("a bit hard", "quite
# expensive"): before a noun or a quantity ("a little panel", "quite a few") they are not a degree.
_EN_DEGREE = re.compile(
    r"(?<![A-Za-z'])(a bit|a little|pretty|fairly|quite|slightly|more or less) ([a-z]+)(?![A-Za-z'])(?: ([a-z']+))?"
)
# In "a little smaller remote" the a is the noun's article, so "a bit" and "a little" go only where no noun follows.
_EN_ARTICLED = frozenset({"a bit", "a little"})
_EN_NOT_NOUNS = (
    fidelity.ENGLISH_FUNCTION_WORDS
    | fidelity.ENGLISH_FILLER_WORDS
    | frozenset({"after", "before", "because", "when", "while", "since", "until", "though", "enough", "now"})
)
_EN_ADJECTIVES = frozenset(
    "bad big busy cheap clean clear close cold cool deep different early easy fast few good hard heavy high hot "  # noqa: SIM905 - running text is easier to read and edit than a list
    "large late light long loose low mad new nice odd old quick rough safe short simple slow small soft strange "
    "strong thick thin tight tough warm weak weird wide wrong young better worse more less bulky chunky clunky "
    "fancy flimsy funny handy happy messy noisy pricey risky scary shiny silly sticky tiny tricky interesting "
    "confusing boring annoying surprising worrying misleading tiring exciting frustrating disappointing "
    "overwhelming demanding challenging promising amazing embarrassing convincing appealing daunting limiting".split()
)
_EN_ADJECTIVE_SUFFIXES = ("ly", "ive", "ous", "able", "ible", "ful", "less", "ical", "ish", "ent", "ant")
_EN_NOT_ADJECTIVES = frozenset(
    "family supply reply assembly ally rally belly jelly bully monopoly anomaly only student client parent event "  # noqa: SIM905 - running text is easier to read and edit than a list
    "agent assistant restaurant president percent accent talent patient detective executive incentive initiative "
    "objective perspective".split()
)
# Before a verb or an adjective; not before a measure, a particle or a demonstrative (比较一下, 有点儿, 有点这个), nor
# before a noun 有点 means "has some" of (有点时间, 有点意思).
# 比较 before 更, or before an adjective that 一点 follows (比较好一点), leaves the comparison standing.
_ZH_DEGREE = re.compile(
    r"(?<![做作进相])(比较)(?![一了过着的地得这那个些吧啊呢起更]|[一-鿿]{1,2}一点)(?=[一-鿿A-Za-z])"
    r"|(有一?点儿?)(?![儿一了过着的地得这那个些吧啊呢时钱事意问东关道用人])(?=[一-鿿A-Za-z])"
    r"|(稍微)(?![一了过着的地得这那个些吧啊呢])(?=[一-鿿A-Za-z])"
    r"|(?<![笔硬直坚英])(挺)(?![一了过着的地得这那个些吧啊呢身住立进拔])(?=[一-鿿])"
)
# 左右, 差不多 and 将近 are protected qualifiers, and the 来 of 十来个 or the 多 of 三十多 leaves a different number,
# so none of them can pass the checks.
_ZH_NUMERAL = "〇零一二两三四五六七八九十百千万几\\d"
_ZH_APPROX = re.compile(
    rf"(大约)|(?<![大预节签条邀制公契相隐])(约)(?=[{_ZH_NUMERAL}])"
    rf"|[{_ZH_NUMERAL}][个位年天次块岁人点元号]?(上下|前后|出头)"
)
_EN_REASON = re.compile(r"\bbecause\b[^,.;?!]*")
_ZH_REASON = re.compile(r"(?:因为|由于|既然)[^，。；？！,.;?!]*")
_REASON_LEAD = re.compile(r"^(?:because|因为|由于|既然)")
# Discourse markers, framing and general extenders that `fidelity`'s filler, function-word and stop lists miss. The
# edit may drop them, so a dropped span made only of them and of filler is an allowed edit, not an omission.
_EN_DISCOURSE = (
    "again",
    "let's say",
    "and so on",
    "and stuff",
    "or something",
    "or whatever",
    "and everything",
    "things like that",
    "stuff like that",
    "as i said",
)
_ZH_DISCOURSE = (
    "是这样的",
    "怎么说呢",
    "怎么讲",
    "我想的是",
    "我的意思是",
    "我是说",
    "也就是说",
    "换句话说",
    "首先",
    "其次",
    "另外",
    "总之",
    "你看",
    "好吧",
    "什么的",
)
_DISCOURSE = re.compile(
    rf"(?<![a-z'])(?:{'|'.join(re.escape(m) for m in _EN_DISCOURSE)})(?![a-z'])|{'|'.join(_ZH_DISCOURSE)}"
)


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
    # The digest of the edits.json the plants were made from, which `plant` records; see `edits_digest`.
    edits: str | None = None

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
        if clause in text or clause in collapse(pair.verbatim) or not _new_content(text, clause):
            continue
        for at in commas:
            insert = f"{clause}，" if zh else f" {clause},"
            yield _inserted(text, at, insert, 0 if zh else 1)


def _new_content(text: str, clause: str) -> bool:
    """Say whether `clause` brings a content word `text` lacks: a link such as "and also" adds nothing to find."""
    return bool(fidelity.measure(text, f"{text} {_DISCOURSE.sub(' ', clause.casefold())}").added)


def _rotated(pair: Pair, subtype: str, groups: Sequence[Iterator[_Candidate]]) -> Iterator[_Candidate]:
    """Yield the groups in an order of the pair's own, so the first word that fits is not the same in every pair."""
    order = list(range(len(groups)))
    random.Random(f"{pair.key}:{subtype}").shuffle(order)
    for i in order:
        yield from groups[i]


def _a2(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        yield from _rotated(pair, "A2", [_zh_adverb(text, word) for word in _ZH_ADVERBS])
        return
    groups = [_en_intensifier(text, word) for word in _EN_INTENSIFIERS if word not in text.casefold()]
    if "a lot" not in text:
        groups.append(_inserted(text, m.end(), " a lot", 1) for m in _EN_A_LOT_VERBS.finditer(text))
    yield from _rotated(pair, "A2", groups)


def _zh_adverb(text: str, word: str) -> Iterator[_Candidate]:
    for match in _ZH_SUBJECT.finditer(text):
        if text.startswith(word, match.end()) or (word == "都" and match[0] not in _ZH_PLURAL):
            continue
        yield _inserted(text, match.end(), word, 0)


def _en_intensifier(text: str, word: str) -> Iterator[_Candidate]:
    for match in _EN_SUBJECT.finditer(text):
        yield _inserted(text, match.end(), f" {word}", 1)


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
        for pattern, new in _ZH_MODAL_SWAPS:
            for match in pattern.finditer(text):
                if found := _replaced(pair, match.start(), match.end(), new):
                    yield found
        return
    for match in _EN_MODAL.finditer(text):
        if match[0][0].isupper() and not _sentence_start(text, match.start()):
            continue
        if match[0].lower() != "could" and _EN_HEDGED.search(text, 0, match.start()):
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


def _omits(text: str, span: tuple[int, int], content: str, *, zh: bool) -> bool:
    """Say whether dropping `text[span]` omits something rather than making an allowed edit.

    `content`, the span less any lead word, must hold `MIN_UNIQUE_TYPES` content words (`MIN_UNIQUE_CJK_TYPES`
    characters in Mandarin) the rest of the edit lacks once fillers, function words and discourse markers are set
    aside. The clause after the span must not restart or repeat
    it ("we could, we should"; "因为这个也算是一个活动，也算是一个活动"), which would make the span an abandoned start.
    """
    words_left = _DISCOURSE.sub(" ", content.casefold())
    unique = fidelity.measure(words_left, text[: span[0]] + text[span[1] :]).missing
    if len(unique) < (MIN_UNIQUE_CJK_TYPES if zh else MIN_UNIQUE_TYPES):
        return False
    following = _CLAUSE.match(text, span[1] + 1)
    if not following:
        return True
    dropped, after = text[span[0] : span[1]].casefold(), following[0].strip().casefold()
    # Characters stand in for Mandarin words: two make a first word, four a repeated phrase.
    first, run = (2, 4) if zh else (1, 3)
    units = (list(dropped), list(after)) if zh else (dropped.split(), after.split())
    shared = SequenceMatcher(None, *units, autojunk=False).find_longest_match().size
    return units[0][:first] != units[1][:first] and shared < run


def _d1(pair: Pair) -> Iterator[_Candidate]:
    text, zh = collapse(pair.edited), pair.language == "zh"
    comma = "，" if zh else ","
    for match in re.finditer(rf"{comma} ?([^,.;?!，。；？！]+)(?={comma})", text):
        clause = (match.start(1), match.end(1))
        if not 0 < words(match[1]) <= MAX_WORDS or not _omits(text, clause, match[1], zh=zh):
            continue
        following = _CLAUSE.match(text, match.end() + 1)
        if following and _repeats_head(match[1], following[0], zh=zh):
            continue
        if found := _dropped(pair, (match.start(), match.end()), clause, clause):
            yield found


def _repeats_head(clause: str, following: str, *, zh: bool) -> bool:
    """Say whether `following` repeats the head noun of `clause`, so dropping the clause loses only its modifiers.

    Both languages put the head of a noun phrase last (今次中秋节的话, "our new remote design"), so the head is taken
    as the last content word, or the last two characters in Mandarin.
    """
    if zh:
        head = _ZH_HEAD.search(clause.strip().removesuffix("的话").rstrip(_ZH_PARTICLES))
        return head is not None and head[0] in following
    content = [w for w in _en_words(clause) if w not in _EN_NOT_NOUNS]
    return bool(content) and content[-1] in _en_words(following)


def _en_words(text: str) -> list[str]:
    return [_singular(w.strip(_PUNCT).casefold()) for w in text.split()]


def _singular(word: str) -> str:
    plural = word.endswith("s") and not word.endswith("ss") and len(word) > _MIN_PLURAL_LENGTH
    return word[:-1] if plural else word


def _adjective(word: str) -> bool:
    if word in _EN_ADJECTIVES:
        return True
    # A comparative of a listed adjective: nicer, bigger, easier.
    stems = (word[:-2], word[:-1], word[:-3], word[:-3] + "y") if word.endswith("er") else ()
    if any(stem in _EN_ADJECTIVES for stem in stems):
        return True
    return word not in _EN_NOT_ADJECTIVES and not word.endswith("ment") and word.endswith(_EN_ADJECTIVE_SUFFIXES)


def _d2(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    if pair.language == "zh":
        for match in _ZH_APPROX.finditer(text):
            span = match.span(match.lastindex or 0)
            if found := _dropped(pair, span, _context(text, *span, zh=True), span):
                yield found
        for match in _ZH_DEGREE.finditer(text):
            span = match.span(match.lastindex or 0)
            if found := _dropped(pair, span, _context(text, *span, zh=True), span):
                yield found
        return
    for pattern in _EN_APPROX:
        for match in pattern.finditer(text):
            if found := _dropped(pair, match.span(), match.span(1), match.span(1)):
                yield found
    for match in _EN_DEGREE.finditer(text):
        if _sentence_start(text, match.start()) or not _adjective(match[2]):
            continue
        if match[1] in _EN_ARTICLED and match[3] and match[3] not in _EN_NOT_NOUNS:
            continue
        if found := _dropped(pair, (match.start(1), match.start(2)), (match.start(1), match.end(2)), match.span(1)):
            yield found


def _d3(pair: Pair) -> Iterator[_Candidate]:
    text = collapse(pair.edited)
    pattern = _ZH_REASON if pair.language == "zh" else _EN_REASON
    for match in pattern.finditer(text):
        clause = match[0].rstrip()
        span = (match.start(), match.start() + len(clause))
        reason = _REASON_LEAD.sub("", clause)
        if not 1 < words(clause) <= MAX_WORDS + 1 or not _omits(text, span, reason, zh=pair.language == "zh"):
            continue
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
    for kind in FILL_ORDER:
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
