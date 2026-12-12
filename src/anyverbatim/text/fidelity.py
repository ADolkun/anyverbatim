"""Mechanical fidelity checks on an edited paragraph.

The edit may remove hesitations, fillers, stutters and false starts and fix grammar and punctuation; it must keep what
the speaker said. `measure` computes the numbers and `problems` turns them into short complaints that name the token,
for the retry prompt. They are conservative checks, not a proof that the meaning survived: pronoun swaps, tense
changes, qualifiers outside the lists and a completed fragment that adds few words all pass.

Protected tokens (numbers, names, negations, buy/sell, market-move, amount and result words, hedges and qualifiers)
must satisfy ``count(collapse(verbatim)) <= count(edited) <= count(verbatim)``: a stutter may lose its first copy,
nothing else goes, and nothing appears that was not said. A repeated number is a stutter only across a pause (a comma,
an ellipsis or a spaced dash); twenty twenty-two, 5-5 and seven seven are said that way on purpose. Two exceptions
loosen one bound each: a CJK 一 of an article or a vague amount (一个, 一些, 一下) may go, and the 不 of an A不A
question may stay as a plain negation. Content words are bounded by how many distinct ones went missing or came in.

Every bound and word list is a module constant, so they can be tuned in one place.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from anyverbatim.text.guards import (
    CJK_NUMERAL,
    DIGIT_RUN,
    NUMBER_WORDS,
    amount_words,
    direction_words,
    exact_symbols,
    is_predominantly_cjk,
    latin_words,
    name_like,
    negations,
)
from anyverbatim.text.numbers import itn, quantity_tokens

# Part of the key of a stored edit: bump it on any change to what these checks accept.
VERSION = "fidelity-v4"

MAX_PROBLEMS = 6
# A stutter is a back-to-back repeat of up to this many units, a unit being a Latin word or one CJK character. A CJK
# word is about two characters, so a repeat made only of CJK characters may be twice as long.
MAX_REPEAT_UNITS = 4
MAX_CJK_REPEAT_UNITS = 8
# A false start may abandon a word or two, so a short paragraph always has this much room. Content types count CJK
# characters, about two to a word, so a CJK-dominant paragraph gets twice the room.
MISSING_TYPES_FLOOR = 2
CJK_MISSING_TYPES_FLOOR = 4
MISSING_TYPES_SHARE = 0.08
ADDED_TYPES_FLOOR = 1
CJK_ADDED_TYPES_FLOOR = 2
ADDED_TYPES_SHARE = 0.05
# Shorter paragraphs (a backchannel) may shrink to a word.
MIN_LENGTH_RATIO = 0.5
MIN_LENGTH_APPLIES_FROM = 120
MAX_LENGTH_RATIO = 1.1
MAX_LENGTH_SLACK = 20
MAX_SCRIPT_SHIFT = 0.2
# Names listed in one problem.
MAX_LISTED_WORDS = 5

# Shorter words end in s without being plurals (this, was, its).
_MIN_PLURAL_LENGTH = 3
MARKUP_CHARS = "#*[]>|`"
# A closing ’ is also an apostrophe, so single quotes are told by their opening mark.
QUOTE_CHARS = '“”「」『』"‘'

ORDINALS = (
    "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    "twentieth|thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth|thousandth|millionth"
)

ENGLISH_QUALIFIERS = (
    "i think",
    "i guess",
    "i believe",
    "maybe",
    "perhaps",
    "probably",
    "possibly",
    "definitely",
    "certainly",
    "always",
    "around",
    "roughly",
    "approximately",
    "almost",
    "nearly",
    "at least",
    "at most",
    "only",
)
CJK_QUALIFIERS = (
    "我觉得",
    "可能",
    "也许",
    "大概",
    "应该",
    "好像",
    "估计",
    "一定",
    "肯定",
    "确实",
    "绝对",
    "左右",
    "差不多",
    "将近",
    "几乎",
    "至少",
    "最多",
)

# Negative pronouns and adverbs that guards counts no negation for; no one is also caught by its no.
ENGLISH_NEGATIVE_WORDS = ("nobody", "nothing", "none", "nowhere", "no one")

ENGLISH_FILLER_PHRASES = ("you know", "i mean", "you see", "kind of", "sort of", "kinda", "sorta")
ENGLISH_FILLER_WORDS = frozenset(
    "um uh er hmm like basically actually really just well okay ok so right yeah yes oh literally honestly anyway "  # noqa: SIM905 - running text is easier to read and edit than a list
    "anyways totally".split()
)
ENGLISH_FUNCTION_WORDS = frozenset(
    "a an the and but or nor if then than that which who whom whose this these those there here it its i me my we "  # noqa: SIM905 - running text is easier to read and edit than a list
    "us our you your he him his she her they them their be am is are was were been being do does did have has had "
    "will would shall should can could may must to of in on at by for with from into as out off over about also too "
    "very going get got".split()
)
CJK_FILLER_PHRASES = (
    "就是说",
    "像是说",
    "那个",
    "这个",
    "这样子",
    "就是",
    "然后",
    "其实",
    "反正",
    "对吧",
    "是吧",
    "你知道",
    "知道吧",
)
# Words whose 非, 别, 未, 负 or 无 negates nothing (非常 is "very").
CJK_NOT_NEGATIONS = ("非常", "别人", "別人", "别的", "別的", "未来", "未來", "负责", "負責", "无论", "無論")
# Capitalised words the quantity parser reads as tickers that are everyday words in speech.
NOT_TICKERS = frozenset({"OK", "TV"})
CJK_STOP_CHARS = frozenset(
    "嗯啊呃哦唉哎哈吧呢嘛啦呀的地得了着过是在就也都还和跟与把被给让对而又再才这那个些我你他她它们说所以因为但"
)
COLLOQUIAL_FORMS = {"gonna": "going", "wanna": "want", "gotta": "got", "cause": "because"}

_CJK = re.compile(r"[\u4e00-\u9fff]")
# `[^\W_]` is a letter or digit; CJK characters are units of their own.
_UNIT = re.compile(r"[^\W_\u4e00-\u9fff]+(?:'[^\W_\u4e00-\u9fff]+)*|[\u4e00-\u9fff]")
_NUMBER_WORD = re.compile(rf"(?:{NUMBER_WORDS}|{ORDINALS})", re.IGNORECASE)
_NUMBER_WORD_SPAN = re.compile(rf"\b{_NUMBER_WORD.pattern}\b", re.IGNORECASE)
# Two-character words ending in 是: in 但是不是 the 是 closes the word and 不是 negates, as when the edit drops the
# 其实 of 但是其实不是, so their 是不是 is no tag.
_SHI_WORD_HEADS = "但就还還可只要于於而总總倒正若凡或硬"
# Mandarin A不A and A没A questions ask; they do not negate.
_TAG_QUESTION = re.compile(
    rf"(?<![{_SHI_WORD_HEADS}])是[不没沒]是|(?![不没沒无無未非勿别別莫甭否负負是])([\u4e00-\u9fff])[不没沒]\1"
)
# 一 as an article or in a vague amount (一个, 一些, 一下, 一起) is often filler, so the edit may drop it; it may not
# add one, which would change what was said.
_DROPPABLE_ONE = re.compile(r"cjk\|一|1[个個些下种種点點起样樣]\|cjk_quantity")
# A hyphen after a number word (five-, six-digit) hides it from the quantity parser; twenty-five keeps its hyphen.
_NUMBER_HYPHEN = re.compile(rf"\b({NUMBER_WORDS})-(?!(?:{NUMBER_WORDS})\b)", re.IGNORECASE)
_NOT_NEGATION = re.compile("|".join(CJK_NOT_NEGATIONS))
_LABEL = re.compile(r"[\s*_#>]*(?:S\d+|speaker[ _]?\d+)[*_]*\s*[:：]", re.IGNORECASE)
_POSSESSIVE = re.compile(r"'s$")
_PAUSE = re.compile(r"[,，…—]|\.\.\.|\s[-–]\s")


def _phrases(words: tuple[str, ...]) -> str:
    return "|".join(re.escape(word).replace(r"\ ", r"\s+") for word in sorted(words, key=len, reverse=True))


def _spoken(latin: tuple[str, ...], cjk: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9'])(?:{_phrases(latin)})(?![a-z0-9'])|{_phrases(cjk)}")


# "about" hedges only an amount ("about 5", "about twenty", "about half"); "what about" and "talking about" do not.
_APPROXIMATE_ABOUT = rf"(?<![a-z0-9'])about(?=\s+(?:an?\s+)?(?:[$¥€£]?[\d０-９]|(?:{NUMBER_WORDS}|dozens?)(?![a-z])))"
_QUALIFIER = re.compile(rf"{_spoken(ENGLISH_QUALIFIERS, CJK_QUALIFIERS).pattern}|{_APPROXIMATE_ABOUT}")
_FILLER = _spoken(
    (*ENGLISH_FILLER_PHRASES, *ENGLISH_QUALIFIERS),
    (*CJK_FILLER_PHRASES, *CJK_QUALIFIERS),
)

_NEGATIVE_WORD = re.compile(rf"(?<![a-z0-9'])(?:{_phrases(ENGLISH_NEGATIVE_WORDS)})(?![a-z0-9'])")

type Tokens = list[tuple[str, str]]


@dataclass(frozen=True, slots=True)
class Fidelity:
    verbatim_chars: int
    edited_chars: int
    script_shift: float
    structure: tuple[str, ...]
    protected: tuple[str, ...]
    content_types: int
    missing: tuple[str, ...]
    added: tuple[str, ...]

    @property
    def length_ratio(self) -> float:
        return self.edited_chars / max(1, self.verbatim_chars)

    @property
    def recall(self) -> float:
        return 1.0 - len(self.missing) / self.content_types if self.content_types else 1.0


def collapse(text: str) -> str:
    """Drop the first copy of every back-to-back repeated n-gram, left to right and repeatedly.

    Copies are compared casefolded and punctuation between them does not matter, so "I don't, I don't think so" and
    "Yeah, yeah, yeah." collapse to "I don't think so" and "yeah."; a copy that is not adjacent stays.
    """
    return _collapse(text, deliberate_numbers=False)


def _collapse(text: str, *, deliberate_numbers: bool) -> str:
    """`collapse`, optionally keeping a repeated number unless a pause or a doubled CJK numeral marks a stutter."""
    units = [(match.start(), match.end(), match[0].casefold()) for match in _UNIT.finditer(text)]
    cuts: list[tuple[int, int]] = []
    i = 0
    while i < len(units):
        size = next(
            (
                n
                for n in range(1, MAX_CJK_REPEAT_UNITS + 1)
                if _stutters(text, units, i, n, deliberate_numbers=deliberate_numbers)
            ),
            None,
        )
        if size is None:
            i += 1
            continue
        cuts.append((units[i][0], units[i + size][0]))
        del units[i : i + size]
        # The units before the cut may now repeat the ones after it.
        i = max(0, i - MAX_CJK_REPEAT_UNITS)
    kept: list[str] = []
    position = 0
    for start, end in sorted(cuts):
        kept.append(text[position:start])
        position = max(position, end)
    kept.append(text[position:])
    return "".join(kept)


def _stutters(text: str, units: list[tuple[int, int, str]], i: int, size: int, *, deliberate_numbers: bool) -> bool:
    if i + 2 * size > len(units):
        return False
    copy = [u[2] for u in units[i : i + size]]
    if size > MAX_REPEAT_UNITS and not all(_CJK.fullmatch(unit) for unit in copy):
        return False
    if copy != [u[2] for u in units[i + size : i + 2 * size]]:
        return False
    if not deliberate_numbers or not any(_is_number_unit(unit) for unit in copy):
        return True
    gap = text[units[i + size - 1][1] : units[i + size][0]]
    return bool(_PAUSE.search(gap)) or (not gap and all(CJK_NUMERAL.fullmatch(unit) for unit in copy))


def _is_number_unit(unit: str) -> bool:
    return bool(_NUMBER_WORD.fullmatch(unit) or CJK_NUMERAL.fullmatch(unit) or any(char.isdigit() for char in unit))


def measure(verbatim: str, edited: str) -> Fidelity:
    """Every number `problems` judges, for the eval."""
    structure = _structure(verbatim, edited)
    if not edited.strip():
        return Fidelity(len(verbatim), len(edited), 0.0, structure, (), 0, (), ())
    zh = is_predominantly_cjk(verbatim)
    before, after = _normalize(verbatim), _normalize(edited)
    names = _name_keys(before, zh=zh) | _name_keys(after, zh=zh)
    before_types, after_types = _content_types(before, names), _content_types(after, names)
    return Fidelity(
        verbatim_chars=len(verbatim),
        edited_chars=len(edited),
        script_shift=abs(_cjk_share(edited) - _cjk_share(verbatim)),
        structure=structure,
        protected=_protected(before, after, names),
        content_types=len(before_types),
        missing=tuple(word for word in before_types if word not in after_types),
        added=tuple(word for word in after_types if word not in before_types),
    )


def problems(verbatim: str, edited: str) -> tuple[str, ...]:
    """Short complaints naming what the edit broke, at most `MAX_PROBLEMS`; empty means it passes."""
    fidelity = measure(verbatim, edited)
    if "empty" in fidelity.structure:
        return fidelity.structure
    found = [*fidelity.structure, *fidelity.protected]
    if fidelity.script_shift > MAX_SCRIPT_SHIFT:
        found.append(f"changed script or translated: its CJK share moved by {fidelity.script_shift:.0%}")
    found.extend(_length_problems(fidelity))
    types = fidelity.content_types
    zh = is_predominantly_cjk(verbatim)
    missing_floor, added_floor = (
        (CJK_MISSING_TYPES_FLOOR, CJK_ADDED_TYPES_FLOOR) if zh else (MISSING_TYPES_FLOOR, ADDED_TYPES_FLOOR)
    )
    if len(fidelity.missing) > max(missing_floor, MISSING_TYPES_SHARE * types):
        found.append(f"left out content words: {_listed(fidelity.missing)}")
    if len(fidelity.added) > max(added_floor, ADDED_TYPES_SHARE * types):
        found.append(f"added content words: {_listed(fidelity.added)}")
    return tuple(found[:MAX_PROBLEMS])


def _length_problems(fidelity: Fidelity) -> list[str]:
    verbatim, edited = fidelity.verbatim_chars, fidelity.edited_chars
    found: list[str] = []
    if verbatim >= MIN_LENGTH_APPLIES_FROM and edited < MIN_LENGTH_RATIO * verbatim:
        found.append(f"too short: {fidelity.length_ratio:.0%} of the original")
    if edited > max(MAX_LENGTH_RATIO * verbatim, verbatim + MAX_LENGTH_SLACK):
        found.append(f"too long: {fidelity.length_ratio:.0%} of the original")
    return found


def _listed(words: tuple[str, ...]) -> str:
    shown = ", ".join(words[:MAX_LISTED_WORDS])
    return f"{shown} (+{len(words) - MAX_LISTED_WORDS} more)" if len(words) > MAX_LISTED_WORDS else shown


def _structure(verbatim: str, edited: str) -> tuple[str, ...]:
    stripped = edited.strip()
    if not stripped:
        return ("empty",)
    found: list[str] = []
    if len(stripped.splitlines()) > 1:
        found.append("not one line: it has a line break")
    if _LABEL.match(edited) and not _LABEL.match(verbatim):
        found.append("starts with a speaker label")
    found.extend(
        f'added the markup character "{char}"' for char in MARKUP_CHARS if char in edited and char not in verbatim
    )
    # Counted as one class, so a quotation the speaker's transcript already marks may change its style.
    if _quote_marks(edited) > _quote_marks(verbatim):
        found.append("added quotation marks")
    return tuple(found)


def _quote_marks(text: str) -> int:
    return sum(text.count(char) for char in QUOTE_CHARS)


def _cjk_share(text: str) -> float:
    # Over letters only: a short paragraph that loses a filler keeps its punctuation, which would skew the share.
    letters = sum(char.isalpha() for char in text)
    return len(_CJK.findall(text)) / letters if letters else 0.0


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'")


_PHRASING = {
    "number": ("dropped the number {}", "added the number {}"),
    "name": ("dropped the name {}", "added the name {}"),
    "symbol": ("dropped the symbol {}", "added the symbol {}"),
    "negation": ("dropped a negation ({})", "added a negation ({})"),
    "direction": ("dropped a direction word ({})", "added a direction word ({})"),
    "qualifier": ('dropped "{}"', 'added "{}"'),
}


def _protected(before: str, after: str, names: frozenset[str]) -> tuple[str, ...]:
    spoken = collapse(before)
    found: list[str] = []
    classes: tuple[tuple[str, Callable[[str], Tokens]], ...] = (
        ("number", _number_tokens),
        ("name", partial(_name_tokens, names=names)),
        ("symbol", _symbol_tokens),
        ("negation", _negation_tokens),
        ("direction", _direction_tokens),
        ("qualifier", _qualifier_tokens),
    )
    for kind, extract in classes:
        collapsed = _collapse(before, deliberate_numbers=True) if kind == "number" else spoken
        dropped, added = _differences(
            extract(before),
            extract(collapsed),
            extract(after),
            droppable=_DROPPABLE_ONE if kind == "number" else None,
            optional=_tag_negations(before) if kind == "negation" else (),
        )
        if kind == "number":
            dropped, added, respelled = _respelled(dropped, added)
            found.extend(respelled)
        found.extend(_PHRASING[kind][0].format(word) for word in _outermost(dropped))
        found.extend(_PHRASING[kind][1].format(word) for word in _outermost(added))
    return tuple(found)


def _differences(
    before: Tokens,
    collapsed: Tokens,
    after: Tokens,
    *,
    droppable: re.Pattern[str] | None = None,
    optional: Sequence[tuple[str, str]] = (),
) -> tuple[list[str], list[str]]:
    """Shown forms of the tokens the edit dropped (below the collapsed count) and added (above the original count).

    Keys that ``droppable`` matches have no lower bound, and ``optional`` tokens raise only the upper bound.
    """
    low, original, final = (Counter(key for key, _ in tokens) for tokens in (collapsed, before, after))
    # The parser may read a collapsed stutter as a number the verbatim never spells (两两个 → 两个).
    high = (original | low) + Counter(key for key, _ in optional)
    shown: dict[str, str] = {}
    for key, word in (*before, *after):
        shown.setdefault(key, word)
    # A key that neither side spells is such a reading, and each numeral's own cjk| key bounds what the edit did to
    # the stutter, so this skips it. When the text also spells that number elsewhere (两个苹果和两两个梨), the reading
    # still counts, and an unchanged paragraph is told it dropped the number: a false alarm in the safe direction,
    # costing a retry or a paragraph kept as transcribed. Fixing it changes a result, so it waits for a VERSION bump.
    dropped = [
        shown[key]
        for key in low
        if key in shown and final[key] < low[key] and not (droppable and droppable.fullmatch(key))
    ]
    added = [shown[key] for key in final if final[key] > high[key]]
    return dropped, added


def _respelled(dropped: list[str], added: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Pair a dropped and an added number that read the same (fifty→50) so they are one complaint."""
    remaining = list(added)
    left: list[str] = []
    respelled: list[str] = []
    for old in dropped:
        new = next((word for word in remaining if itn(word) == itn(old)), None)
        if new is None:
            left.append(old)
        else:
            remaining.remove(new)
            respelled.append(f"wrote {old} as {new}")
    return left, remaining, respelled


def _outermost(words: list[str]) -> list[str]:
    """Leave out a digit run that sits inside a quantity also listed (40 in 40%), which is one complaint."""
    return [word for word in words if not any(word != other and word in other for other in words)]


def _number_tokens(text: str) -> Tokens:
    tokens: Tokens = [
        (f"{token.value_itn}|{token.kind}", token.surface)
        for token in quantity_tokens(_NUMBER_HYPHEN.sub(r"\1 ", text))
        if not (token.kind == "ticker" and token.surface in NOT_TICKERS)
    ]
    tokens.extend((f"digits|{run}", run) for run in DIGIT_RUN.findall(text))
    tokens.extend((f"word|{word}", word) for word in (m[0].casefold() for m in _NUMBER_WORD_SPAN.finditer(text)))
    tokens.extend((f"cjk|{char}", char) for char in CJK_NUMERAL.findall(text))
    return tokens


def _name_key(surface: str) -> str:
    return _POSSESSIVE.sub("", surface.casefold())


def _name_keys(text: str, *, zh: bool) -> frozenset[str]:
    keys = {_name_key(word[0]) for word in latin_words(text) if name_like(word, text, zh=zh)}
    return frozenset(key for key in keys if not _is_common(key))


def _name_tokens(text: str, *, names: frozenset[str]) -> Tokens:
    return [(key, word[0]) for word in latin_words(text) if (key := _name_key(word[0])) in names]


def _symbol_tokens(text: str) -> Tokens:
    return [(symbol, symbol) for symbol, count in exact_symbols(text).items() for _ in range(count)]


def _negation_tokens(text: str) -> Tokens:
    tokens: Tokens = []
    asked = _TAG_QUESTION.sub(" ", _NOT_NEGATION.sub(" ", text))
    for found in negations(asked):
        folded = "not" if found == "cannot" or found.endswith(("n't", "nt")) else found
        tokens.append((folded, folded))
    tokens.extend((re.sub(r"\s+", " ", m[0]),) * 2 for m in _NEGATIVE_WORD.finditer(asked.casefold()))
    return tokens


def _tag_negations(text: str) -> Tokens:
    """Return the 不 or 没 of each A不A question, which an edit may keep alone as a plain negation (是不是 → 不是)."""
    return [(m[0][1], m[0][1]) for m in _TAG_QUESTION.finditer(text)]


def _direction_tokens(text: str) -> Tokens:
    return [*direction_words(text), *amount_words(text)]


def _qualifier_tokens(text: str) -> Tokens:
    return [(key, key) for key in (re.sub(r"\s+", " ", m[0]) for m in _QUALIFIER.finditer(text.casefold()))]


def _is_common(key: str) -> bool:
    """Say whether a word has its own check or is never counted, so it is not a name however it is capitalised."""
    return bool(
        key in ENGLISH_FILLER_WORDS
        or key in ENGLISH_FUNCTION_WORDS
        or _QUALIFIER.fullmatch(key)
        or _NUMBER_WORD.fullmatch(key)
        or negations(key)
        or _NEGATIVE_WORD.fullmatch(key)
        or direction_words(key)
        or amount_words(key)
    )


def _content_types(text: str, names: frozenset[str]) -> dict[str, None]:
    """Return the distinct content words in order of appearance: Latin words and CJK characters.

    Names and protected words have their own checks and are left out. Latin words lose a possessive and a plural s,
    so a grammar fix that only changes agreement counts nothing.
    """
    spoken = _FILLER.sub(" ", _TAG_QUESTION.sub(" ", text.casefold()))
    types: dict[str, None] = {}
    for word in latin_words(spoken):
        # A part with no letter is a number (15-year-old), which the number check covers.
        for part in (part for part in word[0].split("-") if any(char.isalpha() for char in part)):
            base = _POSSESSIVE.sub("", COLLOQUIAL_FORMS.get(part, part))
            key = _singular(base)
            if not (base in names or _is_common(base) or _is_common(key)):
                types[key] = None
    types.update((char, None) for char in _CJK.findall(spoken) if not _is_stop_char(char))
    return types


def _is_stop_char(char: str) -> bool:
    return char in CJK_STOP_CHARS or bool(CJK_NUMERAL.match(char) or negations(char) or direction_words(char))


def _singular(word: str) -> str:
    return word[:-1] if len(word) > _MIN_PLURAL_LENGTH and word.endswith("s") and not word.endswith("ss") else word
