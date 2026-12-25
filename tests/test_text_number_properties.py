"""What holds for any Chinese or digit quantity, over text generated from the grammar.

The speller below is written from the standard reading of Chinese numbers, not from the parser, so it can disagree
with it.
"""

import json
import re
import tempfile
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from anyverbatim.acquire.captions import CaptionKind, CaptionSegment, CaptionTrack
from anyverbatim.llm.protocol import LLMRequest, LLMResponse, Usage
from anyverbatim.text import guards, numbers, numerals
from anyverbatim.text.align import TimedText
from anyverbatim.text.numeric import Evidence, verify_numbers

_DIGITS = "零一二三四五六七八九"
_EXPONENT = {"": 0, "万": 4, "亿": 8, "万亿": 12, "百万": 6, "千万": 7, "千亿": 11}
_EN_EXPONENT = {"K": 3, "k": 3, "M": 6, "B": 9, "T": 12, "bn": 9, "mn": 6, "BN": 9, " million": 6, " billion": 9}
_UNITS = ("元", "美元", "个", "次", "年", "个月", "倍", "个百分点", "公里", "股", "家", "块", "人", "天")
# Words around a quantity that hold no numeral and do not make it rough (几, 数) or a set name (大, 国).
_BEFORE = ("", "收入是", "大约有", "他买了", "公司 ")
_AFTER = ("", "左右", "。", "，好的", " ok")


def _section(n: int) -> str:
    out, gap = "", False
    for unit, place in (("千", 1000), ("百", 100), ("十", 10), ("", 1)):
        digit = n // place % 10
        if not digit:
            gap = bool(out)
            continue
        out += ("零" if gap else "") + _DIGITS[digit] + unit
        gap = False
    return out


def _spell(n: int) -> str:
    for size, unit in ((10**8, "亿"), (10**4, "万")):
        if n >= size:
            high, low = divmod(n, size)
            skipped = "零" if low and low < size // 10 else ""
            return _spell(high) + unit + skipped + (_spell(low) if low else "")
    return _section(n)


def _round_figure(lead_and_power: tuple[int, int]) -> int:
    lead, power = lead_and_power
    return lead * 10**power


@st.composite
def _integers(draw: st.DrawFn) -> int:
    """Sizes and round figures speech is full of, which a uniform draw would almost never give."""
    return draw(
        st.one_of(
            st.integers(1, 9999),
            st.integers(1, 10**11),
            st.tuples(st.integers(1, 999), st.integers(0, 9)).map(_round_figure),
        )
    )


@st.composite
def _spoken(draw: st.DrawFn, n: int) -> str:
    """One of the ways `n` is said: 二 or 两 before a unit, 十 for 一十, the last unit dropped (一万五)."""
    text = re.sub("^一十", "十", _spell(n))
    if draw(st.booleans()):
        text = re.sub("(?<!十)二(?=[百千万亿])", "两", text)
    if draw(st.booleans()):
        for short, long in (("百", "十"), ("千", "百"), ("万", "千"), ("亿", "千万")):
            text = re.sub(f"({short})([一二两三四五六七八九]){long}$", r"\1\2", text)
    if draw(st.booleans()):
        text = text.translate(str.maketrans("万亿两", "萬億兩"))
    return text


@st.composite
def _chinese_quantity(draw: st.DrawFn) -> tuple[str, str]:
    """Spell a quantity, with the value it must read as."""
    n = draw(_integers())
    spoken = draw(_spoken(n))
    form = draw(st.sampled_from(("unit", "bare", "percent", "decimal")))
    unit = draw(st.sampled_from(_UNITS))
    fraction = "".join(map(str, draw(st.lists(st.integers(0, 9), min_size=1, max_size=3))))
    said = "".join(_DIGITS[int(digit)] for digit in fraction)
    if form == "percent":
        return f"百分之{spoken}", f"{n}%"
    if form == "decimal":
        whole = draw(st.integers(1, 99))
        magnitude = draw(st.sampled_from(("", "万", "亿", "万亿")))
        value = Decimal(f"{whole}.{fraction}") * 10 ** _EXPONENT[magnitude]
        figure = format(value.normalize(), "f")
        written = f"{re.sub('^一十', '十', _spell(whole))}点{said}{magnitude}{unit}"
        return written, f"${figure}" if unit == "美元" else f"{figure}{unit}"
    # A bare numeral is a quantity only from two characters, and 三万一个 is 30000 per thing, not 31000 things.
    if form == "bare" and len(spoken) > 1:
        return spoken, str(n)
    if spoken.endswith("一") and len(spoken) > 1:
        unit = "元"
    return f"{spoken}{unit}", f"${n}" if unit == "美元" else f"{n}{unit}"


@st.composite
def _digit_quantity(draw: st.DrawFn) -> tuple[str, str]:
    """Write a figure in digits, as an engine or a caption track does, with its value."""
    n = draw(st.integers(1, 9999))
    written = draw(
        st.sampled_from((str(n), f"{n:,}", str(n).translate(str.maketrans("0123456789", "０１２３４５６７８９"))))
    )
    if draw(st.booleans()):
        magnitude = draw(st.sampled_from(tuple(_EXPONENT)))
        unit = draw(st.sampled_from(("", *_UNITS)))
        value = n * 10 ** _EXPONENT[magnitude]
        return f"{written}{magnitude}{unit}", f"${value}" if unit == "美元" else f"{value}{unit}"
    magnitude = draw(st.sampled_from(tuple(_EN_EXPONENT)))
    symbol = draw(st.sampled_from(("", "$")))
    return f"{symbol}{n}{magnitude}", f"{symbol}{n * 10 ** _EN_EXPONENT[magnitude]}"


def _values(text: str) -> list[str]:
    return [token.value_itn for token in numbers.quantity_tokens(text)]


@given(st.one_of(_chinese_quantity(), _digit_quantity()), st.sampled_from(_BEFORE), st.sampled_from(_AFTER))
def test_a_quantity_reads_as_its_value_and_display_keeps_it(said: tuple[str, str], before: str, after: str) -> None:
    written, value = said
    text = before + written + after
    assert _values(text) == [value]
    assert _values(numerals.display(text)) == [value]


@given(
    st.one_of(_chinese_quantity(), _digit_quantity()),
    st.one_of(_chinese_quantity(), _digit_quantity()),
    st.sampled_from(("-", "−", "到", "~", "、")),
)
def test_a_dash_between_two_quantities_negates_neither(
    first: tuple[str, str], second: tuple[str, str], link: str
) -> None:
    text = first[0] + link + second[0]
    assert not any(value.startswith("-") for value in _values(text))


@given(st.lists(st.integers(1000, 9999), min_size=2, max_size=4), st.sampled_from((",", "、", "，", " ")))
def test_a_list_of_figures_reads_as_each_figure(figures: list[int], separator: str) -> None:
    assert _values(separator.join(map(str, figures))) == list(map(str, figures))


@given(
    st.lists(st.integers(1, 9), min_size=2, max_size=2, unique=True).map(sorted),
    st.sampled_from(("", "万", "亿", "百万", "千万")),
    st.sampled_from(("到", "至", "-", "～")),
    st.sampled_from(("个", "元", "美元", "年", "公里")),
    st.tuples(st.booleans(), st.booleans()),
)
def test_a_range_reads_the_same_in_either_script(
    ends: list[int], magnitude: str, link: str, unit: str, chinese: tuple[bool, bool]
) -> None:
    low, high = (_DIGITS[n] if spoken else str(n) for n, spoken in zip(ends, chinese, strict=True))
    first, last = (n * 10 ** _EXPONENT[magnitude] for n in ends)
    sign, shown = ("$", "") if unit == "美元" else ("", unit)
    text = f"{low}{link}{high}{magnitude}{unit}"
    expected = [f"{sign}{first}", f"{sign}{last}{shown}"]
    # A bare digit before a magnitude-less figure takes no currency of its own.
    if not magnitude:
        expected[0] = str(ends[0])
    assert _values(text) == expected
    assert _values(numerals.display(text)) == expected


@st.composite
def _rough_or_fraction(draw: st.DrawFn) -> tuple[str, str]:
    """Spell one rough figure or fraction in Chinese and in digits."""
    unit = draw(st.sampled_from(("", "个", "元", "岁", "年", "人")))
    kind = draw(st.sampled_from(("几", "几十", "数", "分之")))
    if kind == "几":
        n = draw(st.sampled_from((10, 20, 50, 90, 100)))
        return f"{_spell(n).removeprefix('一') if n < 100 else _spell(n)}几{unit or '个'}", f"{n}几{unit or '个'}"
    if kind == "几十":
        magnitude = draw(st.sampled_from(("万", "亿")))
        return f"几十{magnitude}{unit}", f"几10{magnitude}{unit}"
    if kind == "数":
        place, figure = draw(st.sampled_from((("十", 10), ("百", 100), ("千", 1000))))
        # Bare, only 数10 is rough: 人数100 is a headcount.
        magnitude = draw(st.sampled_from(("", "万", "亿") if figure == 10 else ("万", "亿")))
        return f"数{place}{magnitude}{unit or '个'}", f"数{figure}{magnitude}{unit or '个'}"
    under, over = draw(st.integers(2, 99)), draw(st.integers(1, 99))
    return f"{_spell(under)}分之{_spell(over)}", f"{over}/{under}"


@given(_rough_or_fraction(), st.sampled_from(_BEFORE))
def test_rough_figures_and_fractions_read_alike_in_both_scripts(spellings: tuple[str, str], before: str) -> None:
    chinese, digits = (before + spelling for spelling in spellings)
    assert _values(chinese) == _values(digits)


def test_teens_and_twenties_with_ji_read_as_their_digit_spelling() -> None:
    for after in ("", "万", "亿", "万亿", "万元", "亿美元", "%", "分", *numbers._MEASURE_WORDS):
        for before in ("", "数", "收入"):
            for chinese, digits in (("十", "10"), ("二十", "20")):
                assert _values(f"{before}{chinese}几{after}") == _values(f"{before}{digits}几{after}")


@given(_chinese_quantity(), _chinese_quantity(), st.sampled_from(("营收是{}。", "利润 {} 左右", "{}，好的")))
def test_the_correction_guard_refuses_a_changed_number(
    first: tuple[str, str], second: tuple[str, str], sentence: str
) -> None:
    if first[1] != second[1]:
        assert not guards.check_fix(sentence.format(first[0]), sentence.format(second[0])).ok


@given(_integers(), st.lists(st.sampled_from(("元", "美元", "个", "年", "天")), min_size=2, max_size=2, unique=True))
def test_the_correction_guard_refuses_a_changed_unit(n: int, units: list[str]) -> None:
    original, changed = (f"营收是{_spell(n)}{unit}。" for unit in units)
    assert not guards.check_fix(original, changed).ok


_NUMERAL_RUN = st.text(numbers.NUMERALS + "点", min_size=1, max_size=6)
_PIECES = st.one_of(
    _NUMERAL_RUN,
    _chinese_quantity().map(lambda said: said[0]),
    _digit_quantity().map(lambda said: said[0]),
    st.sampled_from((*numbers.COUNT_CLASSIFIERS, *_UNITS)),
    st.sampled_from(
        ("百分之", "分之", "第", "几", "数", "到", "至", "～", "-", "、", "点", "分", "半", "季度", "月", "日", "号")
    ),
    st.sampled_from(("下午", "涨了", "指数", "农历", "腊月", "年初", "届", "大", "国", "钱", "从", "人")),
    st.sampled_from(("一样", "千万不要", "万一", "周一", "一点", "一些", "两三", "五五开")),
    st.sampled_from(
        (
            ".",
            ",",
            "%",
            "$",
            "/",
            "+",
            " ",
            "。",
            "K",
            "M",
            "bps",
            " percent",
            " dollars",
            "股",
            "A",
            "SPY",
            "$TSLA",
        )
    ),
    st.sampled_from(("one", "two", "twenty", "hundred", "thousand", "million", " and ", "-", "5", "０", "12", "3.5")),
)
_TEXTS = st.lists(_PIECES, max_size=8).map("".join)


@given(_TEXTS)
def test_any_text_has_ordered_tokens_that_quote_it(text: str) -> None:
    tokens = numbers.quantity_tokens(text)
    assert all(token.surface == text[token.char_start : token.char_end] for token in tokens)
    assert all(token.char_start < token.char_end for token in tokens)
    assert all(left.char_end <= right.char_start for left, right in pairwise(tokens))


@given(_TEXTS)
def test_display_keeps_every_value_and_settles_at_once(text: str) -> None:
    shown = numerals.display(text)
    assert numerals.readings(shown) == numerals.readings(text)
    assert numerals.display(shown) == shown


_NO_QUANTITY = st.lists(
    st.sampled_from(
        (
            "我们",
            "今天",
            "估值",
            "公司",
            "，",
            "。",
            " ",
            "the",
            "market",
            "rose",
            "一样",
            "千万不要",
            "万一",
            "周一",
            "一些",
            "一起",
            "两三个",
            "一一对应",
            "五五开",
            "好一点",
            "一定",
        )
    ),
    max_size=8,
).map("，".join)


@given(_NO_QUANTITY)
def test_text_without_a_quantity_is_left_alone(text: str) -> None:
    assert numbers.itn(text) == text
    assert numerals.display(text) == text


class _Picker:
    """An auditor that answers every item with the reading at a drawn position."""

    id = "fake:auditor"

    def __init__(self, picks: list[int]) -> None:
        self.picks = picks

    def complete(self, request: LLMRequest) -> LLMResponse:
        items = json.loads(request.user.split("ITEMS:\n", 1)[1])
        verdicts = [
            {
                "id": item["id"],
                "value": item["readings"][self.picks[item["id"] % len(self.picks)] % len(item["readings"])],
                "confidence": "high",
                "reason": "",
            }
            for item in items
        ]
        return LLMResponse(text=json.dumps({"verdicts": verdicts}), usage=Usage(1, 1), elapsed_s=0.0)


@st.composite
def _two_hearings(draw: st.DrawFn) -> tuple[str, str]:
    """Write one sentence as two sources heard it: the same words and units, each figure's value and script its own."""
    heard = ["", ""]
    for word in ("营收是", "，利润是")[: draw(st.integers(1, 2))]:
        unit = draw(st.sampled_from(("万", "亿", "个", "元", "%", "万元", "美元")))
        shape = draw(st.sampled_from(("figure", "range")))
        for side in range(2):
            n = draw(st.sampled_from((3, 5, 15, 20, 70, 150, 250, 300, 350)))
            if shape == "range" and unit != "%":
                figure = f"2到{n}{unit}"
            elif draw(st.booleans()):
                figure = f"百分之{_spell(n)}" if unit == "%" else f"{_spell(n)}{unit}"
            else:
                figure = f"{n}{unit}"
            heard[side] += word + figure
    return heard[0] + "。", heard[1] + "。"


@given(_two_hearings(), st.lists(st.integers(0, 2), min_size=1, max_size=3))
def test_a_numeric_fix_only_writes_a_value_the_other_source_heard(hearings: tuple[str, str], picks: list[int]) -> None:
    mine, theirs = hearings
    track = CaptionTrack(
        language="zh",
        kind=CaptionKind.MANUAL,
        source_format="json3",
        segments=(CaptionSegment(start=0.0, end=5.0, text=theirs),),
    )
    with tempfile.TemporaryDirectory() as checkpoints:
        result = verify_numbers(
            [TimedText(mine, 0.0, 5.0)],
            language="zh",
            evidence=Evidence(primary="asr:engine", captions=(track,)),
            client=_Picker(picks),
            checkpoint_dir=Path(checkpoints),
        )
    before, after, heard = _values(mine), _values(result.texts[0]), set(_values(theirs))
    assert len(after) == len(before)
    assert all(new == old or new in heard for old, new in zip(before, after, strict=True))
