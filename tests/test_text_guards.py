import pytest

from anyverbatim.text.guards import (
    EntityChange,
    apply_fix,
    check_fix,
    check_numeric_fix,
    drop_copies,
    evidence,
    name_changes,
    symbol_changes,
)


def rejected_by(original: str, fixed: str) -> str | None:
    return check_fix(original, fixed).rejected_by


@pytest.mark.parametrize(
    ("original", "fixed"),
    [
        # Ported: legitimate bilingual prose fixes that keep data intact.
        ("动态适应率", "动态市盈率"),
        ("NVDA 适应率 2024", "NVDA 市盈率 2024"),
        ("第三季度适应率", "第三季度市盈率"),
        ("这家公司的动态适应率比较高", "这家公司的动态市盈率比较高"),
        ("适应率", "市盈率"),
        ("正线", "证券"),
        ("今年的适应率", "今年的市盈率"),
        ("buy BRK.B now thats good", "buy BRK.B now that's good"),
        ("the ¥100 cost is to hihg", "the ¥100 cost is too high"),
        ("NVDA的适应率是−10％", "NVDA的市盈率是−10％"),
        ("the yeild is -10% for BRK.B", "the yield is -10% for BRK.B"),
        ("the ＄１００ cost is to hihg", "the ＄１００ cost is too high"),
        ("the yeild is - 10 %", "the yield is - 10 %"),
        ("现在的适应率是负十", "现在的市盈率是负十"),
        ("reterns were not negative ten percent", "returns were not negative ten percent"),
        ("the 10 million dollars is to hihg", "the 10 million dollars is too high"),
        ("这个地方不是毛利滤", "这个地方不是毛利率"),
        ("价格500亿美元的适应率", "价格500亿美元的市盈率"),
        ("buy $F now thats good", "buy $F now that's good"),
        ("I have a typoo", "I have a typo"),
        # Ported: punctuation and buy/sell-equivalent forms.
        ("我们买了它", "我们买了它。"),
        ("我们買了它", "我们买了它"),
        ("他们賣了它", "他们卖了它"),
        ("we Buy apples", "we buy apples."),
        ("we buy shares", "we bought shares"),
        ("we sell shares", "we sold shares"),
        ("the buyer is here", "the buyer is here."),
        ("the resale is final", "the resale is final."),
        ("the buyback is here", "the buyback is here."),
        ("the buy2 label is here", "the buy2 label is here."),
        ("the _sell_ label is here", "the _sell_ label is here."),
        ("the market is volatil", "the market is volatile"),
        # A fix next to a numeral that keeps every numeral in place.
        ("他一致在说这个问题", "他一直在说这个问题"),
        # Direction words may be added or dropped; only a turn-over is refused.
        ("这家公司的利润很都", "这家公司的利润很多"),
        ("股票长了", "股票涨了"),
        ("it went up and then down", "it went up and then down."),
        ("prices rose then fell", "prices rose, then fell"),
        # A comma group of four digits is two numbers, so spacing them apart changes nothing.
        ("in 2023,2024 it grew", "in 2023, 2024 it grew"),
        # Another link keeps the range and its values.
        ("规模是三到五万", "规模是三至五万"),
    ],
)
def test_safe_fix_is_accepted(original: str, fixed: str) -> None:
    assert rejected_by(original, fixed) is None


@pytest.mark.parametrize(
    ("original", "fixed", "guard"),
    [
        ("这是一个完整的中文句子用于测试", "", "empty"),
        ("这是一个完整的中文句子用于测试", "短", "shrink"),
        ("短", "这是被模型大幅扩写并远超原始长度的内容不应被接受啊啊啊啊啊啊啊", "balloon"),
        ("目标价 $1000", "目标价 $1500", "digits"),
        ("price １０００", "price ２０００", "digits"),
        ("we buy 10 shares", "we buy 20 shares", "digits"),
        ("revenue was $1.2M", "revenue was $12M", "digits"),
        ("目标价位是一百元", "目标价位是一千元", "cjk_numerals"),
        ("他买了一百股", "他买了一千股", "cjk_numerals"),
        ("我们有三个方案", "我们有四个方案", "cjk_numerals"),
        ("这是第一个问题", "这是第二个问题", "cjk_numerals"),
        ("今天买三送一的活动", "今天买四送一的活动", "cjk_numerals"),
        ("买三送一", "买送一", "cjk_numerals"),
        ("买三送一", "买三送", "cjk_numerals"),
        ("买三送一", "买伞送一", "cjk_numerals"),
        # Accepted cost of comparing the numeral sequence: a fix that introduces a numeral is refused too.
        ("这两个公司的情况依样", "这两个公司的情况一样", "cjk_numerals"),
        ("这个价格是分合理的", "这个价格十分合理的", "cjk_numerals"),
        ("万以出现亏损怎么办", "万一出现亏损怎么办", "cjk_numerals"),
        ("上涨了", "下跌了", "direction"),
        ("股价涨了", "股价跌了", "direction"),
        ("指数升了", "指数降了", "direction"),
        ("收入增加了", "收入减少了", "direction"),
        ("收入增了", "收入减了", "direction"),
        ("我们做多", "我们做空", "direction"),
        ("市场多头", "市场空头", "direction"),
        ("今年盈了", "今年亏了", "direction"),
        ("这是利好", "这是利空", "direction"),
        ("牛市来了", "熊市来了", "direction"),
        ("先涨后跌", "先跌后涨", "direction"),
        ("it is up", "it is down", "direction"),
        ("prices rose today", "prices fell today", "direction"),
        ("prices are rising", "prices are falling", "direction"),
        ("we are long here", "we are short here", "direction"),
        ("it closed higher", "it closed lower", "direction"),
        ("I am bullish", "I am bearish", "direction"),
        ("a big gain", "a big loss", "direction"),
        ("sales increased", "sales decreased", "direction"),
        ("Rates Went Up", "Rates Went Down", "direction"),
        ("returns fell to -10% this year", "returns fell to 10% this year", "numeric_spans"),
        ("the yield is 10% right now", "the yield is 10 right now", "numeric_spans"),
        ("the price is € 100 right now", "the price is 100 right now", "quantities"),
        ("revenue was 10 million dollars", "revenue was 10 billion dollars", "quantities"),
        ("金额是一百美元", "金额是一百港元", "quantities"),
        ("现在价格是￥一百元", "现在价格是一百元", "quantities"),
        # A range start shares its end's magnitude, so turning the link into a pause changes the start's value.
        ("规模是三到五万", "规模是三，五万", "cjk_numerals"),
        ("规模是二十到三十万", "规模是二十，三十万", "cjk_numerals"),
        ("大概2到3亿美元", "大概5到6亿美元", "digits"),
        # Both read 200000000 now, but a correction never re-spells a numeral, whatever its value.
        ("大概两到3亿美元", "大概2到3亿美元", "digits"),
        ("价格100块", "价格100元", "quantities"),
        # 数十个 is a rough figure, so a fix that makes it a count states a quantity the speaker did not.
        ("公司有数十个项目", "公司有是十个项目", "cjk_numerals"),
        # 几十点 and 数十点 are rough, so a fix that leaves an exact 十点 states a figure the speaker did not.
        ("今天大盘跌了几十点然后反弹", "今天大盘跌了十点然后反弹", "cjk_numerals"),
        ("指数下跌了数十点然后反弹", "指数下跌了是十点然后反弹", "cjk_numerals"),
        ("we do not buy shares", "we do buy shares", "negation"),
        ("这个地方不是毛利率", "这个地方是毛利率", "negation"),
        ("这个不行那个行", "这个行那个不行", "negation"),
        ("他要買股票", "他要賣股票", "direction"),
        ("we buy then sell", "we sell then buy", "direction"),
        ("we hold shares", "we sell shares", "direction"),
        ("buy BRK.B today", "buy BRK.A today", "numeric_spans"),
        ("the cost is ¥100", "the cost is €100", "numeric_spans"),
        ("buy $F today", "buy $T today", "quantities"),
        ("买入F股", "买入T股", "quantities"),
        ("这是中文句子", "english sentence", "cjk_retention"),
        ("这家公司的动态适应率比较高", "随便讲讲其他的话题内容好", "cjk_similarity"),
        ("这家公司的动态适应率比较高", "这家公司的策略方向相当清楚", "cjk_similarity"),
        # Acronyms and tickers: injected, dropped, replaced, or respelled too far.
        ("买入 NVDA 和 AMD", "买入 NVDA 和 INTC", "symbols"),
        ("今年的适应率", "今年的NVDA适应率", "symbols"),
        ("NVDA 的适应率很高", "的市盈率很高", "symbols"),
        ("AAPL leads while NVDA falls", "NVDA leads while AAPL falls", "symbols"),
        ("the AI trade", "the EV trade", "symbols"),
    ],
)
def test_unsafe_fix_is_rejected_by_the_named_guard(original: str, fixed: str, guard: str) -> None:
    assert rejected_by(original, fixed) == guard


@pytest.mark.parametrize(
    ("original", "fixed"),
    [
        # Ported: every recognized data, modifier, direction and negation change.
        ("returns fell to −10% this year", "returns fell to +10% this year"),
        ("the yield is 10 right now", "the yield is 10% right now"),
        ("the yield is - 10 % right now", "the yield is + 10 % right now"),
        ("the yield is 10 % right now", "the yield is 10 right now"),
        ("the price is 100 € right now", "the price is 100 right now"),
        ("NVDA-10% today", "NVDA+10% today"),
        ("现在价格是＄１００", "现在价格是１００"),
        ("现在价格是￥１００", "现在价格是＄１００"),
        ("现在收益率是负十", "现在收益率是十"),
        ("现在收益率是負１０％", "现在收益率是１０％"),
        ("只有500亿美元", "只有500亿欧元"),
        ("价格100元", "价格100美元"),
        ("价格100美金", "价格100港币"),
        ("金额是人民币100元", "金额是日元100元"),
        ("价格100分", "价格100元"),
        ("AAPL tracks AAPL and NVDA", "AAPL tracks and NVDA"),
        ("AAPL tracks NVDA", "AAPL tracks AAPL and NVDA"),
        ("BRK.A leads while BRK.B falls", "BRK.B leads while BRK.A falls"),
        ("buy NYSE:F today", "buy NYSE:C today"),
        ("buy $F and $T today", "buy $T and $F today"),
        ("buy NYSE:F and NYSE:F", "buy NYSE:F"),
        ("AAPL is 10% while NVDA is 10", "AAPL is 10 while NVDA is 10%"),
        ("returns were negative 10%", "returns were positive 10%"),
        ("returns were minus 10%", "returns were plus 10%"),
        ("the price is 100 dollars", "the price is 100 euros"),
        ("revenue was ten million dollars", "revenue was twenty million dollars"),
        ("the yield is 10 basis points", "the yield is 10 percentage points"),
        ("do not buy at 100", "do buy at 100"),
        ("do buy at 100", "do not buy at 100"),
        ("you cannot buy at 100", "you can buy at 100"),
        ("you can't buy at 100", "you can buy at 100"),
        ("you don’t buy at 100", "you do buy at 100"),
        ("never buy at 100", "buy at 100"),
        ("this is not 10 but 20", "this is 10 but not 20"),
        ("这家公司没有现金流", "这家公司有现金流"),
        ("这家公司尚未盈利", "这家公司已经盈利"),
        ("这个数据并非毛利率", "这个数据就是毛利率"),
        ("你要卖put", "你要买put"),
        ("顶部就慢", "顶部就卖"),
        ("買入之后賣出", "賣出之后買入"),
        ("我们买入之后卖出", "我们买入之后买入"),
        ("we bought shares", "we sold shares"),
        ("we are selling shares", "we are buying shares"),
        ("we buy shares", "we hold shares"),
    ],
)
def test_ported_unsafe_fixes_stay_rejected(original: str, fixed: str) -> None:
    assert rejected_by(original, fixed) is not None


@pytest.mark.parametrize(
    ("original", "fixed", "before", "after"),
    [
        ("under GAP rules the margin fell", "under GAAP rules the margin fell", "GAP", "GAAP"),
        ("这只股票被纳入SMCI指数", "这只股票被纳入MSCI指数", "SMCI", "MSCI"),
        ("the GDP print and the GAP filing", "the GDP print and the GAAP filing", "GAP", "GAAP"),
        ("under GAAP rules", "under GAP rules", "GAAP", "GAP"),
    ],
)
def test_near_acronym_fix_is_accepted_and_reported(original: str, fixed: str, before: str, after: str) -> None:
    verdict = check_fix(original, fixed)
    assert verdict.ok
    (change,) = verdict.entity_changes
    assert (change.before, change.after) == (before, after)
    assert fixed[change.char_start : change.char_end] == after


@pytest.mark.parametrize(
    ("original", "fixed"),
    [
        ("按照SAP准则计算", "按照GAAP准则计算"),
        ("the GDP print", "the GAAP print"),
        ("AI chips", "EV chips"),
        # A substituted letter names a different security or indicator, at any length.
        ("buy MS today", "buy GS today"),
        ("the CPI print", "the PPI print"),
        ("GE results", "GM results"),
        ("NVDA results", "NVDB results"),
    ],
)
def test_acronym_changes_beyond_one_insertion_deletion_or_transposition_are_rejected(original: str, fixed: str) -> None:
    assert rejected_by(original, fixed) is not None


def test_unchanged_symbols_report_no_change() -> None:
    assert check_fix("NVDA 适应率 2024", "NVDA 市盈率 2024").entity_changes == ()


def test_symbol_changes_point_into_the_corrected_text() -> None:
    assert symbol_changes("accordng to GAP and SMCI", "according to GAAP and MSCI") == (
        EntityChange("GAP", "GAAP", 13, 17),
        EntityChange("SMCI", "MSCI", 22, 26),
    )


@pytest.mark.parametrize(
    ("original", "fixed", "before", "after"),
    [
        ("we use open AI tools", "we use OpenAI tools", "AI", "OpenAI"),
        ("我们用open AI的工具", "我们用OpenAI的工具", "AI", "OpenAI"),
        ("we use OpenAI tools", "we use Open AI tools", "OpenAI", "AI"),
        ("buy $GAP now", "buy $GAAP now", "$GAP", "$GAAP"),
        ("the ChatGPT app", "the ChatGTP app", "ChatGPT", "ChatGTP"),
    ],
)
def test_a_ticker_merged_into_or_split_out_of_a_word_is_reported(
    original: str, fixed: str, before: str, after: str
) -> None:
    verdict = check_fix(original, fixed)
    assert verdict.ok
    (change,) = verdict.entity_changes
    assert (change.before, change.after) == (before, after)
    assert fixed[change.char_start : change.char_end] == after


@pytest.mark.parametrize(
    ("original", "fixed"),
    [
        ("1H25 revenue", "1Q25 revenue"),
        ("guidance for 3Q24", "guidance for 3H24"),
        ("watch 10M1", "watch 10N1"),
        ("the 2Y10Y spread", "the 2Y10X spread"),
    ],
)
def test_a_single_letter_ticker_fused_to_a_figure_stays_exact(original: str, fixed: str) -> None:
    assert rejected_by(original, fixed) == "numeric_spans"


@pytest.mark.parametrize(
    ("original", "fixed"),
    [("1H25 revenue", "1H25 revenue."), ("3.35SMH today", "3.35SMH today."), ("at 10AM", "at 10AM.")],
)
def test_an_unchanged_fused_figure_is_accepted(original: str, fixed: str) -> None:
    assert rejected_by(original, fixed) is None


def test_a_merge_that_respells_the_ticker_beyond_one_letter_is_rejected() -> None:
    assert rejected_by("we use open AL tools", "we use OpenAI tools") == "symbols"


def test_a_ticker_holding_two_runs_is_reported_once() -> None:
    assert symbol_changes("on NYSE: GAP today", "on NYSE: GAAP today") == (
        EntityChange("NYSE: GAP", "NYSE: GAAP", 3, 13),
    )


def test_symbol_changes_name_the_words_when_the_count_changes() -> None:
    assert symbol_changes("check the rack layer", "check the RAG layer") == (EntityChange("rack", "RAG", 10, 13),)


@pytest.mark.parametrize(
    ("original", "fixed", "suspects"),
    [
        ("这只股票上周涨了十五个百分点，非常强劲", "这只股票上周涨了五十个百分点，非常强劲", ["十五个百分点"]),
        ("一共是一百五十期", "一共是160期", ["一百五十期"]),
        ("Margins hit 15% this year", "Margins hit 50% this year", ["15%"]),
        ("watch NVDL and 20%", "watch NVDA and 20%", ["NVDL"]),
    ],
)
def test_numeric_fix_confined_to_the_flagged_tokens_is_accepted(original: str, fixed: str, suspects: list[str]) -> None:
    assert check_numeric_fix(original, fixed, suspects)


@pytest.mark.parametrize(
    ("original", "fixed", "suspects"),
    [
        ("营收增长了20%", "营收增长了20%", ["20%"]),
        ("营收增长了20%", "", ["20%"]),
        ("他说一共是一百五十期的数据", "他说一共是150天的数据", ["一百五十期"]),
        ("营收增长了20%，利润增长了30%", "营收增长了25%，利润增长了35%", ["20%"]),
        ("一百五十", "150", ["一百五十"]),
        ("营收是15", "营收是15" + "0" * 30, ["15"]),
    ],
    ids=["echo", "empty", "prose", "unflagged-token", "cjk-dropped", "balloon"],
)
def test_numeric_fix_that_reaches_beyond_the_flagged_tokens_is_rejected(
    original: str, fixed: str, suspects: list[str]
) -> None:
    assert not check_numeric_fix(original, fixed, suspects)


class TestNameChanges:
    @staticmethod
    def pairs(changes: tuple[EntityChange, ...]) -> list[tuple[str, str]]:
        return [(c.before, c.after) for c in changes]

    def test_a_latin_word_in_a_chinese_segment_is_flagged_at_the_final_offsets(self) -> None:
        original, final = "大家可以在 Zorbyx 上支持我们", "大家可以在 Zorbix 上支持我们"
        (change,) = name_changes(original, final, zh=True)
        assert change == EntityChange("Zorbyx", "Zorbix", 6, 12)
        assert final[change.char_start : change.char_end] == "Zorbix"

    def test_any_latin_word_counts_in_a_chinese_segment(self) -> None:
        assert self.pairs(name_changes("我们用 the 吧", "我们用 zorbix 吧", zh=True)) == [("the", "zorbix")]

    @pytest.mark.parametrize(
        ("original", "final"),
        [
            ("we went too the park", "we went to the park"),
            ("the zorbix tool", "the xorbyte tool"),
        ],
    )
    def test_ordinary_lowercase_english_words_are_not_names(self, original: str, final: str) -> None:
        assert name_changes(original, final, zh=False) == ()

    @pytest.mark.parametrize(
        ("original", "final"),
        [
            ("zorbix is here", "Zorbix is here"),
            ("one thing. ok let us go", "one thing. Okay let us go"),
            ('he left. "ok then"', 'he left. "Okay then"'),
            ("i'd go there", "I'd go there"),
            ("so i think so", "so I think so"),
            ("so i'm sure", "so I'm sure"),
        ],
    )
    def test_a_sentence_initial_capital_or_the_pronoun_i_is_not_a_name(self, original: str, final: str) -> None:
        assert name_changes(original, final, zh=False) == ()

    def test_a_mid_sentence_capitalized_name_is_flagged(self) -> None:
        final = "we talked with Zorbix yesterday"
        (change,) = name_changes("we talked with zorbyx yesterday", final, zh=False)
        assert change == EntityChange("zorbyx", "Zorbix", 15, 21)
        assert final[change.char_start : change.char_end] == "Zorbix"

    @pytest.mark.parametrize("final", ["we use ZorBix daily", "we use iZorbix daily"])
    def test_an_uppercase_letter_after_the_first_makes_a_name(self, final: str) -> None:
        assert len(name_changes("we use zorbyx daily", final, zh=False)) == 1

    def test_a_word_inserted_is_a_change_from_nothing(self) -> None:
        assert self.pairs(name_changes("we met them", "we met them, Zorbix", zh=False)) == [("", "Zorbix")]

    def test_a_name_that_replaced_chinese_characters_names_them(self) -> None:
        assert self.pairs(name_changes("我们用了佐比的工具", "我们用了Zorbix的工具", zh=True)) == [("佐比", "Zorbix")]

    def test_a_name_that_lost_its_last_letter_names_the_whole_original_word(self) -> None:
        assert self.pairs(name_changes("we met Zorbyxe today", "we met Zorbix today", zh=False)) == [
            ("Zorbyxe", "Zorbix")
        ]

    def test_each_name_in_a_split_stretch_names_its_own_original(self) -> None:
        original, final = (
            "我们先试了zorb，后来换成佐比，最后选了xorb",
            "我们先试了zorb，后来换成Zorbix，最后选了Xorbyte",
        )
        assert self.pairs(name_changes(original, final, zh=True)) == [("佐比", "Zorbix"), ("xorb", "Xorbyte")]

    @pytest.mark.parametrize(
        ("original", "final"),
        [
            ("we use um Zorbyx", "we use Zorbix"),
            ("the the Zorbyx", "the Zorbix"),
            ("we met Zorbyx and um left", "we met Zorbix left"),
        ],
    )
    def test_a_dropped_word_beside_a_name_stays_out_of_its_original(self, original: str, final: str) -> None:
        assert self.pairs(name_changes(original, final, zh=False)) == [("Zorbyx", "Zorbix")]

    @pytest.mark.parametrize(
        ("original", "final", "zh"),
        [
            ("我们用 Zorbyx 吧", "我们用 Zörbix 吧", True),
            ("we met zorbyx today", "we met Zörbix today", False),
        ],
    )
    def test_accented_letters_belong_to_the_word(self, original: str, final: str, zh: bool) -> None:
        (change,) = name_changes(original, final, zh=zh)
        assert change.after == "Zörbix"
        assert change.before.casefold() == "zorbyx"

    @pytest.mark.parametrize(
        ("original", "final"),
        [("we met Mr. zorbyx", "we met Mr. Zorbix"), ("so Dr. xorbite agreed", "so Dr. Xorbyte agreed")],
    )
    def test_a_capitalized_word_after_a_title_is_a_name(self, original: str, final: str) -> None:
        assert len(name_changes(original, final, zh=False)) == 1

    def test_a_name_beside_a_ticker_change_keeps_its_own_flag(self) -> None:
        original, final = "per zorbyx GAP rules", "per Zorbix GAAP rules"
        tickers = symbol_changes(original, final)
        assert self.pairs(name_changes(original, final, zh=False, symbols=tickers)) == [("zorbyx", "Zorbix")]

    def test_a_stretch_of_changed_words_is_one_change(self) -> None:
        assert self.pairs(name_changes("with Xor byte again", "with Zorbix again", zh=False)) == [
            ("Xor byte", "Zorbix")
        ]

    @pytest.mark.parametrize(
        ("original", "final"),
        [
            ("with zorbix again", "with Zorbix again"),
            ("with Zor bix again", "with Zorbix again"),
            ("with Zorbix again", "with Zor bix again"),
            ("with Zorbix again", "with Zorbix, again"),
            ("涨了2.5Zorbix也涨了", "涨了2.5，Zorbix也涨了"),
            ("with Zorb-ix again", "with Zorbix again"),
            ("with Zorbix's team", "with Zorbixs team"),
        ],
    )
    def test_format_only_changes_are_not_flagged(self, original: str, final: str) -> None:
        assert name_changes(original, final, zh=True) == ()

    def test_a_deletion_leaves_nothing_to_flag(self) -> None:
        assert name_changes("with Zorbix and Xorbyte", "with Zorbix", zh=False) == ()

    def test_cjk_words_are_never_flagged(self) -> None:
        assert name_changes("大家可以在这里支持我们的频到", "大家可以在这里支持我们的频道", zh=True) == ()

    def test_bare_numbers_are_not_words(self) -> None:
        assert name_changes("买了 100 股", "买了 200 股", zh=True) == ()

    def test_a_ticker_change_is_left_to_the_symbol_flag(self) -> None:
        original, final = "according to GAP rules", "according to GAAP rules"
        tickers = symbol_changes(original, final)
        assert name_changes(original, final, zh=False, symbols=tickers) == ()
        assert self.pairs(name_changes(original, final, zh=False)) == [("GAP", "GAAP")]

    def test_a_ticker_merged_into_a_name_is_left_to_the_symbol_flag(self) -> None:
        original, final = "the open AI deal", "the OpenAI deal"
        assert name_changes(original, final, zh=False, symbols=symbol_changes(original, final)) == ()

    def test_changes_come_in_text_order(self) -> None:
        final = "与 Zorbix 和 Xorbyte 合作"
        assert [c.after for c in name_changes("与 Zorbyx 和 Xorbite 合作", final, zh=True)] == ["Zorbix", "Xorbyte"]


@pytest.mark.parametrize(
    ("original", "fixed", "headline"),
    [
        ("so PMW reports tonight", "so PANW reports tonight", "PANW and SNDK earnings"),
        ("I like SNTK here", "I like SNDK here", "PANW and SNDK earnings"),
        ("PMW's margins are up", "PANW's margins are up", "PANW earnings"),
        ("we hire FTEs now", "we hire FDEs now", "The FDE role"),
        ("what does an FDA do", "what does an FDE do", "The FDE role"),
        ("please welcome QVILL to the show", "please welcome quil to the show", "Hosted by quil"),
        ("edit your agents.md first", "edit your AGENTS.md first", ""),
        ("the fde team", "the FDE team", ""),
        ("今天非正指数又创了新高", "今天费城指数又创了新高", ""),
        ("明天公布的飞龙报告很重要", "明天公布的非农报告很重要", ""),
        ("I do not want a token max, it is not us", "I do not want to tokenmax, it is not us", ""),
    ],
)
def test_a_fix_the_source_supports_is_accepted(original: str, fixed: str, headline: str) -> None:
    assert check_fix(original, fixed, known=evidence(headline=headline)).rejected_by is None


@pytest.mark.parametrize(
    ("original", "fixed", "headline", "guard"),
    [
        ("so PMW reports tonight", "so PANW reports tonight", "", "symbols"),
        ("I bought TSM last week", "I bought TSLA last week", "TSLA earnings", "symbols"),
        ("TSMC has good margins", "Tesla has good margins", "Tesla earnings", "symbols"),
        ("APP is my pick", "AAPL is my pick", "AAPL earnings", "symbols"),
        ("our CEO said so", "our CFO said so", "The CFO playbook", "symbols"),
        ("明天会不会涨呢", "明天不会涨呢", "", "negation"),
        ("明天不会涨呢", "明天会不会涨呢", "", "negation"),
        ("他们是不是要降息", "他们不是要降息", "", "negation"),
        ("今年有没有分红", "今年没有分红", "", "negation"),
        ("我差点没赶上车", "我没赶上车", "", "negation"),
        ("两家公司分别上涨", "两家公司别上涨", "", "negation"),
        ("decide whether or not to go", "decide not to go", "", "negation"),
        ("so AAPL reports tonight", "so NVDA reports tonight", "NVDA earnings", "symbols"),
        ("TSMC has good margins", "TSLA has good margins", "TSLA earnings", "symbols"),
        ("AMZN did well today", "AMD did well today", "AMD and NVDA", "symbols"),
        ("the CPI print was hot", "the PPI print was hot", "PPI day", "symbols"),
        ("the CPI print", "the PPI print", "CPI and PPI week", "symbols"),
        ("buy MS today", "buy GS today", "GS earnings", "symbols"),
        ("I would buy gold here", "I would buy GOOGL here", "GOOGL earnings", "symbols"),
        ("NVDA and AMD rallied", "NVDA and and rallied", "NVDA and the chips", "symbols"),
        ("the META center buildout", "the data center buildout", "data center stocks", "symbols"),
        ("so PMW reports tonight", "so reports tonight", "PANW earnings", "symbols"),
        ("the agent can see it", "the agent can't see it", "", "negation"),
        ("it will not only take an hour", "it will normally take an hour", "", "negation"),
        ("it is a no-go for us", "it is a go for us", "", "negation"),
        ("公司去年没收入", "公司去年有收入", "", "negation"),
        ("我没收到通知", "我收到通知", "", "negation"),
        ("跟去年的水平差不多", "跟去年的水平差很多", "", "negation"),
        ("每有机会他就加仓", "没有机会他就加仓", "", "negation"),
        ("这家公司去年未盈利", "这家公司去年为盈利", "", "negation"),
        ("我们今天别去那个地方看看", "我们今天就去那个地方看看", "", "negation"),
        ("I use Zorbbot at work", "I use Quilbot at work", "The Zorb Bot team", "names"),
        ("I use Zorbbot at work", "I use Quilbot at work", "Zorbbot vs Quilbot", "names"),
    ],
)
def test_a_change_the_source_does_not_support_is_refused(original: str, fixed: str, headline: str, guard: str) -> None:
    assert check_fix(original, fixed, known=evidence(headline=headline)).rejected_by == guard


@pytest.mark.parametrize(
    ("original", "fixed", "description", "guard"),
    [
        ("the ISM survey", "the IBM survey", "also about IBM", "symbols"),
        ("please welcome QVILL", "please welcome quil", "hosted by quil", None),
    ],
)
def test_the_description_supports_a_name_and_no_ticker(
    original: str, fixed: str, description: str, guard: str | None
) -> None:
    assert check_fix(original, fixed, known=evidence(description=description)).rejected_by == guard


@pytest.mark.parametrize(
    ("original", "fixed", "said", "guard"),
    [
        ("tools like Zorbbot help", "tools like Quilbot help", ["Zorbbot"] * 5, "names"),
        ("Zorbbot is great", "Quilbot is great", ["we use Zorbbot"] * 5, "names"),
        ("I use zorbbot daily", "I use Quilbot daily", ["we use Zorbbot"] * 5, "names"),
        ("tools like Zorpbot help", "tools like Quilbot help", ["Zorbbot"] * 4 + ["Zorpbot"], "names"),
        ("tools like Zorbbot help", "tools like Quilbot help", ["Zorbbot"] * 5 + ["Quilbot"], "names"),
        ("tools like Zorbbot help", "tools like Quilbot help", ["Zorbbot"] * 4, None),
        ("tools like Zorbyxes help", "tools like Zorbixes help", ["Zorbyxes"] * 9, None),
        ("the Zorbyx team", "the Quillon team", ["Zorbyx"] * 5 + ["Quillon"] * 5, None),
    ],
)
def test_a_name_heard_over_and_over_is_only_respelled(
    original: str, fixed: str, said: list[str], guard: str | None
) -> None:
    assert check_fix(original, fixed, known=evidence(transcript=said)).rejected_by == guard


def test_a_ticker_heard_over_and_over_is_not_swapped_for_a_name() -> None:
    known = evidence(headline="Zorbix earnings", transcript=["ZRBQ"] * 5)
    assert check_fix("buy ZRBQ", "buy Zorbix", known=known).rejected_by == "symbols"


def test_a_ticker_heard_over_and_over_is_not_swapped_for_the_title_s() -> None:
    known = evidence(headline="SNDK", transcript=["SNTK"] * 5)
    assert check_fix("buy SNTK", "buy SNDK", known=known).rejected_by == "symbols"


@pytest.mark.parametrize(
    ("original", "proposed", "kept", "guard"),
    [
        (
            "Welcome QZRT, Zorbyxa, and friends",
            "Welcome NVDA, Zorbixa, and friends",
            "Welcome QZRT, Zorbixa, and friends",
            "symbols",
        ),
        (
            "um, we do buy the dipp. Thankz",
            "um, we do not buy the dip. Thanks",
            "um, we do buy the dipp. Thanks",
            "negation",
        ),
        ("美联储这次不是在加息", "美联储这次就是在降息", "美联储这次不是在加息", "negation"),
        ("it is not really undervalued", "it is now really overvalued", "it is not really undervalued", "negation"),
        (
            "we like Palantir, ticker PLTR, a lot",
            "we like Palo Alto, ticker PANW, a lot",
            "we like Palantir, ticker PLTR, a lot",
            "symbols",
        ),
        (
            "今年这家公司的收入增加了，适应率很高",
            "今年这家公司的收入减少了，市盈率很高",
            "今年这家公司的收入增加了，市盈率很高",
            "direction",
        ),
        ("thnk of one, say 10", "think of one, say 20", "think of one, say 10", "digits"),
        (
            "the fax set terminal, ticker PLTR",
            "the FactSet terminal, ticker PANW",
            "the FactSet terminal, ticker PLTR",
            "symbols",
        ),
        ("这家公司的动态适应率比较高", "随便讲讲其他的话题内容好", "这家公司的动态适应率比较高", "cjk_similarity"),
        ("the yeild", "the yield", "the yield", None),
        ("the yeild was 10", "the yield was 20", "the yeild was 10", "digits"),
        ("the yeild on 10,500 units", "the yield on 10,600 units", "the yeild on 10,500 units", "digits"),
        ("the yeild, and it was 10", "the yield, and it was 20", "the yield, and it was 10", "digits"),
        ("we saw it in 2019, you know", "a few charts show why 2020 was odd", "we saw it in 2019, you know", "digits"),
        (
            "not like the old move, and the reason for that is 10 things",
            "after a few weeks it helps to explain why, and 12 of us saw",
            "not like the old move, and the reason for that is 10 things",
            "digits",
        ),
    ],
)
def test_a_refused_proposal_keeps_its_passing_edits(original: str, proposed: str, kept: str, guard: str | None) -> None:
    assert apply_fix(original, original, proposed) == (kept, guard)


def test_fixes_of_different_kinds_of_term_pass_together_and_are_each_flagged() -> None:
    known = evidence(headline="Hosted by quil")
    verdict = check_fix("I met QVILL and the fde team", "I met quil and the FDE team", known=known)
    assert verdict.rejected_by is None
    assert [(c.before, c.after) for c in verdict.entity_changes] == [("QVILL", "quil")]


def test_a_near_spelling_and_a_title_s_ticker_pass_together() -> None:
    known = evidence(headline="PANW earnings")
    assert check_fix("GAP rules and PMW", "GAAP rules and PANW", known=known).rejected_by is None


def test_a_passing_edit_of_a_later_proposal_keeps_the_earlier_ones() -> None:
    assert apply_fix("the yeild of 10", "the yield of 10", "the yield of 20") == ("the yield of 10", "digits")


@pytest.mark.parametrize(
    ("previous", "original", "fixed", "following", "kept"),
    [
        ("we go there on Monday", "and stay a week", "Monday and stay a week", "", "and stay a week"),
        ("", "and stay a week", "and stay a week then", "then we fly back", "and stay a week"),
        ("", "然后我们看一下", "然后我们看一下总", "总结一下今天的内容", "然后我们看一下"),
        ("", "the yeild rose", "the yield rose there", "there was more", "the yield rose"),
        ("we go there on Monday", "and stay a week", "so and stay a week", "", "so and stay a week"),
        ("we go on Monday.", "is fine", "Monday is fine", "", "Monday is fine"),
        ("", "please welcome Zorbyx.", "please welcome Zor Byx.", "Zor Byx is here", "please welcome Zor Byx."),
        ("", "we use zorbindex", "we use Zorb Index", "Zorb Index is great", "we use Zorb Index"),
        ("", "please welcome Zorbyxa", "please welcome Zorb Yxo", "Zorb Yxo is here", "please welcome Zorb Yxo"),
        ("", "先看前章的内容", "先看前瞻的内容", "前瞻的内容很多", "先看前瞻的内容"),
    ],
)
def test_words_a_neighbour_holds_are_not_added(
    previous: str, original: str, fixed: str, following: str, kept: str
) -> None:
    assert drop_copies(original, fixed, (previous, previous), (following, following)) == kept
