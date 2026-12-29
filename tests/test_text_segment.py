import time
from collections.abc import Sequence
from dataclasses import replace

import pytest

from anyverbatim.contract import Word
from anyverbatim.text import segment as seg
from anyverbatim.text.segment import Token


def chunk_level(text: str, language: str, *, seconds: float | None = None) -> list[str]:
    tokens = seg.pseudo_tokens(text, 0.0, seconds if seconds is not None else len(text) * 0.1, language=language)
    return [sentence.text for sentence in seg.segment_tokens(tokens, language)]


def timed(pieces: Sequence[str], *, step: float = 0.3, gaps: dict[int, float] | None = None) -> list[Token]:
    """One token per piece, each `step` long, with extra silence after the pieces named in `gaps`."""
    tokens: list[Token] = []
    clock = 0.0
    for index, piece in enumerate(pieces):
        tokens.append(Token(piece, clock, clock + step))
        clock += step + (gaps or {}).get(index, 0.0)
    return tokens


def test_zh_splits_at_terminators_and_keeps_them() -> None:
    text = "今天我们来聊聊财报。营收增长了百分之五十！你怎么看？我觉得不错；但是估值很高……所以要小心。"
    assert chunk_level(text, "zh") == [
        "今天我们来聊聊财报。",
        "营收增长了百分之五十！",
        "你怎么看？",
        "我觉得不错；",
        "但是估值很高……",
        "所以要小心。",
    ]


def test_zh_closing_quotes_stay_with_their_sentence() -> None:
    assert chunk_level("他说“我不去了。”然后就走了。", "zh") == ["他说“我不去了。”", "然后就走了。"]


def test_zh_without_punctuation_is_cut_at_pauses() -> None:
    pieces = list("今天我们聊聊财报") + list("营收增长很快") + list("估值也不低")
    tokens = timed(pieces, gaps={7: 0.7, 13: 0.9})
    sentences = seg.segment_tokens(tokens, "zh")
    assert [s.text for s in sentences] == ["今天我们聊聊财报", "营收增长很快", "估值也不低"]
    assert [round(s.start, 1) for s in sentences] == [0.0, 3.1, 5.8]


def test_zh_without_punctuation_or_pauses_is_cut_near_forty_characters() -> None:
    text = "营收增长很快" * 20
    parts = chunk_level(text, "zh")
    assert "".join(parts) == text
    assert all(30 <= len(part) <= 50 for part in parts[:-1]), [len(part) for part in parts]


def test_a_short_pause_does_not_split_punctuated_text() -> None:
    tokens = timed(["我们", "聊聊", "财报", "，", "然后", "看", "估值", "。"], gaps={2: 0.9})
    assert [s.text for s in seg.segment_tokens(tokens, "zh")] == ["我们聊聊财报，然后看估值。"]


ZH_FILLER = "简短的句子。" * 10
EN_FILLER = "Short one. " * 5


def test_overlong_zh_sentence_splits_at_the_comma_nearest_the_middle() -> None:
    first, middle, last = "甲" * 30, "乙" * 70, "丙" * 40
    parts = chunk_level(f"{ZH_FILLER}{first}，{middle}，{last}。", "zh")
    assert parts[-2:] == [f"{first}，{middle}，", f"{last}。"]


def test_overlong_zh_sentence_picks_the_comma_closest_to_the_centre() -> None:
    parts = chunk_level(f"{ZH_FILLER}{'甲' * 20}，{'乙' * 60}，{'丙' * 62}。", "zh")
    assert parts[-2:] == ["甲" * 20 + "，" + "乙" * 60 + "，", "丙" * 62 + "。"]


def test_a_zh_sentence_of_exactly_the_limit_is_left_alone() -> None:
    parts = chunk_level(f"{ZH_FILLER}{'甲' * 59}，{'乙' * 61}。", "zh")
    assert parts[-1] == "甲" * 59 + "，" + "乙" * 61 + "。"


def test_en_splits_at_terminator_space_capital_or_digit() -> None:
    assert chunk_level("It rose. Then it fell! Why? 3 reasons follow.", "en") == [
        "It rose.",
        "Then it fell!",
        "Why?",
        "3 reasons follow.",
    ]


def test_en_a_period_before_a_lowercase_word_splits() -> None:
    parts = chunk_level("It rose. and then fell. why? because.", "en")
    assert parts == ["It rose.", "and then fell.", "why?", "because."]


def test_en_an_ellipsis_before_a_lowercase_word_is_a_pause_not_a_break() -> None:
    assert chunk_level("So... we went. And… then it ended.", "en") == ["So... we went.", "And… then it ended."]


def test_en_abbreviations_do_not_end_sentences() -> None:
    text = "Dr. Smith met Mr. Jones in the U.S. last week. Prof. Lee agreed, e.g. Mr. Kim did."
    assert chunk_level(text, "en") == [
        "Dr. Smith met Mr. Jones in the U.S. last week.",
        "Prof. Lee agreed, e.g. Mr. Kim did.",
    ]


def test_en_abbreviations_hold_before_a_lowercase_word_too() -> None:
    text = "Apples, pears, etc. are cheap, i.e. not costly, vs. last year at Acme Inc. and Acme Co. too."
    assert chunk_level(text, "en") == [text]


def test_en_a_lone_capital_or_ticker_before_a_capital_ends_the_sentence() -> None:
    assert chunk_level("They chose plan B. Then it worked. Buy AAPL. Sell it later.", "en") == [
        "They chose plan B.",
        "Then it worked.",
        "Buy AAPL.",
        "Sell it later.",
    ]


def test_en_never_splits_inside_a_number_or_a_dotted_ticker() -> None:
    text = "BRK.B rose 2.5% to $1,234.50 on Tuesday. AAPL fell 3. Then it recovered."
    assert chunk_level(text, "en") == [
        "BRK.B rose 2.5% to $1,234.50 on Tuesday.",
        "AAPL fell 3.",
        "Then it recovered.",
    ]


def test_en_no_before_a_number_is_an_abbreviation_but_no_alone_is_a_sentence_end() -> None:
    assert chunk_level("It is No. 5 on the list.", "en") == ["It is No. 5 on the list."]
    assert chunk_level("I said no. Then he left.", "en") == ["I said no.", "Then he left."]


def test_en_closing_quote_and_bracket_stay_with_the_sentence() -> None:
    assert chunk_level('He said "go." Then (quietly) left. Okay (really). Fine.', "en") == [
        'He said "go."',
        "Then (quietly) left.",
        "Okay (really).",
        "Fine.",
    ]


@pytest.mark.parametrize(
    "ending",
    [
        "It rose.",
        "Why?",
        "Stop!",
        "Really?!",
        'He said "go."',
        "Okay (really).",
        "Plan B.",
        "Buy AAPL.",
        "I said no.",
        "It rose...",
        "It rose…",
        "It rose,",
        "It rose",
        "Ask Dr.",
        "Apples, etc.",
        "That is, i.e.",
        "We flew to the U.S.",
        "Prof. Lee agreed, e.g.",
    ],
)
def test_closes_sentence_agrees_with_where_the_cutter_cuts_before_a_lowercase_word(ending: str) -> None:
    cut = chunk_level(f"{ending} and then it went on.", "en") == [ending, "and then it went on."]
    assert seg.closes_sentence(ending) is cut
    assert seg.closes_sentence(f"{ending}  ") is cut


@pytest.mark.parametrize(
    ("text", "ends"),
    [("Yeah.", True), ('"Really?"', True), ("so...", True), ("对。", True), ("多少？ ", True), ("Dr.", False),
     ("U.S.", False), ("example.com", False), ("对，", False), ("一", False), ("", False)],
)  # fmt: skip
def test_ends_sentence_reads_marks_of_either_language(text: str, ends: bool) -> None:
    assert seg.ends_sentence(text) is ends


def test_closes_sentence_is_false_without_any_text() -> None:
    assert not seg.closes_sentence("")
    assert not seg.closes_sentence("   ")


def test_en_unpunctuated_text_is_cut_near_twenty_words() -> None:
    text = " ".join(f"word{n}" for n in range(70))
    parts = chunk_level(text, "en")
    assert " ".join(parts) == text
    assert all(15 <= len(part.split()) <= 25 for part in parts[:-1]), [len(p.split()) for p in parts]


def test_en_unpunctuated_text_is_cut_at_pauses_first() -> None:
    words = [f" w{n}" for n in range(12)]
    sentences = seg.segment_tokens(timed(words, gaps={4: 0.8}), "en")
    assert [s.text for s in sentences] == ["w0 w1 w2 w3 w4", "w5 w6 w7 w8 w9 w10 w11"]


def test_overlong_en_sentence_splits_at_the_comma_nearest_the_middle() -> None:
    left = " ".join(f"A{n}" for n in range(10)) + ","
    right = " ".join(f"b{n}" for n in range(35)) + ","
    tail = " ".join(f"c{n}" for n in range(30)) + "."
    parts = chunk_level(f"{EN_FILLER}{left} {right} {tail}", "en")
    assert parts[-2:] == [f"{left} {right}", tail]


def test_overlong_sentence_without_a_comma_is_cut_in_its_middle() -> None:
    words = [f"W{n}" for n in range(90)]
    words[44] += ":"
    parts = chunk_level(EN_FILLER + " ".join(words) + ".", "en")
    long_parts = parts[5:]
    assert len(long_parts) == 2
    assert len(long_parts[0].split()) == 45


def test_a_bare_terminator_after_a_pause_joins_the_sentence_before_it() -> None:
    pieces = ["很"] * 90 + ["。"]
    sentences = seg.segment_tokens(timed(pieces, gaps={89: 0.9}), "zh")
    assert [s.text for s in sentences] == ["很" * 40, "很" * 50 + "。"]


def test_empty_input_has_no_sentences() -> None:
    assert seg.segment_tokens([], "en") == []
    assert seg.segment_tokens(timed([" ", ""]), "zh") == []


def test_sentence_times_come_from_its_tokens() -> None:
    (sentence,) = seg.segment_tokens(
        [Token(" Hello", 1.0, 1.4), Token(" there.", 1.5, 2.2)],
        "en",
    )
    assert (sentence.start, sentence.end, sentence.text) == (1.0, 2.2, "Hello there.")


def test_span_of_finds_the_characters_of_one_origin() -> None:
    tokens = [Token(" Hello", 0, 1, origin=0), Token(" there", 1, 2, origin=0), Token(" friend.", 2, 3, origin=1)]
    (sentence,) = seg.segment_tokens(tokens, "en")
    assert sentence.text == "Hello there friend."
    assert sentence.span_of(0) == (0, 11)
    assert sentence.span_of(1) == (12, 19)
    assert sentence.span_of(7) is None


def test_pseudo_token_times_are_proportional_to_characters() -> None:
    tokens = seg.pseudo_tokens("ab cdef", 10.0, 16.0, language="en")
    assert [t.text for t in tokens] == ["ab", " cdef"]
    assert [(t.start, t.end) for t in tokens] == [(10.0, 12.0), (12.0, 16.0)]
    assert not any(t.timed for t in tokens)


def test_zh_pseudo_tokens_keep_latin_words_and_numbers_whole() -> None:
    texts = [t.text for t in seg.pseudo_tokens("买NVDA涨了3.5%。", 0, 8, language="zh")]
    assert texts == ["买", "NVDA", "涨", "了", "3.5", "%", "。"]


def test_zh_tagged_text_without_cjk_uses_the_english_rules() -> None:
    assert chunk_level("It rose. Then it fell.", "zh") == ["It rose.", "Then it fell."]
    assert seg.is_punctuated("It rose. Then it fell.", "zh")
    assert not seg.is_punctuated(" ".join(["word"] * 80), "zh")
    assert not seg.uses_zh_rules("It rose.", "zh")
    assert seg.uses_zh_rules("它涨了。", "zh-Hans")


class _Budget:
    """Fails a call that runs away instead of letting the test hang: a deterministic stand-in for a timeout."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def spend(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise AssertionError("segmentation did not terminate within its call budget")


def budgeted_units(monkeypatch: pytest.MonkeyPatch, limit: int = 10_000) -> None:
    budget = _Budget(limit)
    real = seg._Cutter.units

    def units(self: seg._Cutter, a: int, b: int) -> int:
        budget.spend()
        return real(self, a, b)

    monkeypatch.setattr(seg._Cutter, "units", units)


def test_a_zh_token_longer_than_the_unit_cap_becomes_its_own_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    budgeted_units(monkeypatch)
    giant = "甲" * 60
    assert [s.text for s in seg.segment_tokens([Token(giant, 0, 1)], "zh")] == [giant]
    after = [Token(t.text, t.start + 4.0, t.end + 4.0) for t in timed(list("丙" * 10))]
    tokens = [*timed(list("乙" * 10)), Token(giant, 3.0, 4.0), *after]
    texts = [s.text for s in seg.segment_tokens(tokens, "zh")]
    assert giant in texts
    assert "".join(texts) == "乙" * 10 + giant + "丙" * 10


def test_an_en_token_holding_many_words_still_terminates(monkeypatch: pytest.MonkeyPatch) -> None:
    budgeted_units(monkeypatch)
    giant = " " + " ".join(["word"] * 80)
    tokens = [*timed([f" w{n}" for n in range(30)]), Token(giant, 9.0, 30.0), *timed([" tail"])]
    texts = [s.text for s in seg.segment_tokens(tokens, "en")]
    assert " ".join(texts) == " ".join([f"w{n}" for n in range(30)]) + giant + " tail"
    assert [s.text for s in seg.segment_tokens([Token(giant, 0, 1)], "en")] == [giant.strip()]


def test_punctuation_density() -> None:
    assert seg.is_punctuated("今天聊财报。" * 5, "zh")
    assert not seg.is_punctuated("今天聊财报" * 40, "zh")
    assert seg.is_punctuated("It rose. Then it fell.", "en")
    assert not seg.is_punctuated(" ".join(["word"] * 80), "en")
    assert seg.is_punctuated(("word " * 39).strip() + ".", "en")


def spans(sentences: Sequence[tuple[float, float]]) -> tuple[list[float], list[float]]:
    return [s for s, _ in sentences], [e for _, e in sentences]


def test_paragraph_breaks_at_a_two_second_pause() -> None:
    starts, ends = spans([(0, 1), (1.5, 2.5), (4.5, 5), (5.2, 6)])
    assert seg.split_paragraphs(starts, ends, [None] * 4) == [(0, 1), (2, 3)]


def test_paragraph_pause_threshold_is_inclusive() -> None:
    assert seg.split_paragraphs([0, 3.0], [1.0, 4.0], [None, None]) == [(0, 0), (1, 1)]
    assert seg.split_paragraphs([0, 2.9], [1.0, 4.0], [None, None]) == [(0, 1)]


def test_paragraph_breaks_after_six_sentences() -> None:
    starts = [float(n) for n in range(13)]
    ends = [n + 0.5 for n in starts]
    assert seg.split_paragraphs(starts, ends, [None] * 13) == [(0, 5), (6, 11), (12, 12)]


def test_paragraph_breaks_after_ninety_seconds() -> None:
    starts = [0.0, 40.0, 80.0, 95.0, 100.0]
    ends = [39.0, 79.0, 94.0, 99.0, 104.0]
    assert seg.split_paragraphs(starts, ends, [None] * 5) == [(0, 2), (3, 4)]


def test_paragraph_never_crosses_a_chapter() -> None:
    starts = [0.0, 1.0, 2.0, 3.0]
    ends = [0.5, 1.5, 2.5, 3.5]
    assert seg.split_paragraphs(starts, ends, [0, 0, 1, 1]) == [(0, 1), (2, 3)]


def test_no_sentences_means_no_paragraphs() -> None:
    assert seg.split_paragraphs([], [], []) == []


def test_chapter_indexes_use_the_last_chapter_that_has_begun() -> None:
    assert seg.chapter_indexes([0.0, 49.9, 50.0, 120.0], [0.0, 50.0, 100.0]) == [0, 0, 1, 2]
    assert seg.chapter_indexes([1.0, 9.0], [5.0, 20.0]) == [0, 0]


def test_a_long_unpunctuated_stretch_inside_punctuated_text_is_cut_too() -> None:
    stretch = " ".join(f"Word{n}" for n in range(60))
    parts = chunk_level(f"{EN_FILLER}{stretch}. Then it ended.", "en")
    assert parts[:5] == ["Short one."] * 5
    assert parts[-1] == "Then it ended."
    assert all(len(part.split()) <= 25 for part in parts[5:-1] + parts[-2:-1])
    assert len(parts) > 8


def test_a_stray_period_before_a_lowercase_word_does_not_hide_an_unpunctuated_stretch() -> None:
    stretch = "hello everyone see example.com today. " + " ".join(f"word{n}" for n in range(60))
    parts = chunk_level(f"{EN_FILLER}{stretch}", "en")
    assert all(len(part.split()) <= 25 for part in parts[5:])


def pieces_of(parts: Sequence[str], *, step: float = 0.5, first: float = 10.0) -> list[Word]:
    return [Word(text=part, start=first + i * step, end=first + (i + 1) * step) for i, part in enumerate(parts)]


def align(text: str, parts: Sequence[str], language: str) -> tuple[list[Token], bool]:
    words = pieces_of(parts)
    return seg.aligned_tokens(text, words, 9.0, 10.0 + len(words), language=language)


def timing(tokens: Sequence[Token]) -> list[tuple[str, bool]]:
    return [(token.text, token.timed) for token in tokens]


def test_zh_a_ticker_split_into_pieces_is_one_timed_token() -> None:
    text = "好，那我们看一下XLP的位置。"
    tokens, complete = align(text, ["好，", "那", "我们", "看一下", "X", "LP", "的", "位", "置。"], "zh")
    assert complete
    assert timing(tokens) == [
        ("好，", True),
        ("那", True),
        ("我们", True),
        ("看一下", True),
        ("XLP", True),
        ("的", True),
        ("位", True),
        ("置。", True),
    ]
    ticker = tokens[4]
    assert (ticker.start, ticker.end) == (12.0, 13.0)


def test_zh_a_name_split_into_three_pieces_is_one_timed_token() -> None:
    tokens, complete = align("他说Ryno很强", ["他", "说", "R", "y", "no", "很", "强"], "zh")
    assert complete
    assert timing(tokens) == [("他", True), ("说", True), ("Ryno", True), ("很", True), ("强", True)]
    assert (tokens[2].start, tokens[2].end) == (11.0, 12.5)


def test_zh_a_decimal_split_around_its_point_is_one_timed_token() -> None:
    tokens, complete = align("成交171.6万手", ["成", "交", "17", "1.", "6", "万", "手"], "zh")
    assert complete
    assert timing(tokens) == [("成", True), ("交", True), ("171.6", True), ("万", True), ("手", True)]
    assert (tokens[2].start, tokens[2].end) == (11.0, 12.5)


def test_zh_a_ticker_never_absorbs_the_characters_next_to_it() -> None:
    tokens, complete = align("QQQ的走势", ["QQ", "Q", "的", "走", "势"], "zh")
    assert complete
    assert timing(tokens) == [("QQQ", True), ("的", True), ("走", True), ("势", True)]


def test_zh_pieces_keep_the_lowest_confidence() -> None:
    words = [Word(text="X", start=1.0, end=1.5, conf=0.9), Word(text="LP", start=1.5, end=2.0, conf=0.4)]
    (token,), complete = seg.aligned_tokens("XLP", words, 0.0, 3.0, language="zh")
    assert complete
    assert token.conf == 0.4


def test_en_pieces_of_one_word_join_across_the_text_gap_the_engine_ignored() -> None:
    tokens, complete = align("ETF SOXX", ["ETF", " SO", "XX"], "en")
    assert complete
    assert timing(tokens) == [("ETF", True), (" SOXX", True)]
    assert (tokens[1].start, tokens[1].end) == (10.5, 11.5)


def test_a_word_is_not_matched_across_a_space_between_latin_characters() -> None:
    tokens, complete = align("SO XX rose", ["SOXX", " rose"], "en")
    assert not complete
    assert timing(tokens) == [("SO", False), (" XX", False), (" rose", True)]


@pytest.mark.parametrize(
    ("language", "text", "parts", "spaced"),
    [
        ("en", "AT & T", [" AT&T"], "AT & T"),
        ("en", "S & P", [" S&P"], "S & P"),
        ("zh", "标S & P数", ["标", "S&P", "数"], "S & P"),
        ("en", "the U. S.", [" the", " U.S."], "U. S."),
        ("en", "a 50 / 50", [" a", " 50/50"], "50 / 50"),
        ("en", "at 10 : 30", [" at", " 10:30"], "10 : 30"),
        ("zh", "成1, 500手", ["成", "1,500", "手"], "1, 500"),
        ("en", "AT&T", ["A", "T&T"], "AT&T"),
        ("en", "buy AT&T now", ["buy", "A", "T&T", "now"], "AT&T"),
    ],
)
def test_a_word_with_punctuation_between_its_runs_matches_spaced_text(
    language: str, text: str, parts: list[str], spaced: str
) -> None:
    tokens, complete = align(text, parts, language)
    assert complete
    assert all(token.timed for token in tokens)
    assert spaced in [token.text.strip() for token in tokens]


def test_a_word_that_reaches_into_the_next_text_run_leaves_both_runs_untimed() -> None:
    tokens, complete = align("买XLP QQQ吧", ["买", "XL", "PQ", "QQ", "吧"], "zh")
    assert not complete
    assert timing(tokens) == [("买", True), ("XLP", False), (" QQQ", False), ("吧", True)]
    tokens, complete = align("ETF SOXX", [" ETFS", "OXX"], "en")
    assert not complete
    assert [timed for _, timed in timing(tokens)] == [False] * len(tokens)


def test_en_whole_words_keep_their_own_tokens_and_times() -> None:
    parts = [" Hello", " there,", " big", " world."]
    tokens, complete = align("Hello there, big world.", parts, "en")
    assert complete
    assert timing(tokens) == [("Hello", True), (" there,", True), (" big", True), (" world.", True)]
    assert [token.start for token in tokens] == [10.0, 10.5, 11.0, 11.5]


def test_en_a_contraction_matches_whole_or_in_two_pieces() -> None:
    expected = [("I", True), (" can't", True), (" go.", True)]
    whole, complete = align("I can't go.", [" I", " can't", " go."], "en")
    assert complete
    assert timing(whole) == expected
    split, complete = align("I can't go.", [" I", " can", "'t", " go."], "en")
    assert complete
    assert timing(split) == expected
    assert (split[1].start, split[1].end) == (10.5, 11.5)


def test_en_a_thousands_number_in_one_word_or_in_pieces_matches() -> None:
    whole, complete = align("It costs 1,500 dollars.", [" It", " costs", " 1,500", " dollars."], "en")
    assert complete
    assert timing(whole)[2] == (" 1,500", True)
    split, complete = align("It costs 1,500 dollars.", [" It", " costs", " 1", ",", "500", " dollars."], "en")
    assert complete
    assert timing(split)[2] == (" 1,500", True)
    assert (split[2].start, split[2].end) == (11.0, 12.5)


def test_en_dotted_abbreviations_match_as_one_word() -> None:
    tokens, complete = align("The U.S. economy grew.", [" The", " U.S.", " economy", " grew."], "en")
    assert complete
    assert timing(tokens) == [("The", True), (" U.S.", True), (" economy", True), (" grew.", True)]


def test_a_sentence_end_between_pieces_does_not_join_them() -> None:
    tokens, complete = align("It ended. Next began.", [" It", " ended", ".", " Next", " began."], "en")
    assert complete
    assert timing(tokens) == [("It", True), (" ended.", True), (" Next", True), (" began.", True)]


def test_a_misheard_word_stays_untimed_and_leaves_its_neighbours_alone() -> None:
    tokens, complete = align("I saw Ryno today", [" I", " saw", " Rhino", " today"], "en")
    assert not complete
    assert timing(tokens) == [("I", True), (" saw", True), (" Ryno", False), (" today", True)]
    assert [(token.start, token.end) for token in tokens if token.timed] == [(10.0, 10.5), (10.5, 11.0), (11.5, 12.0)]
    # The untimed word is spread over the gap between the timed words around it.
    assert (tokens[2].start, tokens[2].end) == (11.0, 11.5)


def test_zh_a_misheard_name_does_not_take_characters_from_its_neighbours() -> None:
    tokens, complete = align("他说Ryno很强", ["他", "说", "Rhino", "很", "强"], "zh")
    assert not complete
    assert timing(tokens) == [("他", True), ("说", True), ("Ryno", False), ("很", True), ("强", True)]


def test_repeated_letters_are_claimed_by_one_word_only() -> None:
    tokens, complete = align("QQQ QQQ", ["QQQ"], "en")
    assert not complete
    assert timing(tokens) == [("QQQ", True), (" QQQ", False)]


def test_a_run_is_timed_whole_or_not_at_all() -> None:
    tokens, complete = align("QQQ", ["QQ", "QQ"], "en")
    assert not complete
    assert timing(tokens) == [("QQQ", False)]
    # A correction that lengthened the run: the engine's "QQ" covers only part of "QQQ".
    tokens, complete = align("参考一QQQ的走势", ["参", "考", "一", "QQ", "的", "走", "势"], "zh")
    assert not complete
    assert timing(tokens) == [
        ("参", True),
        ("考", True),
        ("一", True),
        ("QQQ", False),
        ("的", True),
        ("走", True),
        ("势", True),
    ]
    tokens, complete = align("成交150万手", ["成", "交", "15", "万", "手"], "zh")
    assert not complete
    assert ("150", False) in timing(tokens)
    assert ("15", True) not in timing(tokens)


def test_a_word_cannot_take_the_start_of_the_next_run() -> None:
    tokens, complete = align("saw ab cd ok", ["abc", "xd"], "en")
    assert not complete
    assert not any(token.timed for token in tokens)
    assert "".join(token.text for token in tokens) == "saw ab cd ok"


def test_text_without_a_matching_word_is_not_timed() -> None:
    tokens, complete = align("今天看XLP", ["今", "天", "看"], "zh")
    assert not complete
    assert timing(tokens) == [("今", True), ("天", True), ("看", True), ("XLP", False)]


def _cpu_seconds_to_align(count: int) -> float:
    # Distinct words: repeated ones already make the diff of whole runs grow faster than the text.
    text = " ".join(f"word{i} x{i}y number{i}." for i in range(count))
    words = pieces_of([f" {piece}" for piece in text.split()], step=0.1)
    started = time.process_time()
    tokens, complete = seg.aligned_tokens(text, words, 0.0, 1e6, language="en")
    spent = time.process_time() - started
    assert complete
    assert all(token.timed for token in tokens)
    return spent


def test_alignment_of_a_long_text_stays_fast() -> None:
    # Four times the words cost about four times as much, and about sixteen if the diff turns quadratic. The ratio of
    # CPU times, best of five taken turn about, moves far less with load or a slower machine than the limit allows.
    rounds = [(_cpu_seconds_to_align(250), _cpu_seconds_to_align(1000)) for _ in range(5)]
    small, large = (min(times) for times in zip(*rounds, strict=True))
    assert large < 10 * small


def test_joined_pieces_never_end_before_they_start() -> None:
    words = [Word(text="X", start=5.0, end=6.0), Word(text="LP", start=4.0, end=4.5)]
    (token,), complete = seg.aligned_tokens("XLP", words, 0.0, 10.0, language="zh")
    assert complete
    assert (token.start, token.end) == (5.0, 6.0)


def test_unrelated_text_and_words_cost_no_character_diff() -> None:
    text = " ".join(f"{'abcdefghij'[i % 10]}{i}x" for i in range(6000))
    words = pieces_of([f" w{i}z" for i in range(6000)], step=0.01)
    started = time.perf_counter()
    tokens, complete = seg.aligned_tokens(text, words, 0.0, 1e6, language="en")
    assert not complete
    assert not any(token.timed for token in tokens)
    assert "".join(token.text for token in tokens) == text
    assert time.perf_counter() - started < 2.0


def test_word_spans_names_the_text_each_matched_word_lines_up_with() -> None:
    words = pieces_of(["成", "交", "17", "1.", "6", "万", "Rhino"])
    assert seg.word_spans("成交171.6万手", words) == {0: (0, 1), 1: (1, 2), 2: (2, 4), 3: (4, 5), 4: (6, 7), 5: (7, 8)}


@pytest.mark.parametrize(
    ("text", "parts", "language"),
    [
        ("好，那我们看一下XLP的位置。", ["好，", "那", "我们", "看一下", "X", "LP", "的", "位", "置。"], "zh"),
        ("成交171.6万手", ["成", "交", "17", "1.", "6", "万", "手"], "zh"),
        ("SO XX rose", ["SOXX", " rose"], "en"),
        ("买XLP QQQ吧", ["买", "XL", "PQ", "QQ", "吧"], "zh"),
        ("ETF SOXX", [" ETFS", "OXX"], "en"),
        ("I saw Ryno today", [" I", " saw", " Rhino", " today"], "en"),
        ("成1, 500手", ["成", "1,500", "手"], "zh"),
        ("It ended. Next began.", [" It", " ended", ".", " Next", " began."], "en"),
    ],
)
def test_word_spans_is_the_matching_aligned_tokens_times_by(text: str, parts: list[str], language: str) -> None:
    words = pieces_of(parts)
    spans = seg.word_spans(text, words)
    tokens, complete = align(text, parts, language)
    covered = {i for a, b in spans.values() for i in range(a, b)}
    assert complete == all(i in covered for i, char in enumerate(text) if char.isalnum())
    timed = "".join(token.text for token in tokens if token.timed)
    assert all(text[a:b] in timed for a, b in spans.values())
    assert {t.start for t in tokens if t.timed} <= {words[i].start for i in spans}


def spoken_by(pieces: Sequence[tuple[str, str | None]]) -> list[Token]:
    return [Token(piece, i * 0.3, i * 0.3 + 0.3, speaker=speaker) for i, (piece, speaker) in enumerate(pieces)]


def test_a_sentence_never_crosses_a_change_of_speaker() -> None:
    tokens = spoken_by([(" so", "S1"), (" we", "S1"), (" agree", "S2"), (" then.", "S2")])
    sentences = seg.segment_tokens(tokens, "en")
    assert [(s.text, s.speaker) for s in sentences] == [("so we", "S1"), ("agree then.", "S2")]


def test_bare_punctuation_belongs_to_the_speaker_before_it() -> None:
    tokens = spoken_by([("好", "S1"), ("的", "S1"), ("。", "S2"), ("我", "S2"), ("来", "S2"), ("。", "S2")])
    sentences = seg.segment_tokens(tokens, "zh")
    assert [(s.text, s.speaker) for s in sentences] == [("好的。", "S1"), ("我来。", "S2")]
    assert all(token.speaker == sentence.speaker for sentence in sentences for token in sentence.tokens)


def test_leading_bare_punctuation_takes_the_first_speaker() -> None:
    tokens = spoken_by([("“", None), ("好", "S2"), ("。", "S2")])
    (sentence,) = seg.segment_tokens(tokens, "zh")
    assert (sentence.text, sentence.speaker) == ("“好。", "S2")


def test_paragraphs_break_where_the_speaker_changes() -> None:
    starts, ends = spans([(0, 1), (1.1, 2), (2.1, 3), (3.1, 4)])
    assert seg.split_paragraphs(starts, ends, [None] * 4, speakers=["S1", "S1", "S2", "S1"]) == [
        (0, 1),
        (2, 2),
        (3, 3),
    ]
    assert seg.split_paragraphs(starts, ends, [None] * 4) == [(0, 3)]


def test_an_opening_mark_at_a_turn_start_goes_with_the_turn_it_opens() -> None:
    tokens = spoken_by([("好", "S1"), ("。", "S1"), ("“", "S1"), ("好", "S2"), ("的", "S2"), ("”", "S2")])
    sentences = seg.segment_tokens(tokens, "zh")
    assert [(s.text, s.speaker) for s in sentences] == [("好。", "S1"), ("“好的”", "S2")]


def test_a_sentence_never_crosses_a_change_of_token_language_and_each_run_has_its_own_rules() -> None:
    english = [Token(f" {w}", i * 0.3, i * 0.3 + 0.2) for i, w in enumerate(["we", "went", "home"])]
    mandarin = [Token(c, 1.0 + i * 0.1, 1.05 + i * 0.1, language="zh") for i, c in enumerate("我们回家了。")]
    sentences = seg.segment_tokens([*english, *mandarin, Token(" .", 2.0, 2.0)], "en")
    assert [(s.text, s.language) for s in sentences] == [("we went home", None), ("我们回家了。 .", "zh")]


def test_an_opening_mark_at_a_language_change_goes_with_the_run_it_opens() -> None:
    english = [Token(f" {w}", i * 0.3, i * 0.3 + 0.2) for i, w in enumerate(["we", "left."])]
    quoted = [Token(c, 1.0 + i * 0.1, 1.05 + i * 0.1, language="zh") for i, c in enumerate("“我们走吧。”")]
    english.append(Token(quoted[0].text, quoted[0].start, quoted[0].end))
    sentences = seg.segment_tokens([*english, *quoted[1:]], "en")
    assert [(s.text, s.language) for s in sentences] == [("we left.", None), ("“我们走吧。”", "zh")]


@pytest.mark.parametrize(
    ("language", "text", "parts", "whole"),
    [
        ("zh", "我们看好", ["我", "我们", "看好"], "我们"),
        ("en", "it's fine", [" it", " it's", " fine"], "it's"),
    ],
)
def test_a_restarted_word_leaves_the_text_to_the_word_that_spells_it(
    language: str, text: str, parts: list[str], whole: str
) -> None:
    tokens, _ = align(text, parts, language)
    assert (whole, True) in [(word.strip(), timed) for word, timed in timing(tokens)]


def test_bare_punctuation_keeps_the_side_of_a_doubted_word_it_belongs_to() -> None:
    texts = ('"', "Yes", ".", " (", "eins", ")", " Right", ".")
    tokens = [Token(text=text, start=index, end=index + 1) for index, text in enumerate(texts)]

    marked = seg.mark_doubted(tokens, lambda moment: 4 <= moment < 5)

    assert [token.text for token in marked if token.doubted] == [" (", "eins", ")"]


@pytest.mark.parametrize(
    ("texts", "doubted"),
    [
        pytest.param(("预", "算", "25", "万。"), ["25", "万。"], id="digits and their scale"),
        pytest.param(("预", "算", "二", "十", "五", "万"), ["二", "十", "五", "万"], id="numerals"),
        pytest.param((" about", " 2.5", " million", " users"), [" 2.5", " million"], id="a spaced scale word"),
        pytest.param(tuple("增长百分之二十五左"), list("百分之二十五"), id="a Mandarin percentage"),
        pytest.param(
            (" about", " twenty", " five", " million", " users"), [" twenty", " five", " million"], id="words"
        ),
        pytest.param(
            (" grew", " two", " point", " five", " percent"), [" two", " point", " five", " percent"], id="point"
        ),
        pytest.param(("共", "25，", "万", "一"), ["万", "一"], id="punctuation ends a figure"),
        pytest.param((" in", " 2025", " 30", " came"), [" 30"], id="two figures"),
    ],
)
def test_a_label_takes_a_whole_figure(texts: tuple[str, ...], doubted: list[str]) -> None:
    tokens = [Token(text=text, start=index, end=index + 1) for index, text in enumerate(texts)]
    last = max(index for index, text in enumerate(texts) if text == doubted[-1])

    marked = seg.mark_doubted(tokens, lambda moment: last <= moment < last + 1)

    assert [token.text for token in marked if token.doubted] == doubted


@pytest.mark.parametrize(
    ("language", "texts", "doubted", "expected"),
    [
        pytest.param("zh", (*"预算批准了", "吗?"), {"吗?"}, [("预算批准了吗?", False)], id="a question's last word"),
        pytest.param(
            "zh", (*"收入是两百多", "万。"), {"万。"}, [("收入是两百多万。", False)], id="an amount's last word"
        ),
        pytest.param(
            "en",
            ("It", " really", " costs", " two", " million."),
            {" million."},
            [("It really costs two million.", False)],
            id="English",
        ),
        pytest.param(
            "zh", (*"好我们开始", "吧。"), {*"我们开始", "吧。"}, [("好我们开始吧。", True)], id="a first word"
        ),
        pytest.param(
            "zh", tuple("我们讨论这个감"), {"감"}, [("我们讨论这个", False), ("감", True)], id="another script"
        ),
        pytest.param(
            "zh",
            tuple("好我们今天讨论明年的预算"),
            set("我们"),
            [("好", False), ("我们", True), ("今天讨论明年的预算", False)],
            id="mostly plain past a labelled second word",
        ),
        pytest.param(
            "zh",
            ("Thank", " you.", *"我们继续讨论。"),
            {"Thank", " you."},
            [("Thank you.", True), ("我们继续讨论。", False)],
            id="a sentence of its own first",
        ),
        pytest.param(
            "zh",
            (*"我们继续讨论", ".", " Thank", " you."),
            {" Thank", " you."},
            [("我们继续讨论.", False), ("Thank you.", True)],
            id="a sentence of its own last",
        ),
        pytest.param(
            "zh",
            ("Das", " ist", " wirklich", " sehr", " gut", ".", *"他们签了合同", "吗?"),
            {"Das", " ist", " wirklich", " sehr", " gut", ".", "吗?"},
            [("Das ist wirklich sehr gut.", True), ("他们签了合同吗?", False)],
            id="a last word after a longer labelled sentence",
        ),
        pytest.param(
            "zh",
            tuple("我们讨论这个问题"),
            set("这个问题"),
            [("我们讨论", False), ("这个问题", True)],
            id="longer",
        ),
    ],
)
def test_a_word_or_two_at_the_edge_of_a_sentence_takes_the_label_of_the_words_beside_it(
    language: str, texts: tuple[str, ...], doubted: set[str], expected: list[tuple[str, bool]]
) -> None:
    tokens = [Token(text=text, start=i, end=i + 0.5, doubted=text in doubted) for i, text in enumerate(texts)]

    assert [(s.text, s.doubted) for s in seg.segment_tokens(tokens, language)] == expected


@pytest.mark.parametrize("foreign", ["감사합니까?", "はい。", "Спасибо!"])
def test_a_script_the_units_do_not_count_keeps_its_speaker(foreign: str) -> None:
    texts = ("我们讨论", "。", foreign, "继续", "。")
    speakers = ("S1", "S1", "S2", "S1", "S1")
    tokens = [replace(token, speaker=speaker) for token, speaker in zip(timed(list(texts)), speakers, strict=True)]

    assert [(s.speaker, s.text) for s in seg.segment_tokens(tokens, "zh")] == [
        ("S1", "我们讨论。"),
        ("S2", foreign),
        ("S1", "继续。"),
    ]


@pytest.mark.parametrize("foreign", ["감사합니까?", "はい。", "Спасибо!"])
def test_a_script_the_units_do_not_count_is_still_a_sentence(foreign: str) -> None:
    tokens = timed(["我们讨论", "。", foreign, "继续", "。"])

    assert [sentence.text for sentence in seg.segment_tokens(tokens, "zh")] == ["我们讨论。", foreign, "继续。"]
