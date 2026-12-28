import struct

import pytest

from anyverbatim.contract.models import Word
from anyverbatim.diarize import attribution
from anyverbatim.diarize.attribution import Span, assign, speech_seconds
from anyverbatim.diarize.protocol import Diarization
from anyverbatim.text.numbers import continues_number

FRAME_S = 0.01
CHANNELS = 8
LAG = attribution.WHISPER_LAG_S


def diarization(seconds: float, *active: tuple[int, float, float, float]) -> Diarization:
    """Channels `(channel, start, end, probability)`; every other frame and channel is 0."""
    frames = round(seconds / FRAME_S)
    values = [0.0] * (frames * CHANNELS)
    for channel, start, end, p in active:
        for frame in range(round(start / FRAME_S), round(end / FRAME_S)):
            values[frame * CHANNELS + channel] = p
    data = struct.pack(f"<{len(values)}e", *values)
    return Diarization(turns=(), threshold=0.5, frame_s=FRAME_S, frames=frames, channels=CHANNELS, probs=data)


def words(*spans: tuple[float, float]) -> list[Word]:
    return [Word(text=f"w{i}", start=start, end=end) for i, (start, end) in enumerate(spans)]


def test_a_clean_change_splits_words_and_numbers_by_first_appearance() -> None:
    # Channel 3 speaks first, so it becomes S1 whatever its channel number.
    d = diarization(4, (3, 0, 2, 0.9), (1, 2, 4, 0.9))
    result = assign(words((0.2, 0.6), (0.8, 1.6), (2.2, 2.8), (3.0, 3.6)), d)
    assert result.speakers == ("S1", "S1", "S2", "S2")
    assert result.overlaps == ()


def test_a_word_straddling_a_change_goes_to_the_speaker_covering_more_of_it() -> None:
    d = diarization(4, (0, 0, 2, 0.9), (1, 2, 4, 0.9))
    result = assign(words((0.5, 1.5), (1.7, 2.1), (2.5, 3.5)), d, smoothing=False)
    assert result.speakers == ("S1", "S1", "S2")
    assert result.overlaps == ()


def test_the_larger_summed_probability_wins_among_active_channels() -> None:
    d = diarization(2, (0, 0, 1, 0.6), (1, 0, 1, 0.95))
    assert assign(words((0.2, 0.8)), d).speakers == ("S1",)
    assert assign(words((0.2, 0.8)), d).overlaps == (Span(0.2, 0.8),)
    assert assign(words((0.2, 0.8)), d).overlapped == (True,)


def test_a_word_in_a_short_gap_takes_the_nearest_speaker() -> None:
    d = diarization(6, (0, 0, 1, 0.9), (1, 2, 6, 0.9))
    # 1.7-1.9 sits 0.8 s after channel 0 ends and 0.1 s before channel 1 starts.
    result = assign(words((0.2, 0.8), (1.7, 1.9), (2.5, 3.5)), d, smoothing=False)
    assert result.speakers == ("S1", "S2", "S2")


def test_a_word_beyond_half_a_second_of_any_speaker_takes_the_previous_words_speaker() -> None:
    d = diarization(8, (0, 0, 1, 0.9), (1, 5, 8, 0.9))
    result = assign(words((0.2, 0.8), (2.5, 3.0), (5.5, 6.5)), d, smoothing=False)
    assert result.speakers == ("S1", "S1", "S2")


def test_leading_words_with_no_speaker_nearby_take_the_first_attributed_speaker() -> None:
    d = diarization(6, (2, 3, 6, 0.9))
    assert assign(words((0.2, 0.6), (3.5, 4.0)), d).speakers == ("S1", "S1")


def test_a_second_speaker_over_half_of_a_words_frames_flags_overlap() -> None:
    d = diarization(4, (0, 0, 4, 0.9), (1, 1.0, 1.5, 0.7), (1, 2.6, 2.8, 0.7))
    # Word 1 (1.0-1.6): channel 1 over 5 of its 6 tenths. Word 2 (2.5-3.0): only 2 of 5, so not overlapped.
    result = assign(words((0.2, 0.8), (1.0, 1.6), (1.6, 2.0), (2.5, 3.0)), d)
    assert result.speakers == ("S1", "S1", "S1", "S1")
    assert result.overlaps == (Span(1.0, 1.6),)


def test_consecutive_overlapped_words_merge_into_one_span() -> None:
    d = diarization(3, (0, 0, 3, 0.9), (1, 1.0, 2.0, 0.7))
    result = assign(words((0.2, 0.8), (1.0, 1.4), (1.4, 2.0), (2.2, 2.8)), d)
    assert result.overlaps == (Span(1.0, 2.0),)


def test_a_one_word_blip_is_smoothed_into_the_surrounding_speaker() -> None:
    d = diarization(4, (0, 0, 1.5, 0.9), (1, 1.5, 2.3, 0.9), (0, 2.3, 4, 0.9))
    spans = ((0.2, 0.6), (0.7, 1.2), (1.6, 2.2), (2.5, 3.0), (3.1, 3.6))
    assert assign(words(*spans), d, smoothing=False).speakers == ("S1", "S1", "S2", "S1", "S1")
    assert assign(words(*spans), d, smoothing=True).speakers == ("S1",) * 5


def test_a_short_multi_word_run_is_smoothed_but_a_long_one_is_kept() -> None:
    short = diarization(4, (0, 0, 1.5, 0.9), (1, 1.5, 1.9, 0.9), (0, 1.9, 4, 0.9))
    two_quick = words((0.2, 0.6), (0.7, 1.2), (1.55, 1.7), (1.7, 1.85), (2.5, 3.0), (3.1, 3.5))
    assert assign(two_quick, short).speakers == ("S1",) * 6
    long = diarization(5, (0, 0, 1.5, 0.9), (1, 1.5, 3.0, 0.9), (0, 3.0, 5, 0.9))
    two_slow = words((0.2, 0.6), (0.7, 1.2), (1.6, 2.2), (2.3, 2.9), (3.5, 4.0), (4.1, 4.5))
    assert assign(two_slow, long).speakers == ("S1", "S1", "S2", "S2", "S1", "S1")


def test_a_blip_next_to_a_one_word_neighbour_is_kept() -> None:
    # A single word is short by count, however long it lasts, so it cannot anchor smoothing.
    d = diarization(4, (0, 0, 1.5, 0.9), (1, 1.5, 1.9, 0.9), (0, 1.9, 4, 0.9))
    assert assign(words((0.2, 1.2), (1.55, 1.85), (2.5, 3.0), (3.1, 3.5)), d).speakers == ("S1", "S2", "S1", "S1")


def test_an_overlap_flagged_blip_is_kept() -> None:
    d = diarization(4, (0, 0, 4, 0.6), (1, 1.6, 2.2, 0.9))
    result = assign(words((0.2, 0.6), (0.7, 1.2), (1.6, 2.2), (2.5, 3.0)), d, smoothing=True)
    assert result.speakers == ("S1", "S1", "S2", "S1")
    assert result.overlaps == (Span(1.6, 2.2),)


def test_a_blip_between_two_different_speakers_is_kept() -> None:
    d = diarization(4, (0, 0, 1.5, 0.9), (1, 1.5, 2.3, 0.9), (2, 2.3, 4, 0.9))
    result = assign(words((0.2, 1.2), (1.6, 2.2), (2.5, 3.5)), d)
    assert result.speakers == ("S1", "S2", "S3")


@pytest.mark.parametrize("smoothing", [True, False])
def test_silence_gives_no_speaker(smoothing: bool) -> None:
    result = assign(words((0.2, 0.6), (1.0, 1.4)), diarization(2), smoothing=smoothing)
    assert result.speakers == (None, None)
    assert result.overlaps == ()


def test_no_words_gives_nothing() -> None:
    assert assign([], diarization(2, (0, 0, 2, 0.9))) == ((), (), ())


def test_words_past_the_stored_frames_take_the_previous_speaker() -> None:
    d = diarization(1, (0, 0, 1, 0.9))
    assert assign(words((0.2, 0.8), (3.0, 3.5)), d).speakers == ("S1", "S1")


def test_speech_seconds_sums_segments_in_first_appearance_order() -> None:
    totals = speech_seconds([(0.0, 2.0, "S1"), (2.0, 3.5, "S2"), (4.0, 5.0, "S1"), (5.0, 6.0, None)])
    assert list(totals) == ["S1", "S2"]
    assert totals == pytest.approx({"S1": 3.0, "S2": 1.5})


def test_a_clean_change_halfway_through_a_word_is_not_overlap() -> None:
    d = diarization(4, (0, 0, 2, 0.9), (1, 2, 4, 0.8))
    result = assign(words((0.5, 1.5), (1.75, 2.25), (2.5, 3.5)), d)
    assert result.overlaps == ()
    assert result.speakers == ("S1", "S1", "S2")


def test_overlap_counts_one_other_speaker_at_a_time() -> None:
    # Two others each share a third of the word with the chosen speaker; neither reaches half on its own.
    d = diarization(3, (0, 0, 3, 0.9), (1, 1.0, 1.2, 0.7), (2, 1.2, 1.4, 0.7))
    assert assign(words((0.2, 0.8), (1.0, 1.6), (2.0, 2.8)), d).overlaps == ()


def test_alternating_blips_never_turn_into_new_blips() -> None:
    d = diarization(6, (0, 0, 1.2, 0.9), (1, 1.2, 1.6, 0.9), (0, 1.6, 2.0, 0.9), (1, 2.0, 2.4, 0.9), (0, 2.4, 6, 0.9))
    spans = ((0.1, 0.5), (0.6, 1.1), (1.25, 1.55), (1.65, 1.95), (2.05, 2.35), (2.5, 3.5), (3.6, 4.5))
    raw = assign(words(*spans), d, smoothing=False).speakers
    assert raw == ("S1", "S1", "S2", "S1", "S2", "S1", "S1")
    # Each blip neighbours another blip, so none is moved rather than all being flipped.
    assert assign(words(*spans), d).speakers == raw


def test_a_second_smoothing_pass_changes_nothing() -> None:
    w = words(*((i * 0.4, i * 0.4 + 0.3) for i in range(12)))
    pattern = [0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0]
    once = attribution._smooth(w, list(pattern), [False] * 12)
    assert once != pattern
    assert attribution._smooth(w, once, [False] * 12) == once


def test_a_word_within_half_a_second_past_the_stored_frames_takes_the_nearest_speaker() -> None:
    d = diarization(1, (0, 0, 0.5, 0.9), (1, 0.5, 1.0, 0.9))
    result = assign(words((0.1, 0.4), (1.2, 1.3), (1.7, 1.8)), d)
    assert result.speakers == ("S1", "S2", "S2")


def test_frame_edges_do_not_pull_in_the_frame_before_a_word() -> None:
    assert attribution._frames(0.29, 0.35, diarization(4)) == range(29, 35)


def test_overlapped_words_far_apart_give_separate_spans() -> None:
    d = diarization(8, (0, 0, 8, 0.9), (1, 1.0, 1.5, 0.7), (1, 5.0, 5.5, 0.7))
    result = assign(words((1.0, 1.5), (5.0, 5.5)), d)
    assert result.overlaps == (Span(1.0, 1.5), Span(5.0, 5.5))


def test_a_word_stamped_early_goes_to_the_speaker_who_starts_right_after() -> None:
    d = diarization(4, (0, 0, 2, 0.9), (1, 2.1, 4, 0.9))
    spans = ((0.5, 1.0), (1.2, 1.6), (1.85, 2.05), (2.3, 2.8), (2.9, 3.4))
    assert assign(words(*spans), d, lag_s=LAG).speakers == ("S1", "S1", "S2", "S2", "S2")
    assert assign(words(*spans), d).speakers == ("S1", "S1", "S1", "S2", "S2")


def test_a_word_stays_with_a_speaker_who_is_still_talking_at_the_later_reading() -> None:
    d = diarization(4, (0, 0, 4, 0.6), (1, 2.1, 4, 0.9))
    result = assign(words((0.5, 1.0), (1.95, 2.25)), d, smoothing=False, lag_s=LAG)
    assert result.speakers == ("S1", "S1")


def test_a_word_whose_speaker_has_not_stopped_over_more_than_half_of_the_later_reading_is_kept() -> None:
    d = diarization(4, (0, 0, 2.0, 0.9), (1, 2.0, 4, 0.9))
    # Read later, at 1.9-2.3, channel 0 lasts a quarter of it; at 1.7-2.1 the word was mostly channel 0's.
    assert assign(words((0.5, 1.0), (1.7, 2.1)), d, smoothing=False, lag_s=LAG).speakers == ("S1", "S2")
    assert assign(words((0.5, 1.0), (1.5, 1.9)), d, smoothing=False, lag_s=LAG).speakers == ("S1", "S1")


def punctuated(*spans: tuple[str, float, float]) -> list[Word]:
    return [Word(text=text, start=start, end=end) for text, start, end in spans]


def ends(text: str) -> bool:
    return text.endswith((".", "?", "。", "？"))


@pytest.mark.parametrize("stranded", [1, 2])
def test_words_that_open_a_sentence_another_speaker_continues_move_to_that_speaker(stranded: int) -> None:
    spoken = punctuated(("多少？", 0, 0.5), *[("一", 0.5 + i * 0.2, 0.7 + i * 0.2) for i in range(stranded)],
                        ("千页。", 0.5 + stranded * 0.2, 1.5))  # fmt: skip
    before = ["S1", *["S1"] * stranded, "S2"]
    assert attribution.carry_over(spoken, before, ends, continues_number) == ["S1", *["S2"] * stranded, "S2"]


def test_a_chinese_number_is_not_split_between_two_speakers() -> None:
    spoken = punctuated(("多少", 0, 0.5), ("一", 0.5, 0.7), ("千多页", 0.7, 1.5))
    assert attribution.carry_over(spoken, ["S1", "S1", "S2"], ends, continues_number) == ["S1", "S2", "S2"]


@pytest.mark.parametrize(
    "number",
    [
        ("二", "十", "万块"),
        ("二", "十", "五", "万"),
        ("二十五", "万"),
        ("三", "百", "五", "十块"),
        ("一", "萬"),
        ("三", "十分钟"),
    ],
)
def test_a_chinese_number_of_several_words_moves_as_one(number: tuple[str, ...]) -> None:
    spoken = punctuated(("多少", 0, 0.5), *[(word, 0.5 + i * 0.2, 0.7 + i * 0.2) for i, word in enumerate(number)])
    before = ["S1", *["S1"] * (len(number) - 1), "S2"]
    assert attribution.carry_over(spoken, before, ends, continues_number) == ["S1", *["S2"] * len(number)]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # Two numbers, one from each speaker.
        (("三", "十"), ("五", "十")),
        # A word that opens with a unit's character and is no unit.
        (("二", "十", "五"), ("十", "分好")),
        (("三", "百"), ("百分之", "五十")),
        (("选", "三"), ("百", "分之百")),
        (("二", "十"), ("万一", "呢")),
        (("三",), ("千万别", "去")),
    ],
)
def test_a_number_is_not_given_to_a_speaker_who_does_not_continue_it(
    first: tuple[str, ...], second: tuple[str, ...]
) -> None:
    spoken = punctuated(*[(word, i * 0.2, (i + 1) * 0.2) for i, word in enumerate((*first, *second))])
    speakers = [*["S1"] * len(first), *["S2"] * len(second)]
    assert attribution.carry_over(spoken, speakers, ends, continues_number) == speakers


@pytest.mark.parametrize(
    ("spoken", "speakers"),
    [
        # A short answer of its own.
        ([("Ready?", 0, 0.5), ("Yeah.", 0.5, 0.8), ("Good", 0.8, 1.2)], ["S1", "S2", "S1"]),
        ([("好吗？", 0, 0.5), ("对。", 0.5, 0.8), ("那就好", 0.8, 1.2)], ["S1", "S2", "S1"]),
        # An answer the punctuation set off with a comma only.
        ([("好吗？", 0, 0.5), ("对，", 0.5, 0.8), ("那就好", 0.8, 1.2)], ["S1", "S2", "S1"]),
        ([("Ready?", 0, 0.5), ("yeah,", 0.5, 0.8), ("good", 0.8, 1.2)], ["S1", "S2", "S1"]),
        # A digit and a unit that are not one number: a mark between them, or a pause.
        ([("选", 0, 0.5), ("一。", 0.5, 0.7), ("千万别", 0.7, 1.5)], ["S1", "S1", "S2"]),
        ([("选", 0, 0.5), ("一", 0.5, 0.7), ("千万别", 1.1, 1.5)], ["S1", "S1", "S2"]),
        # No sentence ended before them.
        ([("and", 0, 0.5), ("so", 0.5, 0.8), ("we", 0.8, 1.2)], ["S1", "S1", "S2"]),
        # A pause separates them from what the other speaker says next.
        ([("Ready?", 0, 0.5), ("well", 0.5, 0.8), ("Good", 1.2, 1.6)], ["S1", "S1", "S2"]),
        # Three words are more than the rule takes.
        (
            [("Ready?", 0, 0.5), ("a", 0.5, 0.6), ("b", 0.6, 0.7), ("c", 0.7, 0.8), ("d", 0.8, 0.9)],
            ["S1", "S1", "S1", "S1", "S2"],
        ),
        # The run changes speaker before the other one takes over.
        ([("Ready?", 0, 0.5), ("a", 0.5, 0.6), ("b.", 0.6, 0.7), ("c", 0.7, 0.8)], ["S1", "S1", "S1", "S2"]),
    ],
)
def test_the_carry_rule_leaves_everything_else_where_it_is(
    spoken: list[tuple[str, float, float]], speakers: list[str]
) -> None:
    assert attribution.carry_over(punctuated(*spoken), speakers, ends, continues_number) == speakers
