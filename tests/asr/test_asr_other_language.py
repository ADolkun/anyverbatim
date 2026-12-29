import pytest

from anyverbatim.asr.chunks import Region
from anyverbatim.asr.models import ChunkHypothesis, LanguageScore
from anyverbatim.asr.other_language import doubtful, language_windows


def score(start: float, p: float | None, *, other: bool = True, gap: bool = False) -> LanguageScore:
    return LanguageScore(start=start, end=start + 5, p=p, other_first=other, gap=gap)


def rows(*scores: LanguageScore) -> list[ChunkHypothesis]:
    return [ChunkHypothesis(hypothesis="h", file="f", chunk=0, start=0, end=1000, text="", scores=scores)]


def test_speech_is_judged_in_stretches_of_at_most_ten_seconds() -> None:
    speech = [Region(0, 1), Region(1.5, 4), Region(6, 7), Region(20, 41)]

    assert language_windows(speech) == [Region(0, 4), Region(20, 28), Region(28, 36), Region(36, 41)]


def test_one_certain_window_flags_nothing() -> None:
    assert doubtful(rows(score(0, 0.01), score(5, 0.3), score(10, 0.01))) == ([], [])


def test_certain_windows_too_rare_in_a_long_recording_flag_nothing() -> None:
    calm = [score(100 + i, None) for i in range(400)]

    assert doubtful(rows(score(0, 0.01), score(5, 0.01), score(10, 0.01), *calm)) == ([], [])


def test_a_recording_with_another_language_flags_its_doubtful_windows_and_gaps() -> None:
    certain = [score(0, 0.01), score(5, 0.02), score(10, 0.04)]
    also = score(15, 0.4)
    configured_first = score(20, 0.4, other=False)
    gap, sure_gap = score(25, 0.3, other=False, gap=True), score(30, 0.9, gap=True)

    windows, gaps = doubtful(rows(*certain, also, configured_first, gap, sure_gap, score(35, None)))

    assert windows == [*certain, also]
    assert gaps == [gap]


@pytest.mark.parametrize("p", [0.5, 0.9])
def test_a_window_the_detector_places_half_in_the_configured_languages_is_not_flagged(p: float) -> None:
    certain = [score(0, 0.01), score(5, 0.01), score(10, 0.01)]

    assert doubtful(rows(*certain, score(15, p)))[0] == certain
