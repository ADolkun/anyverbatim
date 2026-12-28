from anyverbatim.contract.models import Word
from evals import boundaries
from evals.recordings_data import RefUtterance


def spoken(*rows: tuple[str, float]) -> list[Word]:
    return [Word(text=text, start=start, end=start + 0.4) for text, start in rows]


REFERENCE = [
    RefUtterance(0, 4, "A", "we met today at noon"),
    RefUtterance(5, 6, "B", "yeah"),
    RefUtterance(7, 11, "A", "then we all left early"),
    RefUtterance(12, 16, "B", "that was a good day"),
    RefUtterance(15, 17, "C", "sure it was indeed"),
]


def test_tokens_are_grouped_by_where_they_stand_in_a_turn() -> None:
    words = spoken(*[(word, i * 0.5) for i, word in enumerate("we met today at noon".split())], ("yeah", 5.0))
    groups = [(token.word, token.group) for token in boundaries.align(REFERENCE[:3], words)]
    assert groups == [(0, "inner"), (1, "inner"), (2, "inner"), (3, "boundary"), (4, "boundary"), (5, "short")]


def test_a_change_under_overlapping_speech_has_no_boundary_tokens() -> None:
    words = spoken(*[(word, 12 + i * 0.5) for i, word in enumerate("that was a good day sure it was indeed".split())])
    tokens = boundaries.align(REFERENCE[3:], words)
    assert {token.group for token in tokens} == {"overlap"}


def test_a_word_stretched_outside_its_utterance_still_counts_and_a_far_repeat_does_not() -> None:
    words = spoken(("then", 5.5), ("we", 7.4), ("all", 30.0))
    tokens = boundaries.align(REFERENCE[2:3], words)
    assert [token.word for token in tokens] == [0, 1]


def test_chinese_is_counted_by_the_character_whatever_the_words_are() -> None:
    reference = [RefUtterance(0, 2, "A", "多少钱呢"), RefUtterance(3, 5, "B", "一千多页")]
    words = spoken(("多少", 0.0), ("钱呢", 1.0), ("一千", 3.0), ("多页", 4.0))
    tokens = boundaries.align(reference, words)
    assert [(token.word, token.group) for token in tokens] == [
        (0, "inner"), (0, "inner"), (1, "boundary"), (1, "boundary"),
        (2, "boundary"), (2, "boundary"), (3, "inner"), (3, "inner"),
    ]  # fmt: skip


def test_nothing_to_align_gives_no_tokens() -> None:
    assert boundaries.align([], spoken(("a", 0))) == []
    assert boundaries.align(REFERENCE, []) == []


def test_errors_are_counted_per_group_after_the_best_one_to_one_labelling() -> None:
    words = spoken(*[(word, i * 0.5) for i, word in enumerate("we met today at noon".split())], ("yeah", 5.0))
    tokens = boundaries.align(REFERENCE[:3], words)
    # The last word of the turn went to the answerer, and the answer kept its own label.
    scores = boundaries.score(tokens, ["x", "x", "x", "x", "y", "y"])
    assert {group: (s.errors, s.tokens) for group, s in scores.items()} == {
        "boundary": (1, 2),
        "short": (0, 1),
        "inner": (0, 3),
        "overlap": (0, 0),
    }
    assert scores["boundary"].rate == 0.5
    assert scores["overlap"].rate != scores["overlap"].rate


def test_a_label_without_a_partner_and_a_word_without_a_speaker_are_errors() -> None:
    reference = [RefUtterance(0, 4, "A", "we met today")]
    words = spoken(("we", 0), ("met", 1), ("today", 2))
    tokens = boundaries.align(reference, words)
    assert boundaries.score(tokens, ["x", "y", None])["inner"].errors == 2
