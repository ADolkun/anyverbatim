from collections.abc import Callable

from anyverbatim import speakers
from anyverbatim.contract import ContextDocument, Segment

MakeDoc = Callable[..., ContextDocument]
MakeSeg = Callable[..., Segment]


def test_a_speaker_is_shown_by_a_sentence_that_is_not_in_doubt(make_doc: MakeDoc, seg: MakeSeg) -> None:
    doc = make_doc(
        [
            seg("Eins zwei.", 0.0, 2.0, speaker="S1"),
            seg("We left.", 3.0, 5.0, speaker="S1"),
            seg("Drei vier.", 6.0, 8.0, speaker="S2", paragraph=1),
        ],
        speakers={"S1": (None, 4.0), "S2": (None, 2.0)},
    )
    first, other, last = doc.segments
    doubted = {"maybe_other_language": True}
    doc = doc.model_copy(
        update={"segments": (first.model_copy(update=doubted), other, last.model_copy(update=doubted))}
    )

    assert [(line.id, line.start, line.first_line) for line in speakers.lines(doc)] == [
        ("S1", 3.0, "We left."),
        ("S2", 6.0, "(unsure) Drei vier."),
    ]
