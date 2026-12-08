import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from anyverbatim.contract.models import LLMUsage
from anyverbatim.errors import LLMOutputError
from anyverbatim.llm.protocol import LLMRequest, LLMResponse, Usage
from anyverbatim.text import correct, edit, fidelity
from anyverbatim.text.edit import EditResult, edit_paragraphs

CLIENT_ID = "fake:editor"
SPOKEN = (
    "So, I I think the, the main thing is, you know, we shipped it in March, and it was, like, it was about 40% faster."
)
WRITTEN = "I think the main thing is that we shipped it in March, and it was about 40% faster."
FRAGMENT = "and then we, we moved the whole team to the"
FRAGMENT_EDITED = "and then we moved the whole team to the"
FRAGMENT_COMPLETED = "Then we moved the whole team to the new office."


def reply(*items: tuple[int, str]) -> str:
    return json.dumps({"paragraphs": [{"i": i, "text": text} for i, text in items]}, ensure_ascii=False)


def payload(request: LLMRequest) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(request.user.split("PARAGRAPHS:\n", 1)[1])
    return body


def asked(request: LLMRequest) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = payload(request)["paragraphs"]
    return items


def echo(request: LLMRequest) -> str:
    return reply(*[(item["i"], item["text"]) for item in asked(request)])


def paragraph(label: str, length: int) -> str:
    """A plain sentence of exactly ``length`` characters that no check minds."""
    text = f"{label} " + "word " * length
    return text[: length - 1].rstrip() + "."


@dataclass
class FakeClient:
    """Replies in order, or through ``respond`` when it is set."""

    replies: list[str] = field(default_factory=list)
    respond: Callable[[LLMRequest], str] | None = None
    requests: list[LLMRequest] = field(default_factory=list)
    name: str = CLIENT_ID

    @property
    def id(self) -> str:
        return self.name

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        text = self.respond(request) if self.respond is not None else self.replies.pop(0)
        return LLMResponse(text=text, usage=Usage(100, 20), elapsed_s=0.01)


def run(
    texts: list[str],
    client: FakeClient,
    tmp_path: Path,
    *,
    speakers: tuple[str | None, ...] = (),
    language: str = "en",
    languages: tuple[str, ...] = (),
) -> EditResult:
    return edit_paragraphs(
        texts,
        speakers=speakers,
        client=client,
        language=language,
        languages=languages,
        checkpoint_dir=tmp_path / "checkpoints",
    )


def failing(real: Callable[[str, str], tuple[str, ...]], edited: str) -> Callable[[str, str], tuple[str, ...]]:
    """A stricter check: it also fails the edit ``edited``."""

    def check(verbatim: str, candidate: str) -> tuple[str, ...]:
        return ("stricter",) if candidate == edited else real(verbatim, candidate)

    return check


def usage(calls: int) -> tuple[LLMUsage, ...]:
    return (LLMUsage(stage="edit", client=CLIENT_ID, calls=calls, input_tokens=100 * calls, output_tokens=20 * calls),)


@pytest.mark.parametrize("limit", [1, 5, 40, 100, 1000])
@pytest.mark.parametrize("lengths", [[10, 10, 10, 10], [50, 3, 3, 60, 3], [200], [], [7, 100, 7, 7, 100, 7]])
def test_batching_matches_correction_batching(lengths: list[int], limit: int) -> None:
    texts = ["x" * n for n in lengths]
    indices = list(range(len(texts)))
    assert edit._batches(texts, indices, limit) == correct._index_batches(texts, indices, limit)


def test_a_batch_closes_after_the_paragraph_that_reaches_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 50)
    texts = [paragraph("a", 20), paragraph("b", 20), paragraph("c", 20), paragraph("d", 20), paragraph("e", 20)]
    client = FakeClient(respond=echo)
    result = run(texts, client, tmp_path)
    assert [[item["text"][0] for item in asked(request)] for request in client.requests] == [
        ["a", "b", "c"],
        ["d", "e"],
    ]
    assert result.batches == 2


def test_an_oversized_paragraph_closes_the_batch_it_joins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 50)
    texts = [paragraph("a", 10), paragraph("b", 120), paragraph("c", 10)]
    client = FakeClient(respond=echo)
    run(texts, client, tmp_path)
    assert [len(asked(request)) for request in client.requests] == [2, 1]


def test_blank_paragraphs_are_neither_sent_nor_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 40)
    texts = [paragraph("a", 20), "", "   ", paragraph("b", 20), paragraph("c", 20)]
    client = FakeClient(respond=echo)
    result = run(texts, client, tmp_path)
    assert [[item["text"][0] for item in asked(request)] for request in client.requests] == [["a", "b"], ["c"]]
    assert result.texts[1] == result.texts[2] == ""
    assert result.texts[0] == texts[0]
    assert result.batches == 2


def test_nothing_to_edit_makes_no_call(tmp_path: Path) -> None:
    client = FakeClient()
    assert run([], client, tmp_path) == EditResult((), (), (), (), 0)
    assert run(["", " "], client, tmp_path).texts == ("", "")
    assert client.requests == []


def test_the_request_carries_the_rules_the_language_and_batch_local_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 30)
    previous, first, second, following = "Earlier thing.", paragraph("a", 20), paragraph("b", 20), "Later thing."
    client = FakeClient(respond=echo)
    run([paragraph("p", 40), first, second, following], client, tmp_path)
    request = client.requests[1]
    assert asked(request) == [{"i": 0, "text": first}, {"i": 1, "text": second}]
    assert payload(request)["before"] == {"text": paragraph("p", 40)}
    assert payload(request)["after"] == {"text": following}
    assert request.user.startswith("Edit these paragraphs for reading. The transcript language is en. ")
    assert 'Return JSON {"paragraphs": [{"i": <index>, "text": "<edited>"}]} with EVERY paragraph given' in request.user
    assert "\n\nPARAGRAPHS:\n" in request.user
    assert "never complete, close or extend a fragment" in request.system
    assert "keep its first and last words where they are" in request.system
    assert "`before` and `after` are the paragraphs around this batch, for reading only" in request.system
    assert request.max_output_tokens == 16384
    assert request.temperature == 0.0
    assert previous not in request.user
    assert "before" not in payload(client.requests[0])


def test_only_a_conversation_gets_speaker_ids(tmp_path: Path) -> None:
    texts = [paragraph("a", 20), paragraph("b", 20), paragraph("c", 20)]
    conversation = FakeClient(respond=echo)
    run(texts, conversation, tmp_path / "one", speakers=("S1", "S2", "S1"))
    request = conversation.requests[0]
    assert [item["speaker"] for item in asked(request)] == ["S1", "S2", "S1"]
    assert "Each paragraph carries `speaker`, the id of the person speaking; never write the id in the text." in (
        request.system
    )
    for name, speakers in {
        "same": ("S1", "S1", "S1"),
        "none": (None, None, None),
        "unlabelled": ("S1", None, None),
    }.items():
        monologue = FakeClient(respond=echo)
        run(texts, monologue, tmp_path / name, speakers=speakers)
        assert all("speaker" not in item for item in asked(monologue.requests[0]))
        assert "`speaker`" not in monologue.requests[0].system


def test_context_neighbours_carry_their_speaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 20)
    client = FakeClient(respond=echo)
    run([paragraph("a", 20), paragraph("b", 20), paragraph("c", 20)], client, tmp_path, speakers=("S1", "S2", "S1"))
    middle = payload(client.requests[1])
    assert middle["before"]["speaker"] == "S1"
    assert middle["after"]["speaker"] == "S1"


def test_the_language_line_names_the_mixed_stretches(tmp_path: Path) -> None:
    client = FakeClient(respond=echo)
    run([paragraph("a", 20)], client, tmp_path, language="zh", languages=("zh", "en"))
    assert "mainly zh, with en mixed in" in client.requests[0].user


def test_context_is_cut_at_a_word_in_latin_and_at_a_character_in_cjk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 1)
    english = " ".join(f"w{n:03d}" for n in range(200))
    chinese = "我们三月份上线了新的功能。" * 60
    client = FakeClient(respond=echo)
    run([english, "short one here.", english], client, tmp_path)
    before, after = payload(client.requests[1])["before"]["text"], payload(client.requests[1])["after"]["text"]
    assert len(before) <= 400
    assert english.endswith(before)
    assert before.startswith("w")
    assert len(after) <= 400
    assert english.startswith(after)
    assert all(len(word) == 4 for word in before.split() + after.split())
    zh_client = FakeClient(respond=echo)
    run([chinese, "好的。", chinese], zh_client, tmp_path / "zh", language="zh")
    assert payload(zh_client.requests[1])["before"]["text"] == chinese[-400:]
    assert payload(zh_client.requests[1])["after"]["text"] == chinese[:400]


def test_context_skips_blank_paragraphs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 1)
    client = FakeClient(respond=echo)
    run(["First point here.", "", " ", "Last point here."], client, tmp_path)
    assert payload(client.requests[0])["after"]["text"] == "Last point here."
    assert payload(client.requests[1])["before"]["text"] == "First point here."


def test_context_that_fits_is_shown_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 1)
    client = FakeClient(respond=echo)
    run(["First point here.", "Second point here.", "Third point here."], client, tmp_path)
    assert payload(client.requests[1])["before"]["text"] == "First point here."
    assert payload(client.requests[1])["after"]["text"] == "Third point here."


def test_applies_edits_that_pass_the_check(tmp_path: Path) -> None:
    result = run([SPOKEN, "Okay."], FakeClient([reply((0, WRITTEN), (1, "Okay."))]), tmp_path)
    assert result.texts == (WRITTEN, "Okay.")
    assert result.kept == ()
    assert result.problems == ((), ())
    assert result.usage == usage(1)


def test_replies_are_stripped(tmp_path: Path) -> None:
    result = run([SPOKEN], FakeClient([reply((0, f"  {WRITTEN}\n"))]), tmp_path)
    assert result.texts == (WRITTEN,)


def test_a_completed_fragment_fails_the_check_and_is_retried_with_its_neighbours(tmp_path: Path) -> None:
    following = "new office on Monday."
    client = FakeClient(
        [reply((0, FRAGMENT_COMPLETED), (1, following)), reply((0, FRAGMENT_EDITED))],
    )
    result = run([FRAGMENT, following], client, tmp_path)
    assert result.texts == (FRAGMENT_EDITED, following)
    assert result.kept == ()
    first, retry = client.requests
    assert payload(first)["paragraphs"] == [{"i": 0, "text": FRAGMENT}, {"i": 1, "text": following}]
    (item,) = asked(retry)
    assert item["i"] == 0
    assert item["text"] == FRAGMENT
    assert item["rejected_reply"] == FRAGMENT_COMPLETED
    assert "new, office" in item["problem"]
    assert item["after"] == {"text": following}
    assert "before" not in item
    assert "failed a fidelity check" in retry.user
    assert "leave the first and last words where they are" in retry.user
    assert result.problems[0] == tuple(fidelity.problems(FRAGMENT, FRAGMENT_COMPLETED))
    assert result.problems[1] == ()


def test_a_failing_paragraph_is_retried_alone_and_the_retry_applied(tmp_path: Path) -> None:
    short = "We shipped in March and it was 40% faster."
    client = FakeClient([reply((0, "Hello there."), (1, short)), reply((1, WRITTEN))])
    result = run(["Hello there.", SPOKEN], client, tmp_path)
    assert result.texts == ("Hello there.", WRITTEN)
    retry = client.requests[1]
    (item,) = asked(retry)
    assert item["i"] == 1
    assert item["rejected_reply"] == short
    assert item["before"] == {"text": "Hello there."}
    assert item["problem"] == "; ".join(fidelity.problems(SPOKEN, short))
    assert result.kept == ()
    assert result.problems[1] != ()
    assert result.usage == usage(2)


def test_a_paragraph_that_fails_twice_is_kept_as_transcribed(tmp_path: Path) -> None:
    bad = "We shipped in March and it was 40% faster."
    worse = "It was faster."
    client = FakeClient([reply((0, bad), (1, "Okay.")), reply((0, worse))])
    result = run([SPOKEN, "Okay."], client, tmp_path)
    assert result.texts == (SPOKEN, "Okay.")
    assert result.kept == (0,)
    assert result.problems == (tuple(fidelity.problems(SPOKEN, worse)), ())
    assert len(client.requests) == 2


def test_a_second_failure_does_not_trigger_a_third_request(tmp_path: Path) -> None:
    client = FakeClient(respond=lambda request: reply(*[(item["i"], "x") for item in asked(request)]))
    result = run([SPOKEN, FRAGMENT], client, tmp_path)
    assert len(client.requests) == 2
    assert result.kept == (0, 1)
    assert result.texts == (SPOKEN, FRAGMENT)


def test_a_wrong_index_set_is_asked_again_once(tmp_path: Path) -> None:
    client = FakeClient([reply((0, WRITTEN)), reply((0, WRITTEN), (1, "Okay."))])
    result = run([SPOKEN, "Okay."], client, tmp_path)
    assert result.texts == (WRITTEN, "Okay.")
    assert "indices [0]; it must contain exactly [0, 1]" in client.requests[1].user
    assert result.usage == usage(2)


@pytest.mark.parametrize(
    "wrong", [reply((0, WRITTEN)), reply((0, WRITTEN), (1, "Okay."), (2, "Okay.")), reply((0, WRITTEN), (0, WRITTEN))]
)
def test_a_wrong_index_set_twice_raises(tmp_path: Path, wrong: str) -> None:
    client = FakeClient([wrong, wrong])
    with pytest.raises(LLMOutputError, match="exactly the requested indices"):
        run([SPOKEN, "Okay."], client, tmp_path)
    assert len(client.requests) == 2


def test_a_wrong_index_set_in_a_retry_raises(tmp_path: Path) -> None:
    client = FakeClient([reply((0, "It was faster.")), reply((1, "x")), reply((1, "x"))])
    with pytest.raises(LLMOutputError):
        run([SPOKEN], client, tmp_path)


def test_a_reply_that_is_not_json_raises(tmp_path: Path) -> None:
    with pytest.raises(LLMOutputError):
        run([SPOKEN], FakeClient(["not json", "still not json"]), tmp_path)


def test_a_rerun_makes_no_calls(tmp_path: Path) -> None:
    texts = [SPOKEN, FRAGMENT, "Okay."]
    first = FakeClient([reply((0, WRITTEN), (1, FRAGMENT_COMPLETED), (2, "Okay.")), reply((1, FRAGMENT_EDITED))])
    done = run(texts, first, tmp_path)
    again = FakeClient()
    assert run(texts, again, tmp_path) == done
    assert again.requests == []


def test_a_rerun_of_a_kept_paragraph_makes_no_calls(tmp_path: Path) -> None:
    first = FakeClient(respond=lambda request: reply(*[(item["i"], "x") for item in asked(request)]))
    done = run([SPOKEN], first, tmp_path)
    again = FakeClient()
    assert run([SPOKEN], again, tmp_path) == done
    assert done.kept == (0,)
    assert again.requests == []


def test_a_stricter_check_asks_again_only_for_the_paragraphs_it_newly_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = [SPOKEN, "um so the plan is to ship it on friday", "Okay."]
    edited = [WRITTEN, "The plan is to ship it on Friday.", "Okay."]
    run(texts, FakeClient([reply(*enumerate(edited))]), tmp_path)
    client = FakeClient([reply((1, "The plan is to ship it on Friday!"))])
    real = fidelity.problems
    monkeypatch.setattr(fidelity, "problems", failing(real, edited[1]))
    result = run(texts, client, tmp_path)
    assert len(client.requests) == 1
    (item,) = asked(client.requests[0])
    assert item["i"] == 1
    assert item["rejected_reply"] == edited[1]
    assert item["problem"] == "stricter"
    assert result.texts == (WRITTEN, "The plan is to ship it on Friday!", "Okay.")
    assert result.problems == ((), ("stricter",), ())
    third = FakeClient()
    assert run(texts, third, tmp_path) == result
    assert third.requests == []


def test_a_stricter_check_keeps_a_paragraph_whose_stored_retry_fails_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run([SPOKEN], FakeClient([reply((0, "It was faster.")), reply((0, WRITTEN))]), tmp_path)
    real = fidelity.problems
    monkeypatch.setattr(fidelity, "problems", failing(real, WRITTEN))
    client = FakeClient()
    result = run([SPOKEN], client, tmp_path)
    assert client.requests == []
    assert result.kept == (0,)
    assert result.texts == (SPOKEN,)
    assert result.problems == (("stricter",),)


def test_usage_is_metered_under_edit_and_reused_batches_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 30)
    texts = [paragraph("a", 40), paragraph("b", 40), SPOKEN]
    first = FakeClient([reply((0, texts[0])), reply((0, texts[1])), reply((0, "It was faster.")), reply((0, WRITTEN))])
    done = run(texts, first, tmp_path)
    assert done.usage == usage(4)
    assert done.batches == 3
    again = FakeClient()
    reused = run(texts, again, tmp_path)
    assert again.requests == []
    assert reused.usage == usage(4)
    assert reused.batches == 3


def test_an_invalid_json_reply_is_billed_too(tmp_path: Path) -> None:
    result = run([SPOKEN], FakeClient(["oops", reply((0, WRITTEN))]), tmp_path)
    assert result.usage == usage(2)


def test_the_checkpoint_key_does_not_depend_on_where_a_batch_sits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edit, "BATCH_CHARS", 1)
    before, middle, after = "Before it.", paragraph("m", 30), "After it."
    run([before, middle, after], FakeClient(respond=echo), tmp_path)
    shifted = FakeClient(respond=echo)
    run(["Something else.", "More of it.", before, middle, after], shifted, tmp_path)
    sent = [asked(request)[0]["text"] for request in shifted.requests]
    assert sent == ["Something else.", "More of it.", before]


def test_the_checkpoint_key_covers_the_client_the_prompt_and_the_neighbours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run([SPOKEN], FakeClient([reply((0, WRITTEN))]), tmp_path)
    other_client = FakeClient([reply((0, WRITTEN))], name="fake:other")
    run([SPOKEN], other_client, tmp_path)
    assert len(other_client.requests) == 1
    monkeypatch.setattr(edit, "PROMPT_VERSION", edit.PROMPT_VERSION + "-bumped")
    bumped = FakeClient([reply((0, WRITTEN))])
    run([SPOKEN], bumped, tmp_path)
    assert len(bumped.requests) == 1
    monkeypatch.undo()
    neighbour = FakeClient([reply((0, WRITTEN), (1, "Okay."))])
    run([SPOKEN, "Okay."], neighbour, tmp_path)
    assert len(neighbour.requests) == 1


def test_an_unreadable_or_mismatched_checkpoint_is_asked_again(tmp_path: Path) -> None:
    run([SPOKEN], FakeClient([reply((0, WRITTEN))]), tmp_path)
    (path,) = (tmp_path / "checkpoints").iterdir()
    path.write_text("{not json")
    client = FakeClient([reply((0, WRITTEN))])
    assert run([SPOKEN], client, tmp_path).texts == (WRITTEN,)
    assert len(client.requests) == 1
    stored = json.loads(path.read_text())
    stored["reply"]["paragraphs"][0]["i"] = 7
    path.write_text(json.dumps(stored))
    again = FakeClient([reply((0, WRITTEN))])
    run([SPOKEN], again, tmp_path)
    assert len(again.requests) == 1


def test_speakers_must_cover_every_paragraph(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="speakers covers 1 paragraphs, but there are 2"):
        run(["a", "b"], FakeClient(), tmp_path, speakers=("S1",))
