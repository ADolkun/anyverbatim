import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from anyverbatim.contract.models import Edit, Flag, LLMUsage
from anyverbatim.errors import LLMOutputError
from anyverbatim.llm.protocol import LLMRequest, LLMResponse, Usage
from anyverbatim.text import correct
from anyverbatim.text.correct import CorrectionContext, CorrectionResult, Rejection, correct_segments

CLIENT_ID = "fake:proofreader"


def fixed(*items: tuple[int, str]) -> str:
    return json.dumps({"fixed": [{"i": i, "text": text} for i, text in items]}, ensure_ascii=False)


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
    context: CorrectionContext | None = None,
    confidence: list[list[float] | None] | None = None,
    language: str = "zh",
    languages: tuple[str | None, ...] = (),
) -> CorrectionResult:
    return correct_segments(
        texts,
        client=client,
        language=language,
        context=context or CorrectionContext(),
        checkpoint_dir=tmp_path / "checkpoints",
        confidence=confidence,
        languages=languages,
    )


def test_applies_a_fix_and_preserves_structure(tmp_path: Path) -> None:
    result = run(["动态适应率", "没问题"], FakeClient([fixed((0, "动态市盈率"))]), tmp_path)
    assert result.texts == ("动态市盈率", "没问题")
    assert result.edits == (
        (Edit(stage="correction", before="动态适应率", after="动态市盈率", llm=CLIENT_ID),),
        (),
    )
    assert result.flags == ((), ())
    assert result.rejections == ()
    assert result.usage == (
        LLMUsage(stage="correction", client=CLIENT_ID, calls=1, input_tokens=100, output_tokens=20),
    )


def test_rejected_fixes_are_reported_with_their_guard(tmp_path: Path) -> None:
    texts = ["这是一个完整的中文句子用于测试", "目标价 $1000", "我们要买入这只股票"]
    client = FakeClient([fixed((0, "   "), (1, "目标价 $1500"), (2, "我们要卖出这只股票"))])
    result = run(texts, client, tmp_path)
    assert result.texts == tuple(texts)
    assert result.edits == ((), (), ())
    assert [(r.segment, r.reason) for r in result.rejections] == [(0, "empty"), (1, "digits"), (2, "direction")]


def test_the_passing_part_of_a_refused_proposal_is_applied(tmp_path: Path) -> None:
    client = FakeClient([fixed((0, "we do not buy the dip. Thanks"))])
    result = run(["we do buy the dip. Thankz"], client, tmp_path, language="en")
    kept = "we do buy the dip. Thanks"
    assert result.texts == (kept,)
    assert result.edits[0] == (Edit(stage="correction", before="we do buy the dip. Thankz", after=kept, llm=CLIENT_ID),)
    assert result.rejections == (Rejection(0, "first", kept, "we do not buy the dip. Thanks", "negation"),)


def test_words_a_fix_copies_from_the_next_segment_are_taken_back(tmp_path: Path) -> None:
    client = FakeClient([fixed((0, "we will go there on Monday"))])
    result = run(["we will go there on", "Monday and stay a week"], client, tmp_path, language="en")
    assert result.texts == ("we will go there on", "Monday and stay a week")
    assert result.edits == ((), ())
    assert [(r.segment, r.reason) for r in result.rejections] == [(0, "neighbour")]


@pytest.mark.parametrize("batch_chars", [1800, 10])
@pytest.mark.parametrize(
    ("heard", "moved"),
    [
        (
            ["last week we met Zorbyx", "Quillon who told us a lot"],
            ["last week we met Zorbyx Quillon", "who told us a lot"],
        ),
        (["接下来我们来看一下市", "盈率现在到底是多少"], ["接下来我们来看一下市盈率", "现在到底是多少"]),
        (["最近一段时间大家都在买美", "国国债的收益率很高"], ["最近一段时间大家都在买美国", "国债的收益率很高"]),
        (["接下来我们来看一下市", "盈率率先回升的公司"], ["接下来我们来看一下市盈率", "率先回升的公司"]),
        (["今天我们先来聊一聊美国国", "债收益率"], ["今天我们先来聊一聊美国", "国债收益率"]),
        (["I really think", "that that is the point"], ["I really think that", "that is the point"]),
        (
            ["we think that we are now in a", "rate hiking hiking cycle again"],
            ["we think that we are now in a rate hiking", "hiking cycle again"],
        ),
    ],
)
def test_a_word_moved_across_a_segment_break_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heard: list[str], moved: list[str], batch_chars: int
) -> None:
    monkeypatch.setattr(correct, "BATCH_CHARS", batch_chars)
    replies = [fixed(*enumerate(moved))] if batch_chars > 100 else [fixed((0, moved[0])), fixed((1, moved[1]))]
    result = run(heard, FakeClient(replies), tmp_path)
    assert result.texts == tuple(moved)


def test_the_uploader_s_words_reach_the_prompt_and_the_guards(tmp_path: Path) -> None:
    client = FakeClient([fixed((0, "PANW reports tonight"))])
    context = CorrectionContext(title="PANW earnings", description="d" * 2000)
    result = run(["PMW reports tonight"], client, tmp_path, context=context, language="en")
    assert result.texts == ("PANW reports tonight",)
    assert [flag.note for flag in result.flags[0]] == ["PMW → PANW"]
    assert '"title": "PANW earnings"' in client.requests[0].user
    assert "d" * 1500 + "…" in client.requests[0].user
    assert "d" * 1501 not in client.requests[0].user


def test_bad_and_repeated_indices_are_skipped(tmp_path: Path) -> None:
    client = FakeClient([fixed((5, "越界索引"), (0, "动态市盈率"), (0, "动态适应律"))])
    result = run(["动态适应率"], client, tmp_path)
    assert result.texts == ("动态市盈率",)
    assert [(r.segment, r.reason) for r in result.rejections] == [(5, "index"), (0, "index")]


def test_an_echoed_segment_is_neither_an_edit_nor_a_rejection(tmp_path: Path) -> None:
    result = run(["没问题"], FakeClient([fixed((0, " 没问题 "))]), tmp_path)
    assert result.edits == ((),)
    assert result.rejections == ()


def test_acronym_fixes_are_flagged_at_their_offsets_after_a_length_change(tmp_path: Path) -> None:
    client = FakeClient([fixed((0, "according to GAAP and MSCI"))])
    result = run(["accordng to GAP and SMCI"], client, tmp_path, language="en")
    (text,) = result.texts
    assert text == "according to GAAP and MSCI"
    assert result.flags == (
        (
            Flag(kind="entity_corrected", char_start=13, char_end=17, note="GAP → GAAP"),
            Flag(kind="entity_corrected", char_start=22, char_end=26, note="SMCI → MSCI"),
        ),
    )
    assert [text[f.char_start : f.char_end] for f in result.flags[0]] == ["GAAP", "MSCI"]


def test_a_ticker_merged_into_a_name_is_applied_and_flagged_on_the_name(tmp_path: Path) -> None:
    client = FakeClient([fixed((0, "the OpenAI deal and the GAAP rules"))])
    result = run(["the open AI deal and the GAP rules"], client, tmp_path)
    (text,) = result.texts
    assert text == "the OpenAI deal and the GAAP rules"
    assert result.rejections == ()
    assert result.flags == (
        (
            Flag(kind="entity_corrected", char_start=4, char_end=10, note="AI → OpenAI"),
            Flag(kind="entity_corrected", char_start=24, char_end=28, note="GAP → GAAP"),
        ),
    )


@pytest.mark.parametrize(
    ("original", "proposed"),
    [
        ("买入 NVDA 的理由", "买入 的理由"),
        ("今年的适应率", "今年的NVDA适应率"),
        ("目标价位是一百元", "目标价位是一千元"),
        ("revenue was $1.2M this year", "revenue was $12M this year"),
        ("we do not buy here", "we do buy here"),
        ("我们要买入这只股票", "我们要卖出这只股票"),
    ],
)
def test_unsafe_proposals_leave_the_text_alone(tmp_path: Path, original: str, proposed: str) -> None:
    result = run([original], FakeClient([fixed((0, proposed))]), tmp_path)
    assert result.texts == (original,)
    assert result.edits == ((),)
    assert len(result.rejections) == 1


def test_word_fix_around_a_numeral_is_accepted(tmp_path: Path) -> None:
    result = run(["他一致在说这个问题"], FakeClient([fixed((0, "他一直在说这个问题"))]), tmp_path)
    assert result.texts == ("他一直在说这个问题",)


def test_malformed_reply_is_retried_once(tmp_path: Path) -> None:
    client = FakeClient(['{"oops": true}', fixed((0, "动态市盈率"))])
    result = run(["动态适应率"], client, tmp_path)
    assert result.texts == ("动态市盈率",)
    assert len(client.requests) == 2
    assert result.usage[0].calls == 2


def test_malformed_reply_twice_raises(tmp_path: Path) -> None:
    client = FakeClient(['{"result": "wrong shape"}', '{"fixed": [{"i": "0", "text": "x"}]}'])
    with pytest.raises(LLMOutputError):
        run(["原文"], client, tmp_path)
    assert len(client.requests) == 2
    assert not (tmp_path / "checkpoints").exists() or not any((tmp_path / "checkpoints").iterdir())


def test_llm_failure_propagates(tmp_path: Path) -> None:
    def boom(request: LLMRequest) -> str:
        raise RuntimeError("llm down")

    with pytest.raises(RuntimeError):
        run(["原文"], FakeClient(respond=boom), tmp_path)


def test_a_checkpoint_hit_skips_the_llm(tmp_path: Path) -> None:
    first = run(["动态适应率", "没问题"], FakeClient([fixed((0, "动态市盈率"))]), tmp_path)
    again = FakeClient()
    second = run(["动态适应率", "没问题"], again, tmp_path)
    assert again.requests == []
    assert second.texts == first.texts
    assert second.edits == first.edits
    assert second.usage == first.usage, "a reused batch still counts toward the cost"
    assert first.usage, "a reused batch still counts toward the cost"


def test_checkpoints_are_keyed_by_client_and_batch_text(tmp_path: Path) -> None:
    run(["动态适应率"], FakeClient([fixed()]), tmp_path)
    other_client = FakeClient([fixed()], name="fake:other")
    run(["动态适应率"], other_client, tmp_path)
    other_text = FakeClient([fixed()])
    run(["前南很好"], other_text, tmp_path)
    assert len(other_client.requests) == 1
    assert len(other_text.requests) == 1
    assert len(list((tmp_path / "checkpoints").iterdir())) == 3


def test_unreadable_checkpoint_is_redone(tmp_path: Path) -> None:
    run(["动态适应率"], FakeClient([fixed()]), tmp_path)
    (checkpoint,) = (tmp_path / "checkpoints").iterdir()
    checkpoint.write_text("not json")
    client = FakeClient([fixed((0, "动态市盈率"))])
    assert run(["动态适应率"], client, tmp_path).texts == ("动态市盈率",)
    assert len(client.requests) == 1


def test_batches_split_by_character_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(correct, "BATCH_CHARS", 6)
    client = FakeClient(respond=lambda request: fixed())
    run(["一二三四", "五六七八", "甲乙", "丙丁"], client, tmp_path)
    batches = [json.loads(r.user.split("SEGMENTS:\n", 1)[1]) for r in client.requests]
    assert [[item["i"] for item in batch] for batch in batches] == [[0, 1], [2, 3]]


def test_prompt_carries_language_glossary_and_capped_creator_note(tmp_path: Path) -> None:
    client = FakeClient([fixed()])
    context = CorrectionContext(glossary=("市盈率", "GAAP"), creator_note="x" * 700)
    run(["原文"], client, tmp_path, context=context)
    (request,) = client.requests
    assert "The transcript language is zh." in request.user
    assert "Prefer these domain terms when relevant: 市盈率, GAAP." in request.user
    assert "PINNED" in request.user
    assert "x" * 600 + "…" in request.user
    assert "x" * 601 not in request.user
    assert "GAP→GAAP" in request.system


class TestSecondPass:
    TEXTS = ("动态适应率", "没问题")

    @staticmethod
    def second_pass_only(request: LLMRequest) -> str:
        if "LOW-CONFIDENCE" in request.system:
            return fixed((0, "动态市盈率"))
        return fixed()

    def test_fixes_low_confidence_segments_only(self, tmp_path: Path) -> None:
        client = FakeClient(respond=self.second_pass_only)
        result = run(list(self.TEXTS), client, tmp_path, confidence=[[0.2, 0.3], [0.95]])
        assert result.texts == ("动态市盈率", "没问题")
        second = [r for r in client.requests if "LOW-CONFIDENCE" in r.system]
        assert len(second) == 1
        assert '"i": 1' not in second[0].user
        assert [u.stage for u in result.usage] == ["correction", "correction_low_confidence"]

    def test_does_not_run_without_confidence(self, tmp_path: Path) -> None:
        client = FakeClient(respond=self.second_pass_only)
        result = run(list(self.TEXTS), client, tmp_path)
        assert result.texts == self.TEXTS
        assert all("LOW-CONFIDENCE" not in r.system for r in client.requests)

    def test_skips_segments_without_probabilities(self, tmp_path: Path) -> None:
        client = FakeClient(respond=self.second_pass_only)
        result = run(list(self.TEXTS), client, tmp_path, confidence=[None, []])
        assert result.texts == self.TEXTS
        assert len(client.requests) == 1

    def test_guards_also_apply_to_the_second_pass(self, tmp_path: Path) -> None:
        def unsafe(request: LLMRequest) -> str:
            return fixed((0, "我们要卖出")) if "LOW-CONFIDENCE" in request.system else fixed()

        result = run(["我们要买入"], FakeClient(respond=unsafe), tmp_path, confidence=[[0.1]])
        assert result.texts == ("我们要买入",)
        assert result.rejections == (Rejection(0, "low_confidence", "我们要买入", "我们要卖出", "direction"),)

    def test_both_passes_record_an_edit_and_flags_point_at_the_final_text(self, tmp_path: Path) -> None:
        def respond(request: LLMRequest) -> str:
            if "LOW-CONFIDENCE" in request.system:
                return fixed((0, "according to GAAP rules"))
            return fixed((0, "acording to GAAP rules"))

        result = run(["acordng to GAP rules"], FakeClient(respond=respond), tmp_path, confidence=[[0.1]], language="en")
        assert result.texts == ("according to GAAP rules",)
        assert [(e.before, e.after) for e in result.edits[0]] == [
            ("acordng to GAP rules", "acording to GAAP rules"),
            ("acording to GAAP rules", "according to GAAP rules"),
        ]
        assert result.flags == ((Flag(kind="entity_corrected", char_start=13, char_end=17, note="GAP → GAAP"),),)

    @staticmethod
    def two_steps(first: str, second: str) -> Callable[[LLMRequest], str]:
        return lambda request: fixed((0, second if "LOW-CONFIDENCE" in request.system else first))

    def test_two_allowed_steps_cannot_add_up_to_a_forbidden_change(self, tmp_path: Path) -> None:
        client = FakeClient(respond=self.two_steps("按照GAP准则计算", "按照GAAP准则计算"))
        result = run(["按照GP准则计算"], client, tmp_path, confidence=[[0.1]])
        assert result.texts == ("按照GAP准则计算",)
        assert result.rejections == (Rejection(0, "low_confidence", "按照GAP准则计算", "按照GAAP准则计算", "symbols"),)

    def test_sap_to_gaap_is_refused_across_both_passes(self, tmp_path: Path) -> None:
        client = FakeClient(respond=self.two_steps("按照GAP准则计算", "按照GAAP准则计算"))
        result = run(["按照SAP准则计算"], client, tmp_path, confidence=[[0.1]])
        assert result.texts == ("按照SAP准则计算",)
        assert [r.reason for r in result.rejections] == ["symbols", "symbols"]

    def test_confidence_must_cover_every_segment(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="confidence"):
            run(list(self.TEXTS), FakeClient(), tmp_path, confidence=[[0.1]])


def test_batches_count_both_passes_and_checkpoint_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(correct, "BATCH_CHARS", 6)
    texts = ["一二三四", "五六七八", "甲乙", "丙丁"]
    confidence: list[list[float] | None] = [[0.1], None, [0.2], [0.9]]
    first = FakeClient(respond=lambda request: fixed())
    result = run(texts, first, tmp_path, confidence=confidence)
    assert len(first.requests) == 3
    assert result.batches == 3
    again = FakeClient()
    reused = run(texts, again, tmp_path, confidence=confidence)
    assert again.requests == []
    assert reused.batches == 3


def test_a_retried_batch_is_one_batch_but_two_calls(tmp_path: Path) -> None:
    client = FakeClient(["not json", fixed()])
    result = run(["动态适应率"], client, tmp_path)
    assert len(client.requests) == 2
    assert result.batches == 1


def proposes(text: str) -> FakeClient:
    return FakeClient([fixed((0, text))])


class TestNameFlags:
    ORIGINAL = "大家可以在 Zorbyx 上支持我们的频道"
    FINAL = "大家可以在 Zorbix 上支持我们的频道"

    def test_a_changed_name_in_a_chinese_segment_is_flagged_at_the_final_offsets(self, tmp_path: Path) -> None:
        result = run([self.ORIGINAL], proposes(self.FINAL), tmp_path)
        assert result.flags == ((Flag(kind="entity_corrected", char_start=6, char_end=12, note="Zorbyx → Zorbix"),),)

    def test_ordinary_lowercase_english_words_are_not_flagged(self, tmp_path: Path) -> None:
        result = run(["we went too the park"], proposes("we went to the park"), tmp_path, language="en")
        assert result.texts == ("we went to the park",)
        assert result.flags == ((),)

    @pytest.mark.parametrize(
        ("original", "proposed"),
        [("ok i'd go there", "Okay I'd go there"), ("so i think so", "so I think so")],
    )
    def test_a_sentence_initial_capital_and_the_pronoun_i_are_not_flagged(
        self, tmp_path: Path, original: str, proposed: str
    ) -> None:
        result = run([original], proposes(proposed), tmp_path, language="en")
        assert result.texts == (proposed,)
        assert result.flags == ((),)

    def test_a_mid_sentence_capitalized_name_is_flagged_in_english(self, tmp_path: Path) -> None:
        result = run(["we talked with zorbyx today"], proposes("we talked with Zorbix today"), tmp_path, language="en")
        assert result.flags == ((Flag(kind="entity_corrected", char_start=15, char_end=21, note="zorbyx → Zorbix"),),)

    def test_a_segment_takes_its_own_language(self, tmp_path: Path) -> None:
        texts = ["大家可以在 Zorbyx 上支持我们", "we use zorbyx today"]
        client = FakeClient([fixed((0, "大家可以在 Zorbix 上支持我们"), (1, "we use zorbix today"))])
        result = run(texts, client, tmp_path, languages=("zh", "en"))
        assert [[f.note for f in flags] for flags in result.flags] == [["Zorbyx → Zorbix"], []]

    def test_a_name_beside_a_ticker_change_is_flagged_beside_it(self, tmp_path: Path) -> None:
        result = run(["按 zorbyx GAP 规则"], proposes("按 Zorbix GAAP 规则"), tmp_path)
        assert [f.note for f in result.flags[0]] == ["zorbyx → Zorbix", "GAP → GAAP"]

    def test_ticker_and_name_flags_come_in_text_order_without_duplicates(self, tmp_path: Path) -> None:
        client = FakeClient([fixed((0, "Zorbix 报告了 GAAP 数据"))])
        result = run(["Zorbyx 报告了 GAP 数据"], client, tmp_path)
        assert result.flags == (
            (
                Flag(kind="entity_corrected", char_start=0, char_end=6, note="Zorbyx → Zorbix"),
                Flag(kind="entity_corrected", char_start=11, char_end=15, note="GAP → GAAP"),
            ),
        )
