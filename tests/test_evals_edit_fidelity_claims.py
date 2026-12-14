import json
from pathlib import Path

import pytest

from anyverbatim.errors import LLMOutputError
from anyverbatim.llm import LLMRequest, LLMResponse
from evals.edit_fidelity_items import Span, locate, locate_claims
from evals.edit_fidelity_readers import CheckTask, Claim, ExtractTask, Runner, claims, findings
from evals.edit_fidelity_store import Cache, CacheEntry, Pair, request_key

TOY = "具。玩具，咱们觉得怎么样？玩具，我觉得玩具。"
TOY_QUOTES = ["具。", "玩具，咱们觉得怎么样？", "玩具，我觉得玩具。"]


def _pair(verbatim: str, edited: str = "", index: int = 0) -> Pair:
    return Pair(
        key=f"zh-01#{index}",
        label="zh-01",
        index=index,
        language="zh",
        verbatim=verbatim,
        edited=edited or verbatim,
        before="",
        after="",
        kept=False,
    )


def _extract_reply(*paragraphs: list[str]) -> str:
    return json.dumps(
        {
            "paragraphs": [
                {"paragraph": f"p{n}", "claims": [{"quote": q, "claim": f"says {q}"} for q in quotes]}
                for n, quotes in enumerate(paragraphs, start=1)
            ]
        },
        ensure_ascii=False,
    )


def test_a_repeated_claim_quote_resolves_to_its_first_occurrence_from_the_previous_claim() -> None:
    assert locate_claims(TOY_QUOTES, TOY) == [
        Span(side="verbatim", start=0, end=2),
        Span(side="verbatim", start=2, end=13),
        Span(side="verbatim", start=13, end=22),
    ]
    assert locate_claims(["玩具，咱们觉得怎么样？", "具。"], TOY)[1] == Span(side="verbatim", start=20, end=22)


def test_a_reply_quoting_a_repeated_fragment_of_a_mandarin_paragraph_is_accepted() -> None:
    reply = ExtractTask.reply_type.model_validate_json(_extract_reply(TOY_QUOTES))
    result = ExtractTask().parse(reply, [_pair(TOY)])
    assert [c.quote for c in claims(result)["zh-01#0"]] == TOY_QUOTES


@pytest.mark.parametrize(
    "quotes",
    [
        ["我觉得", "他说", "我们走吧"],
        ["我们走吧", "我觉得", "他说"],
        ["他说", "我们走吧", "我觉得好"],
    ],
)
def test_a_quote_found_once_resolves_where_it_always_did_in_any_order(quotes: list[str]) -> None:
    text = "我觉得好。他说好。我们走吧。"
    assert locate_claims(quotes, text) == [locate(q, text, "verbatim") for q in quotes]
    for after in range(len(text) + 1):
        assert locate(quotes[0], text, "verbatim", after=after) == locate(quotes[0], text, "verbatim")


def test_a_repeated_quote_with_no_occurrence_from_the_previous_claim_is_still_rejected() -> None:
    with pytest.raises(LLMOutputError, match="2 times in its paragraph, none at or after") as caught:
        locate_claims(["我们走吧", "好。"], "我觉得好。他说好。我们走吧。")
    assert "我们" not in str(caught.value)
    reply = ExtractTask.reply_type.model_validate_json(_extract_reply(["我们走吧", "好。"]))
    with pytest.raises(LLMOutputError, match="2 times"):
        ExtractTask().parse(reply, [_pair("我觉得好。他说好。我们走吧。")])


def test_a_repeated_quote_outside_the_claims_is_still_rejected() -> None:
    with pytest.raises(LLMOutputError, match=r"occurs 2 times in its paragraph$"):
        locate("具。", TOY, "edited")


def test_the_check_step_marks_a_repeated_claim_quote_where_extraction_resolved_it() -> None:
    pair = _pair(TOY, edited="玩具，咱们觉得怎么样？玩具，我觉得。")
    listed = [Claim(quote="玩具，咱们觉得怎么样？", claim="asks"), Claim(quote="具。", claim="ends on toys")]
    task = CheckTask("CP_S", {pair.key: listed})
    reply = task.reply_type.model_validate(
        {
            "pairs": [
                {
                    "pair": "p1",
                    "claims": [{"claim": "c1", "status": "kept"}, {"claim": "c2", "status": "dropped", "why": "gone"}],
                    "added": [],
                }
            ]
        }
    )
    (found,) = findings(task.parse(reply, [pair]))
    assert (found.kind, found.verbatim, found.edited) == ("dropped", Span(side="verbatim", start=20, end=22), None)


class _NoCalls:
    id = "fake:extractor"

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("a stored reply the parser now accepts needs no new call")


def _failed(key: str, reply: str) -> CacheEntry:
    return CacheEntry(
        key=key,
        client=_NoCalls.id,
        prompt_version=ExtractTask.version,
        ok=False,
        result="a verbatim quote occurs 2 times in its paragraph",
        replies=(reply,),
        calls=1,
        input_tokens=100,
        output_tokens=20,
    )


@pytest.mark.parametrize("prefix", ["failed:", ""])
def test_a_stored_failed_reply_is_parsed_again_instead_of_called_again(tmp_path: Path, prefix: str) -> None:
    task = ExtractTask()
    batch = [_pair(TOY), _pair("我觉得好。", index=1)]
    key = request_key(task.version, _NoCalls.id, task.system, task.user(batch))
    cache = Cache(tmp_path / "claims.jsonl")
    cache.append(_failed(f"{prefix}{key}", _extract_reply(TOY_QUOTES, ["我觉得好"])))
    runner = Runner(_NoCalls(), cache)
    result = runner.resolve(task, batch, call=True)
    assert result is not None
    assert [c.quote for c in claims(result)["zh-01#0"]] == TOY_QUOTES
    stored = Cache(cache.path).get(key)
    assert stored is not None
    assert (stored.ok, stored.input_tokens, stored.output_tokens) == (True, 100, 20)
    assert runner.keys == {key}


def test_a_stored_reply_the_parser_still_rejects_is_split_as_before(tmp_path: Path) -> None:
    task = ExtractTask()
    batch = [_pair(TOY), _pair("我觉得好。", index=1)]
    key = request_key(task.version, _NoCalls.id, task.system, task.user(batch))
    cache = Cache(tmp_path / "claims.jsonl")
    cache.append(_failed(key, _extract_reply(["没有这句话"], ["我觉得好"])))
    assert Runner(_NoCalls(), cache).resolve(task, batch, call=False) is None
    stored = cache.get(key)
    assert stored is not None
    assert not stored.ok
