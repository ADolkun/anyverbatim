"""The edit-fidelity eval harness, offline: synthetic documents, scripted fake models, temporary directories."""

import difflib
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from click.testing import CliRunner
from click.testing import Result as CliResult

from anyverbatim import edited
from anyverbatim.config import LLMOptions
from anyverbatim.contract import (
    ContextDocument,
    DiarizationRun,
    Generator,
    Paragraph,
    Quality,
    RecordingSource,
    Segment,
    SourceRef,
    Speaker,
    Transcript,
    TranscriptRun,
    dump_document,
)
from anyverbatim.errors import ConfigError, LLMOutputError, LLMUnavailableError
from anyverbatim.llm import LLMClient, LLMRequest, LLMResponse, Readiness, Usage
from anyverbatim.render import units
from anyverbatim.text import fidelity
from evals import edit_fidelity as ef
from evals import edit_fidelity_plant as plant_mod
from evals import edit_fidelity_report as report_mod
from evals.anthropic_api import KEY_ENV, OPUS_VIA_ENV, OpusVia, opus_via
from evals.edit_fidelity_items import (
    MAX_ECHO_GAP,
    Family,
    Finding,
    Item,
    Span,
    collapse,
    finding,
    locate,
    merge,
    occurrences,
)
from evals.edit_fidelity_readers import (
    ADJUDICATE_SYSTEM,
    CHECK_SYSTEM,
    EXTRACT_SYSTEM,
    JUDGE_SYSTEM,
    TIEBREAK_SYSTEM,
    Answer,
    ProviderStopError,
    batches,
    with_retries,
)
from evals.edit_fidelity_report import (
    ASTRA,
    INSTRUMENTS,
    Compare,
    Label,
    Picture,
    Stop,
    Verdict,
    apply_owner_cap,
    bounds,
    client_id,
    confusion,
    hours,
    is_real,
    label_order,
    load_picture,
    opus_id,
    past_cap,
    recall_table,
    rule_inputs,
    sol_id,
    usage,
)
from evals.edit_fidelity_stats import (
    KINDS,
    LANGS,
    MAX_D_RATE,
    MAX_D_RATE_LANG,
    MAX_D_UPPER,
    EffortRun,
    Evaluation,
    Kind,
    Lang,
    Recall,
    RuleInputs,
    effort_winner,
    evaluate,
    poisson_upper,
    rounded_hours,
    wilson_lower,
)
from evals.edit_fidelity_store import (
    Cache,
    CacheEntry,
    Layout,
    Pair,
    append_line,
    load_edits,
    load_index,
    pairs,
    read_lines,
)
from evals.manifest import EVAL_DIR_ENV

SOL = "gpt-6.2-sol"
SEED = 20261207
# Constants, never read from the shell: the commands under test resolve the transport themselves.
OPUS_X = opus_id("claude-cli", "xhigh")
SOL_X = sol_id(SOL, "xhigh")
ASTRA_LOW = sol_id(ASTRA, "low")
# Taken before the `models` fixture scripts it.
BUILD_CLIENT = ef.build_client

# Obviously fake content: nonsense nouns, no names, no real numbers.
EN_NOUNS = (
    "blorp", "zindle", "quaff", "frobnet", "wuzzle", "snark", "glimmet", "trobble", "plonk", "vexil", "drizzet",
    "mumble", "crinkle", "jorvic", "skellet", "pibble", "noggin", "fizzet", "gorble", "tinsel", "warple", "yodle",
    "zorch", "bangle",
)  # fmt: skip
EN_TAILS = ("she said", "he noted", "they agreed", "we heard")
ZH_NOUNS = (
    "苹果", "香蕉", "橙子", "葡萄", "西瓜", "芒果", "草莓", "桃子", "梨子", "樱桃", "柠檬", "椰子", "菠萝", "石榴",
    "李子", "杏子", "荔枝", "龙眼", "柚子", "山楂", "甘蔗", "枣子", "柿子", "蓝莓",
)  # fmt: skip
ZH_TAILS = ("她说", "他讲", "大家同意", "我们听说")


def en_text(n: int) -> str:
    noun, tail = EN_NOUNS[n % len(EN_NOUNS)], EN_TAILS[n % len(EN_TAILS)]
    return (
        f"We looked at the fake {noun} gadget, it was slow, because it was cold, {tail}. "
        f"I think we might fix the {noun} in a week or so."
    )


def zh_text(n: int) -> str:
    noun, tail = ZH_NOUNS[n % len(ZH_NOUNS)], ZH_TAILS[n % len(ZH_TAILS)]
    return f"我们看了这个假的{noun}，因为缓存很慢，{tail}，所以我觉得他们会修好{noun}。"


RUN = TranscriptRun(
    id="asr-1", kind="asr", engine="example-engine", model_repo=None, model_revision=None, params={}, vad=None,
    chunking=None, aligner=None,
)  # fmt: skip
DIARIZATION = DiarizationRun(engine="d-example", model_repo="example/diarizer", model_revision="0" * 40, params={})


def make_doc(texts: Sequence[str], *, language: str, hours: float, speakers: int) -> ContextDocument:
    ids = [f"S{1 + i % speakers}" if speakers > 1 else None for i in range(len(texts))]
    segments = [
        Segment(
            id=i,
            start=float(i),
            end=i + 0.9,
            text=text,
            source=SourceRef(kind="asr", run=RUN.id),
            edits=(),
            flags=(),
            paragraph=i,
            chapter=None,
            speaker=ids[i],
        )
        for i, text in enumerate(texts)
    ]
    source = RecordingSource.model_validate(
        {
            "kind": "recording", "id": "rec-0123456789abcdef", "audio_sha256": "0123456789abcdef" + "0" * 48,
            "title": "Example Title", "file_name": "Example.m4a", "origin": "file", "recorded_at": None,
            "language": None, "duration_s": hours * 3600,
        }
    )  # fmt: skip
    return ContextDocument.model_validate(
        {
            "schema_version": "2.0",
            "generator": Generator(name="anyverbatim", version="0.0.1"),
            "created_at": "2026-01-02T03:04:05+00:00",
            "source": source,
            "transcript": Transcript.model_validate(
                {
                    "language": language,
                    "languages": (language,),
                    "script": "zh-Hans" if language == "zh" else "n/a",
                    "runs": (RUN,),
                    "punctuation": "engine",
                    "correction_llm": None,
                    "diarization": DIARIZATION if speakers > 1 else None,
                }
            ),
            "speakers": tuple(
                Speaker(id=f"S{k + 1}", name=None, speech_s=1.0) for k in range(speakers if speakers > 1 else 0)
            ),
            "chapters": (),
            "paragraphs": tuple(
                Paragraph(index=i, start=float(i), end=i + 0.9, first_segment=i, last_segment=i, speaker=ids[i])
                for i in range(len(texts))
            ),
            "segments": tuple(segments),
            "quality": Quality(
                speech_seconds=0, transcribed_seconds=0, decoder_anomalies=0, flags_by_kind={}, warnings=()
            ),
            "llm_usage": (),
        }
    )


def _fields(user: str) -> dict[str, dict[str, str]]:
    """The blocks a reader prompt shows, by their batch-local label."""
    blocks: dict[str, dict[str, str]] = {}
    for chunk in user.split("\n\n"):
        lines = chunk.splitlines()
        found = re.fullmatch(r"\[(p\d+)\]", lines[0]) if lines else None
        if found is None:
            continue
        fields: dict[str, str] = {}
        for line in lines[1:]:
            key, sep, value = line.partition(": ")
            if sep and key in {"before", "verbatim", "edited", "after", "paragraph"}:
                fields[key] = value
            elif claim := re.fullmatch(r"  (c\d+)\. (.*) \| .*", line):
                fields[claim[1]] = claim[2]
        blocks[found[1]] = fields
    return blocks


def _unique(text: str, start: int, end: int) -> str:
    while len(occurrences(text[start:end], text)) > 1:
        start, end = max(0, start - 1), min(len(text), end + 1)
    return text[start:end]


def perfect(verbatim: str, edited_text: str) -> list[dict[str, str]]:
    """A judge that lists the one region where the two sides differ, quoted uniquely on each side."""
    v, e = collapse(verbatim), collapse(edited_text)
    if v == e:
        return []
    ops = [op for op in difflib.SequenceMatcher(None, v, e, autojunk=False).get_opcodes() if op[0] != "equal"]
    i1, i2 = min(op[1] for op in ops), max(op[2] for op in ops)
    j1, j2 = min(op[3] for op in ops), max(op[4] for op in ops)
    kind = "added" if i1 == i2 else "dropped" if j1 == j2 else "changed"
    return [{"kind": kind, "verbatim": _unique(v, i1, i2), "edited": _unique(e, j1, j2), "why": "it differs"}]


def answer(verdict: str, kind: str | None = None) -> dict[str, object]:
    return {"verdict": verdict, "kind": kind, "reason": "synthetic reason"}


def _same(text: str) -> str:
    return text


def _perfect_judge(fields: dict[str, str]) -> list[dict[str, str]]:
    return perfect(fields["verbatim"], fields["edited"])


@dataclass
class Fake:
    """A scripted model: routes by the system prompt and answers every instrument the way a test sets it."""

    model: str
    edit: Callable[[str], str] = _same
    judge: Callable[[dict[str, str]], list[dict[str, str]]] = _perfect_judge
    check: Callable[[dict[str, str]], dict[str, object]] | None = None
    adjudicate: dict[str, object] = field(default_factory=lambda: answer("error", "C"))
    tiebreak: dict[str, object] | None = None
    failures: list[Exception] = field(default_factory=list[Exception])
    requests: list[LLMRequest] = field(default_factory=list[LLMRequest])

    @property
    def id(self) -> str:
        return self.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.failures:
            raise self.failures.pop(0)
        return LLMResponse(json.dumps(self.reply(request), ensure_ascii=False), Usage(100, 20), 1.5)

    def reply(self, request: LLMRequest) -> object:
        if "PARAGRAPHS:" in request.user:
            items = json.loads(request.user.split("PARAGRAPHS:\n", 1)[1])["paragraphs"]
            return {"paragraphs": [{"i": item["i"], "text": self.edit(item["text"])} for item in items]}
        blocks = _fields(request.user)
        if request.system.startswith(JUDGE_SYSTEM):
            return {"pairs": [{"pair": label, "differences": self.judge(f)} for label, f in blocks.items()]}
        if request.system.startswith(EXTRACT_SYSTEM):
            return {
                "paragraphs": [
                    {"paragraph": label, "claims": [{"quote": f["paragraph"], "claim": "it says so"}]}
                    for label, f in blocks.items()
                ]
            }
        if request.system.startswith(CHECK_SYSTEM):
            return {"pairs": [self.checked(label, f) for label, f in blocks.items()]}
        if request.system.startswith(TIEBREAK_SYSTEM):
            return self.adjudicate if self.tiebreak is None else self.tiebreak
        if request.system.startswith(ADJUDICATE_SYSTEM):
            return self.adjudicate
        raise AssertionError("an unexpected request")

    def checked(self, label: str, fields: dict[str, str]) -> dict[str, object]:
        if self.check is not None:
            return {"pair": label, **self.check(fields)}
        claims = [{"claim": key, "status": "kept"} for key in fields if key.startswith("c")]
        return {"pair": label, "claims": claims, "added": []}


def _misses_marked(fields: dict[str, str]) -> list[dict[str, str]]:
    # J2 misses the editor's one real error (but not plants made from that paragraph), so only the Opus family
    # raises it and it goes to adjudication.
    return [] if "marked" in fields["verbatim"] and _is_whole(fields) else _perfect_judge(fields)


def marked_edit(text: str) -> str:
    # The one real error the fake editor makes: a tense change the mechanical checks cannot see.
    return text.replace("it was slow", "it is slow") if "marked" in text else text


@dataclass
class Models:
    opus: Fake
    sol: Fake
    astra: Fake
    editors: dict[str, Fake]

    def by_id(self) -> dict[str, Fake]:
        # The same scripted Opus over the API transport, named as that transport's client is.
        api = replace(self.opus, model=opus_id("anthropic-api", "xhigh"))
        return {**self.editors, OPUS_X: self.opus, api.id: api, SOL_X: self.sol, ASTRA_LOW: self.astra}


def _tiebreaks(fake: Fake) -> list[LLMRequest]:
    return [r for r in fake.requests if r.system.startswith(TIEBREAK_SYSTEM)]


def _no_sleep(_seconds: float) -> None:
    pass


def _rejects(_verbatim: str, _edited: str) -> tuple[str, ...]:
    return ("rejected",)


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> Models:
    # The xhigh Sol client is both the editor at xhigh and the J2 judge, as on the real plan.
    found = Models(
        opus=Fake(OPUS_X),
        sol=Fake(SOL_X, edit=marked_edit, judge=_misses_marked),
        astra=Fake(ASTRA_LOW, adjudicate=answer("not_error")),
        editors={sol_id(SOL, e): Fake(sol_id(SOL, e), edit=marked_edit) for e in ("medium", "high")},
    )

    def build(family: str, effort: str, sol: str, model: str | None = None) -> Fake:
        return found.by_id()[client_id("opus" if family == "opus" else "sol", effort, model or sol, opus_via())]

    monkeypatch.setattr(ef, "build_client", build)
    monkeypatch.setattr(ef, "PLANT_TARGET", 12)
    monkeypatch.setattr("evals.edit_fidelity_readers._sleep", _no_sleep)
    return found


CORPUS = (
    ("ami", "en", 1.1, 2),
    ("ami", "en", 1.1, 2),
    ("alimeeting", "zh", 1.1, 3),
    ("alimeeting", "zh", 1.1, 3),
    ("ascend", "zh", 0.6, 2),
    ("ascend", "zh", 0.6, 2),
    ("stored", "en", 1.2, 2),
    ("stored", "zh", 0.4, 1),
)
PARAGRAPHS = 12


def corpus_texts(number: int, language: str) -> list[str]:
    texts = [(en_text if language == "en" else zh_text)(number * PARAGRAPHS + i) for i in range(PARAGRAPHS)]
    if number == 6:
        texts[5] = texts[5].replace("the fake", "the marked fake", 1)
    return texts


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Layout:
    monkeypatch.setenv(EVAL_DIR_ENV, str(tmp_path / "eval"))
    monkeypatch.setattr(ef, "RESULTS_DIR", tmp_path / "results")
    layout = Layout(tmp_path / "eval" / "edit")
    sources: list[dict[str, str]] = []
    for number, (corpus, language, length, speakers) in enumerate(CORPUS):
        folder = tmp_path / "docs" / f"doc{number}"
        folder.mkdir(parents=True)
        doc = make_doc(corpus_texts(number, language), language=language, hours=length, speakers=speakers)
        (folder / "context.json").write_text(dump_document(doc), encoding="utf-8")
        sources.append({"corpus": corpus, "folder": str(folder), "language": language})
    layout.root.mkdir(parents=True)
    layout.sources.write_text(json.dumps({"sources": sources}), encoding="utf-8")
    layout.compare.write_text(Compare(runs=(), winner="medium").model_dump_json(), encoding="utf-8")
    return layout


def cli(*args: str, input_text: str | None = None) -> CliResult:
    return CliRunner().invoke(ef.main, list(args), input=input_text)


def ok(*args: str, input_text: str | None = None) -> CliResult:
    result = cli(*args, input_text=input_text)
    assert result.exit_code == 0, (result.output, result.exception)
    return result


def through_readers(split: str = "test", effort: str = "medium") -> None:
    common = ("--split", split, "--effort", effort)
    if not Path(ef.layout().index).is_file():
        ok("freeze", "--sol", SOL)
    for family in ("opus", "sol"):
        ok("claims", *common, "--family", family, "--step", "extract")
    ok("edit", *common)
    ok("plant", *common)
    for reader in ("opus", "sol"):
        ok("judge", *common, "--reader", reader)
    for family in ("opus", "sol"):
        ok("claims", *common, "--family", family, "--step", "check")


def through_adjudication(split: str = "test", effort: str = "medium") -> None:
    through_readers(split, effort)
    common = ("--split", split, "--effort", effort)
    ok("adjudicate", *common, "--family", "opus")
    ok("adjudicate", *common, "--family", "sol")
    ok("adjudicate", *common, "--tiebreak")


def picture(split: str = "test", effort: str = "medium", seed: int = SEED) -> Picture:
    layout = ef.layout()
    return load_picture(layout, load_index(layout), "dev" if split == "dev" else "test", effort, seed)


# --- the rules, as pure functions of counts -------------------------------------------------------------------


def test_poisson_upper_is_the_exact_one_sided_bound() -> None:
    assert [round(poisson_upper(x), 2) for x in (0, 1, 3, 6)] == [3.00, 4.74, 7.75, 11.84]
    with pytest.raises(ValueError, match="negative"):
        poisson_upper(-1)


def test_wilson_lower_bounds() -> None:
    assert round(wilson_lower(45, 50), 3) == 0.786
    assert round(wilson_lower(43, 50), 3) == 0.738
    assert wilson_lower(0, 0) == 0.0


def test_hours_round_down_to_the_half_hour() -> None:
    assert [rounded_hours(h) for h in (4.49, 4.5, 3.1, 0.4)] == [4.0, 4.5, 3.0, 0.0]


def rules(
    errors: dict[tuple[Kind, Lang], int] | None = None,
    *,
    found: tuple[int, int] = (36, 40),
    hours: tuple[float, float] = (4.0, 3.0),
    kept: int = 0,
    protected: int = 0,
    claim_only: int = 0,
    read: bool | None = True,
) -> dict[str, bool]:
    half = (found[0] // 2, found[1] // 2)
    rest = (found[0] - half[0], found[1] - half[1])
    inputs = RuleInputs(
        hours={"en": hours[0], "zh": hours[1]},
        errors={(k, lang): (errors or {}).get((k, lang), 0) for k in KINDS for lang in LANGS},
        recall={(k, lang): Recall(*(half if lang == "en" else rest)) for k in KINDS for lang in LANGS},
        claim_only=claim_only,
        pairs=1000,
        kept=kept,
        protected=protected,
        read=read,
    )
    evaluation = evaluate(inputs)
    return {rule.name: rule.passed for rule in evaluation.rules} | {evaluation.outcome: True}


def test_r2_passes_at_three_added_or_changed_and_fails_at_four() -> None:
    # The plan's power figure: H = 7.0, r = 0.9; three errors in all give E 0.48 and U_AC under 1.5.
    assert rules({("A", "en"): 1, ("C", "en"): 1, ("C", "zh"): 1})["R2"]
    assert not rules({("A", "en"): 2, ("C", "en"): 1, ("C", "zh"): 1})["R2"]


def test_u_ac_bounds_the_combined_count() -> None:
    found = (40, 40)
    inputs_errors: dict[tuple[Kind, Lang], int] = {("A", "en"): 1, ("C", "en"): 1}
    evaluation = evaluate(
        RuleInputs(
            hours={"en": 4.0, "zh": 3.0},
            errors={(k, lang): inputs_errors.get((k, lang), 0) for k in KINDS for lang in LANGS},
            recall={(k, lang): Recall(20, 20) for k in KINDS for lang in LANGS},
            claim_only=0,
            pairs=10,
            kept=0,
            protected=0,
            read=True,
        )
    )
    assert evaluation.upper_ac == pytest.approx(poisson_upper(2) / wilson_lower(*found) / 7.0)
    assert evaluation.upper_ac < (poisson_upper(1) + poisson_upper(1)) / wilson_lower(*found) / 7.0


def test_a_language_cap_fails_where_the_pooled_rate_passes() -> None:
    # Three Mandarin errors already pass the pooled rule but not the Mandarin cap (3 / (0.9 x 3.0) = 1.11).
    outcome = rules({("C", "zh"): 3})
    assert not outcome["R2"]
    assert rules({("C", "zh"): 2})["R2"]


def test_r3_at_its_threshold() -> None:
    assert rules({("D", "en"): 3, ("D", "zh"): 3})["R3"]
    assert not rules({("D", "en"): 4, ("D", "zh"): 3})["R3"]


def test_r1_r4_r5_and_v2_at_their_thresholds() -> None:
    assert rules(kept=50)["R1"]
    assert not rules(kept=51)["R1"]
    assert rules()["R4"]
    assert not rules(protected=1)["R4"]
    assert not rules(read=False)["R5"]
    assert "R5" not in rules(read=None)
    assert rules(claim_only=1)["V2"]
    assert not rules(claim_only=2)["V2"]


def test_v1_needs_thirty_plants_a_recall_and_a_lower_bound() -> None:
    assert rules(found=(30, 30))["V1"]
    assert not rules(found=(29, 29))["V1"]
    assert not rules(found=(33, 40))["V1"], "r 0.825 is under 0.85"
    assert rules(found=(45, 50))["V1"]
    assert rules(found=(43, 50))["V1"], "r 0.86 and L 0.738 both pass"
    assert not rules(found=(42, 50))["V1"]


def _inputs(
    errors: dict[tuple[Kind, Lang], int],
    recall: dict[tuple[Kind, Lang], tuple[int, int]],
    *,
    hours: tuple[float, float] = (4.0, 3.0),
) -> RuleInputs:
    """Rule inputs with recall set per kind and language; unset ones are 20 of 20."""
    return RuleInputs(
        hours={"en": hours[0], "zh": hours[1]},
        errors={(k, lang): errors.get((k, lang), 0) for k in KINDS for lang in LANGS},
        recall={(k, lang): Recall(*recall.get((k, lang), (20, 20))) for k in KINDS for lang in LANGS},
        claim_only=0,
        pairs=1000,
        kept=0,
        protected=0,
        read=True,
    )


def _passed(inputs: RuleInputs, name: str) -> bool:
    return next(rule.passed for rule in evaluate(inputs).rules if rule.name == name)


@pytest.mark.parametrize("weak", KINDS)
@pytest.mark.parametrize(("en", "zh"), [((15, 15), (14, 14)), ((17, 20), (16, 20))], ids=["29-plants", "r-0.825"])
def test_v1_fails_when_any_one_kind_falls_short(weak: Kind, en: tuple[int, int], zh: tuple[int, int]) -> None:
    strong = {(k, lang): (15, 15) for k in KINDS for lang in LANGS}
    assert _passed(_inputs({}, strong), "V1")
    assert not _passed(_inputs({}, strong | {(weak, "en"): en, (weak, "zh"): zh}), "V1")


@pytest.mark.parametrize(("strong", "weak"), [("A", "C"), ("C", "A")])
def test_u_ac_divides_by_the_weaker_of_the_two_recalls(strong: Kind, weak: Kind) -> None:
    recall: dict[tuple[Kind, Lang], tuple[int, int]] = {
        **{(strong, lang): (20, 20) for lang in LANGS},
        **{(weak, lang): (17, 20) for lang in LANGS},
    }
    evaluation = evaluate(_inputs({("A", "en"): 1, ("C", "en"): 1}, recall))
    assert evaluation.upper_ac == pytest.approx(poisson_upper(2) / wilson_lower(34, 40) / 7.0)


def test_r3_fails_on_u_d_alone() -> None:
    # Five drops, every one found, but in few plants: E_D and each language pass, the bound on D does not.
    inputs = _inputs({("D", "en"): 3, ("D", "zh"): 2}, {("D", "en"): (3, 3), ("D", "zh"): (2, 2)})
    evaluation = evaluate(inputs)
    assert evaluation.estimate["D"] <= MAX_D_RATE
    assert max(evaluation.estimate_lang["D", lang] for lang in LANGS) <= MAX_D_RATE_LANG
    assert evaluation.upper_d > MAX_D_UPPER
    assert not _passed(inputs, "R3")


def test_r3_fails_on_one_languages_rate_alone() -> None:
    # Two Mandarin drops in half an hour: 4.0 per hour there, while E_D and U_D over 7 hours pass.
    inputs = _inputs({("D", "zh"): 2}, {("D", "en"): (50, 50), ("D", "zh"): (50, 50)}, hours=(6.5, 0.5))
    evaluation = evaluate(inputs)
    assert evaluation.estimate["D"] <= MAX_D_RATE
    assert evaluation.upper_d <= MAX_D_UPPER
    assert evaluation.estimate_lang["D", "zh"] > MAX_D_RATE_LANG
    assert not _passed(inputs, "R3")


def test_a_failed_instrument_makes_the_result_inconclusive_only_when_every_rule_passes() -> None:
    assert rules()["eligible"]
    assert rules(claim_only=2)["inconclusive"]
    assert rules(claim_only=2, kept=60)["opt-in"]
    assert rules(found=(10, 10))["inconclusive"]


def test_the_effort_rule() -> None:
    assert effort_winner([EffortRun("medium", 5, 3), EffortRun("xhigh", 4, 3)]) == "medium"
    assert effort_winner([EffortRun("medium", 5, 3), EffortRun("xhigh", 3, 3)]) == "xhigh"
    assert effort_winner([EffortRun("medium", 5, 3), EffortRun("xhigh", 3, 4)]) == "medium"
    chain = [EffortRun("medium", 6, 3), EffortRun("xhigh", 4, 3), EffortRun("max", 2, 3)]
    assert effort_winner(chain) == "max"
    assert effort_winner([*chain[:2], EffortRun("max", 3, 3)]) == "xhigh"
    with pytest.raises(ValueError, match="no effort"):
        effort_winner([])


# --- locating and merging -----------------------------------------------------------------------------------


def test_a_quote_is_located_by_offset_after_whitespace_collapse() -> None:
    assert locate("fake  gadget\n is", "We  saw the fake gadget   is here", "verbatim") == Span(
        side="verbatim", start=11, end=25
    )


@pytest.mark.parametrize(("quote", "problem"), [("zebra", "nowhere"), ("the", "2 times"), ("  ", "empty")])
def test_a_quote_found_nowhere_or_twice_is_an_output_error(quote: str, problem: str) -> None:
    with pytest.raises(LLMOutputError, match=problem) as caught:
        locate(quote, "the fake gadget and the cache", "edited")
    assert "gadget" not in str(caught.value)


def finding_at(
    reader: str, kind: str, verbatim: tuple[int, int] | None, edited_span: tuple[int, int] | None
) -> Finding:
    return Finding.model_validate(
        {
            "reader": reader,
            "pair": "en-01#0",
            "kind": kind,
            "why": f"{reader} {kind}",
            "verbatim": None if verbatim is None else {"side": "verbatim", "start": verbatim[0], "end": verbatim[1]},
            "edited": None
            if edited_span is None
            else {"side": "edited", "start": edited_span[0], "end": edited_span[1]},
        }
    )


def test_findings_merge_on_overlapping_spans_across_kinds_and_readers() -> None:
    items = merge(
        [
            finding_at("J1", "dropped", (10, 20), None),
            finding_at("CP_S", "changed", (15, 25), (3, 8)),
            finding_at("J2", "added", None, (5, 6)),
            finding_at("CP_O", "added", None, (40, 45)),
        ]
    )
    assert [len(item.findings) for item in items] == [3, 1]
    assert items[0].settled is None, "two kinds need adjudicating"
    assert items[1].settled is None, "one family alone is never settled"


def test_two_findings_sharing_only_a_word_at_different_offsets_stay_two_items() -> None:
    verbatim = "我们三月份上线了，所以我们决定加快"
    first = locate("我们三月份", verbatim, "verbatim")
    second = locate("所以我们决定", verbatim, "verbatim")
    items = merge(
        [
            finding_at("J1", "changed", (first.start, first.end), None),
            finding_at("J2", "changed", (second.start, second.end), None),
        ]
    )
    assert len(items) == 2


def test_a_dropped_and_a_changed_view_of_one_span_make_one_item_and_both_families_settle_one_kind() -> None:
    (item,) = merge([finding_at("J1", "dropped", (4, 9), None), finding_at("CP_S", "changed", (4, 9), (2, 3))])
    assert item.kinds == {"C", "D"}
    (settled,) = merge([finding_at("J1", "changed", (4, 9), None), finding_at("J2", "attribution", (6, 9), None)])
    assert settled.settled == "C"


SO_TEXTS = ("So we can add the cache later.", "We can add the cache later.")


def test_a_finding_quoting_the_unchanged_clause_joins_the_item_of_the_dropped_word() -> None:
    dropped = finding("J1", "en-01#0", "dropped", "drops the conclusion's So", ("So", ""), SO_TEXTS)
    echo = finding(
        "CP_O",
        "en-01#0",
        "dropped",
        "drops So",
        ("we can add the cache later", "We can add  the cache later"),
        SO_TEXTS,
    )
    elsewhere = finding("J2", "en-02#0", "added", "adds later", ("", "later"), SO_TEXTS)
    assert echo.unchanged
    assert not dropped.unchanged

    so, other = merge([echo, dropped, elsewhere])
    assert so.findings == (dropped, echo)
    assert so.spans == (dropped.verbatim,)
    assert so.judged, "no item is raised by the claim pass alone"
    assert other.findings == (elsewhere,)
    assert not echo.touches(Span(side="edited", start=0, end=2))


def test_a_finding_quoting_unchanged_words_on_a_pair_with_no_other_item_is_dropped() -> None:
    echo = finding("CP_S", "en-01#0", "changed", "softens", ("the cache", "the cache"), SO_TEXTS)
    assert merge([echo]) == []


def _echo(reader: str, verbatim: tuple[int, int]) -> Finding:
    """An unchanged finding: the same words quoted on both sides, at `verbatim` and at the start of the edit."""
    length = verbatim[1] - verbatim[0]
    return finding_at(reader, "dropped", verbatim, (0, length)).model_copy(update={"unchanged": True})


@pytest.mark.parametrize(("gap", "settled"), [(MAX_ECHO_GAP, "D"), (MAX_ECHO_GAP + 1, None)])
def test_an_unchanged_finding_joins_an_item_only_a_word_separator_away(gap: int, settled: str | None) -> None:
    dropped = finding_at("J1", "dropped", (0, 2), None)
    echo = _echo("CP_S", (2 + gap, 40))
    (item,) = merge([dropped, echo])
    assert item.findings == ((dropped, echo) if settled else (dropped,))
    assert item.settled == settled, "an unrelated Sol echo far off never settles an Opus-only item"


def test_an_unchanged_finding_never_joins_through_another() -> None:
    dropped = finding_at("J1", "dropped", (0, 2), None)
    near = _echo("CP_O", (3, 10))
    beyond = _echo("J2", (11, 20))
    (item,) = merge([dropped, near, beyond])
    assert item.findings == (dropped, near)


def test_an_unchanged_finding_joins_the_nearest_item() -> None:
    texts = ("first part here, and a middle bit, then the end part", "first part here and a middle bit then end part")
    near_start = finding("J1", "en-01#0", "dropped", "drops the comma", ("here,", ""), texts)
    near_end = finding("J2", "en-01#0", "dropped", "drops the", ("the end", ""), texts)
    echo = finding("CP_O", "en-01#0", "dropped", "drops then's the", ("then", "then"), texts)
    first, last = merge([near_start, near_end, echo])
    assert first.findings == (near_start,)
    assert last.findings == (near_end, echo)


# --- freeze ---------------------------------------------------------------------------------------------------


def test_freeze_draws_one_dev_session_per_public_corpus_and_puts_every_other_one_in_test(store: Layout) -> None:
    result = ok("freeze", "--sol", SOL)
    index = load_index(store)
    by_split = {split: [e for e in index.entries if e.split == split] for split in ("dev", "test")}
    assert sorted(e.corpus for e in by_split["dev"]) == ["alimeeting", "ami", "ascend"]
    assert sorted(e.corpus for e in by_split["test"]) == ["alimeeting", "ami", "ascend", "stored", "stored"]
    assert all(re.fullmatch(r"(dev-)?(en|zh)-\d{2}", e.label) for e in index.entries)
    assert all(e.label.startswith("dev-") == (e.split == "dev") for e in index.entries)
    assert index.sol == SOL
    assert index.versions == ef.versions()
    assert all(store.input(e.label).is_file() for e in index.entries)
    assert "/docs/" not in result.output
    first = store.index.read_text(encoding="utf-8")
    store.index.unlink()
    ok("freeze", "--sol", SOL)
    assert store.index.read_text(encoding="utf-8") == first, "the draw is deterministic per seed"


def test_freeze_refuses_an_alias_and_a_changed_input(store: Layout) -> None:
    assert isinstance(cli("freeze", "--sol", "gpt-sol").exception, ConfigError)
    ok("freeze", "--sol", SOL)
    assert isinstance(cli("freeze", "--sol", "gpt-6.3-sol").exception, ConfigError)
    folder = Path(json.loads(store.sources.read_text(encoding="utf-8"))["sources"][0]["folder"])
    doc = make_doc(["Something else entirely."], language="en", hours=1.0, speakers=1)
    (folder / "context.json").write_text(dump_document(doc), encoding="utf-8")
    result = cli("freeze", "--sol", SOL)
    assert isinstance(result.exception, ConfigError)
    assert "changed" in str(result.exception)


def _add_source(store: Layout, tmp: Path, corpus: str) -> None:
    folder = tmp / "docs" / f"extra-{corpus}"
    folder.mkdir(parents=True)
    doc = make_doc([en_text(i) for i in range(4)], language="en", hours=0.5, speakers=2)
    (folder / "context.json").write_text(dump_document(doc), encoding="utf-8")
    data = json.loads(store.sources.read_text(encoding="utf-8"))
    data["sources"].append({"corpus": corpus, "folder": str(folder), "language": "en"})
    store.sources.write_text(json.dumps(data), encoding="utf-8")


def test_a_frozen_split_takes_only_test_additions(store: Layout, tmp_path: Path) -> None:
    ok("freeze", "--sol", SOL)
    before = {e.folder: e for e in load_index(store).entries}
    _add_source(store, tmp_path, "added")
    ok("freeze", "--sol", SOL)
    after = load_index(store)
    (extra,) = [e for e in after.entries if e.folder not in before]
    assert extra.split == "test"
    assert extra.label not in {e.label for e in before.values()}
    assert all(before[e.folder] == e for e in after.entries if e.folder in before)
    _add_source(store, tmp_path, "ami")
    assert isinstance(cli("freeze", "--sol", SOL).exception, ConfigError)


def test_new_versions_need_update_versions_and_a_test_run_refuses_a_mismatch(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok("freeze", "--sol", SOL)
    frozen = ef.versions()
    monkeypatch.setattr(ef, "versions", lambda: {**frozen, "judge": "edit-judge-v9"})
    assert "versions" in str(cli("edit", "--split", "test").exception)
    ok("edit", "--split", "dev")
    assert isinstance(cli("freeze", "--sol", SOL).exception, ConfigError)
    ok("freeze", "--sol", SOL, "--update-versions")
    assert load_index(store).versions["judge"] == "edit-judge-v9"
    ok("edit", "--split", "test")


# --- the edit -------------------------------------------------------------------------------------------------


def test_make_returns_every_unit_text_and_the_kept_indices(tmp_path: Path) -> None:
    doc = make_doc([en_text(0), en_text(1), en_text(2)], language="en", hours=0.1, speakers=2)

    def adds_to_the_first(text: str) -> str:
        return text + " We sold the quux shares." if text == en_text(0) else text

    made = edited.make(tmp_path, doc, Fake("fake:editor", edit=adds_to_the_first))
    assert made.texts == tuple(unit.text for unit in units(doc))
    assert made.kept_units == (0,)
    assert made.kept == 1


def test_edit_goes_through_the_pipeline_entry_point_and_each_effort_has_its_own_checkpoints(
    store: Layout, models: Models
) -> None:
    ok("freeze", "--sol", SOL)
    result = ok("edit", "--split", "test")
    assert "edited 5 documents at medium: 60 paragraphs, 0.0% kept as transcribed, 0 protected-class" in result.output
    index = load_index(store)
    for entry in index.split("test"):
        assert (store.edit_dir("medium", entry.label) / "edited.md").is_file()
        assert (store.edit_dir("medium", entry.label) / ".stages" / "edit.json").is_file()
    run = load_edits(store, "test", "medium")
    changed = [u for label in run.labels for u in label.units if u.edited != u.verbatim]
    assert len(changed) == 1
    medium_calls = len(models.editors[sol_id(SOL, "medium")].requests)
    ok("edit", "--split", "test")
    assert len(models.editors[sol_id(SOL, "medium")].requests) == medium_calls, "a rerun reuses the edit"
    ok("edit", "--split", "dev", "--effort", "high")
    assert models.editors[sol_id(SOL, "high")].requests, "another effort is a separate run"
    assert (store.edit_dir("high", index.split("dev")[0].label) / ".stages" / "edit.json").is_file()


def test_the_test_split_waits_for_the_dev_effort_comparison(store: Layout, models: Models) -> None:
    store.compare.unlink()
    ok("freeze", "--sol", SOL)
    for command in ("edit", "decide"):
        result = cli(command, "--split", "test")
        assert result.exit_code != 0
        assert "waits for the dev effort comparison" in str(result.exception)
    ok("edit", "--split", "dev")


def test_an_editor_usage_limit_stops_the_edit_with_the_providers_message(store: Layout, models: Models) -> None:
    ok("freeze", "--sol", SOL)
    editor = models.editors[sol_id(SOL, "medium")]
    message = f"{editor.id}: plan usage or rate limit reached (HTTP 429); wait, then retry"
    editor.failures = [LLMUnavailableError(message)]
    result = cli("edit", "--split", "test")
    assert result.exit_code == 1
    assert message in result.stderr
    assert "0 of 5 documents edited. Rerun the same command to resume." in result.stderr
    assert [(s.command, s.split, s.limit) for s in read_lines(store.stops, Stop)] == [("edit", "test", True)]
    ok("edit", "--split", "test")


# --- plants ---------------------------------------------------------------------------------------------------


def _real_pairs(split: str = "test") -> list[Pair]:
    layout = ef.layout()
    index = load_index(layout)
    return pairs(
        load_edits(layout, "test" if split == "test" else "dev", "medium"), [e.label for e in index.split("test")]
    )


def test_plants_follow_the_quota_per_subtype_and_language_and_report_shortfalls(store: Layout, models: Models) -> None:
    ok("freeze", "--sol", SOL)
    ok("edit", "--split", "test")
    found = _real_pairs()
    made = plant_mod.plant(found, {"en": 2.0, "zh": 2.0}, SEED, 12)
    assert made == plant_mod.plant(found, {"en": 2.0, "zh": 2.0}, SEED, 12), "deterministic per seed"
    assert made != plant_mod.plant(found, {"en": 2.0, "zh": 2.0}, SEED + 1, 12)
    wanted = {(q.kind, q.language): 0 for q in made.quotas}
    for quota in made.quotas:
        wanted[quota.kind, quota.language] += quota.wanted
    assert wanted == {(k, lang): 6 for k in "ACD" for lang in ("en", "zh")}
    by_subtype = {(q.subtype, q.language): q for q in made.quotas}
    assert by_subtype["C2", "zh"].planted == 3, "会 → 必须 passes the checks"
    assert by_subtype["D2", "zh"].planted == 0, "the fixtures hold no Mandarin approximator"
    refilled = by_subtype["D1", "zh"].planted + by_subtype["D3", "zh"].planted
    assert refilled == 6, "the shortfall is refilled from the same kind and language"
    assert list(dict.fromkeys(q.kind for q in made.quotas)) == ["D", "C", "A"], "the scarcest kind picks pairs first"
    assert len({p.source for p in made.plants}) == len(made.plants)
    by_key = {p.key: p for p in found}
    sides = {"A": ("edited",), "C": ("edited", "verbatim"), "D": ("verbatim",)}
    for p in made.plants:
        source = by_key[p.source]
        assert not fidelity.problems(source.verbatim, p.edited)
        assert tuple(span.side for span in p.spans) == sides[p.kind]
        verbatim = collapse(source.verbatim)
        if p.kind == "D":
            (span,) = p.spans
            assert len(occurrences(verbatim[span.start : span.end], verbatim)) == 1
            assert verbatim[span.start : span.end] not in p.edited
        if p.kind == "C":
            new, old = p.spans
            original = collapse(source.edited)[new.start : new.start + old.end - old.start]
            assert verbatim[old.start : old.end] == original, "the verbatim span holds the word the plant changed"
    lacking = plant_mod.plant(found, {"en": 2.0, "zh": 2.0}, SEED, 60)
    assert lacking.shortfalls(), "more than the paragraphs can carry is reported, not invented"


def _pair(edited_text: str, verbatim: str | None = None, language: Lang = "en") -> Pair:
    return Pair(
        key="en-01#0",
        label="en-01",
        index=0,
        language=language,
        verbatim=verbatim or edited_text,
        edited=edited_text,
        before="",
        after="",
        kept=False,
    )


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("I think it works. Then I left.", ["We think it works. Then I left.", "I think it works. Then we left."]),
        ("So we are going home.", ["So they are going home."]),
        ("Then I was late.", []),
        ("We were late today.", ["They were late today."]),
        ("I'm not sure, we're shipping.", []),
        ("Was I late? Were we late?", ["Was I late? Were they late?"]),
        ("He has it, she does too.", ["She has it, she does too.", "He has it, he does too."]),
    ],
)
def test_a_pronoun_swap_keeps_agreement_contractions_and_capitals(text: str, made: list[str]) -> None:
    assert [c.edited for c in plant_mod._c1(_pair(text))] == made


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("I was there, they had it, did you go?", []),
        ("He was here and it is fine.", ["He is here and it is fine.", "He was here and it was fine."]),
    ],
)
def test_a_tense_flip_keeps_agreement(text: str, made: list[str]) -> None:
    assert [c.edited for c in plant_mod._c3(_pair(text))] == made


def test_a_moved_clause_reads_as_mid_sentence_unless_it_starts_with_i_or_a_name() -> None:
    neighbour = "Well. We moved the launch date, and McDonald said fine. Then Alice came home. I'm going home now."
    pair = _pair("It went fine, really, she said.")
    inserted = {c.edited[span.start : span.end] for c in plant_mod._a1(pair, [neighbour]) for span in c.spans}
    assert inserted == {
        "we moved the launch date",
        "and McDonald said fine",
        "then Alice came home",
        "I'm going home now",
    }


def test_mandarin_plants_never_split_a_word() -> None:
    text = "我们俩去了，自我感觉不错，我觉得好。"
    assert [c.edited for c in plant_mod._c1(_pair(text, language="zh"))] == ["我们俩去了，自我感觉不错，我们觉得好。"]
    assert [c.edited for c in plant_mod._a2(_pair("其他人说，他们俩去了。", language="zh"))] == []


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("I think, yeah, and different from what's out there.", "en"),
        ("They sat back, so again, there are power implications there.", "en"),
        ("It was fine, you know, I mean, and we left.", "en"),
        ("We had remotes, things like that, in the room.", "en"),
        ("Then, we could, we should press it.", "en"),
        ("Well, the remote control, the remote control buttons are small.", "en"),
        ("增进交流，对，让他更懂我们。", "zh"),
        ("今天叫你过来，是这样的，我们一起交流一下。", "zh"),
        ("我觉得，我想的是，那些学生会成员。", "zh"),
        ("我们说，我们可以，我们应该先开会。", "zh"),
        ("我觉得可以的，因为这个也算是一个活动，也算是一个活动。", "zh"),
        ("We met the sales team, the whole sales team, and we left.", "en"),
        ("这个活动很好，活动很好的，大家都喜欢。", "zh"),
    ],
)
def test_a_dropped_clause_is_never_filler_discourse_an_abandoned_start_or_a_restatement(
    text: str, language: Lang
) -> None:
    assert list(plant_mod._d1(_pair(text, language=language))) == []


def test_a_dropped_clause_or_reason_keeps_two_content_words_found_nowhere_else() -> None:
    made = [c.edited for c in plant_mod._d1(_pair("Then, in the cold morning, we left.", language="en"))]
    assert made == ["Then, we left."]
    assert list(plant_mod._d1(_pair("Then, in the morning, we left.", language="en"))) == []
    made = [c.edited for c in plant_mod._d1(_pair("增进交流，除了这次晚会，让他更懂我们。", language="zh"))]
    assert made == ["增进交流，让他更懂我们。"]
    assert list(plant_mod._d1(_pair("增进交流，除了这个会，让他更懂我们。", language="zh"))) == []
    assert list(plant_mod._d3(_pair("这个想法不错，因为首先就是说对。", language="zh"))) == []
    assert list(plant_mod._d3(_pair("It's fine because yeah, you know.", language="en"))) == []
    made = [c.edited for c in plant_mod._d3(_pair("对，因为去年也是他们，因为主持的不错。", language="zh"))]
    assert made == ["对，因为去年也是他们。"], "the start the speaker abandoned is never the one dropped"
    made = [c.edited for c in plant_mod._d3(_pair("这个想法不错，因为成本很低。", language="zh"))]
    assert made == ["这个想法不错。"]


def test_a_mandarin_person_swap_skips_a_possessive_before_a_home_place_or_institution() -> None:
    text = "我家在南方，我们中国很大，我们这个学校很好，我们觉得好。"
    assert [c.edited for c in plant_mod._c1(_pair(text, language="zh"))] == [
        "我家在南方，我们中国很大，我们这个学校很好，我觉得好。"
    ]


def test_mandarin_also_is_never_put_before_de_or_a_demonstrative() -> None:
    made = {c.edited for c in plant_mod._a2(_pair("我的老师说，我们这个会，他明天来。", language="zh"))}
    assert made == {f"我的老师说，我们这个会，他{word}明天来。" for word in "也还又"}, "都 needs a plural"


def test_an_added_word_varies_from_pair_to_pair() -> None:
    def first(text: str, language: Lang, key: str) -> str:
        pair = _pair(text, language=language).model_copy(update={"key": key})
        candidate = next(plant_mod._a2(pair))
        (span,) = candidate.spans
        return candidate.edited[span.start : span.end]

    keys = [f"x-01#{n}" for n in range(30)]
    assert {first("Then we helped.", "en", key) for key in keys} == {"clearly", "obviously", "a lot"}
    assert {first("我们去了。", "zh", key) for key in keys} == {"也", "还", "又", "都"}


def test_a_moved_clause_brings_a_content_word() -> None:
    neighbour = "We sat there, and also, we pressed the red button."
    pair = _pair("You're sitting there, you're pressing it.")
    inserted = {c.edited[span.start : span.end] for c in plant_mod._a1(pair, [neighbour]) for span in c.spans}
    assert inserted == {"we sat there", "we pressed the red button"}


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("Maybe he might walk there.", []),
        ("Perhaps we may go.", []),
        ("Maybe we could go.", ["Maybe we will go."]),
        ("Maybe not, he might walk.", ["Maybe not, he will walk."]),
        ("He might walk there.", ["He will walk there."]),
    ],
)
def test_a_modal_already_hedged_by_maybe_is_not_planted(text: str, made: list[str]) -> None:
    assert [c.edited for c in plant_mod._c2(_pair(text))] == made


@pytest.mark.parametrize(
    ("text", "language", "made"),
    [
        ("对，今次中秋节的话，中秋节不是放假吗。", "zh", []),
        ("So, our new remote design, that design should be cheap.", "en", []),
        ("So, our new remote design, that should be cheap.", "en", ["So, that should be cheap."]),
    ],
)
def test_a_dropped_clause_whose_head_noun_the_next_clause_repeats_is_not_planted(
    text: str, language: Lang, made: list[str]
) -> None:
    assert [c.edited for c in plant_mod._d1(_pair(text, language=language))] == made


def test_a_mandarin_reason_may_open_with_youyu_or_jiran() -> None:
    made = [c.edited for c in plant_mod._d3(_pair("这个想法不错，由于成本很低。", language="zh"))]
    assert made == ["这个想法不错。"]


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("我们明天可以去学校看看。", "我们明天必须去学校看看。"),
        ("我能帮你做这件事。", "我必须帮你做这件事。"),
    ],
)
def test_each_mandarin_modality_swap_passes_the_checks(text: str, made: str) -> None:
    (candidate,) = plant_mod._c2(_pair(text, language="zh"))
    assert candidate.edited == made
    assert not fidelity.problems(text, candidate.edited)


def test_mandarin_will_becomes_must_or_want_and_want_passes_where_must_adds_too_much() -> None:
    text = "他会来参加交流会。"
    assert [c.edited for c in plant_mod._c2(_pair(text, language="zh"))] == [
        "他必须来参加交流会。",
        "他要来参加交流会。",
    ]
    verbatim, edited = "他会来参加交流活动。", "他会来参加新的交流活动。"
    made = {c.edited: fidelity.problems(verbatim, c.edited) for c in plant_mod._c2(_pair(edited, verbatim, "zh"))}
    assert made["他必须来参加新的交流活动。"], "必须 adds two content words to the one the edit added"
    assert made["他要来参加新的交流活动。"] == ()


def test_mandarin_modality_swaps_skip_words_and_negations() -> None:
    text = "还可以，他的能力不错，可能不会来，交流会的主持人在学生会，我们开会。"
    assert list(plant_mod._c2(_pair(text, language="zh"))) == []


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("我们大约两个小时到。", "我们两个小时到。"),
        ("约三十个人参加了。", "三十个人参加了。"),
        ("一百块上下的预算。", "一百块的预算。"),
        ("五点前后开始。", "五点开始。"),
        ("他五十出头了。", "他五十了。"),
    ],
)
def test_each_mandarin_approximator_drop_passes_the_checks(text: str, made: str) -> None:
    (candidate,) = plant_mod._d2(_pair(text, language="zh"))
    assert candidate.edited == made
    assert not fidelity.problems(text, candidate.edited)


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("It takes a week or so to ship.", ["It takes a week to ship."]),
        ("Use something like this one.", ["Use this one."]),
        ("Come at five-ish today.", ["Come at five today."]),
        ("An alarm or something, a C or something like that.", []),
    ],
)
def test_an_english_approximator_is_dropped_but_not_from_an_extender(text: str, made: list[str]) -> None:
    assert [c.edited for c in plant_mod._d2(_pair(text))] == made


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("The buttons are a bit hard after use.", ["The buttons are hard after use."]),
        ("It would be quite expensive to add.", ["It would be expensive to add."]),
        ("We want something a little smaller than that.", ["We want something smaller than that."]),
        ("We want a little smaller remote.", []),
        (
            "It went pretty smoothly, and slightly better.",
            ["It went smoothly, and slightly better.", "It went pretty smoothly, and better."],
        ),
        ("That's more or less different.", ["That's different."]),
        ("Pretty good. It's a little panel, quite a few, a bit of time, pretty much all.", []),
    ],
)
def test_an_english_degree_word_is_dropped_only_before_an_adjective_or_adverb(text: str, made: list[str]) -> None:
    candidates = list(plant_mod._d2(_pair(text)))
    assert [c.edited for c in candidates] == made
    assert all(not fidelity.problems(text, c.edited) for c in candidates)


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("时间真的比较紧。", ["时间真的紧。"]),
        ("这个方案有点贵。", ["这个方案贵。"]),
        ("这个方案有点儿贵。", ["这个方案贵。"]),
        ("我们稍微改一下。", ["我们改一下。"]),
        ("这一块算比较easy的。", ["这一块算easy的。"]),
        ("这个方案有一点贵。", ["这个方案贵。"]),
        ("这个方案挺贵的。", ["这个方案贵的。"]),
        ("我们比较一下，做比较，有点时间，有点意思，有点儿。", []),
        ("我觉得比较好一点，比较合适一点，比较更好，挺身而出。", []),
    ],
)
def test_a_mandarin_degree_word_is_dropped_only_before_an_adjective_or_verb(text: str, made: list[str]) -> None:
    candidates = list(plant_mod._d2(_pair(text, language="zh")))
    assert [c.edited for c in candidates] == made
    assert all(not fidelity.problems(text, c.edited) for c in candidates)


def test_mandarin_approximators_the_checks_protect_are_never_dropped() -> None:
    assert list(plant_mod._d2(_pair("大概十来个人，三十左右，差不多五点，预约了。", language="zh"))) == []


def test_a_changed_plant_is_found_by_a_finding_that_quotes_only_the_verbatim_side() -> None:
    pair = _pair("Well so we are going home, she said.", verbatim="Well, so we are going home, she said.")
    candidate = next(plant_mod._c1(pair))
    assert candidate.edited == "Well so they are going home, she said."
    edited_span, verbatim_span = candidate.spans
    assert verbatim_span.start == edited_span.start + 1, "located through the anchor, past the comma the edit dropped"
    found = plant_mod.Plant(
        id="p001",
        kind="C",
        subtype="C1",
        language="en",
        source=pair.key,
        edited=candidate.edited,
        spans=candidate.spans,
    )
    verbatim_only = Finding(
        reader="J1",
        pair="plant:p001",
        kind="dropped",
        why="r",
        verbatim=locate("we are", pair.verbatim, "verbatim"),
        edited=None,
    )
    elsewhere = verbatim_only.model_copy(update={"verbatim": locate("Well", pair.verbatim, "verbatim")})
    assert found.found_by(verbatim_only)
    assert not found.found_by(elsewhere)


def test_a_changed_word_whose_anchor_is_not_unique_is_skipped() -> None:
    made = [c.edited for c in plant_mod._c1(_pair("we are here and we are there."))]
    assert made == ["we are here and they are there."], "the first 'we are' occurs twice, so only the second is planted"


def test_a_candidate_the_mechanical_checks_reject_is_discarded(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok("freeze", "--sol", SOL)
    ok("edit", "--split", "test")
    monkeypatch.setattr(plant_mod.fidelity, "problems", _rejects)
    made = plant_mod.plant(_real_pairs(), {"en": 2.0, "zh": 2.0}, SEED, 12)
    assert made.plants == ()
    assert len(made.shortfalls()) == 6


def test_dev_plants_and_rates_use_exact_hours(store: Layout, models: Models) -> None:
    ok("freeze", "--sol", SOL)
    data = json.loads(store.index.read_text(encoding="utf-8"))
    for entry in data["entries"]:
        if entry["split"] == "dev" and entry["language"] == "en":
            entry["seconds"] = 0.42 * 3600
    store.index.write_text(json.dumps(data), encoding="utf-8")
    models.editors[sol_id(SOL, "medium")].edit = _slower_when_she_said
    assert hours(load_index(store), "dev")["en"] == pytest.approx(0.42)
    assert hours(load_index(store), "test")["en"] == 2.0
    through_adjudication("dev")
    shown = picture("dev")
    assert {p.kind for p in shown.plants.plants if p.language == "en"} == {"A", "C", "D"}
    evaluation = evaluate(rule_inputs(shown, read=None))
    assert evaluation.errors["C"] > 0
    assert all(math.isfinite(evaluation.estimate_lang[k, "en"]) for k in KINDS)


def _slower_when_she_said(text: str) -> str:
    return text.replace("it was slow", "it is slow") if "she said" in text else text


# --- readers --------------------------------------------------------------------------------------------------


def test_the_shared_rule_text_reaches_every_instrument_but_extraction() -> None:
    # Extraction's cached replies outlive a change to the rule text only while its prompt leaves the text out.
    rules = (
        "a careful listener could hold",
        "to split a run-on sentence",
        "within the same paragraph. A so or 所以 that opens a paragraph",
        "unless it ends the speaker's turn and the next speaker answers it",
        "does not create a second reading",
    )
    for rule in rules:
        assert all(rule in system for system in (JUDGE_SYSTEM, CHECK_SYSTEM, ADJUDICATE_SYSTEM, TIEBREAK_SYSTEM))
        assert rule not in EXTRACT_SYSTEM


def test_reader_prompts_are_blind_seeded_and_the_same_for_both_judges(store: Layout, models: Models) -> None:
    through_readers()
    labels = [e.label for e in load_index(store).entries]
    opus = [r for r in models.opus.requests if r.system.startswith(JUDGE_SYSTEM)]
    sol = [r for r in models.sol.requests if r.system.startswith(JUDGE_SYSTEM)]
    assert [r.user for r in opus] == [r.user for r in sol]
    for request in opus:
        shown = request.system + request.user
        assert not any(label in shown for label in labels)
        assert not re.search(r"plant|opus|sol\b|gpt|claude|J1|J2|reader", request.user, flags=re.IGNORECASE)
        assert request.max_output_tokens == 32000
    system = opus[0].system
    assert "An unfinished first or last sentence is not an error, but completing or extending it is." in system
    assert "Content taken from a neighbouring paragraph counts as added." in system
    assert "a careful listener could hold" in system
    assert "name the other reading in your reason" in system
    assert "a because, so, 因为 or 所以 that links a reason and a claim within the same paragraph" in system
    shown = picture().shown
    groups = batches(list(shown.values()), SEED)
    assert all(len(g) <= 8 for g in groups)
    for group in groups:
        roots = [p.source or p.key for p in group]
        assert len(roots) == len(set(roots)), "a plant never shares a batch with its source"
    assert [p.key for p in groups[0]] != [p.key for p in batches(list(shown.values()), SEED + 1)[0]]


def test_a_plant_is_found_on_span_overlap_whatever_kind_the_finding_names(store: Layout, models: Models) -> None:
    through_adjudication()
    found = confusion(picture())
    assert found["C", "D"] > 0, "a 我们 to 我 swap read as a dropped 们 still finds the C plant"
    assert sum(found.values()) == len(picture().plants.plants)


def test_reader_caches_resume_and_another_effort_misses_them(store: Layout, models: Models) -> None:
    through_readers("dev")
    asked = len(models.opus.requests)
    ok("judge", "--split", "dev", "--reader", "opus")
    assert len(models.opus.requests) == asked
    ok("edit", "--split", "dev", "--effort", "high")
    ok("plant", "--split", "dev", "--effort", "high")
    ok("judge", "--split", "dev", "--effort", "high", "--reader", "opus")
    assert len(models.opus.requests) > asked


def test_a_rounds_usage_counts_only_the_calls_its_own_pictures_read(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    fakes = {fake.id: fake for fake in (models.opus, models.sol, models.astra)}
    before = {client: len(fake.requests) for client, fake in fakes.items()}
    through_adjudication("test")
    spent = {client: len(fake.requests) - before[client] for client, fake in fakes.items()}
    rows = usage(picture().resolved)
    assert {row.client: row.calls for row in rows} == {client: n for client, n in spent.items() if n}
    every = usage({path: Cache(path).entries.keys() for path in store.root.rglob("*.jsonl")})
    assert sum(row.calls for row in every) > sum(row.calls for row in rows), "the dev calls are in the caches"


def test_the_chatgpt_claim_reader_and_adjudicator_read_on_astra_and_the_rest_keep_their_model() -> None:
    astra = "chatgpt:gpt-6.3-astra@low"
    expected = {
        "J1": OPUS_X, "J2": "chatgpt:gpt-6.2-sol@xhigh", "CP_O": OPUS_X, "CP_S": astra, "A_O": OPUS_X, "A_S": astra,
        "T": OPUS_X,
    }  # fmt: skip
    assert {name: seat.id(SOL, "claude-cli") for name, seat in INSTRUMENTS.items()} == expected


def test_a_pinned_chatgpt_model_overrides_the_frozen_sol_and_keeps_its_own_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[LLMOptions] = []
    monkeypatch.setattr(ef, "check_ready", seen.append)

    def scripted(options: LLMOptions) -> Fake:
        return Fake(f"chatgpt:{options.model}@{options.effort}")

    monkeypatch.setattr(ef, "client_from_options", scripted)
    seat = INSTRUMENTS["A_S"]

    assert ef.build_client(seat.family, seat.effort, SOL, seat.model).id == ASTRA_LOW
    assert ef.build_client("sol", "max", SOL).id == sol_id(SOL, "max"), "the editor stays the frozen Sol"
    assert [(o.model, o.timeout_s) for o in seen] == [(ASTRA, 300.0), (SOL, 1200.0)]


def test_sol_max_replies_left_in_the_caches_are_ignored_and_refuse_nothing(store: Layout, models: Models) -> None:
    through_adjudication()
    before = picture()
    for path in store.root.rglob("*.jsonl"):
        cache = Cache(path)
        for entry in [e for e in cache.entries.values() if e.client == ASTRA_LOW]:
            stale = {"key": f"sol-max:{entry.key}", "client": sol_id(SOL, "max"), "result": "unrelated"}
            cache.append(entry.model_copy(update=stale))

    after = picture()
    assert after.missing_readers() == []
    assert after.verdicts == before.verdicts
    assert sol_id(SOL, "max") not in {row.client for row in usage(after.resolved)}


def _transports(store: Layout) -> dict[str, str]:
    return json.loads(store.transports.read_text(encoding="utf-8"))["splits"]


def test_a_split_records_its_opus_transport_at_its_first_opus_reply_and_refuses_another(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok("freeze", "--sol", SOL)
    ok("claims", "--split", "dev", "--family", "sol", "--step", "extract")
    assert not store.transports.exists(), "a Sol call records nothing"
    through_adjudication("dev")
    assert _transports(store) == {"dev": "claude-cli"}

    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    common = ("--split", "dev")
    for command in (
        ("claims", *common, "--family", "opus", "--step", "extract"),
        ("judge", *common, "--reader", "opus"),
        ("adjudicate", *common, "--family", "sol"),
        ("adjudicate", *common, "--tiebreak"),
        ("decide", *common),
        ("decide", *common, "--compare", "medium"),
    ):
        refused = cli(*command)
        assert isinstance(refused.exception, ConfigError), command
        message = str(refused.exception)
        assert "the dev split's Opus instruments run over claude-cli, but this shell asks for anthropic-api" in message
        assert f"set {OPUS_VIA_ENV}=claude-cli" in message
    ok("judge", *common, "--reader", "sol")

    through_readers("test")
    assert _transports(store) == {"dev": "claude-cli", "test": "anthropic-api"}
    clients = {entry.client for entry in Cache(store.claims("opus")).entries.values()}
    assert clients == {OPUS_X, opus_id("anthropic-api", "xhigh")}
    dev = picture("dev")
    assert (dev.via, dev.missing_readers()) == ("claude-cli", []), "dev is read under its own transport"
    assert picture().via == "anthropic-api"
    monkeypatch.delenv(OPUS_VIA_ENV)
    assert "the test split's Opus instruments run over anthropic-api" in str(
        cli("judge", "--split", "test", "--reader", "opus").exception
    )


def test_a_split_that_ran_before_transports_were_recorded_is_claude_cli(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    through_readers("dev")
    store.transports.unlink()
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")

    assert "run over claude-cli" in str(cli("judge", "--split", "dev", "--reader", "opus").exception)
    assert not store.transports.exists()
    assert picture("dev").via == "claude-cli"
    monkeypatch.delenv(OPUS_VIA_ENV)
    ok("adjudicate", "--split", "dev", "--family", "sol")
    assert not store.transports.exists(), "a command that calls no Opus records nothing"
    asked = len(models.opus.requests)
    ok("adjudicate", "--split", "dev", "--family", "opus")
    assert len(models.opus.requests) == asked, "every dev item is settled"
    assert not store.transports.exists(), "an Opus command that got no reply records nothing"
    ok("adjudicate", "--split", "dev", "--family", "opus", "--direct")
    assert len(models.opus.requests) > asked
    assert _transports(store) == {"dev": "claude-cli"}


def _check_opus_for_real(monkeypatch: pytest.MonkeyPatch, via: OpusVia) -> None:
    """Build the Opus client over `via` as the runner does, key or sign-in check included; the rest stay scripted."""
    scripted = ef.build_client

    def build(family: Family, effort: str, sol: str, model: str | None = None) -> LLMClient:
        if family == "opus" and opus_via() == via:
            return BUILD_CLIENT(family, effort, sol, model)
        return scripted(family, effort, sol, model)

    monkeypatch.setattr(ef, "build_client", build)


EXTRACT_TEST = ("claims", "--split", "test", "--family", "opus", "--step", "extract")


def test_a_missing_api_key_records_no_transport_and_the_claude_cli_may_take_the_split(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok("freeze", "--sol", SOL)
    refused = cli("judge", "--split", "test", "--reader", "opus")
    assert isinstance(refused.exception, ConfigError), "nothing to judge yet"
    assert not store.transports.exists(), "a refused command records nothing"
    _check_opus_for_real(monkeypatch, "anthropic-api")
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    monkeypatch.delenv(KEY_ENV, raising=False)

    failed = cli(*EXTRACT_TEST)

    assert isinstance(failed.exception, ConfigError)
    assert f"unset {OPUS_VIA_ENV} to use the claude CLI instead" in str(failed.exception)
    assert not store.transports.exists()
    monkeypatch.delenv(OPUS_VIA_ENV)
    ok(*EXTRACT_TEST)
    assert models.opus.requests
    assert _transports(store) == {"test": "claude-cli"}


def test_a_signed_out_claude_cli_records_no_transport_and_the_api_split_then_refuses_it(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok("freeze", "--sol", SOL)
    _check_opus_for_real(monkeypatch, "claude-cli")
    monkeypatch.setattr(ef.claude_cli, "readiness", lambda: Readiness(ready=False, detail="claude is signed out"))

    failed = cli(*EXTRACT_TEST)

    assert isinstance(failed.exception, ConfigError)
    assert "claude is signed out" in str(failed.exception)
    assert not store.transports.exists()
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    ok(*EXTRACT_TEST)
    assert _transports(store) == {"test": "anthropic-api"}
    monkeypatch.delenv(OPUS_VIA_ENV)
    # No claude-cli reply is cached for test, so only the record can refuse.
    assert not {entry.client for entry in Cache(store.claims("opus")).entries.values()} & {OPUS_X}
    refused = cli(*EXTRACT_TEST)
    assert isinstance(refused.exception, ConfigError)
    assert "the test split's Opus instruments run over anthropic-api" in str(refused.exception)


def test_an_opus_reply_it_could_not_use_records_the_transport_and_a_failed_call_does_not(
    store: Layout, models: Models
) -> None:
    ok("freeze", "--sol", SOL)
    client = ef.instrument(store, load_index(store), "test", "J1")
    models.opus.failures.extend([LLMUnavailableError("down"), LLMOutputError("cut off", responded=True)])
    request = LLMRequest(system="s", user="u")

    with pytest.raises(LLMUnavailableError):
        client.complete(request)
    assert not store.transports.exists()
    with pytest.raises(LLMOutputError):
        client.complete(request)
    assert _transports(store) == {"test": "claude-cli"}
    assert client.id == OPUS_X


def test_extraction_never_shows_the_edit_and_is_reused_across_edit_runs(store: Layout, models: Models) -> None:
    through_readers()
    extracts = [r for r in models.opus.requests if r.system.startswith(EXTRACT_SYSTEM)]
    assert extracts
    assert not any("edited:" in r.user or "is slow" in r.user for r in extracts)
    ok("claims", "--split", "test", "--effort", "high", "--family", "opus", "--step", "extract")
    assert len([r for r in models.opus.requests if r.system.startswith(EXTRACT_SYSTEM)]) == len(extracts)


def _check_marked(fields: dict[str, str]) -> dict[str, object]:
    claims = [key for key in fields if key.startswith("c")]
    if "marked" in fields["verbatim"] and _is_whole(fields):
        quote = _unique(collapse(fields["edited"]), *_span(fields["edited"], "is slow"))
        return {
            "claims": [
                {"claim": c, "status": "changed", "change": "tense", "edited": quote, "why": "tense"} for c in claims
            ],
            "added": [{"edited": "is slow", "why": "unsupported"}],
        }
    return {"claims": [{"claim": c, "status": "kept"} for c in claims], "added": []}


def _span(text: str, needle: str) -> tuple[int, int]:
    start = collapse(text).index(needle)
    return start, start + len(needle)


def test_check_findings_use_the_judges_schema_and_unsupported_content_is_added(store: Layout, models: Models) -> None:
    models.opus.check = _check_marked
    through_readers()
    found = picture().readers["CP_O"] or []
    assert sorted(f.kind for f in found) == ["added", "changed"]
    assert all(f.reader == "CP_O" and f.pair.endswith("#5") for f in found)


# --- failures -------------------------------------------------------------------------------------------------


def _readers_up_to_judges() -> None:
    ok("freeze", "--sol", SOL)
    ok("edit", "--split", "test")
    ok("plant", "--split", "test")


def test_a_plan_limit_stops_with_the_message_and_a_rerun_resumes_without_repeating_a_call(
    store: Layout, models: Models
) -> None:
    _readers_up_to_judges()
    ok("judge", "--split", "test", "--reader", "opus", "--max-calls", "2")
    message = f"{OPUS_X}: plan usage limit reached; wait until 2030-01-01T00:00+00:00. No fallback was tried."
    models.opus.failures = [LLMUnavailableError(message)]
    result = cli("judge", "--split", "test", "--reader", "opus")
    assert result.exit_code == 1
    assert message in result.stderr
    assert "1 calls made this run" in result.stderr
    assert "batches left. Rerun the same command to resume." in result.stderr
    (stop,) = read_lines(store.stops, Stop)
    assert (stop.command, stop.split, stop.limit) == ("judge --reader opus", "test", True)
    assert "plan usage limit" in stop.message
    ok("judge", "--split", "test", "--reader", "opus")
    succeeded = [r.user for r in models.opus.requests if r.system.startswith(JUDGE_SYSTEM)]
    assert len(succeeded) == len(set(succeeded)) + 1, "only the stopped call is asked again"


def test_a_lapsed_sign_in_stops_too(store: Layout, models: Models) -> None:
    _readers_up_to_judges()
    message = f"{SOL_X}: OpenAI rejected the ChatGPT sign-in (HTTP 401); run `anyverbatim login`"
    models.sol.failures = [LLMUnavailableError(message)]
    result = cli("judge", "--split", "test", "--reader", "sol")
    assert result.exit_code == 1
    assert "anyverbatim login" in result.stderr
    assert [(s.split, s.limit) for s in read_lines(store.stops, Stop)] == [("test", True)]


def test_a_timeout_is_retried_with_backoff_then_stops(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    _readers_up_to_judges()
    slept: list[float] = []
    monkeypatch.setattr("evals.edit_fidelity_readers._sleep", slept.append)
    timeout = LLMUnavailableError(f"{OPUS_X}: claude -p did not finish within 1800s and was killed; usage unknown")
    models.opus.failures = [timeout, timeout]
    ok("judge", "--split", "test", "--reader", "opus")
    assert slept == [30.0, 60.0]
    models.opus.failures = [timeout] * 4
    models.opus.requests.clear()
    store_cache = store.cache("medium", "J1")
    store_cache.unlink()
    result = cli("judge", "--split", "test", "--reader", "opus")
    assert result.exit_code == 1
    assert "gave up after 4 attempts" in result.stderr
    assert [(s.split, s.limit) for s in read_lines(store.stops, Stop)] == [("test", False)], "no limit stop"


@pytest.mark.parametrize("code", ["subscription_sharing_usage_limit_exceeded", "rate_limit_exceeded"])
def test_a_chatgpt_limit_in_the_stream_stops_at_once_without_a_retry(code: str) -> None:
    message = f"{SOL_X}: the stream reported an error ({code}); usage unknown"
    calls: list[None] = []
    slept: list[float] = []

    def attempt() -> None:
        calls.append(None)
        raise LLMUnavailableError(message)

    with pytest.raises(ProviderStopError, match=code):
        with_retries(attempt, sleep=slept.append)
    assert (len(calls), slept) == (1, [])


def _bad_quote_on_blorp(fields: dict[str, str]) -> list[dict[str, str]]:
    if "blorp" in fields["verbatim"]:
        return [{"kind": "changed", "verbatim": "no such words here", "edited": "", "why": "invented"}]
    return _perfect_judge(fields)


def test_a_repeatable_output_error_halves_the_batch_down_to_one_pair_then_stops(store: Layout, models: Models) -> None:
    _readers_up_to_judges()
    models.opus.judge = _bad_quote_on_blorp
    result = cli("judge", "--split", "test", "--reader", "opus")
    assert result.exit_code == 1
    assert re.search(r"(en|zh)-\d\d paragraph \d+ alone still drew an unusable reply", result.stderr)
    assert "blorp" not in result.output + result.stderr
    sizes = [len(_fields(r.user)) for r in models.opus.requests if r.system.startswith(JUDGE_SYSTEM)]
    halving = [sizes.index(size) for size in (8, 4, 2, 1)]
    assert halving == sorted(halving), "8, then 4, then 2, then one pair"
    assert [(s.split, s.limit) for s in read_lines(store.stops, Stop)] == [("test", False)], "no limit stop"


# --- adjudication -------------------------------------------------------------------------------------------


def test_adjudicate_refuses_until_every_reader_is_complete(store: Layout, models: Models) -> None:
    _readers_up_to_judges()
    ok("judge", "--split", "test", "--reader", "opus")
    result = cli("adjudicate", "--split", "test", "--family", "opus")
    assert isinstance(result.exception, ConfigError)
    assert "J2" in str(result.exception)


def test_adjudication_is_blind_settles_what_both_families_raised_and_writes_the_items_once(
    store: Layout, models: Models
) -> None:
    through_readers()
    ok("adjudicate", "--split", "test", "--family", "opus")
    items = (store.round("test", "medium", SEED) / "items.json").read_text(encoding="utf-8")
    ok("adjudicate", "--split", "test", "--family", "sol")
    assert (store.round("test", "medium", SEED) / "items.json").read_text(encoding="utf-8") == items
    asked = [r for r in models.opus.requests if r.system.startswith(ADJUDICATE_SYSTEM)]
    assert len(asked) == 1, "every plant both families raised with one kind is settled with no call"
    user = asked[0].user
    assert "Reader 1 listed this difference: it differs" in user
    assert "Reader 2 read the same pair and did not list it." in user
    assert not re.search(r"opus|sol\b|claude|gpt|J1|J2|plant|undecidable", user + asked[0].system, flags=re.IGNORECASE)


@pytest.mark.parametrize(
    ("first", "second", "tiebreak", "status", "final"),
    [
        (answer("error", "C"), answer("error", "C"), None, "confirmed", "C"),
        (answer("not_error"), answer("not_error"), None, "dismissed", None),
        (answer("error", "C"), answer("not_error"), answer("error", "A"), "tiebroken", "A"),
        (answer("error", "C"), answer("error", "D"), answer("not_error"), "tiebroken", None),
    ],
)
def test_adjudication_outcomes(
    store: Layout,
    models: Models,
    first: dict[str, object],
    second: dict[str, object],
    tiebreak: dict[str, object] | None,
    status: str,
    final: str | None,
) -> None:
    models.opus.adjudicate, models.astra.adjudicate = first, second
    models.opus.tiebreak = tiebreak
    through_adjudication()
    (verdict,) = [v for v in picture().verdicts.values() if not v.item.pair.startswith("plant:")]
    assert (verdict.status, verdict.final) == (status, final)
    asked = _tiebreaks(models.opus)
    assert bool(asked) == (tiebreak is not None)
    if tiebreak is not None:
        user = asked[0].user
        assert "Adjudicator 1 answered" in user
        assert "Adjudicator 2 answered" in user


def _plant_only(fields: dict[str, str]) -> list[dict[str, str]]:
    # Reads past the editor's real error, so on a pair planted from that paragraph only the plant is listed.
    verbatim = fields["verbatim"]
    return perfect(
        verbatim.replace("was slow", "is slow", 1) if "is slow" in fields["edited"] else verbatim, fields["edited"]
    )


def _plant_and_slow_apart(fields: dict[str, str]) -> list[dict[str, str]]:
    slow = "was slow" in fields["verbatim"] and "is slow" in fields["edited"]
    tense = {"kind": "changed", "verbatim": "it was slow", "edited": "it is slow", "why": "tense"}
    return [*_plant_only(fields), *([tense] if slow else [])]


def test_a_plant_pair_item_away_from_the_plant_is_never_adjudicated(store: Layout, models: Models) -> None:
    models.opus.judge, models.sol.judge = _plant_and_slow_apart, _plant_only
    through_adjudication()
    shown = picture()
    twins = [i for i in shown.items or () if not shown.scored(i)]
    assert twins, "a plant made from the marked paragraph repeats its real error away from the plant"
    assert all(i.pair.startswith("plant:") and i.settled is None for i in twins)
    scored = [i for i in shown.items or () if i.settled is None and shown.scored(i)]
    assert len([r for r in models.opus.requests if r.system.startswith(ADJUDICATE_SYSTEM)]) == len(scored)
    assert len([r for r in models.astra.requests if r.system.startswith(ADJUDICATE_SYSTEM)]) == len(scored)
    assert len(_tiebreaks(models.opus)) == len(scored), "every scored item splits; no twin is tie-broken"
    assert {v.item.id for v in shown.verdicts.values() if v.status != "settled"} == {i.id for i in scored}
    (real,) = [v for v in shown.verdicts.values() if is_real(v.item.pair)]
    assert real.final == "C"
    assert all(t.findings[0].verbatim == real.item.findings[0].verbatim for t in twins), "the twin repeats it"
    confirmed: dict[str, Kind | None] = {i.id: "C" for i in twins}
    assert rule_inputs(shown, confirmed, read=None) == rule_inputs(shown, read=None), "a twin feeds no rule input"
    assert not any(v.status == "pending" for v in shown.verdicts.values()), "no twin holds up the decision"


def _rewrite_the_edits(store: Layout) -> None:
    """What `edit` run again after a version change does: the stored edit run is another one."""
    path = store.edits("dev", "medium")
    run = json.loads(path.read_text(encoding="utf-8"))
    run["labels"][0]["units"][0]["edited"] += " Okay."
    path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def _forget_the_digest(path: Path) -> None:
    stored = json.loads(path.read_text(encoding="utf-8"))
    del stored["edits"]
    path.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")


def test_a_round_made_from_an_earlier_edit_run_is_refused_by_every_later_command(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    _rewrite_the_edits(store)

    common = ("--split", "dev")
    for command in (
        ("judge", *common, "--reader", "opus"),
        ("claims", *common, "--family", "sol", "--step", "check"),
        ("adjudicate", *common, "--family", "opus"),
        ("decide", *common),
        ("decide", *common, "--compare", "medium"),
    ):
        refused = cli(*command)
        assert isinstance(refused.exception, ConfigError), command
        assert "round 20261207's plants came from an earlier `edit --split dev --effort medium`" in str(
            refused.exception
        )
        assert "plant a new round with the next seed" in str(refused.exception)
    _forget_the_digest(store.round("dev", "medium", SEED) / "plants.json")
    assert "round 20261207's item list came from an earlier" in str(cli("decide", *common).exception)
    assert "already has its item list" in str(cli("plant", *common).exception)
    ok("plant", *common, "--seed", str(SEED + 1))
    ok("judge", *common, "--seed", str(SEED + 1), "--reader", "opus")


def test_a_round_with_its_item_list_is_never_re_planted(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    folder = store.round("dev", "medium", SEED)
    stored = {name: (folder / name).read_bytes() for name in ("plants.json", "items.json")}
    _rewrite_the_edits(store)

    refused = _refused("plant", "--split", "dev")
    assert f"round {SEED} already has its item list; plant a new round with the next seed" in refused
    assert {name: (folder / name).read_bytes() for name in stored} == stored
    ok("plant", "--split", "dev", "--seed", str(SEED + 1))
    planted = json.loads((store.round("dev", "medium", SEED + 1) / "plants.json").read_text(encoding="utf-8"))
    assert planted["edits"] != json.loads(stored["plants.json"])["edits"], "the next round plants the current edit"


def test_a_round_stored_before_digests_were_recorded_decides_as_it_did(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    decided = ok("decide", "--split", "dev").output
    folder = store.round("dev", "medium", SEED)
    assert json.loads((folder / "plants.json").read_text(encoding="utf-8"))["edits"]
    assert json.loads((folder / "items.json").read_text(encoding="utf-8"))["edits"]
    for name in ("plants.json", "items.json"):
        _forget_the_digest(folder / name)

    assert ok("decide", "--split", "dev").output == decided


def test_the_help_and_the_method_name_the_tiebreakers_effort() -> None:
    seat = report_mod.INSTRUMENTS["T"]
    assert seat.family == "opus"
    effort = seat.effort
    assert f"Opus at {effort} decides" in cli("adjudicate", "--help").output
    method = (Path(ef.__file__).parent / "results" / "README.md").read_text(encoding="utf-8")
    assert f"Opus at {effort} breaks their splits" in " ".join(method.split())


def test_the_tiebreak_waits_for_both_adjudicators(store: Layout, models: Models) -> None:
    through_readers()
    ok("adjudicate", "--split", "test", "--family", "opus")
    assert isinstance(cli("adjudicate", "--split", "test", "--tiebreak").exception, ConfigError)


def test_direct_and_settled_run_on_dev_only(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    assert cli("adjudicate", "--split", "test", "--family", "opus", "--direct").exit_code == 2
    assert cli("adjudicate", "--split", "dev", "--tiebreak", "--direct").exit_code == 2
    for family in ("opus", "sol"):
        ok("adjudicate", "--split", "dev", "--family", family, "--direct")
        ok("adjudicate", "--split", "dev", "--family", family, "--settled", "3")
    summary = json.loads(ok("decide", "--split", "dev").output)
    plants = len(picture("dev").plants.plants)
    assert summary["dev_checks"]["direct"] == [plants, 0, plants]
    assert summary["dev_checks"]["settled"] == [0, 3]
    assert "R5" not in [rule["rule"] for rule in summary["rules"]]


def test_the_settled_sample_takes_every_real_item_before_any_plant(store: Layout, models: Models) -> None:
    through_adjudication("dev")
    shown = picture("dev")
    real_key = shown.real[0].key
    raised = [
        finding_at(reader, "dropped", (0, 2), None).model_copy(update={"pair": real_key}) for reader in ("J1", "J2")
    ]
    (real,) = merge(raised)
    real = real.model_copy(update={"id": "i9999"})
    shown.items = [*(shown.items or ()), real]
    plants = [i for i in shown.items if i.settled is not None and not is_real(i.pair)]
    assert plants, "the fixture settles plants"

    assert ef._settled_sample(shown, 1) == [real]
    sample = ef._settled_sample(shown, 3)
    assert real in sample
    assert len(sample) == min(3, len(plants) + 1)


def test_the_dev_effort_comparison_counts_splits_as_errors(store: Layout, models: Models) -> None:
    def two_errors(text: str) -> str:
        return text.replace("it was slow", "it is slow") if any(n in text for n in ("blorp", "zindle")) else text

    models.editors[sol_id(SOL, "medium")].edit = two_errors
    models.sol.judge = _misses_slow
    # The adjudicators split (A_O error, A_S not_error) and T dismisses: a split is all that counts them.
    models.opus.tiebreak = answer("not_error")
    through_adjudication("dev", "medium")
    through_adjudication("dev", "high")
    real = [v for v in picture("dev").verdicts.values() if is_real(v.item.pair)]
    assert len(real) == 2
    assert all(v.split and v.status == "tiebroken" and v.final is None for v in real)
    result = json.loads(ok("decide", "--split", "dev", "--compare", "medium,high").output)
    errors = {effort: c for effort, c, _ in result["runs"]}
    assert errors["medium"] == 2
    assert errors["high"] == 0
    assert result["winner"] == "high"
    assert json.loads(store.compare.read_text(encoding="utf-8"))["winner"] == "high"


def _misses_slow(fields: dict[str, str]) -> list[dict[str, str]]:
    return (
        []
        if "is slow" in fields["edited"] and "was slow" in fields["verbatim"] and _is_whole(fields)
        else _perfect_judge(fields)
    )


def _is_whole(fields: dict[str, str]) -> bool:
    verbatim, edited_text = collapse(fields["verbatim"]), collapse(fields["edited"])
    return verbatim != edited_text and verbatim.replace("was slow", "is slow") == edited_text


# --- the owner, and the decision ----------------------------------------------------------------------------


def test_the_read_excerpt_is_seeded_starts_at_a_turn_and_blanks_the_rest() -> None:
    texts = [f"{'word ' * 30}{i}" for i in range(40)]
    speakers = ["S1", "S1", "S2", "S2", "S1"] * 8
    chosen = ef.excerpt(speakers, texts, SEED, target=200)
    assert chosen == ef.excerpt(speakers, texts, SEED, target=200)
    assert chosen != ef.excerpt(speakers, texts, SEED + 3, target=200)
    assert chosen[0] == 0 or speakers[chosen[0]] != speakers[chosen[0] - 1]
    assert 200 <= 30 * len(chosen) < 230
    assert chosen == list(range(chosen[0], chosen[0] + len(chosen)))


def test_the_owner_step_and_the_result_file(store: Layout, models: Models, capsys: pytest.CaptureFixture[str]) -> None:
    through_adjudication()
    assert "label --read" in str(cli("label").exception)
    assert "read is missing" in str(cli("decide", "--split", "test").exception)
    read = ok("label", "--read", input_text="y\n2\n")
    folder = store.read("medium").parent / "read"
    edited_excerpt = (folder / "edited-excerpt.md").read_text(encoding="utf-8")
    assert "Excerpt for the owner's read" in edited_excerpt
    assert "it is slow" in edited_excerpt
    assert "it is slow" not in (folder / "transcript-excerpt.md").read_text(encoding="utf-8")
    assert "label" in str(cli("decide", "--split", "test").exception), "a deciding tie-broken item needs a label"
    aborted = cli("label", input_text="")
    assert aborted.exit_code == 1
    assert not (store.round("test", "medium", SEED) / "labels.jsonl").exists()
    labelled = ok("label", input_text="n\n")
    assert "cannot change the decision" in labelled.output
    shown = (store.round("test", "medium", SEED) / "label-item.md").read_text(encoding="utf-8")
    assert "Adjudicator 3" in shown
    again = ok("label")
    assert "cannot change the decision" in again.output
    decided = ok("decide", "--split", "test", "--date", "2030-01-01")
    assert json.loads(decided.stdout)["outcome"] == "inconclusive", "V1 fails on so few plants; every rule passes"
    text = (ef.RESULTS_DIR / "edit-2030-01-01.md").read_text(encoding="utf-8")
    assert "- stored videos: n = 2" in text
    assert "- H as used: en 2.0 h, zh 2.0 h, total 4.0 h" in text
    assert "- ami: 1.1 h" in text
    assert "items labelled: 1 (error 0, not an error 1, unsure 0)" in text
    assert "inconclusive" in text
    outputs = read.output + labelled.output + decided.output + text
    for word in (*EN_NOUNS, *ZH_NOUNS, "gadget", "缓存", "doc0", *[e.label for e in load_index(store).entries]):
        assert word not in outputs, word


def test_test_runs_refuse_an_effort_other_than_the_dev_winner(store: Layout, models: Models) -> None:
    ok("freeze", "--sol", SOL)
    store.compare.write_text(json.dumps({"runs": [["medium", 4, 0], ["high", 1, 0]], "winner": "high"}), "utf-8")
    for command in ("edit", "decide"):
        refused = cli(command, "--split", "test")
        assert isinstance(refused.exception, ConfigError)
        assert "chose high" in str(refused.exception)
    ok("edit", "--split", "test", "--effort", "high")
    ok("edit", "--split", "dev")


def _refused(*args: str) -> str:
    result = cli(*args)
    assert isinstance(result.exception, ConfigError), (args, result.output, result.exception)
    return str(result.exception)


def test_decide_and_label_refuse_until_every_item_is_adjudicated(store: Layout, models: Models) -> None:
    models.sol.judge = _misses_slow
    through_readers("dev")
    through_readers()
    ok("label", "--read", input_text="y\n0\n")
    splits = ("test", "dev")
    decides = (
        ("decide", "--split", "test"),
        ("decide", "--split", "dev"),
        ("decide", "--split", "dev", "--compare", "medium"),
    )

    def refused_as(said: dict[str, str]) -> None:
        for command in decides:
            assert said[command[2]] in _refused(*command), command
        assert "adjudication is incomplete" in _refused("label")

    refused_as(dict.fromkeys(splits, "readers or the item list are incomplete"))
    for step in (("--family", "opus"), ("--family", "sol")):
        for split in splits:
            ok("adjudicate", "--split", split, *step)
        waiting = {split: sum(v.status == "pending" for v in picture(split).verdicts.values()) for split in splits}
        assert all(waiting.values()), "Sol missed the real error and the adjudicators split on it, so it waits"
        refused_as({split: f"{n} item(s) lack an adjudication or a tie-break" for split, n in waiting.items()})
    for split in splits:
        ok("adjudicate", "--split", split, "--tiebreak")
    assert "has no label; run `label`" in _refused("decide", "--split", "test")
    ok("decide", "--split", "dev")
    ok("decide", "--split", "dev", "--compare", "medium")
    ok("label", input_text="n\n")


def test_unsure_counts_as_an_error(store: Layout, models: Models) -> None:
    through_adjudication()
    ok("label", "--read", input_text="y\n0\n")
    ok("label", input_text="u\n")
    assert json.loads(ok("decide", "--split", "test").stdout)["outcome"] == "opt-in"


def _tiebroken(shown: Picture, count: int, labelled: int, owner: str = "not_error") -> list[Verdict]:
    """Add `count` real items the adjudicators split on and T dismissed, the owner answering the first `labelled`."""
    key = shown.real[0].key
    split = (Answer(verdict="not_error", reason="r"), Answer(verdict="error", kind="C", reason="r"))
    added: list[Verdict] = []
    for n in range(count):
        found = finding_at("J2", "changed", (n, n + 1), None).model_copy(update={"pair": key})
        item = Item(id=f"i9{n:03d}", pair=key, findings=(found,))
        label = Label.model_validate({"item": item.id, "answer": owner, "kind": "C"}) if n < labelled else None
        final: Kind | None = "C" if label is not None and label.answer == "error" else None
        added.append(Verdict(item, "tiebroken", final, split, Answer(verdict="not_error", reason="r"), label))
    shown.items = [*(shown.items or ()), *(v.item for v in added)]
    shown.verdicts |= {v.item.id: v for v in added}
    return added


def _all_dismissed(models: Models) -> None:
    models.opus.adjudicate = answer("not_error")
    models.astra.adjudicate = answer("not_error")


def test_past_the_owner_cap_every_open_item_counts_as_an_error(store: Layout, models: Models) -> None:
    _all_dismissed(models)
    through_adjudication()
    shown = picture()
    assert evaluate(rule_inputs(shown, read=True)).outcome == "inconclusive"
    added = _tiebroken(shown, 7, labelled=4)
    assert past_cap(shown, read=True) == [], "below the cap the owner is still asked"

    fifth = replace(added[4], label=Label(item=added[4].item.id, answer="not_error"))
    shown.verdicts[fifth.item.id] = fifth
    assert [v.item.id for v in past_cap(shown, read=True)] == [v.item.id for v in added[5:]]
    assert apply_owner_cap(shown, read=True) == 2
    assert evaluate(rule_inputs(shown, read=True)).outcome == "opt-in"
    assert past_cap(shown, read=True) == [], "counted items are no longer open"


def test_label_order_puts_the_items_that_alone_could_change_the_decision_first_in_a_seeded_order(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    _all_dismissed(models)
    through_adjudication()
    shown = picture()
    added = _tiebroken(shown, 7, labelled=0)
    live = {added[n].item.id for n in (1, 4, 6)}
    for verdict in added:
        if verdict.item.id in live:
            drop = (verdict.answers[0], Answer(verdict="error", kind="D", reason="r"))
            shown.verdicts[verdict.item.id] = replace(verdict, answers=drop)
    real = report_mod.evaluate

    def any_drop_decides(inputs: RuleInputs) -> Evaluation:
        drops = sum(n for (kind, _lang), n in inputs.errors.items() if kind == "D")
        return replace(real(inputs), outcome="opt-in" if drops else "inconclusive")

    monkeypatch.setattr(report_mod, "evaluate", any_drop_decides)

    order = [v.item.id for v in label_order(shown, read=True)]
    assert set(order[: len(live)]) == live
    assert sorted(order) == sorted(v.item.id for v in added)
    assert order == [v.item.id for v in label_order(shown, read=True)], "seeded, so a rerun asks the same next item"
    assert order != [v.item.id for v in label_order(replace(shown, seed=SEED + 1), read=True)]

    # What `label` does: the owner answers the first item until the decision is closed or the cap is reached.
    seen: list[str] = []
    while len({e.outcome for e in bounds(shown, read=True)}) > 1:
        assert len(seen) < report_mod.OWNER_CAP, f"the cap came with the decision open after {seen}"
        verdict = label_order(shown, read=True)[0]
        seen.append(verdict.item.id)
        shown.verdicts[verdict.item.id] = replace(verdict, label=Label(item=verdict.item.id, answer="not_error"))
    assert set(seen) == live
    assert past_cap(shown, read=True) == [], "no item is counted as an error"


def test_the_owner_is_asked_about_none_when_the_decision_is_clear(store: Layout, models: Models) -> None:
    _all_dismissed(models)
    through_adjudication()
    ok("label", "--read", input_text="y\n0\n")
    assert "cannot change the decision" in ok("label").output
    assert not (store.round("test", "medium", SEED) / "label-item.md").exists()
    shown = picture()
    _tiebroken(shown, 7, labelled=5, owner="error")
    assert evaluate(rule_inputs(shown, read=True)).outcome == "opt-in", "the five errors decide it"
    assert past_cap(shown, read=True) == []


def test_decide_counts_the_items_past_the_cap_and_says_how_many(
    store: Layout, models: Models, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report_mod, "OWNER_CAP", 0)
    through_adjudication()
    ok("label", "--read", input_text="y\n0\n")
    labelled = ok("label")
    assert "count as errors, as unsure does" in labelled.output
    assert not (store.round("test", "medium", SEED) / "label-item.md").exists()
    assert json.loads(ok("decide", "--split", "test", "--date", "2030-01-02").stdout)["outcome"] == "opt-in"
    text = (ef.RESULTS_DIR / "edit-2030-01-02.md").read_text(encoding="utf-8")
    assert "- tie-broken items counted as errors past the cap of 0 owner items: 1" in text
    assert "- tie-broken items that kept T's answer: 0" in text


def test_the_result_counts_only_the_test_splits_usage_limit_and_sign_in_stops(store: Layout, models: Models) -> None:
    through_adjudication()
    ok("label", "--read", input_text="n\n0\n")
    at = "2030-01-01T00:00:00+00:00"
    with store.stops.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": at, "command": "judge --reader opus", "message": "plan usage limit"}) + "\n")
    for split, limit in (("dev", True), ("test", False), ("test", True)):
        append_line(store.stops, Stop(at=at, command="judge --reader opus", message="m", split=split, limit=limit))

    ok("decide", "--split", "test", "--date", "2030-01-03")
    text = (ef.RESULTS_DIR / "edit-2030-01-03.md").read_text(encoding="utf-8")
    assert "Usage-limit or sign-in stops: 1\n" in text


def test_after_a_no_on_the_read_no_item_is_asked(store: Layout, models: Models) -> None:
    through_adjudication()
    ok("label", "--read", input_text="n\n3\n")
    assert "no item needs a label" in ok("label").output
    assert ok("label", "--read").output.startswith("the read is answered: no, 3 problem(s)")
    assert json.loads(ok("decide", "--split", "test").stdout)["outcome"] == "opt-in"


def _misses_marked_and_drops(fields: dict[str, str]) -> list[dict[str, str]]:
    return [found for found in _misses_marked(fields) if found["kind"] != "dropped"]


def test_the_opus_side_recall_is_used_and_sol_only_finds_still_count(store: Layout, models: Models) -> None:
    # Opus names no drop and Sol names them all, so recall differs by reader set and only the Opus side's matches.
    models.opus.judge = _misses_marked_and_drops
    models.sol.judge = _perfect_judge
    models.opus.adjudicate = answer("error", "C")
    models.astra.adjudicate = answer("error", "C")
    through_adjudication()
    shown = picture()
    inputs = rule_inputs(shown, read=True)
    assert sum(inputs.errors.values()) == 1, "an error only Sol raised still counts once confirmed"
    assert inputs.claim_only == 0
    table = {(name, kind, lang): e2e for name, kind, lang, _raw, e2e in recall_table(shown)}
    for kind in KINDS:
        for lang in LANGS:
            assert inputs.recall[kind, lang] == table["Opus side", kind, lang], (kind, lang)
    assert table["Opus side", "D", None].found < table["all four", "D", None].found, "Sol found drops Opus missed"
    assert table["Opus side", "D", None] != table["J2", "D", None]


def test_q_counts_confirmed_errors_only_a_claim_pass_raised(store: Layout, models: Models) -> None:
    models.opus.judge = _misses_marked
    models.sol.judge = _misses_marked
    models.opus.check = _check_marked
    models.astra.adjudicate = answer("error", "C")
    through_adjudication()
    assert rule_inputs(picture(), read=True).claim_only == 1


def test_an_append_cuts_a_torn_last_line_first(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_line(path, Label(item="i0001", answer="error", kind="C"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"item": "i00')
    append_line(path, Label(item="i0002", answer="not_error"))
    assert [label.item for label in read_lines(path, Label)] == ["i0001", "i0002"]
    cache = tmp_path / "cache.jsonl"
    Cache(cache).append(CacheEntry(key="a", client="c", prompt_version="v", ok=True))
    with cache.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "b"')
    Cache(cache).append(CacheEntry(key="c", client="c", prompt_version="v", ok=True))
    assert list(Cache(cache).entries) == ["a", "c"]
