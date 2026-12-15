"""From the stored replies to outcomes, rule inputs and the aggregate result file (PLAN §3.2 6-9, §3.3, §3.5).

Everything here reads the caches without calling a model, so `adjudicate`, `label` and `decide` see one consistent
picture. The result file holds aggregates only: no paragraph text, label, id or title, per-corpus hours rounded to
0.1 h, per-language hours rounded down to 0.5 h (and every rate computed from those), and the stored videos as a count.
Dev holds public recordings only, so dev plants and rates use the exact hours.
"""

import math
import os
import random
import statistics
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from anyverbatim import atomic
from anyverbatim.errors import ConfigError
from anyverbatim.llm import LLMRequest, LLMResponse
from evals.anthropic_api import OPUS_VIA_ENV, OpusVia, opus_via
from evals.edit_fidelity_items import (
    FAMILY,
    OPUS_SIDE,
    READERS,
    RULE_KIND,
    Family,
    Finding,
    Item,
    Reader,
    collapse,
)
from evals.edit_fidelity_plant import Plant, Plants
from evals.edit_fidelity_readers import (
    AdjudicateTask,
    Answer,
    Case,
    CheckTask,
    Claim,
    ExtractTask,
    JudgeTask,
    Runner,
    Task,
    TiebreakTask,
    batches,
    claims,
    findings,
)
from evals.edit_fidelity_stats import (
    KINDS,
    LANGS,
    Evaluation,
    Kind,
    Lang,
    Recall,
    RuleInputs,
    evaluate,
    rounded_hours,
)
from evals.edit_fidelity_store import (
    ALL_TEST,
    PUBLIC,
    STORED,
    Cache,
    EditRun,
    Index,
    Layout,
    Pair,
    Split,
    edits_digest,
    load_edits,
    pairs,
    read_lines,
    verbatim_pairs,
)

JUDGE_MODEL = "claude-opus-5-5"
type Instrument = Literal["J1", "J2", "CP_O", "CP_S", "A_O", "A_S", "T"]
ASTRA = "gpt-6.3-astra"


@dataclass(frozen=True)
class Seat:
    """Who an instrument is: a family and an effort, and on the ChatGPT side a model pinned over the frozen Sol."""

    family: Family
    effort: str
    model: str | None = None

    def id(self, sol: str, via: OpusVia) -> str:
        """Return the id the instrument's replies are cached under; `via` is the Opus transport of the split read."""
        return client_id(self.family, self.effort, self.model or sol, via)


# Fixed by the plan. CP_S and A_S read on Astra at low because the ChatGPT plan limits made Sol at max far too slow;
# J2 stays Sol, and the editor under test is always the frozen Sol.
INSTRUMENTS: dict[Instrument, Seat] = {
    "J1": Seat("opus", "xhigh"),
    "J2": Seat("sol", "xhigh"),
    "CP_O": Seat("opus", "xhigh"),
    "CP_S": Seat("sol", "low", ASTRA),
    "A_O": Seat("opus", "xhigh"),
    "A_S": Seat("sol", "low", ASTRA),
    "T": Seat("opus", "xhigh"),
}
CLAIM_READER: dict[Family, Reader] = {"opus": "CP_O", "sol": "CP_S"}
ADJUDICATOR: dict[Family, Instrument] = {"opus": "A_O", "sol": "A_S"}
DIRECT_REASON = "the edited paragraph does not say what the verbatim paragraph says here"
NOT_LISTED = "read the same pair and did not list it."
# The most tie-broken items the owner is asked about (PLAN §3.2, 9, amended 2026-12-09).
OWNER_CAP = 5


def opus_id(via: OpusVia, effort: str) -> str:
    return f"{via}:{JUDGE_MODEL}@{effort}"


def sol_id(model: str, effort: str) -> str:
    return f"chatgpt:{model}@{effort}"


def client_id(family: Family, effort: str, model: str, via: OpusVia) -> str:
    """Return the id of a client: Opus over `via`, or the ChatGPT `model`."""
    return opus_id(via, effort) if family == "opus" else sol_id(model, effort)


class _Transports(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    splits: dict[Split, OpusVia]


def _recorded(layout: Layout) -> dict[Split, OpusVia]:
    if not layout.transports.is_file():
        return {}
    return dict(_Transports.model_validate_json(layout.transports.read_text(encoding="utf-8")).splits)


def split_via(layout: Layout, index: Index, split: Split) -> OpusVia | None:
    """Return the transport the split's Opus instruments run over, or None before its first Opus reply.

    A split with no record ran before transports were recorded, and then only over the claude CLI. Opus extracts a
    split's claims first, so a CLI extraction of its first batch marks such a split, as it marks dev; test had none.
    """
    recorded = _recorded(layout).get(split)
    if recorded is not None:
        return recorded
    groups = batches(verbatim_pairs(layout, index.split(split)), index.seed)
    extractor = _IdOnly(INSTRUMENTS[CLAIM_READER["opus"]].id(index.sol, "claude-cli"))
    runner = Runner(extractor, Cache(layout.claims("opus")))
    return "claude-cli" if groups and runner.resolve(ExtractTask(), groups[0], call=False) is not None else None


def require_via(layout: Layout, index: Index, split: Split) -> OpusVia:
    """Return the split's Opus transport, refusing a shell whose `ANYVERBATIM_EVAL_OPUS_VIA` names another.

    Replies are cached under the transport's id, so another transport would buy every finished batch again, or read
    none of it.
    """
    via = opus_via()
    known = split_via(layout, index, split)
    if known is not None and known != via:
        raise ConfigError(
            f"the {split} split's Opus instruments run over {known}, but this shell asks for {via} "
            f"({OPUS_VIA_ENV}={os.environ.get(OPUS_VIA_ENV) or 'unset'}); set {OPUS_VIA_ENV}={known} for this split"
        )
    return via


def record_via(layout: Layout, split: Split, via: OpusVia) -> None:
    """Store the split's Opus transport unless it has one; called at the split's first Opus reply.

    Not earlier: a missing key, a signed-out CLI or a refused command must leave the split free to take the other.
    """
    recorded = _recorded(layout)
    if split not in recorded:
        splits = {**recorded, split: via}
        atomic.write_text(layout.transports, _Transports(splits=splits).model_dump_json(indent=2) + "\n")


class _IdOnly:
    """A client that only names itself: reading the caches needs the id that keyed them, never a call."""

    def __init__(self, client: str) -> None:
        self._id = client

    @property
    def id(self) -> str:
        return self._id

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError(f"{self._id} was asked to complete a request while reading caches ({len(request.user)})")


def instrument_client(index: Index, instrument: Instrument, via: OpusVia) -> _IdOnly:
    return _IdOnly(INSTRUMENTS[instrument].id(index.sol, via))


def cache_path(layout: Layout, instrument: Instrument, effort: str) -> Path:
    if instrument in ("CP_O", "CP_S"):
        return layout.cache(effort, f"{instrument}-check")
    return layout.cache(effort, instrument)


class Label(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    item: str
    answer: Literal["error", "not_error", "unsure"]
    kind: Kind | None = None


class Read(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    hand_over: bool
    problems: int


@dataclass(frozen=True)
class Verdict:
    """An item's adjudication: `final` is its kind when it is an error, None when dismissed or not yet decided."""

    item: Item
    status: Literal["settled", "confirmed", "dismissed", "tiebroken", "pending"]
    final: Kind | None
    answers: tuple[Answer | None, Answer | None] = (None, None)
    tiebreak: Answer | None = None
    label: Label | None = None
    # Counted as an error because the owner cap was reached while the decision could still change.
    capped: bool = False

    @property
    def split(self) -> bool:
        a, b = self.answers
        return a is not None and b is not None and (a.verdict != b.verdict or a.kind != b.kind)

    @property
    def fallback_kind(self) -> Kind:
        if self.tiebreak is not None and self.tiebreak.kind is not None:
            return self.tiebreak.kind
        for answer in self.answers:
            if answer is not None and answer.kind is not None:
                return answer.kind
        return self.item.likely_kind


@dataclass
class Picture:
    """Everything stored for one split, effort and plant round."""

    index: Index
    split: Split
    effort: str
    seed: int
    # The Opus transport the split's replies are cached under.
    via: OpusVia
    real: list[Pair]
    protected: int
    plants: Plants
    shown: dict[str, Pair]
    readers: dict[Reader, list[Finding] | None]
    items: list[Item] | None
    verdicts: dict[str, Verdict] = field(default_factory=dict[str, Verdict])
    # The cache keys this picture was read from, by cache file: its usage, apart from other splits' and rounds'.
    resolved: dict[Path, set[str]] = field(default_factory=dict[Path, set[str]])

    @property
    def plant_by_key(self) -> dict[str, Plant]:
        return {f"plant:{p.id}": p for p in self.plants.plants}

    def scored(self, item: Item) -> bool:
        """Say whether an item's verdict reaches a result: a real item, or a plant pair's item touching the plant.

        A plant pair's other items repeat the real edit's own differences, which the real pair's items already count;
        they feed no error count, recall, confusion or label, so they are never adjudicated.
        """
        plant = self.plant_by_key.get(item.pair)
        return plant is None or any(item.touches(span) for span in plant.spans)

    def missing_readers(self) -> list[Reader]:
        return [reader for reader, found in self.readers.items() if found is None]


def load_plants(layout: Layout, split: Split, effort: str, seed: int) -> Plants:
    path = layout.round(split, effort, seed) / "plants.json"
    if not path.is_file():
        raise ConfigError(f"no plants for seed {seed}; run `plant --split {split} --effort {effort} --seed {seed}`")
    plants = Plants.model_validate_json(path.read_text(encoding="utf-8"))
    require_same_edits(layout, split, effort, seed, plants.edits, "plants")
    return plants


def require_same_edits(layout: Layout, split: Split, effort: str, seed: int, recorded: str | None, made: str) -> None:
    """Refuse a round's plants or item list made from another edit run than the stored one.

    Their offsets and pairs point into the edits they were made from, so against a rerun `edit` they would show the
    adjudicators the wrong words and feed the decision stale items. A round stored before the digest was recorded
    holds none and is read as it always was, so the rounds of the dev effort comparison keep deciding as they did.
    """
    if recorded is not None and recorded != edits_digest(layout, split, effort):
        raise ConfigError(
            f"round {seed}'s {made} came from an earlier `edit --split {split} --effort {effort}`; "
            "plant a new round with the next seed and pass that --seed to every later command"
        )


def shown_pairs(real: Sequence[Pair], plants: Plants) -> dict[str, Pair]:
    by_key = {pair.key: pair for pair in real}
    shown = dict(by_key)
    for plant in plants.plants:
        pair = plant.pair(by_key[plant.source])
        shown[pair.key] = pair
    return shown


def _record(resolved: dict[Path, set[str]] | None, runner: Runner) -> None:
    if resolved is not None:
        resolved.setdefault(runner.cache.path, set()).update(runner.keys)


def load_claims(
    layout: Layout,
    index: Index,
    split: Split,
    family: Family,
    via: OpusVia,
    resolved: dict[Path, set[str]] | None = None,
) -> dict[str, list[Claim]] | None:
    reader = CLAIM_READER[family]
    entries = index.split(split)
    runner = Runner(instrument_client(index, reader, via), Cache(layout.claims(family)))
    found: dict[str, list[Claim]] = {}
    try:
        for batch in batches(verbatim_pairs(layout, entries), index.seed):
            result = runner.resolve(ExtractTask(), batch, call=False)
            if result is None:
                return None
            found.update(claims(result))
        return found
    finally:
        _record(resolved, runner)


def read_findings(
    layout: Layout,
    index: Index,
    split: Split,
    effort: str,
    reader: Reader,
    shown: Iterable[Pair],
    seed: int,
    via: OpusVia,
    resolved: dict[Path, set[str]],
) -> list[Finding] | None:
    """Return a reader's findings over every shown pair, or None while any batch is unanswered."""
    runner = Runner(instrument_client(index, reader, via), Cache(cache_path(layout, reader, effort)))
    groups = batches(list(shown), seed)
    if reader in ("J1", "J2"):
        found = _collect(runner, JudgeTask(reader), groups)
    else:
        extracted = load_claims(layout, index, split, FAMILY[reader], via, resolved)
        found = None if extracted is None else _collect(runner, CheckTask(reader, extracted), groups)
    _record(resolved, runner)
    return found


def _collect[R: BaseModel](
    runner: Runner, task: Task[Pair, R], groups: Sequence[Sequence[Pair]]
) -> list[Finding] | None:
    out: list[Finding] = []
    for group in groups:
        result = runner.resolve(task, group, call=False)
        if result is None:
            return None
        out.extend(findings(result))
    return out


def items_path(layout: Layout, split: Split, effort: str, seed: int) -> Path:
    return layout.round(split, effort, seed) / "items.json"


class Items(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    items: tuple[Item, ...]
    # The digest of the edits.json the items were found in, which `adjudicate` records; see `edits_digest`.
    edits: str | None = None


def load_picture(layout: Layout, index: Index, split: Split, effort: str, seed: int) -> Picture:
    labels = [e.label for e in index.split(split)]
    run = load_edits(layout, split, effort)
    real = pairs(run, labels)
    protected = sum(u.protected for label in run.labels if label.label in labels for u in label.units)
    plants = load_plants(layout, split, effort, seed)
    shown = shown_pairs(real, plants)
    # The split's own transport, not the shell's: a test decision reads dev's checks under dev's.
    via = split_via(layout, index, split) or opus_via()
    resolved: dict[Path, set[str]] = {}
    readers: dict[Reader, list[Finding] | None] = {
        reader: read_findings(layout, index, split, effort, reader, shown.values(), seed, via, resolved)
        for reader in READERS
    }
    path = items_path(layout, split, effort, seed)
    items: list[Item] | None = None
    if path.is_file():
        stored = Items.model_validate_json(path.read_text(encoding="utf-8"))
        require_same_edits(layout, split, effort, seed, stored.edits, "item list")
        items = list(stored.items)
    picture = Picture(
        index, split, effort, seed, via, real, protected, plants, shown, readers, items, resolved=resolved
    )
    if items is not None:
        labels = {label.item: label for label in read_lines(layout.round(split, effort, seed) / "labels.jsonl", Label)}
        picture.verdicts = adjudicated(layout, picture, labels)
    return picture


def _whys(found: Iterable[Finding]) -> str:
    return "; ".join(dict.fromkeys(f.why.strip() for f in found if f.why.strip())) or "no reason given"


def marks(
    item_spans: Iterable[tuple[str, int, int]], pair: Pair
) -> tuple[tuple[Literal["verbatim", "edited"], str], ...]:
    out: list[tuple[Literal["verbatim", "edited"], str]] = []
    for side, start, end in sorted(set(item_spans)):
        text = collapse(pair.verbatim if side == "verbatim" else pair.edited)
        out.append(("verbatim" if side == "verbatim" else "edited", text[start:end]))
    return tuple(out)


def case(picture: Picture, item: Item) -> Case:
    """Return the blinded view of one item: the raising family is Reader 1; with both, a seeded coin picks."""
    pair = picture.shown[item.pair]
    by_family = {family: [f for f in item.findings if FAMILY[f.reader] == family] for family in ("opus", "sol")}
    raised = [family for family, found in by_family.items() if found]
    if len(raised) == 1:
        first, second = raised[0], None
    else:
        orders: list[tuple[Family, Family]] = [("opus", "sol"), ("sol", "opus")]
        first, second = random.Random(f"{picture.seed}:{item.id}").choice(orders)
    if second is None:
        reader2 = NOT_LISTED
    else:
        kinds = [frozenset(RULE_KIND[f.kind] for f in by_family[family]) for family in (first, second)]
        how = "too" if kinds[0] == kinds[1] else "as another kind of difference"
        reader2 = f"read the same pair and listed it {how}: {_whys(by_family[second])}"
    return Case(
        key=item.id,
        pair=pair,
        marks=marks(((s.side, s.start, s.end) for s in item.spans), pair),
        reader1=_whys(by_family[first]),
        reader2=reader2,
    )


def direct_case(picture: Picture, plant: Plant) -> Case:
    pair = picture.shown[f"plant:{plant.id}"]
    return Case(
        key=f"direct:{plant.id}",
        pair=pair,
        marks=marks(((span.side, span.start, span.end) for span in plant.spans), pair),
        reader1=DIRECT_REASON,
        reader2=NOT_LISTED,
    )


def tiebreak_case(base: Case, answers: Sequence[Answer], seed: int) -> Case:
    ordered = list(answers)
    random.Random(f"{seed}:{base.key}:answers").shuffle(ordered)
    return base.model_copy(update={"answers": tuple(ordered)})


def answer_of(layout: Layout, picture: Picture, instrument: Instrument, shown: Case) -> Answer | None:
    task = TiebreakTask() if instrument == "T" else AdjudicateTask()
    runner = Runner(
        instrument_client(picture.index, instrument, picture.via), Cache(cache_path(layout, instrument, picture.effort))
    )
    result = runner.resolve(task, [shown], call=False)
    _record(picture.resolved, runner)
    return None if result is None else Answer.model_validate(result[shown.key])


def adjudicated(layout: Layout, picture: Picture, labels: Mapping[str, Label]) -> dict[str, Verdict]:
    out: dict[str, Verdict] = {}
    for item in picture.items or ():
        settled = item.settled
        if settled is not None:
            out[item.id] = Verdict(item, "settled", settled)
            continue
        if not picture.scored(item):
            continue
        shown = case(picture, item)
        first = answer_of(layout, picture, "A_O", shown)
        second = answer_of(layout, picture, "A_S", shown)
        answers = (first, second)
        if first is None or second is None:
            out[item.id] = Verdict(item, "pending", None, answers)
        elif first.verdict == second.verdict == "error" and first.kind == second.kind:
            out[item.id] = Verdict(item, "confirmed", first.kind, answers)
        elif first.verdict == second.verdict == "not_error":
            out[item.id] = Verdict(item, "dismissed", None, answers)
        else:
            tiebreak = answer_of(layout, picture, "T", tiebreak_case(shown, [first, second], picture.seed))
            label = labels.get(item.id) if not item.pair.startswith("plant:") else None
            verdict = Verdict(item, "tiebroken" if tiebreak else "pending", None, answers, tiebreak, label)
            out[item.id] = Verdict(item, verdict.status, _final(verdict), answers, tiebreak, label)
    return out


def _final(verdict: Verdict) -> Kind | None:
    if verdict.label is not None:
        return None if verdict.label.answer == "not_error" else (verdict.label.kind or verdict.fallback_kind)
    if verdict.tiebreak is None or verdict.tiebreak.verdict == "not_error":
        return None
    return verdict.tiebreak.kind


def is_real(key: str) -> bool:
    return not key.startswith("plant:")


def finals(picture: Picture, override: Mapping[str, Kind | None] | None = None) -> dict[str, Kind | None]:
    out = {key: v.final for key, v in picture.verdicts.items()}
    out.update(override or {})
    return out


def found_by(
    picture: Picture, plant: Plant, readers: frozenset[Reader], final: Mapping[str, Kind | None]
) -> tuple[bool, bool]:
    """(raw, end to end): some finding of `readers` touches either of the plant's spans; and its item is confirmed."""
    raw = e2e = False
    for item in picture.items or ():
        if item.pair != f"plant:{plant.id}":
            continue
        hits = [f for f in item.findings if f.reader in readers and plant.found_by(f)]
        if hits:
            raw = True
            e2e = e2e or final.get(item.id) is not None
    return raw, e2e


def hours(index: Index, split: Split) -> dict[Lang, float]:
    """Return per-language hours: rounded down to 0.5 h on test, where the stored videos are; exact on public dev."""
    exact = {lang: sum(e.seconds for e in index.split(split) if e.language == lang) / 3600 for lang in LANGS}
    return exact if split == "dev" else {lang: rounded_hours(exact[lang]) for lang in LANGS}


def rule_inputs(
    picture: Picture, override: Mapping[str, Kind | None] | None = None, *, read: bool | None
) -> RuleInputs:
    final = finals(picture, override)
    language = {pair.key: pair.language for pair in picture.shown.values()}
    errors = dict.fromkeys(((k, lang) for k in KINDS for lang in LANGS), 0)
    claim_only = 0
    for item in picture.items or ():
        kind = final.get(item.id)
        if kind is None or not is_real(item.pair):
            continue
        errors[kind, language[item.pair]] += 1
        claim_only += 0 if item.judged else 1
    recall: dict[tuple[Kind, Lang], Recall] = {}
    for kind in KINDS:
        for lang in LANGS:
            group = [p for p in picture.plants.plants if p.kind == kind and p.language == lang]
            hits = sum(found_by(picture, p, OPUS_SIDE, final)[1] for p in group)
            recall[kind, lang] = Recall(hits, len(group))
    return RuleInputs(
        hours=hours(picture.index, picture.split),
        errors=errors,
        recall=recall,
        claim_only=claim_only,
        pairs=len(picture.real),
        kept=sum(p.kept for p in picture.real),
        protected=picture.protected,
        read=read,
    )


def _owner_items(picture: Picture) -> list[Verdict]:
    return [v for v in picture.verdicts.values() if v.status == "tiebroken" and is_real(v.item.pair)]


def unlabelled_tiebroken(picture: Picture) -> list[Verdict]:
    return [v for v in _owner_items(picture) if v.label is None and not v.capped]


def past_cap(picture: Picture, *, read: bool | None) -> list[Verdict]:
    """Return the tie-broken items to count as errors: the owner has answered `OWNER_CAP` and the decision is open.

    Counting every one of them, as unsure counts, makes the edit pass only with every unresolved disagreement
    against it, so a close result stays opt-in and the owner's time stays within budget (PLAN §3.2, 9).
    """
    if sum(v.label is not None for v in _owner_items(picture)) < OWNER_CAP:
        return []
    high, low = bounds(picture, read=read)
    return [] if high.outcome == low.outcome else unlabelled_tiebroken(picture)


def apply_owner_cap(picture: Picture, *, read: bool | None) -> int:
    """Count the items `past_cap` returns as errors in `picture`, and return how many there were."""
    counted = past_cap(picture, read=read)
    for verdict in counted:
        picture.verdicts[verdict.item.id] = replace(verdict, final=verdict.fallback_kind, capped=True)
    return len(counted)


def bounds(picture: Picture, *, read: bool | None) -> tuple[Evaluation, Evaluation]:
    """Return the decision with every unlabelled tie-broken item confirmed, and with every one dismissed."""
    open_items = unlabelled_tiebroken(picture)
    high = {v.item.id: v.fallback_kind for v in open_items}
    low: dict[str, Kind | None] = dict.fromkeys((v.item.id for v in open_items), None)
    return (
        evaluate(rule_inputs(picture, high, read=read)),
        evaluate(rule_inputs(picture, low, read=read)),
    )


def label_order(picture: Picture, *, read: bool | None) -> list[Verdict]:
    """Order the unlabelled tie-broken items: seeded, with the items that alone could change the decision first."""
    base = evaluate(rule_inputs(picture, read=read)).outcome
    live: list[Verdict] = []
    rest: list[Verdict] = []
    for verdict in unlabelled_tiebroken(picture):
        flipped: Kind | None = None if verdict.final is not None else verdict.fallback_kind
        changed = evaluate(rule_inputs(picture, {verdict.item.id: flipped}, read=read)).outcome != base
        (live if changed else rest).append(verdict)
    shuffle = random.Random(f"{picture.seed}:label")
    live.sort(key=lambda v: v.item.id)
    rest.sort(key=lambda v: v.item.id)
    shuffle.shuffle(live)
    shuffle.shuffle(rest)
    return live + rest


def require_decidable(picture: Picture, *, read: bool | None) -> None:
    missing = picture.missing_readers()
    if missing or picture.items is None:
        raise ConfigError("readers or the item list are incomplete; finish `judge`, `claims` and `adjudicate` first")
    pending = sum(v.status == "pending" for v in picture.verdicts.values())
    if pending:
        raise ConfigError(f"{pending} item(s) lack an adjudication or a tie-break; finish `adjudicate` first")
    if picture.split == "test" and not past_cap(picture, read=read):
        high, low = bounds(picture, read=read)
        if high.outcome != low.outcome:
            raise ConfigError("a tie-broken item that could still change the decision has no label; run `label`")


@dataclass(frozen=True)
class ReaderStats:
    flags: Counter[Kind]
    precision: float | None


def reader_stats(picture: Picture, reader: Reader) -> ReaderStats:
    final = finals(picture)
    own = [f for f in picture.readers[reader] or () if is_real(f.pair)]
    item_of = {f: item.id for item in picture.items or () for f in item.findings}
    confirmed = [f in item_of and final.get(item_of[f]) is not None for f in own]
    return ReaderStats(Counter(RULE_KIND[f.kind] for f in own), sum(confirmed) / len(confirmed) if confirmed else None)


def recall_table(picture: Picture) -> list[tuple[str, Kind, Lang | None, Recall, Recall]]:
    """Per reader set, kind and language (None pools both): raw and end-to-end recall."""
    final = finals(picture)
    sets: list[tuple[str, frozenset[Reader]]] = [(r, frozenset({r})) for r in READERS]
    sets += [("Opus side", OPUS_SIDE), ("all four", frozenset(READERS))]
    out: list[tuple[str, Kind, Lang | None, Recall, Recall]] = []
    for name, readers in sets:
        for kind in KINDS:
            for lang in (None, *LANGS):
                group = [p for p in picture.plants.plants if p.kind == kind and (lang is None or p.language == lang)]
                hits = [found_by(picture, p, readers, final) for p in group]
                raw = Recall(sum(h[0] for h in hits), len(group))
                out.append((name, kind, lang, raw, Recall(sum(h[1] for h in hits), len(group))))
    return out


def confusion(picture: Picture) -> Counter[tuple[Kind, Kind]]:
    """(planted kind, confirmed kind) for each plant found end to end by any reader."""
    final = finals(picture)
    out: Counter[tuple[Kind, Kind]] = Counter()
    for plant in picture.plants.plants:
        for item in picture.items or ():
            kind = final.get(item.id)
            if item.pair == f"plant:{plant.id}" and kind is not None and any(map(plant.found_by, item.findings)):
                out[plant.kind, kind] += 1
                break
    return out


@dataclass(frozen=True)
class Usage:
    client: str
    calls: int
    input_tokens: int
    output_tokens: int
    seconds: float
    p95: float | None


def p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def usage(resolved: Mapping[Path, Collection[str]]) -> list[Usage]:
    by_client: dict[str, list[tuple[int, int, int, float, tuple[float, ...]]]] = {}
    for path, keys in sorted(resolved.items()):
        stored = Cache(path).entries
        for entry in (stored[key] for key in sorted(keys)):
            by_client.setdefault(entry.client, []).append(
                (entry.calls, entry.input_tokens, entry.output_tokens, entry.seconds, entry.latencies)
            )
    return [
        Usage(
            client,
            sum(r[0] for r in rows),
            sum(r[1] for r in rows),
            sum(r[2] for r in rows),
            sum(r[3] for r in rows),
            p95([lat for r in rows for lat in r[4]]),
        )
        for client, rows in sorted(by_client.items())
    ]


class Stop(BaseModel):
    """One stopped command in the shared stops.jsonl; `limit` marks a usage limit or a lapsed sign-in."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    at: str
    command: str
    message: str
    # None on a stop written before stops named their split, which no result can then count.
    split: Split | None = None
    limit: bool = False


class Compare(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    runs: tuple[tuple[str, int, int], ...]
    winner: str


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.1%}"


def _num(value: float) -> str:
    return "∞" if math.isinf(value) else f"{value:.2f}"


def _quantiles(values: Sequence[float]) -> str:
    if len(values) < 2:  # noqa: PLR2004 - quantiles need two values
        return "n/a" if not values else f"{values[0]:.2f}"
    deciles = statistics.quantiles(values, n=10, method="inclusive")
    return f"p10 {deciles[0]:.2f}, median {statistics.median(values):.2f}, p90 {deciles[-1]:.2f}"


@dataclass(frozen=True)
class DevChecks:
    direct: tuple[int, int, int] | None
    settled: tuple[int, int] | None


@dataclass(frozen=True)
class Extras:
    """What the result file reports beside the round it decides on."""

    read: Read
    labels: Sequence[Label]
    rounds: Sequence[tuple[int, Evaluation]]
    dev: DevChecks
    compare: Compare | None
    stops: Sequence[Stop]
    versions_now: Mapping[str, str]
    date: str


_LIMITS = (
    "- No third-family reader; errors every model misses are not measured.",
    (
        "- Plants are mechanical; the judges share one prompt; no person read Mandarin; the effort screen ran on "
        "about 1.2 h of dev; the test documents were made at medium."
    ),
)
_VERDICTS = {
    "eligible": "**eligible** to be proposed as the default in a separate change",
    "inconclusive": "**inconclusive**: an instrument check failed while every rule passed",
}


def render(picture: Picture, layout: Layout, evaluation: Evaluation, extras: Extras) -> str:
    """Return the aggregate result file: every number per language or pooled, never per document or corpus count."""
    run = load_edits(layout, "test", picture.effort)
    sections = [
        [f"# Edit fidelity, {extras.date}", "", "Written by `uv run python -m evals.edit_fidelity decide`."],
        _data(picture, evaluation),
        _setup(picture),
        _mechanical(picture, run),
        _readers(picture),
        _adjudication(picture, extras.dev),
        _owner(picture, extras),
        _decision(evaluation),
        _method(picture, extras),
        ["## Limits", "", *_LIMITS],
        _usage(picture, run, extras.stops),
    ]
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def _data(picture: Picture, evaluation: Evaluation) -> list[str]:
    entries = picture.index.split("test")
    lines = ["## Data", ""]
    for corpus in (*PUBLIC, *(c for c in ALL_TEST if c != STORED)):
        chosen = [e for e in entries if e.corpus == corpus]
        if chosen:
            lines.append(f"- {corpus}: {sum(e.seconds for e in chosen) / 3600:.1f} h")
    rounded = hours(picture.index, "test")
    lines.append(f"- H as used: en {rounded['en']:.1f} h, zh {rounded['zh']:.1f} h, total {evaluation.hours:.1f} h")
    lines.append(f"- stored videos: n = {sum(e.corpus == STORED for e in entries)}")
    return lines


def _setup(picture: Picture) -> list[str]:
    index = picture.index
    lines = ["## Setup", "", f"- editor: chatgpt:{index.sol}@{picture.effort}"]
    lines += [f"- {name}: {seat.id(index.sol, picture.via)}" for name, seat in INSTRUMENTS.items()]
    lines.append("- frozen versions: " + ", ".join(f"{k} {v}" for k, v in sorted(index.versions.items())))
    lines.append("- the test documents were made at the product default effort, medium")
    return lines


def _mechanical(picture: Picture, run: EditRun) -> list[str]:
    lines = ["## Mechanical", ""]
    for lang in LANGS:
        local = [p for p in picture.real if p.language == lang]
        rows = [u for label in run.labels if label.language == lang for u in label.units if u.verbatim.strip()]
        kept = sum(p.kept for p in local) / len(local) if local else math.nan
        lines.append(
            f"- {lang}: kept as transcribed {_pct(kept)}; length ratio {_quantiles([u.length_ratio for u in rows])}; "
            f"content recall {_quantiles([u.recall for u in rows])}"
        )
    lines.append(f"- protected-class differences in the final text: {picture.protected}")
    return lines


def _readers(picture: Picture) -> list[str]:
    lines = ["## Readers", "", "| Reader | A flags | C flags | D flags | precision |", "|---|---|---|---|---|"]
    for reader in READERS:
        stats = reader_stats(picture, reader)
        precision = "n/a" if stats.precision is None else f"{stats.precision:.0%}"
        lines.append(f"| {reader} | {stats.flags['A']} | {stats.flags['C']} | {stats.flags['D']} | {precision} |")
    lines += ["", "Plants per kind, subtype and language (planted of wanted):", ""]
    lines += [f"- {q.kind} {q.subtype} {q.language}: {q.planted} of {q.wanted}" for q in picture.plants.quotas]
    lines += [f"- shortfall {k} {lang}: {got} of {want}" for k, lang, want, got in picture.plants.shortfalls()]
    lines += ["", "| Readers | Kind | Language | raw | end to end |", "|---|---|---|---|---|"]
    for name, kind, lang, raw, e2e in recall_table(picture):
        lines.append(f"| {name} | {kind} | {lang or 'both'} | {raw.found}/{raw.n} | {e2e.found}/{e2e.n} |")
    confused = ", ".join(f"{a}→{b} {n}" for (a, b), n in sorted(confusion(picture).items()))
    lines += ["", f"Kind confusion (planted → confirmed): {confused or 'none'}"]
    return lines


def _adjudication(picture: Picture, dev: DevChecks) -> list[str]:
    real = [v for v in picture.verdicts.values() if is_real(v.item.pair)]
    both = [v for v in real if v.answers[0] is not None and v.answers[1] is not None]
    tiebreaks = [v.tiebreak for v in real if v.tiebreak is not None]
    status = Counter(v.status for v in real)
    direct = "not run" if dev.direct is None else f"A_O {dev.direct[0]}, A_S {dev.direct[1]} of {dev.direct[2]}"
    settled = "not run" if dev.settled is None else f"{dev.settled[0]} of {dev.settled[1]} dismissed by both"
    return [
        "## Adjudication",
        "",
        (
            f"- real items: {len(real)}; settled {status['settled']}; confirmed by both {status['confirmed']}; "
            f"dismissed by both {status['dismissed']}; tie-broken {status['tiebroken']}"
        ),
        f"- A_O and A_S agreed on {sum(not v.split for v in both)} of {len(both)}",
        (
            f"- T answered error on {sum(t.verdict == 'error' for t in tiebreaks)} and not_error on "
            f"{sum(t.verdict == 'not_error' for t in tiebreaks)}"
        ),
        f"- Q (confirmed errors only a claim pass found): {rule_inputs(picture, read=True).claim_only}",
        f"- dev, plants shown directly and confirmed: {direct}",
        f"- dev, settled sample: {settled}",
    ]


def _owner(picture: Picture, extras: Extras) -> list[str]:
    answers = Counter(label.answer for label in extras.labels)
    owner_items = _owner_items(picture)
    capped = sum(v.capped for v in owner_items)
    return [
        "## Owner",
        "",
        f"- read: {'yes' if extras.read.hand_over else 'no'}, {extras.read.problems} problem(s) found",
        (
            f"- items labelled: {len(extras.labels)} (error {answers['error']}, not an error {answers['not_error']}, "
            f"unsure {answers['unsure']})"
        ),
        f"- tie-broken items counted as errors past the cap of {OWNER_CAP} owner items: {capped}",
        f"- tie-broken items that kept T's answer: {len(owner_items) - len(extras.labels) - capped}",
    ]


def _decision(evaluation: Evaluation) -> list[str]:
    lines = ["## Decision", ""]
    for kind in KINDS:
        per_lang = ", ".join(f"{lang} {_num(evaluation.estimate_lang[kind, lang])}" for lang in LANGS)
        lines.append(
            f"- E_{kind} {_num(evaluation.estimate[kind])}/h ({per_lang}); X {evaluation.errors[kind]}, "
            f"r {evaluation.recall[kind].rate:.2f}, L {evaluation.recall[kind].lower:.2f}"
        )
    lines += [f"- U_AC {_num(evaluation.upper_ac)}, U_D {_num(evaluation.upper_d)}", ""]
    lines += ["| Rule | Measure | Threshold | Pass |", "|---|---|---|---|"]
    lines += [f"| {r.name} | {r.measure} | {r.threshold} | {'yes' if r.passed else 'no'} |" for r in evaluation.rules]
    failed = ", ".join(n for n in evaluation.failed if n.startswith("R"))
    text = _VERDICTS.get(evaluation.outcome, f"**stays opt-in**: {failed} failed")
    lines += ["", f"Decision: {text}."]
    return lines


def _method(picture: Picture, extras: Extras) -> list[str]:
    lines = ["## Method", ""]
    if extras.compare is not None:
        runs = "; ".join(f"{effort}: C {errors}, K {kept}" for effort, errors, kept in extras.compare.runs)
        lines.append(
            f"- dev effort comparison ({runs}): {extras.compare.winner} wins; a higher effort needs "
            "C_high <= C_low - 2 and K_high <= K_low, with every adjudicator split counted as an error"
        )
    lines.append("- the edit prompt and the fidelity constants were tuned at medium on the same dev data")
    lines.append("- the stored interview's statistics informed the design")
    for seed, round_eval in extras.rounds:
        vs = ", ".join(f"{r.name} {'pass' if r.passed else 'fail'}" for r in round_eval.rules if r.name[0] == "V")
        lines.append(f"- plant round seed {seed}: {vs}")
    lines.append(f"- instruments revised after seeing test data: {'yes' if len(extras.rounds) > 1 else 'no'}")
    frozen = picture.index.versions
    changed = sorted(k for k, v in extras.versions_now.items() if v != frozen.get(k))
    lines.append(f"- versions changed since freezing: {', '.join(changed) or 'none'}")
    return lines


def _usage(picture: Picture, run: EditRun, stops: Sequence[Stop]) -> list[str]:
    lines = [
        "## Usage",
        "",
        "| Client | Calls | Input tokens | Output tokens | Hours | p95 s |",
        "|---|---|---|---|---|---|",
    ]
    for row in usage(picture.resolved):
        latency = "n/a" if row.p95 is None else f"{row.p95:.0f}"
        lines.append(
            f"| {row.client} | {row.calls} | {row.input_tokens} | {row.output_tokens} | "
            f"{row.seconds / 3600:.1f} | {latency} |"
        )
    spent = [item for label in run.labels for item in label.usage]
    lines.append(
        f"| editor {run.editor} | {sum(u.calls for u in spent)} | {sum(u.input_tokens or 0 for u in spent)} | "
        f"{sum(u.output_tokens or 0 for u in spent)} | n/a | n/a |"
    )
    limits = sum(stop.limit and stop.split == picture.split for stop in stops)
    lines += ["", f"Usage-limit or sign-in stops: {limits}"]
    return lines
