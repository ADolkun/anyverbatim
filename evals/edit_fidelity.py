"""Edit-fidelity eval runner: ``uv run python -m evals.edit_fidelity <command>`` (PLAN §3, E5).

Does the opt-in LLM edit (``edited.md``) change meaning? Order, per split and editor effort:
``freeze --sol SLUG`` → ``claims --step extract`` (both families, from the start) → ``edit`` → ``plant`` →
``judge`` (both readers) and ``claims --step check`` (both families) → ``adjudicate --family opus`` and
``--family sol`` → ``adjudicate --tiebreak`` → on test, ``label --read`` then ``label`` → ``decide``.

Every command is resumable and writes only under ``$ANYVERBATIM_EVAL_DIR/edit``, except ``decide --split test``,
which writes the aggregate ``evals/results/edit-<date>.md``. Printed output is aggregates and generic labels only;
the owner's ``label`` writes what it shows to a file in the eval directory rather than to the terminal.

A usage or plan limit, or a lapsed sign-in, stops a command with the provider's message, the calls made and the items
left, and exit status 1: rerun the same command once the limit resets or after signing in, and it resumes.

The Opus instruments run through the claude CLI on the owner's subscription unless `ANYVERBATIM_EVAL_OPUS_VIA` is
`anthropic-api`, which bills `ANTHROPIC_API_KEY` instead (`evals.anthropic_api`); the client id names the transport.
A split keeps the transport of its first Opus reply, and a command whose shell asks for the other one refuses.
"""

import json
import random
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import NoReturn

import click
from pydantic import BaseModel

from anyverbatim import atomic, edited
from anyverbatim.config import LLMOptions
from anyverbatim.contract import load_document
from anyverbatim.errors import AnyverbatimError, ConfigError, LLMError
from anyverbatim.llm import ClaudeCLIClient, check_ready, claude_cli, client_from_options
from anyverbatim.llm.protocol import LLMClient, LLMRequest, LLMResponse
from anyverbatim.llm.retry import RetryingClient
from anyverbatim.render import escape, render_edited, units
from anyverbatim.text import edit, fidelity
from evals.anthropic_api import AnthropicAPIClient, opus_via
from evals.edit_fidelity_items import READERS, Family, Item, Reader, merge
from evals.edit_fidelity_plant import PLANT_VERSION, TARGET, plant, words
from evals.edit_fidelity_readers import (
    VERSIONS,
    AdjudicateTask,
    Answer,
    Case,
    CheckTask,
    ExtractTask,
    JudgeTask,
    OutOfCalls,
    OutputStopError,
    ProviderStopError,
    Runner,
    Task,
    TiebreakTask,
    batches,
    render_case,
    with_retries,
)
from evals.edit_fidelity_report import (
    ADJUDICATOR,
    ASTRA,
    CLAIM_READER,
    INSTRUMENTS,
    JUDGE_MODEL,
    OWNER_CAP,
    Compare,
    DevChecks,
    Extras,
    Instrument,
    Items,
    Label,
    Picture,
    Read,
    Stop,
    answer_of,
    apply_owner_cap,
    bounds,
    cache_path,
    case,
    direct_case,
    finals,
    hours,
    is_real,
    items_path,
    label_order,
    load_claims,
    load_picture,
    load_plants,
    past_cap,
    record_via,
    render,
    require_decidable,
    require_via,
    rule_inputs,
    shown_pairs,
    tiebreak_case,
)
from evals.edit_fidelity_stats import EffortRun, Evaluation, effort_winner, evaluate
from evals.edit_fidelity_store import (
    SEED,
    STORED,
    Cache,
    EditRun,
    Index,
    LabelEdit,
    Layout,
    Split,
    UnitEdit,
    append_line,
    check_versions,
    edits_digest,
    freeze,
    load_edits,
    load_index,
    pairs,
    read_lines,
    verbatim_pairs,
)
from evals.manifest import eval_dir

RESULTS_DIR = Path(__file__).parent / "results"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_TIMEOUT_S = 900.0
# Keyed by the family, or by the ChatGPT model an instrument pins over the frozen Sol, and the effort.
# Twice E6's dev p95 per client: Sol at max 576 s (the edit; extraction 301 s), Sol at xhigh 374 s (the dev edit; J2 is
# 32 s), Opus at xhigh 27 s over the CLI. Opus gets 120 s because the API transport has no dev measurement and a
# stream can pause while the model thinks. Astra at low is unmeasured; 300 s stands until a dev p95 exists. A client
# not listed keeps the default.
TIMEOUTS_S: dict[tuple[str, str], float] = {
    ("sol", "max"): 1200.0,
    ("sol", "xhigh"): 750.0,
    ("opus", "xhigh"): 120.0,
    (ASTRA, "low"): 300.0,
}
READ_WORDS = 2200
# The read is of the stored interview: the one stored English document with two or more speakers.
CONVERSATION_SPEAKERS = 2
PLANT_TARGET = TARGET


def layout() -> Layout:
    return Layout(eval_dir() / "edit")


def versions() -> dict[str, str]:
    return {"edit": edit.PROMPT_VERSION, "fidelity": fidelity.VERSION, "plant": PLANT_VERSION, **VERSIONS}


def build_client(family: Family, effort: str, sol: str, model: str | None = None) -> LLMClient:
    """Build a real client, checked for readiness first; chatgpt never opens a browser, so a lapsed sign-in raises.

    `model` pins a ChatGPT model other than the frozen Sol, as `Seat.model` does.
    """
    timeout = TIMEOUTS_S.get((model or family, effort), DEFAULT_TIMEOUT_S)
    inner: LLMClient
    if family == "opus" and opus_via() == "anthropic-api":
        inner = AnthropicAPIClient.from_env(model=JUDGE_MODEL, effort=effort, timeout_s=timeout)
    elif family == "opus":
        readiness = claude_cli.readiness()
        if not readiness.ready:
            raise ConfigError(readiness.detail)
        inner = ClaudeCLIClient(model=JUDGE_MODEL, effort=effort, timeout_s=timeout)
    else:
        options = LLMOptions(provider="chatgpt", model=model or sol, effort=effort, timeout_s=timeout)
        check_ready(options)
        inner = client_from_options(options)
    return RetryingClient(inner)


def instrument(store: Layout, index: Index, split: Split, name: Instrument) -> LLMClient:
    """Build the instrument's client; an Opus one records the split's transport at its first reply."""
    seat = INSTRUMENTS[name]
    client = build_client(seat.family, seat.effort, index.sol, seat.model)
    if seat.family != "opus":
        return client
    return _Recording(client, partial(record_via, store, split, opus_via()))


class _Recording:
    """`client`, calling `record` once at its first reply, an unusable one included: the transport answered."""

    def __init__(self, client: LLMClient, record: Callable[[], None]) -> None:
        self._client = client
        self._record: Callable[[], None] | None = record

    @property
    def id(self) -> str:
        return self._client.id

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            response = self._client.complete(request)
        except LLMError as exc:
            if exc.responded:
                self._replied()
            raise
        self._replied()
        return response

    def _replied(self) -> None:
        if self._record is not None:
            self._record()
            self._record = None


def _stopped(command: str, message: str, done: str, *, split: Split, limit: bool) -> NoReturn:
    store = layout()
    at = datetime.now(UTC).isoformat(timespec="seconds")
    append_line(store.stops, Stop(at=at, command=command, message=message, split=split, limit=limit))
    click.echo(f"{message}\n{done}. Rerun the same command to resume.", err=True)
    sys.exit(1)


def _drive[S, R: BaseModel](
    command: str, split: Split, runner: Runner, task: Task[S, R], groups: Sequence[Sequence[S]]
) -> bool:
    """Resolve every batch, calling for the missing ones; False when `--max-calls` ran out first."""
    try:
        for group in groups:
            runner.resolve(task, group, call=True)
    except OutOfCalls:
        left = sum(runner.resolve(task, g, call=False) is None for g in groups)
        click.echo(f"stopped after {runner.calls} calls (--max-calls); {left} of {len(groups)} batches left")
        return False
    except (ProviderStopError, OutputStopError) as exc:
        left = sum(runner.resolve(task, g, call=False) is None for g in groups)
        done = f"{runner.calls} calls made this run; {left} of {len(groups)} batches left"
        _stopped(command, str(exc), done, split=split, limit=isinstance(exc, ProviderStopError) and exc.limit)
    return True


def _comparison(store: Layout) -> Compare | None:
    return Compare.model_validate_json(store.compare.read_text(encoding="utf-8")) if store.compare.is_file() else None


def _require_winner(store: Layout, effort: str) -> None:
    comparison = _comparison(store)
    if comparison is None:
        raise ConfigError(
            "the test split waits for the dev effort comparison; run `decide --split dev --compare` first"
        )
    if comparison.winner != effort:
        raise ConfigError(f"the dev effort comparison chose {comparison.winner}; test runs at the winner, not {effort}")


@click.group()
def main() -> None:
    """Edit-fidelity eval (data under $ANYVERBATIM_EVAL_DIR/edit)."""


_split = click.option("--split", type=click.Choice(["dev", "test"]), required=True)
_effort = click.option(
    "--effort", type=click.Choice(EFFORTS), default="medium", show_default=True, help="Editor effort."
)
_seed = click.option("--seed", default=SEED, show_default=True, help="The plant round.")
_max_calls = click.option("--max-calls", type=int, default=None, help="Stop after this many calls (quota).")


@main.command(name="freeze")
@click.option("--sol", required=True, help="The versioned Sol slug gpt-sol resolves to, e.g. gpt-6.2-sol.")
@click.option("--update-versions", is_flag=True, help="Record the code's prompt versions in the frozen index.")
def freeze_command(sol: str, *, update_versions: bool) -> None:
    """Draw the split by seed from sources.json, copy the inputs, and pin Sol and every version."""
    index = freeze(layout(), sol, versions(), update_versions=update_versions)
    for split in ("dev", "test"):
        labels = [e.label for e in index.split(split)]
        click.echo(f"{split}: {len(labels)} documents: {', '.join(labels)}")


@main.command(name="edit")
@_split
@_effort
def edit_command(split: Split, effort: str) -> None:
    """Edit every document of the split through the pipeline's own entry point, then measure every paragraph."""
    store = layout()
    index = load_index(store)
    if split == "test":
        check_versions(index, versions())
        _require_winner(store, effort)
    editor = build_client("sol", effort, index.sol)
    labels: list[LabelEdit] = []
    for entry in index.split(split):
        doc = load_document(store.input(entry.label))
        try:
            made = with_retries(partial(edited.make, store.edit_dir(effort, entry.label), doc, editor))
        except ProviderStopError as exc:
            _stopped(
                "edit",
                exc.message,
                f"{len(labels)} of {len(index.split(split))} documents edited",
                split=split,
                limit=exc.limit,
            )
        except AnyverbatimError as exc:
            # The type only: an error's message may quote the reply, and printed output never holds transcript text.
            failure = f"the edit of {entry.label} failed ({type(exc).__name__}); its finished batches are kept"
            _stopped("edit", failure, "Fix the cause first", split=split, limit=False)
        found = units(doc)
        rows = []
        for i, unit in enumerate(found):
            measured = fidelity.measure(unit.text, made.texts[i])
            rows.append(
                UnitEdit(
                    index=i,
                    verbatim=unit.text,
                    edited=made.texts[i],
                    kept=i in made.kept_units,
                    length_ratio=measured.length_ratio,
                    recall=measured.recall,
                    added=len(measured.added),
                    protected=len(measured.protected),
                )
            )
        labels.append(LabelEdit(label=entry.label, language=entry.language, units=tuple(rows), usage=made.usage))
    run = EditRun(effort=effort, editor=editor.id, labels=tuple(labels))
    path = store.edits(split, effort)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(path, run.model_dump_json(indent=2) + "\n")
    found_pairs = pairs(run, [entry.label for entry in index.split(split)])
    kept = sum(p.kept for p in found_pairs)
    protected = sum(u.protected for label in labels for u in label.units)
    calls = sum(u.calls for label in labels for u in label.usage)
    click.echo(
        f"edited {len(labels)} documents at {effort}: {len(found_pairs)} paragraphs, "
        f"{kept / max(1, len(found_pairs)):.1%} kept as transcribed, {protected} protected-class differences, "
        f"{calls} editor calls in all"
    )


@main.command(name="plant")
@_split
@_effort
@_seed
def plant_command(split: Split, effort: str, seed: int) -> None:
    """Plant errors by quota into the split's edits (no LLM), deterministic per seed."""
    store = layout()
    index = load_index(store)
    target = store.round(split, effort, seed)
    if (target / "items.json").is_file():
        raise ConfigError(f"round {seed} already has its item list; plant a new round with the next seed")
    real = pairs(load_edits(store, split, effort), [e.label for e in index.split(split)])
    made = plant(real, hours(index, split), seed, PLANT_TARGET).model_copy(
        update={"edits": edits_digest(store, split, effort)}
    )
    target.mkdir(parents=True, exist_ok=True)
    atomic.write_text(target / "plants.json", made.model_dump_json(indent=2) + "\n")
    for quota in made.quotas:
        click.echo(f"{quota.kind} {quota.subtype} {quota.language}: {quota.planted} of {quota.wanted}")
    for kind, lang, wanted, got in made.shortfalls():
        click.echo(f"shortfall: {kind} {lang} planted {got} of {wanted}")


@main.command(name="judge")
@_split
@_effort
@_seed
@click.option("--reader", type=click.Choice(["opus", "sol"]), required=True)
@_max_calls
def judge_command(split: Split, effort: str, seed: int, reader: Family, max_calls: int | None) -> None:
    """One judge reads every pair and plant, 8 per call, blind and in a seeded order."""
    store = layout()
    index = load_index(store)
    name: Reader = "J1" if reader == "opus" else "J2"
    if reader == "opus":
        require_via(store, index, split)
    real = pairs(load_edits(store, split, effort), [e.label for e in index.split(split)])
    shown = list(shown_pairs(real, load_plants(store, split, effort, seed)).values())
    groups = batches(shown, seed)
    runner = Runner(instrument(store, index, split, name), Cache(cache_path(store, name, effort)), max_calls=max_calls)
    if _drive(f"judge --reader {reader}", split, runner, JudgeTask(name), groups):
        click.echo(f"{name}: all {len(shown)} pairs read in {len(groups)} batches ({runner.calls} calls this run)")


@main.command(name="claims")
@_split
@_effort
@_seed
@click.option("--family", type=click.Choice(["opus", "sol"]), required=True)
@click.option("--step", type=click.Choice(["extract", "check"]), required=True)
@_max_calls
def claims_command(split: Split, effort: str, seed: int, family: Family, step: str, max_calls: int | None) -> None:
    """Run a claim pass: extract each verbatim paragraph's claims blind to the edit, then check them against it."""
    store = layout()
    index = load_index(store)
    reader = CLAIM_READER[family]
    # Only the Opus family's ids name a transport.
    via = require_via(store, index, split) if family == "opus" else opus_via()
    if step == "extract":
        groups = batches(verbatim_pairs(store, index.split(split)), index.seed)
        runner = Runner(instrument(store, index, split, reader), Cache(store.claims(family)), max_calls=max_calls)
        if _drive(f"claims --family {family} --step extract", split, runner, ExtractTask(), groups):
            click.echo(f"{reader}: claims of every paragraph extracted ({runner.calls} calls this run)")
        return
    extracted = load_claims(store, index, split, family, via)
    if extracted is None:
        raise ConfigError(f"the {family} extraction is incomplete; run `claims --family {family} --step extract`")
    real = pairs(load_edits(store, split, effort), [e.label for e in index.split(split)])
    shown = list(shown_pairs(real, load_plants(store, split, effort, seed)).values())
    groups = batches(shown, seed)
    runner = Runner(
        instrument(store, index, split, reader), Cache(cache_path(store, reader, effort)), max_calls=max_calls
    )
    if _drive(f"claims --family {family} --step check", split, runner, CheckTask(reader, extracted), groups):
        click.echo(f"{reader}: all {len(shown)} pairs checked ({runner.calls} calls this run)")


def _adjudicate(
    command: str, store: Layout, picture: Picture, name: Instrument, cases: Sequence[Case], max_calls: int | None
) -> bool:
    task: Task[Case, Answer] = TiebreakTask() if name == "T" else AdjudicateTask()
    runner = Runner(
        instrument(store, picture.index, picture.split, name),
        Cache(cache_path(store, name, picture.effort)),
        max_calls=max_calls,
    )
    done = _drive(command, picture.split, runner, task, [[c] for c in cases])
    if done:
        click.echo(f"{name}: {len(cases)} items answered ({runner.calls} calls this run)")
    return done


def _settled_sample(picture: Picture, count: int) -> list[Item]:
    """Return a seeded `count` of the settled items, every real one first: plants say little about the real ones."""
    settled = sorted(
        (i for i in picture.items or () if i.settled is not None and picture.scored(i)), key=lambda i: i.id
    )
    shuffle = random.Random(f"{picture.seed}:settled")
    real = [i for i in settled if is_real(i.pair)]
    plants = [i for i in settled if not is_real(i.pair)]
    shuffle.shuffle(real)
    shuffle.shuffle(plants)
    return sorted([*real, *plants][:count], key=lambda i: i.id)


@main.command(name="adjudicate")
@_split
@_effort
@_seed
@click.option("--family", type=click.Choice(["opus", "sol"]), default=None)
@click.option("--tiebreak", is_flag=True, help=f"Opus at {INSTRUMENTS['T'].effort} decides the adjudicators' splits.")
@click.option("--direct", is_flag=True, help="Dev only: show each plant to the adjudicator as a raised item.")
@click.option(
    "--settled", "settled_n", type=int, default=None, help="Dev only: adjudicate a seeded N of settled items."
)
@_max_calls
def adjudicate_command(
    split: Split,
    effort: str,
    seed: int,
    family: Family | None,
    settled_n: int | None,
    max_calls: int | None,
    *,
    tiebreak: bool,
    direct: bool,
) -> None:
    """Write the item list once every reader is done, then adjudicate what the readers do not settle."""
    if (family is None) == (not tiebreak):
        raise click.UsageError("pass exactly one of --family or --tiebreak")
    if (direct or settled_n is not None) and (split != "dev" or family is None):
        raise click.UsageError("--direct and --settled run on dev only, with --family")
    store = layout()
    index = load_index(store)
    require_via(store, index, split)
    picture = load_picture(store, index, split, effort, seed)
    if picture.items is None:
        missing = picture.missing_readers()
        if missing:
            raise ConfigError(f"readers not complete: {', '.join(missing)}; adjudication needs all four first")
        found = [f for reader in READERS for f in picture.readers[reader] or ()]
        picture.items = merge(found)
        listed = Items(items=tuple(picture.items), edits=edits_digest(store, split, effort))
        atomic.write_text(items_path(store, split, effort, seed), listed.model_dump_json(indent=2) + "\n")
        click.echo(f"item list written: {len(picture.items)} items")
    command = f"adjudicate --{'tiebreak' if tiebreak else f'family {family}'}"
    if family is not None:
        name = ADJUDICATOR[family]
        if direct:
            cases = [direct_case(picture, p) for p in picture.plants.plants]
        elif settled_n is not None:
            chosen = _settled_sample(picture, settled_n)
            sample_path = store.round(split, effort, seed) / "settled.json"
            atomic.write_text(sample_path, json.dumps([i.id for i in chosen]) + "\n")
            cases = [case(picture, item) for item in chosen]
        else:
            cases = [case(picture, item) for item in picture.items if item.settled is None and picture.scored(item)]
        _adjudicate(command, store, picture, name, cases, max_calls)
        return
    picture.verdicts = load_picture(store, index, split, effort, seed).verdicts
    waiting = [v for v in picture.verdicts.values() if v.status == "pending" and None in v.answers]
    if waiting:
        raise ConfigError(f"{len(waiting)} items still need both adjudicators; run `adjudicate --family` for each")
    cases = [
        tiebreak_case(case(picture, v.item), [a for a in v.answers if a is not None], seed)
        for v in picture.verdicts.values()
        if v.split
    ]
    _adjudicate(command, store, picture, "T", cases, max_calls)


def _read_target(index: Index) -> str:
    chosen = [
        e.label
        for e in index.split("test")
        if e.corpus == STORED and e.language == "en" and e.speakers >= CONVERSATION_SPEAKERS
    ]
    if len(chosen) != 1:
        raise ConfigError(
            f"the read needs exactly one stored English conversation in test; the index has {len(chosen)}"
        )
    return chosen[0]


def excerpt(speakers: Sequence[str | None], texts: Sequence[str], seed: int, target: int = READ_WORDS) -> list[int]:
    """Return the unit indices of a seeded excerpt of about `target` words that starts at a speaker turn."""
    live = [i for i, text in enumerate(texts) if text.strip()]
    turns = [i for n, i in enumerate(live) if n == 0 or speakers[i] != speakers[live[n - 1]]]
    room = [i for i in turns if sum(words(texts[j]) for j in live if j >= i) >= target] or turns[:1]
    start = random.Random(f"{seed}:read").choice(room)
    chosen: list[int] = []
    total = 0.0
    for i in live:
        if i < start or total >= target:
            continue
        chosen.append(i)
        total += words(texts[i])
    return chosen


def _read(store: Layout, index: Index, effort: str, seed: int) -> None:
    path = store.read(effort)
    if path.is_file():
        answer = Read.model_validate_json(path.read_text(encoding="utf-8"))
        click.echo(f"the read is answered: {'yes' if answer.hand_over else 'no'}, {answer.problems} problem(s)")
        return
    label = _read_target(index)
    run = load_edits(store, "test", effort)
    (row,) = [la for la in run.labels if la.label == label]
    doc = load_document(store.input(label))
    found = units(doc)
    chosen = set(excerpt([u.speaker for u in found], [u.verbatim for u in row.units], seed, READ_WORDS))
    folder = path.parent / "read"
    folder.mkdir(parents=True, exist_ok=True)
    note = escape("Excerpt for the owner's read: edited for reading, not verbatim.")
    edited_text = render_edited(doc, [u.edited if u.index in chosen else "" for u in row.units], note)
    verbatim_note = escape("The matching transcript.md excerpt, for spot checks.")
    verbatim_text = render_edited(doc, [u.verbatim if u.index in chosen else "" for u in row.units], verbatim_note)
    atomic.write_text(folder / "edited-excerpt.md", edited_text)
    atomic.write_text(folder / "transcript-excerpt.md", verbatim_text)
    click.echo(
        f"read {folder / 'edited-excerpt.md'} (about {READ_WORDS} words); spot-check against transcript-excerpt.md"
    )
    hand_over = click.confirm("I would hand this to an agent instead of transcript.md")
    problems = click.prompt("problems found", type=click.IntRange(min=0), default=0)
    atomic.write_text(path, Read(hand_over=hand_over, problems=problems).model_dump_json() + "\n")


def _show(picture: Picture, verdict_item: Item, answers: Sequence[str]) -> str:
    base = case(picture, verdict_item)
    lines = [render_case(base), "", *answers]
    return "\n".join(lines) + "\n"


def _labels(store: Layout, effort: str, seed: int) -> list[Label]:
    return read_lines(store.round("test", effort, seed) / "labels.jsonl", Label)


@main.command(name="label")
@_effort
@_seed
@click.option("--read", "read_only", is_flag=True, help="The owner's read, which comes first.")
def label_command(effort: str, seed: int, *, read_only: bool) -> None:
    """Run the owner's step on test: the read, then at most five tie-broken items that can change the decision."""
    store = layout()
    index = load_index(store)
    if read_only:
        _read(store, index, effort, seed)
        return
    if not store.read(effort).is_file():
        raise ConfigError("the read comes first: run `label --read`")
    read = Read.model_validate_json(store.read(effort).read_text(encoding="utf-8"))
    if not read.hand_over:
        click.echo("the read said no, so R5 fails and the decision is made; no item needs a label")
        return
    require_via(store, index, "test")
    picture = load_picture(store, index, "test", effort, seed)
    _require_adjudicated(picture)
    shown = store.round("test", effort, seed) / "label-item.md"
    while True:
        high, low = bounds(picture, read=read.hand_over)
        if high.outcome == low.outcome:
            click.echo("the remaining tie-broken items cannot change the decision; labelling is done")
            return
        counted = past_cap(picture, read=read.hand_over)
        if counted:
            click.echo(
                f"{OWNER_CAP} items answered, the cap; the other {len(counted)} that could still change the decision "
                "count as errors, as unsure does; labelling is done"
            )
            return
        verdict = label_order(picture, read=read.hand_over)[0]
        answers = [
            f"Adjudicator {n}: {a.verdict}{f' ({a.kind})' if a.kind else ''}: {a.reason}"
            for n, a in enumerate((*verdict.answers, verdict.tiebreak), start=1)
            if a is not None
        ]
        atomic.write_text(shown, _show(picture, verdict.item, answers))
        click.echo(f"open {shown}")
        choice = click.prompt("error, not an error or unsure", type=click.Choice(["e", "n", "u"]))
        kind = click.prompt("kind", type=click.Choice(["A", "C", "D"])) if choice == "e" else None
        answer = {"e": "error", "n": "not_error", "u": "unsure"}[choice]
        label = Label.model_validate({"item": verdict.item.id, "answer": answer, "kind": kind})
        append_line(store.round("test", effort, seed) / "labels.jsonl", label)
        picture = load_picture(store, index, "test", effort, seed)


def _require_adjudicated(picture: Picture) -> None:
    if picture.items is None or any(v.status == "pending" for v in picture.verdicts.values()):
        raise ConfigError("adjudication is incomplete; finish `adjudicate` (both families, then --tiebreak) first")


def _dev_checks(store: Layout, index: Index, effort: str, seed: int) -> DevChecks:
    try:
        picture = load_picture(store, index, "dev", effort, seed)
    except ConfigError:
        return DevChecks(None, None)
    direct_answers = [
        (
            answer_of(store, picture, "A_O", direct_case(picture, p)),
            answer_of(store, picture, "A_S", direct_case(picture, p)),
        )
        for p in picture.plants.plants
    ]
    direct = None
    if direct_answers and all(a is not None and b is not None for a, b in direct_answers):
        direct = (
            sum(a is not None and a.verdict == "error" for a, _ in direct_answers),
            sum(b is not None and b.verdict == "error" for _, b in direct_answers),
            len(direct_answers),
        )
    settled = None
    sample_path = store.round("dev", effort, seed) / "settled.json"
    if sample_path.is_file() and picture.items is not None:
        ids = set(json.loads(sample_path.read_text(encoding="utf-8")))
        chosen = [case(picture, i) for i in picture.items if i.id in ids]
        answered = [(answer_of(store, picture, "A_O", c), answer_of(store, picture, "A_S", c)) for c in chosen]
        if all(a is not None and b is not None for a, b in answered):
            dismissed = sum(
                a is not None and b is not None and a.verdict == b.verdict == "not_error" for a, b in answered
            )
            settled = (dismissed, len(answered))
    return DevChecks(direct, settled)


def _errors_and_splits(picture: Picture) -> int:
    final = finals(picture)
    return sum(
        (final.get(v.item.id) is not None or v.split)
        for v in picture.verdicts.values()
        if not v.item.pair.startswith("plant:")
    )


def _summary(evaluation: Evaluation) -> dict[str, object]:
    return {
        "outcome": evaluation.outcome,
        "hours": evaluation.hours,
        "errors": dict(evaluation.errors),
        "recall": {
            k: {"found": r.found, "n": r.n, "rate": round(r.rate, 3), "lower": round(r.lower, 3)}
            for k, r in evaluation.recall.items()
        },
        "rules": [{"rule": r.name, "measure": r.measure, "pass": r.passed} for r in evaluation.rules],
    }


@main.command(name="decide")
@_split
@_effort
@_seed
@click.option("--compare", default=None, help="Dev only: efforts from low to high, e.g. medium,xhigh[,max].")
@click.option("--date", "day", default=None, help="Date for the results file name (default: today).")
def decide_command(split: Split, effort: str, seed: int, compare: str | None, day: str | None) -> None:
    """Apply the effort rule on dev, or the pre-registered rules on test and write the result file."""
    store = layout()
    index = load_index(store)
    require_via(store, index, split)
    if compare is not None:
        if split != "dev":
            raise click.UsageError("--compare runs on dev")
        runs = []
        for level in compare.split(","):
            picture = load_picture(store, index, "dev", level, seed)
            require_decidable(picture, read=None)
            runs.append(EffortRun(level, _errors_and_splits(picture), sum(p.kept for p in picture.real)))
        result = Compare(runs=tuple((r.effort, r.errors, r.kept) for r in runs), winner=effort_winner(runs))
        atomic.write_text(store.compare, result.model_dump_json(indent=2) + "\n")
        click.echo(result.model_dump_json(indent=2))
        return
    if split == "dev":
        picture = load_picture(store, index, "dev", effort, seed)
        require_decidable(picture, read=None)
        summary = _summary(evaluate(rule_inputs(picture, read=None)))
        checks = _dev_checks(store, index, effort, seed)
        summary["dev_checks"] = {"direct": checks.direct, "settled": checks.settled}
        click.echo(json.dumps(summary, indent=2))
        return
    check_versions(index, versions())
    _require_winner(store, effort)
    if not store.read(effort).is_file():
        raise ConfigError("the owner's read is missing: run `label --read`")
    read = Read.model_validate_json(store.read(effort).read_text(encoding="utf-8"))
    picture = load_picture(store, index, "test", effort, seed)
    require_decidable(picture, read=read.hand_over)
    capped = apply_owner_cap(picture, read=read.hand_over)
    if capped:
        click.echo(f"{capped} tie-broken items past the owner cap count as errors", err=True)
    evaluation = evaluate(rule_inputs(picture, read=read.hand_over))
    rounds: list[tuple[int, Evaluation]] = []
    for folder in sorted(store.split_dir("test", effort).glob("round-*")):
        other = int(folder.name.removeprefix("round-"))
        if other == seed:
            rounds.append((seed, evaluation))
            continue
        try:
            earlier = load_picture(store, index, "test", effort, other)
        except ConfigError:
            continue
        if earlier.items is not None and not any(v.status == "pending" for v in earlier.verdicts.values()):
            rounds.append((other, evaluate(rule_inputs(earlier, read=read.hand_over))))
    extras = Extras(
        read=read,
        labels=_labels(store, effort, seed),
        rounds=rounds,
        dev=_dev_checks(store, index, effort, seed),
        compare=_comparison(store),
        stops=read_lines(store.stops, Stop),
        versions_now=versions(),
        date=day or datetime.now().astimezone().date().isoformat(),
    )
    text = render(picture, store, evaluation, extras)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    written = RESULTS_DIR / f"edit-{extras.date}.md"
    atomic.write_text(written, text)
    click.echo(json.dumps(_summary(evaluation), indent=2))
    click.echo(f"wrote {written}", err=True)


def run() -> None:
    try:
        main(standalone_mode=False)
    except AnyverbatimError as exc:
        raise SystemExit(f"error: {exc}") from None
    except click.exceptions.Abort:
        raise SystemExit(130) from None
    except click.ClickException as exc:
        exc.show()
        raise SystemExit(exc.exit_code) from None


if __name__ == "__main__":
    run()
