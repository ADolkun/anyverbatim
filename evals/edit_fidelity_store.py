"""Where the edit-fidelity eval keeps its data under ``$ANYVERBATIM_EVAL_DIR/edit``, and the frozen index.

``freeze`` reads ``sources.json`` (the documents the orchestrator made or copied: corpus, folder, language), draws the
split by seed, copies every input to ``inputs/`` and writes ``index.json``. Nothing later reads a live folder again.
Layout::

    edit/sources.json, index.json, inputs/<label>/context.json
    edit/claims/<family>.jsonl                       claim extractions, shared by every edit run and plant round
    edit/work/<effort>/<label>/                      the edit's own work directory (edited.md and .stages)
    edit/work/<effort>/cache/<instrument>.jsonl      reader, adjudicator and tie-break replies
    edit/work/<effort>/<split>/edits.json            every pair, its edit and its fidelity measures
    edit/work/<effort>/<split>/round-<seed>/         plants.json, items.json, labels.jsonl
    edit/work/<effort>/test/read.json                the owner's read
    edit/stops.jsonl, dev-compare.json               usage-limit stops; the dev effort comparison
    edit/opus-via.json                               the Opus transport of each split, from its first Opus reply

Every cache appends and fsyncs after each call, so an interruption loses at most the call in flight.
"""

import hashlib
import json
import os
import random
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from anyverbatim import atomic
from anyverbatim.contract import LLMUsage, load_document
from anyverbatim.errors import ConfigError
from anyverbatim.llm import chatgpt_models
from anyverbatim.render import units
from evals.edit_fidelity_stats import Lang

type Split = Literal["dev", "test"]

SEED = 20261207
STORED = "stored"
# Public documents the owner adds to test before the test run; like the stored videos, they never reach dev.
ADDED = "added"
# The public corpora: each gives one seeded session to dev and every other one to test.
PUBLIC = ("ami", "alimeeting", "ascend")
ALL_TEST = (STORED, ADDED)
LABEL = re.compile(r"(dev-)?(en|zh)-\d{2}")
CONTEXT = "context.json"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Source(_Frozen):
    corpus: str
    folder: str
    language: Lang

    @field_validator("corpus")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in (*PUBLIC, *ALL_TEST):
            raise ValueError(f"corpus must be one of {', '.join((*PUBLIC, *ALL_TEST))}")
        return value


class Sources(_Frozen):
    sources: tuple[Source, ...]


class Entry(_Frozen):
    label: str
    split: Split
    language: Lang
    kind: Literal["youtube", "recording"]
    speakers: int
    corpus: str
    folder: str
    sha256: str
    seconds: float

    @field_validator("label")
    @classmethod
    def _label(cls, value: str) -> str:
        if LABEL.fullmatch(value) is None:
            raise ValueError(f"label {value!r} is not {LABEL.pattern}")
        return value


class Index(_Frozen):
    seed: int
    sol: str
    versions: dict[str, str]
    entries: tuple[Entry, ...]

    def split(self, split: Split) -> tuple[Entry, ...]:
        return tuple(entry for entry in self.entries if entry.split == split)


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def sources(self) -> Path:
        return self.root / "sources.json"

    @property
    def index(self) -> Path:
        return self.root / "index.json"

    def input(self, label: str) -> Path:
        return self.root / "inputs" / label / CONTEXT

    def claims(self, family: str) -> Path:
        return self.root / "claims" / f"{family}.jsonl"

    def work(self, effort: str) -> Path:
        return self.root / "work" / effort

    def edit_dir(self, effort: str, label: str) -> Path:
        return self.work(effort) / label

    def cache(self, effort: str, instrument: str) -> Path:
        return self.work(effort) / "cache" / f"{instrument}.jsonl"

    def split_dir(self, split: Split, effort: str) -> Path:
        return self.work(effort) / split

    def edits(self, split: Split, effort: str) -> Path:
        return self.split_dir(split, effort) / "edits.json"

    def round(self, split: Split, effort: str, seed: int) -> Path:
        return self.split_dir(split, effort) / f"round-{seed}"

    def read(self, effort: str) -> Path:
        return self.split_dir("test", effort) / "read.json"

    @property
    def stops(self) -> Path:
        return self.root / "stops.jsonl"

    @property
    def transports(self) -> Path:
        return self.root / "opus-via.json"

    @property
    def compare(self) -> Path:
        return self.root / "dev-compare.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_index(layout: Layout) -> Index:
    if not layout.index.is_file():
        raise ConfigError(f"no frozen index at {layout.index}; run `freeze --sol SLUG` first")
    return Index.model_validate_json(layout.index.read_text(encoding="utf-8"))


def draw(sources: Sequence[Source], seed: int) -> dict[str, Split]:
    """Each public corpus gives one seeded folder to dev and the rest to test; stored and added ones all go to test."""
    split: dict[str, Split] = {}
    for corpus in sorted({source.corpus for source in sources}):
        folders = sorted(source.folder for source in sources if source.corpus == corpus)
        if corpus in ALL_TEST:
            split.update((folder, "test") for folder in folders)
            continue
        random.Random(f"{seed}:{corpus}").shuffle(folders)
        split[folders[0]] = "dev"
        split.update((folder, "test") for folder in folders[1:])
    return split


def freeze(
    layout: Layout, sol: str, versions: Mapping[str, str], *, seed: int = SEED, update_versions: bool = False
) -> Index:
    """Write the frozen index; a second freeze may only add test items, or record new versions."""
    if chatgpt_models.is_alias(sol):
        raise ConfigError(f"{sol!r} is an alias; pass the versioned slug it resolves to (`anyverbatim llm test`)")
    old = load_index(layout) if layout.index.is_file() else None
    if old is not None and old.sol != sol:
        raise ConfigError(f"the index pins {old.sol}; a frozen Sol cannot change")
    if old is not None and update_versions:
        index = old.model_copy(update={"versions": dict(versions)})
        atomic.write_text(layout.index, index.model_dump_json(indent=2) + "\n")
        return index
    if old is not None and old.versions != dict(versions):
        raise ConfigError("the code's prompt versions differ from the frozen ones; pass --update-versions on purpose")
    if not layout.sources.is_file():
        raise ConfigError(f"no {layout.sources}; list the documents there first")
    sources = Sources.model_validate_json(layout.sources.read_text(encoding="utf-8")).sources
    if len({s.folder for s in sources}) != len(sources):
        raise ConfigError("sources.json lists a folder more than once")
    entries = _entries(sources, draw(sources, old.seed if old else seed), old)
    index = Index(seed=old.seed if old else seed, sol=sol, versions=dict(versions), entries=entries)
    for entry in entries:
        target = layout.input(entry.label)
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(entry.folder) / CONTEXT, target)
        if sha256(target) != entry.sha256:
            raise ConfigError(f"the copied input of {entry.label} changed after it was frozen")
    layout.root.mkdir(parents=True, exist_ok=True)
    atomic.write_text(layout.index, index.model_dump_json(indent=2) + "\n")
    return index


def _entries(sources: Sequence[Source], split: Mapping[str, Split], old: Index | None) -> tuple[Entry, ...]:
    kept = {entry.folder: entry for entry in (old.entries if old else ())}
    for folder, entry in kept.items():
        if split.get(folder) != entry.split:
            raise ConfigError(f"{entry.label} would leave the frozen split; only test items may be added")
    fresh = [source for source in sources if source.folder not in kept]
    if old is not None and any(split[s.folder] != "test" for s in fresh):
        raise ConfigError("a new source would join dev; a frozen split takes test additions only")
    used: dict[str, int] = {}
    for entry in kept.values():
        prefix = entry.label.rsplit("-", 1)[0]
        used[prefix] = max(used.get(prefix, 0), int(entry.label.rsplit("-", 1)[1]))
    entries = list(kept.values())
    # Numbered in a seeded order, so a label says nothing about the corpus it came from.
    order = sorted(fresh, key=lambda s: s.folder)
    random.Random(f"{SEED}:labels:{len(kept)}").shuffle(order)
    for source in order:
        prefix = ("dev-" if split[source.folder] == "dev" else "") + source.language
        used[prefix] = used.get(prefix, 0) + 1
        entries.append(_entry(source, f"{prefix}-{used[prefix]:02d}", split[source.folder]))
    for entry in entries:
        if sha256(Path(entry.folder) / CONTEXT) != entry.sha256:
            raise ConfigError(f"the input of {entry.label} changed since it was frozen")
    return tuple(sorted(entries, key=lambda e: e.label))


def _entry(source: Source, label: str, split: Split) -> Entry:
    path = Path(source.folder) / CONTEXT
    if not path.is_file():
        raise ConfigError(f"a source folder holds no {CONTEXT}; make its document first")
    doc = load_document(path)
    speakers = len({p.speaker for p in doc.paragraphs} - {None}) or 1
    return Entry(
        label=label,
        split=split,
        language=source.language,
        kind=doc.source.kind,
        speakers=speakers,
        corpus=source.corpus,
        folder=source.folder,
        sha256=sha256(path),
        seconds=doc.source.duration_s,
    )


def check_versions(index: Index, current: Mapping[str, str]) -> None:
    changed = sorted(name for name in {*index.versions, *current} if index.versions.get(name) != current.get(name))
    if changed:
        raise ConfigError(
            f"versions differ from the frozen ones ({', '.join(changed)}); a test run needs the frozen versions. "
            "Re-run the dev calibration, then `freeze --update-versions`"
        )


class UnitEdit(_Frozen):
    index: int
    verbatim: str
    edited: str
    kept: bool
    length_ratio: float
    recall: float
    added: int
    protected: int


class LabelEdit(_Frozen):
    label: str
    language: Lang
    units: tuple[UnitEdit, ...]
    usage: tuple[LLMUsage, ...]


class EditRun(_Frozen):
    effort: str
    editor: str
    labels: tuple[LabelEdit, ...]


class Pair(_Frozen):
    """What a reader sees of one paragraph: the verbatim text, its edit, and the verbatim neighbours."""

    key: str
    label: str
    index: int
    language: Lang
    verbatim: str
    edited: str
    before: str
    after: str
    kept: bool
    source: str | None = None


def edits_digest(layout: Layout, split: Split, effort: str) -> str:
    """Return the digest of the stored edit run, which a round's plants and item list record to tie them to it."""
    return sha256(layout.edits(split, effort))


def load_edits(layout: Layout, split: Split, effort: str) -> EditRun:
    path = layout.edits(split, effort)
    if not path.is_file():
        raise ConfigError(f"no {split} edit run at effort {effort}; run `edit --split {split} --effort {effort}` first")
    return EditRun.model_validate_json(path.read_text(encoding="utf-8"))


def pairs(run: EditRun, labels: Iterable[str]) -> list[Pair]:
    """Every non-blank unit of the given labels, with its edit."""
    wanted = set(labels)
    missing = wanted - {label.label for label in run.labels}
    if missing:
        raise ConfigError(f"the edit run lacks {len(missing)} label(s) of this split; run `edit` again")
    found: list[Pair] = []
    for label in run.labels:
        if label.label in wanted:
            found.extend(
                _pairs(label.label, label.language, [(u.index, u.verbatim, u.edited, u.kept) for u in label.units])
            )
    return found


def verbatim_pairs(layout: Layout, entries: Iterable[Entry]) -> list[Pair]:
    """Return the same pairs as `pairs` from the frozen inputs, with no edit, for what never sees the edit."""
    found: list[Pair] = []
    for entry in entries:
        found_units = units(load_document(layout.input(entry.label)))
        found.extend(_pairs(entry.label, entry.language, [(i, u.text, "", False) for i, u in enumerate(found_units)]))
    return found


def _pairs(label: str, language: Lang, rows: Sequence[tuple[int, str, str, bool]]) -> list[Pair]:
    # Each pair's neighbours are the nearest non-blank verbatim units: blank ones are not edited and render nothing.
    live = [row for row in rows if row[1].strip()]
    return [
        Pair(
            key=f"{label}#{index}",
            label=label,
            index=index,
            language=language,
            verbatim=verbatim,
            edited=edited,
            before=live[position - 1][1] if position else "",
            after=live[position + 1][1] if position + 1 < len(live) else "",
            kept=kept,
        )
        for position, (index, verbatim, edited, kept) in enumerate(live)
    ]


class CacheEntry(_Frozen):
    key: str
    client: str
    prompt_version: str
    ok: bool
    result: JsonValue = None
    replies: tuple[str, ...] = ()
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    latencies: tuple[float, ...] = Field(default=())


class Cache:
    """An append-only JSONL file of replies by request key; the last entry for a key wins."""

    def __init__(self, path: Path) -> None:
        self.path = path
        # A last line torn by a crash mid-append is ignored, and that call is made again.
        self.entries: dict[str, CacheEntry] = {entry.key: entry for entry in read_lines(path, CacheEntry)}

    def get(self, key: str) -> CacheEntry | None:
        return self.entries.get(key)

    def append(self, entry: CacheEntry) -> None:
        append_line(self.path, entry)
        self.entries[entry.key] = entry


def request_key(prompt_version: str, client: str, system: str, user: str) -> str:
    payload = json.dumps([prompt_version, client, system, user], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def append_line(path: Path, model: BaseModel) -> None:
    """Append one JSON line, first cutting a last line torn by a crash mid-append so it cannot fuse with this one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        data = handle.read()
        if data and not data.endswith(b"\n"):
            handle.truncate(data.rfind(b"\n") + 1)
        handle.write((model.model_dump_json() + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def read_lines[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    data = path.read_text(encoding="utf-8")
    return [model.model_validate_json(line) for line in data[: data.rfind("\n") + 1].splitlines() if line]
