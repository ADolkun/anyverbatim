"""Count Whisper seam echoes in stored ASR rows: ``uv run python -m evals.seam_echoes``.

Whisper drops the unfinished last segment of a decode window and starts the next window on the leftover audio, so
the word at the seam can come out twice. Every command reads stored ``hypotheses.jsonl`` rows only (no ASR, no LLM,
no network) and prints aggregate JSON: counts and rates, never transcript text, file ids or paths.

A **stop-signature duplicate** is a word that ends in ``. ? !`` followed within ``STOP_GAP_S`` by the same word (same
key: casefolded letters and digits). Most are seam echoes: YouTube's own captions show the word once. Only Latin
words count, since Mandarin reduplication (好好, 聊聊) is real speech.

- ``rates``: stop-signature duplicates per hour of audio, by engine and language of the file's first row.
- ``paired``: the same audio decoded as a whole file and in chunks. A chunk is at most 30 s, so it has far fewer
  seams; the duplicates only the whole-file decode has are mostly seam echoes, per hour.
- ``merges --before DIR``: the duplicates ``DIR`` holds that the live rows hold once, and how many of those the
  reference repeats adjacently within ``REFERENCE_WINDOW_S``. A merge the reference repeats removed a real repeat.
- ``residual``: tail-word echoes per hour, the second kind of seam echo: the next window decodes a word that fits the
  tail of the last one (``something.`` then ``thing.``). Exact repeats at a zero gap count too.

Only the live layouts are scanned: the YouTube eval files under ``$ANYVERBATIM_EVAL_DIR/runs`` and each corpus under
``recordings/asr``. Archives (``recordings/asr-*-before-<date>``, ``asr-prompt-echo-<date>``) sit beside them and stay
out. ``DIR`` is laid out the way ``evals.run_recordings_asr rescore --before`` expects, with the YouTube eval files'
worker folders directly under ``DIR/runs/<hyp>/<file>/``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import click

from anyverbatim.asr.models import HYPOTHESES_FILE, ChunkHypothesis
from anyverbatim.contract.models import Word
from anyverbatim.errors import AnyverbatimError
from evals.manifest import eval_dir
from evals.recordings_corpus import AMI, ASR_CORPORA, asr_layout, load_items
from evals.store import CAPTION_HYPOTHESIS, Layout, read_rows

YOUTUBE = "youtube"
STOPS = (".", "?", "!")
STOP_GAP_S = 0.1
TAIL_MAX_S = 0.3
TAIL_SUFFIX_LETTERS = 3
SAME_ECHO_S = 1.5
REFERENCE_WINDOW_S = 5.0
FILLERS = frozenset({"um", "uh"})
ENGLISH = "en"

_LATIN = re.compile("[a-z]")

type Reference = list[tuple[float, str]]
type Report = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Duplicate:
    start: float
    key: str
    stop: bool


@dataclass(slots=True)
class Tally:
    files: int = 0
    seconds: float = 0.0
    count: int = 0

    def entry(self, field: str, **labels: str) -> dict[str, object]:
        hours = self.seconds / 3600
        return {
            **labels,
            "files": self.files,
            "hours": round(hours, 2),
            field: self.count,
            "per_hour": _per(hours, self.count),
        }


@dataclass(slots=True)
class Pair:
    files: int = 0
    seconds: float = 0.0
    whole: int = 0
    chunked: int = 0
    whole_only: int = 0
    chunked_only: int = 0

    def entry(self, corpus: str) -> dict[str, object]:
        hours = self.seconds / 3600
        both = self.whole - self.whole_only
        return {
            "corpus": corpus,
            "files": self.files,
            "hours": round(hours, 2),
            "whole": self.whole,
            "chunked": self.chunked,
            "both": both,
            "whole_only": self.whole_only,
            "chunked_only": self.chunked_only,
            "per_hour": {
                "both": _per(hours, both),
                "whole_only": _per(hours, self.whole_only),
                "chunked_only": _per(hours, self.chunked_only),
                "excess": _per(hours, self.whole_only - self.chunked_only),
            },
        }


@dataclass(slots=True)
class Merges:
    files: int = 0
    merged: int = 0
    checked: int = 0
    repeated_in_reference: int = 0

    def add(self, other: Merges) -> None:
        self.files += other.files
        self.merged += other.merged
        self.checked += other.checked
        self.repeated_in_reference += other.repeated_in_reference

    def entry(self, **labels: str) -> dict[str, object]:
        share = round(self.repeated_in_reference / self.checked, 3) if self.checked else None
        return {
            **labels,
            "files": self.files,
            "merged": self.merged,
            "checked": self.checked,
            "repeated_in_reference": self.repeated_in_reference,
            "share": share,
        }


def key(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


def _per(hours: float, count: int) -> float | None:
    return round(count / hours, 2) if hours else None


def _ends_sentence(word: Word) -> bool:
    return word.text.rstrip().endswith(STOPS)


def _within(value: float, limit: float) -> bool:
    # Word times are rounded to centiseconds, so 0.30 s often subtracts to 0.3000000000000007.
    return round(value, 3) <= limit


def duplicates(rows: Sequence[ChunkHypothesis]) -> list[Duplicate]:
    """Adjacent equal Latin words inside a row, whether or not the first one closes a sentence."""
    found: list[Duplicate] = []
    for row in rows:
        for a, b in pairwise(row.words):
            word = key(a.text)
            if word and word == key(b.text) and _LATIN.search(word):
                found.append(Duplicate(a.start, word, _ends_sentence(a) and _within(b.start - a.end, STOP_GAP_S)))
    return found


def _shared_suffix(a: str, b: str) -> int:
    return next(
        (n for n, (x, y) in enumerate(zip(reversed(a), reversed(b), strict=False)) if x != y), min(len(a), len(b))
    )


def tail_echoes(rows: Sequence[ChunkHypothesis]) -> int:
    count = 0
    for row in rows:
        for a, b in pairwise(row.words):
            first, second = key(a.text), key(b.text)
            if not (_ends_sentence(a) and _LATIN.search(first) and _LATIN.search(second)):
                continue
            if b.start > a.end or not _within(b.end - b.start, TAIL_MAX_S):
                continue
            count += first.endswith(second) or _shared_suffix(first, second) >= TAIL_SUFFIX_LETTERS
    return count


def stop_duplicates(rows: Sequence[ChunkHypothesis]) -> int:
    return sum(d.stop for d in duplicates(rows))


def seconds(rows: Sequence[ChunkHypothesis]) -> float:
    return sum(r.end - r.start for r in rows)


def language(rows: Sequence[ChunkHypothesis]) -> str:
    return (rows[0].language or "?")[:2] if rows else "?"


def live_layouts() -> list[tuple[str, Layout]]:
    """Return the YouTube eval files and each recordings corpus, as ``(name, layout)``."""
    return [(YOUTUBE, Layout(eval_dir())), *((corpus, asr_layout(corpus)) for corpus in ASR_CORPORA)]


def before_layout(before: Path, name: str) -> Layout:
    return Layout(before if name == YOUTUBE else before / name)


def worker_files(layout: Layout) -> Iterator[tuple[str, str, Path]]:
    """``(hypothesis, item, rows path)`` for each worker folder of a layout."""
    for path in sorted(layout.runs.glob(f"*/*/{HYPOTHESES_FILE}")):
        yield path.parts[-3], path.parts[-2], path


def per_engine(field: str, count: Callable[[Sequence[ChunkHypothesis]], int]) -> Report:
    tallies: dict[tuple[str, str], Tally] = defaultdict(Tally)
    for _, layout in live_layouts():
        for hypothesis, _, path in worker_files(layout):
            rows = read_rows(path)
            tally = tallies[hypothesis, language(rows)]
            tally.files += 1
            tally.seconds += seconds(rows)
            tally.count += count(rows)
    return {"groups": [t.entry(field, engine=h, language=lang) for (h, lang), t in sorted(tallies.items())]}


def rates() -> Report:
    return per_engine("stop_duplicates", stop_duplicates)


def residual() -> Report:
    return per_engine("tail_echoes", tail_echoes)


def _unmatched(these: Sequence[Duplicate], others: Sequence[Duplicate]) -> list[Duplicate]:
    return [d for d in these if not any(o.key == d.key and abs(o.start - d.start) <= SAME_ECHO_S for o in others)]


def paired(whole: str, chunked: str) -> Report:
    groups: list[dict[str, object]] = []
    for name, layout in live_layouts():
        total = Pair()
        for hypothesis, item, path in worker_files(layout):
            other = layout.rows_path(chunked, item)
            if hypothesis != whole or not other.is_file():
                continue
            rows = read_rows(path)
            if language(rows) != ENGLISH:
                continue
            a, b = duplicates(rows), duplicates(read_rows(other))
            total.files += 1
            total.seconds += seconds(rows)
            total.whole += len(a)
            total.chunked += len(b)
            total.whole_only += len(_unmatched(a, b))
            total.chunked_only += len(_unmatched(b, a))
        if total.files:
            groups.append(total.entry(name))
    return {"groups": groups}


def _reference(name: str) -> dict[str, Reference]:
    """Return timed reference words per item: YouTube's auto captions, or AMI's utterances spread over their time."""
    words: dict[str, Reference] = {}
    if name == YOUTUBE:
        for hypothesis, item, path in worker_files(Layout(eval_dir())):
            if hypothesis == CAPTION_HYPOTHESIS:
                words[item] = [(w.start, key(w.text)) for row in read_rows(path) for w in row.words]
    elif name == AMI:
        for item in load_items(AMI):
            lines = item.reference.utterances if item.reference else ()
            words[item.id] = [
                (line.start + (i + 0.5) * (line.end - line.start) / len(tokens), key(token))
                for line in lines
                for tokens in [line.text.split()]
                for i, token in enumerate(tokens)
            ]
    return {item: sorted(w for w in timed if w[1] and w[1] not in FILLERS) for item, timed in words.items()}


def _repeated(reference: Reference, merged: Duplicate) -> bool:
    near = [k for t, k in reference if abs(t - merged.start) <= REFERENCE_WINDOW_S]
    return any(p == q == merged.key for p, q in pairwise(near))


def _merged(before: Sequence[ChunkHypothesis], after: Sequence[ChunkHypothesis]) -> list[Duplicate]:
    """Duplicates of ``before`` whose word the live rows still hold, once, at the same place."""
    kept = [(w.start, key(w.text)) for row in after for w in row.words]
    gone = _unmatched(duplicates(before), duplicates(after))
    return [d for d in gone if any(k == d.key and abs(t - d.start) <= SAME_ECHO_S for t, k in kept)]


def merges(before: Path) -> Report:
    tallies: dict[tuple[str, str], Merges] = defaultdict(Merges)
    for name, live in live_layouts():
        files = [f for f in worker_files(before_layout(before, name)) if live.rows_path(f[0], f[1]).is_file()]
        references = _reference(name) if files else {}
        for hypothesis, item, path in files:
            rows = read_rows(path)
            if language(rows) != ENGLISH:
                continue
            found = _merged(rows, read_rows(live.rows_path(hypothesis, item)))
            tally = tallies[name, hypothesis]
            tally.files += 1
            tally.merged += len(found)
            if item in references:
                tally.checked += len(found)
                tally.repeated_in_reference += sum(_repeated(references[item], d) for d in found)
    total = Merges()
    for tally in tallies.values():
        total.add(tally)
    return {
        "groups": [t.entry(corpus=name, hypothesis=h) for (name, h), t in sorted(tallies.items())],
        "total": total.entry(),
    }


@click.group()
def main() -> None:
    """Whisper seam echoes in stored rows (data under $ANYVERBATIM_EVAL_DIR); prints aggregate JSON only."""


@main.command("rates")
def rates_command() -> None:
    """Stop-signature duplicates per hour, by engine and language."""
    click.echo(json.dumps(rates(), indent=2))


@main.command("paired")
@click.option("--whole", default="w-prod", show_default=True, help="The whole-call hypothesis.")
@click.option("--chunked", default="w-vad", show_default=True, help="The chunked hypothesis of the same audio.")
def paired_command(whole: str, chunked: str) -> None:
    """Duplicates both decodes of the same English audio hold, and the ones only one holds, per hour."""
    click.echo(json.dumps(paired(whole, chunked), indent=2))


@main.command("merges")
@click.option(
    "--before",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Holds <corpus>/runs/<hyp>/<item>/ worker folders from before (YouTube eval files: runs/<hyp>/<file>/).",
)
def merges_command(before: Path) -> None:
    """Duplicates the before rows hold that the live rows hold once, and how many of those the reference repeats."""
    click.echo(json.dumps(merges(before), indent=2))


@main.command("residual")
def residual_command() -> None:
    """Tail-word echoes per hour, by engine and language."""
    click.echo(json.dumps(residual(), indent=2))


def run_cli() -> None:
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
    run_cli()
