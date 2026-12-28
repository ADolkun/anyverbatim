"""Speaker errors at changes of speaker on the public corpora: ``uv run python -m evals.run_boundaries``.

Reads the stored ``w-runs-lid`` rows and diarizations (``evals.run_recordings_asr run``, ``evals.run_diarization
run``), attributes them with the pipeline's own code and prints counts per corpus; ``evals/boundaries.py`` defines
the groups. It runs no ASR or diarizer.

Without ``--punctuator`` the words carry only Whisper's own punctuation, which Mandarin mostly lacks. With it, the
pipeline's punctuation stage runs through the Claude CLI first and the rows are the final sentences' speakers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

import click

from anyverbatim import stages
from anyverbatim.asr import registry
from anyverbatim.contract.models import Word
from anyverbatim.diarize import attribution
from anyverbatim.diarize import registry as diarize_registry
from anyverbatim.diarize.protocol import load as load_diarization
from anyverbatim.errors import AnyverbatimError, ConfigError
from anyverbatim.llm import ClaudeCLIClient
from anyverbatim.text import numbers
from anyverbatim.text import segment as seg
from anyverbatim.text.punctuate import punctuate
from evals import boundaries
from evals.recordings_corpus import asr_layout, finished_rows, load_items
from evals.recordings_data import recordings_dir
from evals.recordings_scoring import words_from_rows

if TYPE_CHECKING:
    from anyverbatim.diarize.protocol import Diarization
    from anyverbatim.llm.protocol import LLMClient
    from evals.recordings_corpus import Item

CORPORA = ("ami", "alimeeting", "ascend")
ENGINE = "w-runs-lid"
DIARIZER = "d-nemotron-8bit"

Spoken = tuple[list[Word], list[str | None]]
Counts = dict[str, dict[boundaries.Group, tuple[int, int]]]


def plain_variants(words: Sequence[Word], diarization: Diarization) -> dict[str, Spoken]:
    """Each rule added in turn over the engine's words: none, the later reading, then the carry rule."""
    before = attribution.assign(words, diarization)
    later = attribution.assign(words, diarization, lag_s=attribution.WHISPER_LAG_S)
    carried = attribution.carry_over(words, later.speakers, seg.ends_sentence, numbers.continues_number)
    return {
        "stamped": (list(words), list(before.speakers)),
        "lag": (list(words), list(later.speakers)),
        "lag+carry": (list(words), carried),
    }


def punctuated_variants(item: Item, diarization: Diarization, client: LLMClient) -> dict[str, Spoken]:
    """Punctuate the pipeline's own stretches; give the speakers before and after the carry rule."""
    rows = finished_rows(asr_layout(item.corpus), ENGINE, [item])[item.id]
    diarized = stages.Diarized(diarize_registry.get(DIARIZER), diarization)
    source = stages.from_asr_rows(rows, registry.get(ENGINE), None, diarized, stretch_languages=True)
    result = punctuate(
        [s.text for s in source.stretches],
        language=source.language,
        client=client,
        checkpoint_dir=recordings_dir() / "boundaries" / "punctuate",
        languages=[s.language for s in source.stretches],
        speakers=[s.speaker for s in source.stretches],
    )
    stretches = tuple(
        stretch.model_copy(update={"text": text}) for stretch, text in zip(source.stretches, result.texts, strict=True)
    )
    plain = [(Word(text=w.text, start=w.start, end=w.end), s.speaker) for s in stretches for w in s.words]
    final = [
        (Word(text=t.text.strip(), start=t.start, end=t.end), sentence.speaker)
        for sentence in stages.final_sentences(stretches, source.language)
        for t in sentence.tokens
    ]
    return {
        name: ([word for word, _ in spoken], [speaker for _, speaker in spoken])
        for name, spoken in (("lag", plain), ("lag+carry", final))
    }


def measure(corpora: Sequence[str], punctuator: str | None) -> Counts:
    """Errors and tokens per variant and group, summed over each corpus and over all of them."""
    client = ClaudeCLIClient(model=punctuator, effort="low") if punctuator else None
    counts: Counts = {}
    for corpus in corpora:
        for item in load_items(corpus, ()):
            reference = item.reference
            if reference is None:
                raise ConfigError(f"{item.id} has no reference")
            worker = recordings_dir() / "runs" / "diarization" / DIARIZER / corpus / item.id / "worker"
            diarization = load_diarization(worker, item.id, DIARIZER)
            if client is None:
                words = words_from_rows(finished_rows(asr_layout(corpus), ENGINE, [item])[item.id])
                variants = plain_variants(words, diarization)
            else:
                variants = punctuated_variants(item, diarization, client)
            for name, (words, speakers) in variants.items():
                tokens = boundaries.align(reference.utterances, words)
                for group, score in boundaries.score(tokens, speakers).items():
                    for key in (f"{corpus} {name}", f"all {name}"):
                        total = counts.setdefault(key, dict.fromkeys(boundaries.GROUPS, (0, 0)))
                        total[group] = (total[group][0] + score.errors, total[group][1] + score.tokens)
    return counts


@click.command()
@click.option("--corpus", "corpora", multiple=True, type=click.Choice(CORPORA), default=CORPORA, show_default=True)
@click.option("--punctuator", help="Claude model that punctuates first, for example sonnet.")
def main(corpora: tuple[str, ...], punctuator: str | None) -> None:
    """Print errors/tokens at changes of speaker per corpus and variant."""
    counts = measure(corpora, punctuator)
    click.echo(
        json.dumps({key: {g: f"{e}/{n}" for g, (e, n) in groups.items()} for key, groups in counts.items()}, indent=2)
    )


def run_cli() -> None:
    try:
        main(standalone_mode=False)
    except AnyverbatimError as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    run_cli()
