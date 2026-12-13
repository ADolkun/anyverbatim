"""`edited.md`: the transcript's paragraphs edited for reading by the run's LLM, stored beside the verbatim document.

Opt-in (`TextOptions.edited`), and never part of `context.json` or the run key: the edit is derived from a finished
document, so turning it on, or changing its prompt, never makes a document stale. `.stages/edit.json` holds the stored
edit, keyed by the paragraphs it was made from (`units`), their languages and the LLM; `.stages/edit/` holds the
per-request checkpoints of `text.edit`.

One invariant keeps the file honest: `edited.md` exists only while the stored edit was made from the document's
current paragraphs. `refresh` enforces it whenever a document is written or reused, at no LLM cost: it re-renders the
file after a speaker rename and removes it once the text changed. Only `make`, which a run calls under `--edited`,
spends LLM calls.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from anyverbatim import atomic, store
from anyverbatim.contract import ContextDocument, LLMUsage
from anyverbatim.llm.protocol import LLMClient, LLMRequest, LLMResponse
from anyverbatim.llm.retry import RetryingClient
from anyverbatim.render import EDITED_MD, Unit, escape, render_edited, units
from anyverbatim.store import StageStore, input_hash
from anyverbatim.text import edit, fidelity, guards, numbers

# The stored edit's version. Deliberately not in `pipeline.stage_versions()`, which the run key folds in whole.
VERSION = f"1+{edit.PROMPT_VERSION}+{fidelity.VERSION}+{numbers.VERSION}+{guards.VERSION}"
STAGE = edit.STAGE
_CONVERSATION_MIN_SPEAKERS = 2


class _Record(BaseModel):
    """`.stages/edit.json`: the edited text of every unit, and what made it."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    units: str
    llm: str
    texts: tuple[str, ...]
    kept: tuple[int, ...]
    usage: tuple[LLMUsage, ...]


@dataclass(frozen=True)
class Edited:
    """The `edited.md` a run made or reused: its text, how many of its passages are as transcribed, and its cost.

    `texts` holds the stored edit of every `render.units(document)` entry, in order, and `kept_units` the indices of
    those kept as transcribed. `usage` is what the stored edit cost in total, reused checkpoints included; `reused`
    says no LLM was asked now.
    """

    text: str
    passages: int
    kept: int
    usage: tuple[LLMUsage, ...]
    reused: bool
    texts: tuple[str, ...]
    kept_units: tuple[int, ...]

    @property
    def notices(self) -> tuple[str, ...]:
        if not self.kept:
            return ()
        return (f"{EDITED_MD}: {_kept_count(self.kept, self.passages)}: {_kept_reason(self.kept)} twice",)


def make(
    directory: Path, document: ContextDocument, client: LLMClient, *, started: Callable[[], None] | None = None
) -> Edited:
    """Write `edited.md` from the stored edit of `document`'s paragraphs, editing them first when none is stored.

    `started` is called just before the first LLM request, never when the stored edit or its checkpoints answer.
    Raises the `LLMError` of a failed edit, after keeping every finished batch. The caller holds the source's lock.
    """
    found = units(document)
    digest = _digest(found)
    transcript = document.transcript
    key = input_hash(
        STAGE,
        VERSION,
        {"units": digest, "language": transcript.language, "languages": list(transcript.languages), "llm": client.id},
    )
    stages = StageStore(directory)
    asking: LLMClient
    if isinstance(client, RetryingClient):
        # Beneath the retries, where the edit's `UsageMeter.metered` puts its meter: hidden above them, the meter
        # would miss a billed reply that came with a failed attempt.
        announced = _Announced(client.inner, started)
        asking = client.around(lambda _inner: announced)
    else:
        announced = _Announced(client, started)
        asking = announced

    def compute() -> _Record:
        result = edit.edit_paragraphs(
            [unit.text for unit in found],
            speakers=[unit.speaker for unit in found],
            client=asking,
            language=transcript.language,
            languages=transcript.languages,
            checkpoint_dir=stages.work_dir(STAGE),
        )
        return _Record(units=digest, llm=client.id, texts=result.texts, kept=result.kept, usage=result.usage)

    record, _ = stages.run(STAGE, VERSION, key, _Record, compute)
    text = _write(directory, document, record)
    return Edited(
        text=text,
        passages=_passages(unit.text for unit in found),
        kept=len(record.kept),
        usage=record.usage,
        # A version bump recomputes the stored edit, often from its checkpoints alone, which costs nothing now.
        reused=not announced.asked,
        texts=record.texts,
        kept_units=record.kept,
    )


@dataclass
class _Announced:
    """`client`, calling `started` once, just before the first request goes out."""

    client: LLMClient
    started: Callable[[], None] | None
    asked: bool = False

    @property
    def id(self) -> str:
        return self.client.id

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.asked:
            self.asked = True
            if self.started is not None:
                self.started()
        return self.client.complete(request)


def refresh(directory: Path, document: ContextDocument) -> bool:
    """Bring `edited.md` in line with `document` without asking the LLM; True only when it removed the file.

    A stored edit of the current paragraphs, whatever prompt or LLM made it, writes the file when it is missing or its
    speaker labels changed. Otherwise the file goes: a stored edit of other paragraphs is kept, so its checkpoints
    still answer a later `--edited` run, and a file with no readable stored edit cannot be vouched for. The caller
    holds the source's lock.
    """
    record = StageStore(directory).record(STAGE, _Record)
    if record is not None and record.output.units == _digest(units(document)):
        _write(directory, document, record.output)
        return False
    path = directory / EDITED_MD
    if not path.is_file():
        return False
    path.unlink()
    return True


def note(llm: str, kept: int, passages: int) -> str:
    """Return the Markdown line under `edited.md`'s facts line: who edited it, that it is not verbatim, what is kept."""
    text = (
        f"Edited for reading by {llm}: hesitations, false starts and repetitions removed, grammar lightly fixed. "
        "Not verbatim: quote transcript.md or context.md."
    )
    if kept:
        text += f" {_kept_count(kept, passages)}: {_kept_reason(kept)}."
    return escape(text)


def _write(directory: Path, document: ContextDocument, record: _Record) -> str:
    rendered = render_edited(document, record.texts, note(record.llm, len(record.kept), _passages(record.texts)))
    path = directory / EDITED_MD
    try:
        current = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        current = None
    if current != rendered:
        atomic.write_text(path, rendered)
    return rendered


def _digest(found: Sequence[Unit]) -> str:
    # Speaker ids only in a conversation, as the edit's prompt has them; names never, so a rename or a merge keeps the
    # stored edit, which `refresh` then renders under the new labels.
    if len({unit.speaker for unit in found} - {None}) >= _CONVERSATION_MIN_SPEAKERS:
        return store.digest([[unit.text, unit.speaker] for unit in found])
    return store.digest([unit.text for unit in found])


def _passages(texts: Iterable[str]) -> int:
    # What a reader sees as a passage is a non-blank unit; blank ones are not edited and render nothing.
    return sum(1 for text in texts if text.strip())


def _kept_count(kept: int, passages: int) -> str:
    return f"{kept} of {passages} passages {'is' if kept == 1 else 'are'} as transcribed"


def _kept_reason(kept: int) -> str:
    return f"{'its' if kept == 1 else 'their'} edit failed a fidelity check"
