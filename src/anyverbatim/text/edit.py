"""LLM pass that edits transcript paragraphs for reading, checked paragraph by paragraph against what was said.

Each paragraph (one speaker's words) is rewritten into clean written prose in the speaker's own words: hesitations,
fillers, stutters and false starts go, punctuation and light grammar are fixed. Nothing else may change.
`anyverbatim.text.fidelity.problems` enforces that on every reply: a paragraph that fails is retried once with the
reply it gave and the problem, and when it fails again its transcribed text is kept and its index is reported in
`EditResult.kept`. A reply that is not the expected JSON, or does not carry exactly the paragraphs asked for, is asked
again once and then raises `LLMOutputError`, so an edit never ships with paragraphs silently missing.

Paragraphs are cut from continuous speech, so one can begin or end mid-sentence. A batch therefore travels with the end
of the paragraph before it and the start of the one after it, as read-only context the reply must not contain, and the
prompt says never to complete or extend a fragment.

In a conversation (two or more speakers) each paragraph also carries its speaker's id ("S2", never a name).

Every validated reply, first request or retry, is checkpointed by its exact request before the checks run, so a resume
never pays twice and a stricter check re-applies to stored replies for free, asking again only for the paragraphs whose
retry request changes.
"""

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from anyverbatim import atomic
from anyverbatim.contract.models import LLMUsage
from anyverbatim.errors import LLMOutputError
from anyverbatim.llm.jsonio import complete_json
from anyverbatim.llm.protocol import LLMClient, LLMRequest
from anyverbatim.llm.usage import UsageMeter
from anyverbatim.text import fidelity
from anyverbatim.text.batching import index_batches
from anyverbatim.text.segment import language_line, uses_zh_rules

_log = logging.getLogger(__name__)

# Part of every checkpoint key: bump it on any prompt or reply-handling change, which asks the LLM again. A change to
# the checks bumps `fidelity.VERSION` instead, which stored replies are simply checked against again.
PROMPT_VERSION = "edit-v3"
STAGE = "edit"
# A batch closes after the paragraph that brings its running total to this many characters, so it holds at most this
# many plus one paragraph.
BATCH_CHARS = 3000
# Replies echo about their input size back; the claude CLI also counts thinking tokens here.
_MAX_OUTPUT_TOKENS = 16384
# How much of the neighbouring paragraph is shown: enough to see that a sentence runs on across the cut.
_CONTEXT_CHARS = 400
_CONVERSATION_MIN_SPEAKERS = 2

_SYSTEM = (
    "You edit speech transcripts for reading. You get numbered paragraphs in order; each is one speaker's words. "
    "Return every paragraph edited into clean written prose in the speaker's own words. "
    "Remove: hesitations; filler phrases (you know, I mean, you see); words used only as discourse markers or tics, "
    "when they carry no meaning (like, basically, actually, really, just, well, okay, literally, honestly, anyway, "
    '"right?"; 那个, 就是, 然后, 其实, 对吧, 对不对, 是不是); "so" only where it opens a paragraph, a turn or a '
    'question; "kind of", "sort of" and "a bit" only where they stand '
    'alone and qualify nothing (keep "sort of suitable", "kind of brought"); '
    "stutters and words or phrases repeated by accident; false starts that add nothing the rest of the paragraph does "
    "not say. "
    "Where the speaker restarts a sentence, keep the version they settled on. "
    "Fix: punctuation, capitals and light grammar slips (agreement, a missing article or linking word), and join "
    "fragments into full sentences within the paragraph, only where the meaning is plain. "
    "Change a word only to fix grammar; never swap in a synonym or a more formal word. "
    "Keep: every statement, claim, opinion, question, example, story, joke and aside; every hedge, qualifier and "
    "limiter (maybe, probably, I think, I guess, about, around, almost, at least, only, "
    '"really" or "just" when they carry meaning; 可能, 应该, 大概, 左右, 差不多, 至少); every number, amount, unit, '
    "date, name, ticker, product and quotation, written exactly as given, even inside a false start or a "
    'self-correction ("three, I mean four" keeps both); negation, certainty, tense, who did what, and the '
    "speaker's person (I, we, you); every modal as spoken (would, could, can, will, should, must; 要, 会, 能, 可以, "
    "应该), never adding one, even to repair a fragment; and scope and reason words (including, because; 包括, 因为) "
    "where they give a scope or a reason, and so or 所以 where they draw a conclusion from a reason given earlier in "
    "the same paragraph. "
    "A paragraph may begin or end in the middle of a sentence, because the speaker paused or the transcript split a "
    "long sentence: keep its first and last words where they are, and never complete, close or extend a fragment. "
    "Never: summarize, shorten by leaving content out, or merge points; add anything not said (no facts, names, "
    "numbers, explanations, or transitions that add meaning); correct what the speaker got wrong; guess at a garbled "
    "or unclear passage; translate or change script (every word stays in the language it was spoken; Simplified "
    "stays Simplified); move words between paragraphs, split or merge paragraphs, or add line breaks, labels, "
    "headings, brackets, notes or quotation marks. "
    "In a garbled or tangled passage, remove only fillers, stutters and the abandoned words of a restart, and keep "
    "the remaining words in their order: never reorder clauses, merge two clauses into one, change a conjunction "
    "(when, if, because, which; 因为, 还有) or add a linking word to make it read smoothly. "
    "When you delete a filler (就是, 就是说, 那个, like) that stands between two parts of a tangled passage, keep a "
    "comma in its place; a word that a later word answers (if … then; 因为 … 所以) is not an abandoned restart. "
    'Unclear text may stay unclear: "it was when the team, um, it\'s the cost that they the deadline moved" becomes '
    '"It was when the team, it\'s the cost that they the deadline moved.", never "The team moved the deadline '
    'because of the cost."; "这个嗯预算的话就是他们时间也是" becomes "这个预算的话他们时间也是", never '
    '"他们的预算时间也定了". '
    "When unsure whether something is filler or content, keep it. "
    "A paragraph that is only filler or a backchannel (然后, 就是, yeah) stays as given; never return an empty text. "
    "`before` and `after` are the paragraphs around this batch, for reading only: never include them."
)
_CONVERSATION = " Each paragraph carries `speaker`, the id of the person speaking; never write the id in the text."
_SCHEMA_HINT = 'Return JSON {"paragraphs": [{"i": <index>, "text": "<edited>"}]} with EVERY paragraph given, once each.'
_RETRY_ASK = (
    "Your edits of these paragraphs failed a fidelity check. Redo each one from its original `text`, fixing what "
    "`problem` names: keep every number, name, negation and qualifier, leave out nothing the speaker said, add "
    "nothing, and leave the first and last words where they are. Each paragraph carries its own `before` and "
    "`after`, for reading only. "
)


class _Paragraph(BaseModel):
    model_config = ConfigDict(strict=True)
    i: int
    text: str


class _Paragraphs(BaseModel):
    model_config = ConfigDict(strict=True)
    paragraphs: list[_Paragraph]


class _Checkpoint(BaseModel):
    """A request's validated reply and what it cost, so a reused reply still counts toward the edit's LLM usage."""

    reply: _Paragraphs
    usage: tuple[LLMUsage, ...]


@dataclass(frozen=True, slots=True)
class EditResult:
    """Results aligned with the input.

    ``kept`` lists the indices whose transcribed text was kept because the edit failed the fidelity check twice.
    ``problems`` holds, for every paragraph that failed a check at least once, what its last failed check named, and
    ``()`` for the others. ``batches`` counts batch requests, checkpoint reuses included; the LLM calls made exceed it
    only by retries.
    """

    texts: tuple[str, ...]
    kept: tuple[int, ...]
    problems: tuple[tuple[str, ...], ...]
    usage: tuple[LLMUsage, ...]
    batches: int


@dataclass(frozen=True, slots=True)
class _Rejected:
    reply: str
    problems: tuple[str, ...]


def edit_paragraphs(
    texts: Sequence[str],
    *,
    speakers: Sequence[str | None] = (),
    client: LLMClient,
    language: str,
    languages: Sequence[str] = (),
    checkpoint_dir: Path,
) -> EditResult:
    """Edit ``texts`` for reading and return the checked result; blank paragraphs come back as ``""`` and are not sent.

    ``speakers`` is per paragraph when given; ids reach the prompt only when two or more distinct ones appear, so a
    one-speaker transcript's requests do not depend on its id. ``languages`` are the transcript's stretch languages.
    """
    if speakers and len(speakers) != len(texts):
        raise ValueError(f"speakers covers {len(speakers)} paragraphs, but there are {len(texts)}")
    run = _Run(
        texts,
        speakers=speakers,
        client=client,
        language=language,
        languages=languages,
        checkpoint_dir=checkpoint_dir,
    )
    for batch in index_batches(texts, [i for i, text in enumerate(texts) if text.strip()], BATCH_CHARS):
        run.edit_batch(batch)
    result = EditResult(
        texts=tuple(run.texts),
        kept=tuple(sorted(run.kept)),
        problems=tuple(run.problems),
        usage=run.meter.summary(),
        batches=run.batches,
    )
    _log.info(
        "edit: %d paragraphs in %d batches, %d failed a check, %d kept as transcribed",
        len(texts),
        result.batches,
        sum(1 for found in result.problems if found),
        len(result.kept),
    )
    return result


class _Run:
    def __init__(
        self,
        texts: Sequence[str],
        *,
        speakers: Sequence[str | None],
        client: LLMClient,
        language: str,
        languages: Sequence[str],
        checkpoint_dir: Path,
    ) -> None:
        self.texts = ["" if not text.strip() else text for text in texts]
        self.kept: list[int] = []
        self.problems: list[tuple[str, ...]] = [() for _ in texts]
        self.meter = UsageMeter()
        self.batches = 0
        self._source = tuple(texts)
        self._language = language
        self._speakers = tuple(speakers) if len({*speakers} - {None}) >= _CONVERSATION_MIN_SPEAKERS else ()
        self._system = _SYSTEM + (_CONVERSATION if self._speakers else "")
        self._intro = "Edit these paragraphs for reading. " + language_line(language, languages)
        self._client = client
        self._checkpoint_dir = checkpoint_dir

    def edit_batch(self, indices: list[int]) -> None:
        self.batches += 1
        reply = self._reply(self._first_user(indices), list(range(len(indices))))
        rejected = self._check(indices, reply, range(len(indices)), {})
        if rejected:
            reply = self._reply(self._retry_user(indices, rejected), sorted(rejected))
            self._check(indices, reply, sorted(rejected), rejected)

    def _check(
        self, indices: list[int], reply: dict[int, str], asked: Sequence[int], previous: dict[int, _Rejected]
    ) -> dict[int, _Rejected]:
        """Apply the replies that pass the fidelity check and return the ones that do not; a second failure is kept."""
        rejected: dict[int, _Rejected] = {}
        for local in asked:
            index = indices[local]
            found = fidelity.problems(self._source[index], reply[local])
            self.problems[index] = found or self.problems[index]
            if not found:
                self.texts[index] = reply[local]
            elif local in previous:
                self.texts[index] = self._source[index]
                self.kept.append(index)
            else:
                rejected[local] = _Rejected(reply[local], found)
        return rejected

    def _first_user(self, indices: list[int]) -> str:
        payload: dict[str, object] = {}
        before = self._neighbour(indices[0], -1)
        after = self._neighbour(indices[-1], 1)
        if before is not None:
            payload["before"] = before
        payload["paragraphs"] = [self._item(local, index) for local, index in enumerate(indices)]
        if after is not None:
            payload["after"] = after
        return self._prompt(self._intro + _SCHEMA_HINT, payload)

    def _retry_user(self, indices: list[int], rejected: dict[int, _Rejected]) -> str:
        items: list[dict[str, object]] = []
        for local in sorted(rejected):
            index = indices[local]
            item = self._item(local, index)
            for key, step in (("before", -1), ("after", 1)):
                if (neighbour := self._neighbour(index, step)) is not None:
                    item[key] = neighbour
            items.append(
                {**item, "rejected_reply": rejected[local].reply, "problem": "; ".join(rejected[local].problems)}
            )
        return self._prompt(_RETRY_ASK + _SCHEMA_HINT, {"paragraphs": items})

    @staticmethod
    def _prompt(ask: str, payload: dict[str, object]) -> str:
        return ask + "\n\nPARAGRAPHS:\n" + json.dumps(payload, ensure_ascii=False)

    def _item(self, local: int, index: int) -> dict[str, object]:
        item: dict[str, object] = {"i": local}
        if self._speakers and self._speakers[index] is not None:
            item["speaker"] = self._speakers[index]
        item["text"] = self._source[index]
        return item

    def _neighbour(self, index: int, step: int) -> dict[str, str] | None:
        """Return the nearest non-blank paragraph in a direction, as transcribed and cut to what a reader needs."""
        stop = -1 if step < 0 else len(self._source)
        for i in range(index + step, stop, step):
            text = self._source[i].strip()
            if text:
                shown = _tail(text, self._language) if step < 0 else _head(text, self._language)
                speaker = self._speakers[i] if self._speakers else None
                return {"speaker": speaker, "text": shown} if speaker is not None else {"text": shown}
        return None

    def _reply(self, user: str, expected: list[int]) -> dict[int, str]:
        path = self._checkpoint_path(user)
        cached = self._load(path, expected)
        if cached is not None:
            self.meter.merge(cached.usage)
            return _by_index(cached.reply)
        spent = UsageMeter()
        client = spent.metered(STAGE, self._client)
        complaint = ""
        for _ in range(2):
            request = LLMRequest(
                system=self._system,
                user=user + complaint,
                max_output_tokens=_MAX_OUTPUT_TOKENS,
                temperature=0.0,
            )
            reply = complete_json(client, request, _Paragraphs)
            got = sorted(paragraph.i for paragraph in reply.paragraphs)
            if got == expected:
                self.meter.merge(spent.summary())
                self._save(path, reply, spent.summary())
                return _by_index(reply)
            complaint = f"\n\nYour previous reply had the indices {got}; it must contain exactly {expected}, once each."
        raise LLMOutputError(f"{self._client.id} did not return exactly the requested indices {expected} twice")

    def _checkpoint_path(self, user: str) -> Path:
        key = json.dumps([PROMPT_VERSION, self._client.id, self._system, user], ensure_ascii=False)
        return self._checkpoint_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _load(self, path: Path, expected: list[int]) -> _Checkpoint | None:
        if not path.exists():
            return None
        try:
            checkpoint = _Checkpoint.model_validate_json(path.read_bytes())
        except ValidationError:
            # Only this module writes these files, atomically; an unreadable one is stale, and redoing it is safe.
            _log.warning("edit: ignoring an unreadable checkpoint %s", path.name)
            return None
        if sorted(paragraph.i for paragraph in checkpoint.reply.paragraphs) != expected:
            return None
        return checkpoint

    def _save(self, path: Path, reply: _Paragraphs, usage: tuple[LLMUsage, ...]) -> None:
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, _Checkpoint(reply=reply, usage=usage).model_dump(mode="json"))


def _by_index(reply: _Paragraphs) -> dict[int, str]:
    return {paragraph.i: paragraph.text.strip() for paragraph in reply.paragraphs}


def _tail(text: str, language: str) -> str:
    if len(text) <= _CONTEXT_CHARS:
        return text
    shown = text[-_CONTEXT_CHARS:]
    if uses_zh_rules(text, language) or text[-_CONTEXT_CHARS - 1].isspace():
        return shown.strip()
    # The cut landed inside a word: drop the stub rather than show a fragment of it.
    word = re.search(r"\s", shown)
    return shown[word.end() :].strip() if word else shown


def _head(text: str, language: str) -> str:
    if len(text) <= _CONTEXT_CHARS:
        return text
    shown = text[:_CONTEXT_CHARS]
    if uses_zh_rules(text, language) or text[_CONTEXT_CHARS].isspace():
        return shown.strip()
    stub = re.search(r"\s\S*$", shown)
    return shown[: stub.start()].strip() if stub else shown
