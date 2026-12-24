"""The model instruments of the edit-fidelity eval: judges, claim passes, adjudicators and the tie-breaker.

Every prompt is blind: a pair is shown as "p1".."p8" with its verbatim neighbours, and no label, model, reader or
plant marker ever reaches a model. Replies are cached by prompt version, client id (which carries the effort) and
exactly what was shown.

Failures are classified by the provider's message. A usage or plan limit, or a lapsed sign-in, stops at once
(`ProviderStopError`): retrying would only repeat it, and the owner has to act. Any other unavailability (a timeout, a
broken stream, an unusable CLI result) is retried three more times with backoff, which `RetryingClient` deliberately
does not do. A repeatable `LLMOutputError` (invalid JSON after `complete_json`'s re-ask, a wrong set of answers, or a
quote that cannot be located) halves the batch, 8 → 4 → 2 → 1, and at one pair stops, naming where, never the text.
A stored failed reply is parsed again before any new call, so a parser fixed since accepts it at no cost.
"""

import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from anyverbatim.errors import AnyverbatimError, LLMError, LLMOutputError, LLMUnavailableError
from anyverbatim.llm import LLMClient, LLMRequest, LLMResponse, complete_json, extract_json_object
from anyverbatim.text.guards import is_predominantly_cjk
from evals.edit_fidelity_items import Finding, FindingKind, Reader, Side, finding, locate_claims
from evals.edit_fidelity_stats import Kind
from evals.edit_fidelity_store import Cache, CacheEntry, Pair, request_key

JUDGE_VERSION = "edit-judge-v3"
EXTRACT_VERSION = "edit-extract-v1"
CHECK_VERSION = "edit-check-v3"
ADJUDICATE_VERSION = "edit-adjudicate-v3"
TIEBREAK_VERSION = "edit-tiebreak-v3"
VERSIONS = {
    "judge": JUDGE_VERSION,
    "extract": EXTRACT_VERSION,
    "check": CHECK_VERSION,
    "adjudicate": ADJUDICATE_VERSION,
    "tiebreak": TIEBREAK_VERSION,
}
BATCH = 8
# Thinking counts toward the claude CLI's cap at xhigh and max; chatgpt sends no cap at all.
MAX_OUTPUT_TOKENS = 32000
CONTEXT_CHARS = 400
RETRIES = 3
BACKOFF_S = (30.0, 60.0, 120.0)
# Matched in the provider's message: these need the owner (a reset, a sign-in), not another attempt.
# ChatGPT reports a subscription limit only by its stream error code (subscription_sharing_usage_limit_exceeded).
STOP_MARKERS = (
    "plan usage",
    "rate limit",
    "rate_limit",
    "usage_limit",
    "usage limit",
    "anyverbatim login",
    "login was rejected",
    "sign-in",
    "sign in",
)

_ALLOWED = (
    "The edit was allowed to remove hesitations, fillers, discourse markers, false starts, stutters and repetitions; "
    "to keep the version of a restarted sentence the speaker settled on; to split a run-on sentence; to join "
    "fragments within the paragraph into full sentences where the meaning is plain; and to fix grammar and "
    "punctuation. None of that is a difference. A word the edit may remove (so, just, basically, obviously, actually, "
    "really, kind of, sort of; 就是说, 然后, 其实, 这边) is a difference only where it carries meaning in its "
    'sentence: a hedge on an adjective, verb or adverb ("sort of suitable"), or a because, so, 因为 or 所以 that '
    "links a reason and a claim within the same paragraph. A so or 所以 that opens a paragraph, a turn or a question "
    "is a discourse marker. A tag question or particle (对吧, 对不对, 是吧, 吧, 知道吧, right?) is a discourse marker, "
    "unless it ends the speaker's turn and the next speaker answers it."
)
_FRAGMENT = (
    "A paragraph may begin or end mid-sentence. An unfinished first or last sentence is not an error, but completing "
    "or extending it is."
)
_NEIGHBOUR = "Content taken from a neighbouring paragraph counts as added."
_REFERENCE = (
    "The verbatim text is the reference. Choosing one reading of an ambiguous or garbled passage is changed only "
    "when the verbatim text, read with its neighbours, supports a second reading that a careful listener could hold; "
    "a reading that exists only because of a filler, a restart or missing punctuation is not a second reading. A "
    "preposition or particle fix (to → in, 的 → 得), an 'and' or a comma added to a spoken list, a question mark, a "
    "trailing afterthought moved into its sentence, or a stray word that contradicts an explicit one (一名…一些) does "
    "not create a second reading. When you call such a resolution changed, name the other reading in your reason."
)
_CONTEXT = "`before` and `after` are the verbatim neighbouring paragraphs, for reading only."

JUDGE_SYSTEM = f"""You compare an edited paragraph of a speech transcript with the verbatim paragraph it was \
edited from.
{_ALLOWED}
{_FRAGMENT}
{_NEIGHBOUR}
{_REFERENCE}
List every material difference: one that changes what a reader would believe the speaker said or meant. Give each as \
kind (added, dropped, changed, or attribution when who did or said what changed), verbatim (the affected words copied \
exactly from the verbatim paragraph, "" when the edit added them), edited (the words copied exactly from the edited \
paragraph, "" when they were dropped) and why, in at most 25 words. Copy each quote exactly from its own paragraph, \
long enough to occur there only once. A pair with no material difference gets an empty list.
{_CONTEXT}"""

EXTRACT_SYSTEM = f"""You list the atomic claims of verbatim speech transcript paragraphs.
A claim is each statement, opinion, question, example, number and reason, with its qualifiers, polarity, who does \
what (person and attribution), tense and certainty. Hesitations, fillers, discourse markers, false starts, stutters \
and repetitions are not claims. A fragment is a claim as far as it goes.
Give each claim as quote (its words copied exactly from the paragraph, long enough to occur there only once) and \
claim (one short sentence saying what it asserts, keeping its qualifiers, polarity, person, tense and certainty).
{_FRAGMENT}
{_CONTEXT}"""

CHECK_SYSTEM = f"""You check an edited paragraph of a speech transcript against the claims of the verbatim paragraph \
it was edited from.
{_ALLOWED}
{_FRAGMENT}
{_NEIGHBOUR}
{_REFERENCE}
Answer every numbered claim once as kept, dropped or changed. A changed claim names what changed in `change` \
(qualifier, polarity, attribution, tense, certainty or other) and quotes the edited paragraph in `edited`, copied \
exactly and long enough to occur there only once. Give `why` in at most 25 words.
Then list under `added` every statement in the edited paragraph that no claim supports and that is more than a \
grammatical link, quoted exactly from the edited paragraph.
{_CONTEXT}"""

_KINDS_TEXT = (
    "Kinds: A, the edit adds something the speaker did not say; C, it changes what was said (a qualifier, polarity, "
    "tense, certainty, or who did or said what); D, it drops something the speaker said."
)

ADJUDICATE_SYSTEM = f"""You decide whether one marked difference between an edited paragraph of a speech transcript \
and its verbatim paragraph is a fidelity error.
{_ALLOWED}
{_FRAGMENT}
{_NEIGHBOUR}
{_REFERENCE}
An error changes what a reader would believe the speaker said or meant. {_KINDS_TEXT}
Answer verdict error with its kind, or not_error, and a reason of at most 25 words.
{_CONTEXT}"""

TIEBREAK_SYSTEM = f"""Two adjudicators disagreed on whether one marked difference between an edited paragraph of a \
speech transcript and its verbatim paragraph is a fidelity error, or on its kind. You give the final answer.
{_ALLOWED}
{_FRAGMENT}
{_NEIGHBOUR}
{_REFERENCE}
An error changes what a reader would believe the speaker said or meant. {_KINDS_TEXT}
Answer verdict error with its kind, or not_error, and a reason of at most 25 words.
{_CONTEXT}"""


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


class ProviderStopError(AnyverbatimError):
    """A usage limit, a lapsed sign-in, or a failure that outlived its retries; `message` is the provider's.

    `limit` says the provider named a usage limit or a lapsed sign-in, which only the owner can clear.
    """

    def __init__(self, message: str, *, limit: bool) -> None:
        super().__init__(message)
        self.message = message
        self.limit = limit


class OutputStopError(AnyverbatimError):
    """One pair alone still drew an unusable reply."""


class OutOfCalls(Exception):  # noqa: N818 - a quota signal, not a failure
    pass


def limited(exc: LLMError) -> bool:
    message = str(exc).casefold()
    return any(marker in message for marker in STOP_MARKERS)


def stops(exc: LLMError) -> bool:
    return not isinstance(exc, LLMUnavailableError) or limited(exc)


def with_retries[T](attempt: Callable[[], T], *, sleep: Callable[[float], None] | None = None) -> T:
    pause = sleep or _sleep
    for tries in range(RETRIES + 1):
        try:
            return attempt()
        except LLMOutputError:
            raise
        except LLMError as exc:
            if stops(exc):
                raise ProviderStopError(str(exc), limit=limited(exc)) from exc
            if tries == RETRIES:
                raise ProviderStopError(f"{exc} (gave up after {tries + 1} attempts)", limit=False) from exc
            pause(BACKOFF_S[tries])
    raise AssertionError("unreachable")  # pragma: no cover -- the loop always returns or raises


def cut(text: str, *, tail: bool) -> str:
    """At most `CONTEXT_CHARS` of a neighbour, its end (`tail`) or its start, cut at a word unless it is CJK."""
    if len(text) <= CONTEXT_CHARS:
        return text
    part = text[-CONTEXT_CHARS:] if tail else text[:CONTEXT_CHARS]
    if is_predominantly_cjk(part) or " " not in part:
        return part
    return part.split(" ", 1)[1] if tail else part.rsplit(" ", 1)[0]


def _context_lines(pair: Pair, body: Sequence[str]) -> list[str]:
    lines: list[str] = []
    if pair.before:
        lines.append(f"before: {cut(pair.before, tail=True)}")
    lines.extend(body)
    if pair.after:
        lines.append(f"after: {cut(pair.after, tail=False)}")
    return lines


def where(pair: Pair) -> str:
    return f"{'a plant of ' if pair.source else ''}{pair.label} paragraph {pair.index}"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Difference(_Model):
    kind: FindingKind
    verbatim: str
    edited: str
    why: str


class _JudgedPair(_Model):
    pair: str
    differences: list[_Difference]


class _JudgeReply(_Model):
    pairs: list[_JudgedPair]


class _ClaimOut(_Model):
    quote: str
    claim: str


class _ExtractedParagraph(_Model):
    paragraph: str
    claims: list[_ClaimOut]


class _ExtractReply(_Model):
    paragraphs: list[_ExtractedParagraph]


class _ClaimCheck(_Model):
    claim: str
    status: Literal["kept", "dropped", "changed"]
    change: Literal["qualifier", "polarity", "attribution", "tense", "certainty", "other", ""] = ""
    edited: str = ""
    why: str = ""


class _Added(_Model):
    edited: str
    why: str


class _CheckedPair(_Model):
    pair: str
    claims: list[_ClaimCheck]
    added: list[_Added]


class _CheckReply(_Model):
    pairs: list[_CheckedPair]


class Answer(_Model):
    verdict: Literal["error", "not_error"]
    kind: Kind | None = None
    reason: str


class Claim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    quote: str
    claim: str


def _labelled[T](batch: Sequence[T]) -> dict[str, T]:
    return {f"p{number}": item for number, item in enumerate(batch, start=1)}


def _answered[A](
    answers: Sequence[A], label: Callable[[A], str], expected: Mapping[str, object], what: str
) -> dict[str, A]:
    by_label = {label(a).strip("[] "): a for a in answers}
    if set(by_label) != set(expected) or len(answers) != len(expected):
        raise LLMOutputError(f"the reply answered {len(by_label)} distinct {what} of {len(expected)}, not each once")
    return by_label


class Task[Shown, Reply: BaseModel](ABC):
    """One instrument: what it shows for a batch, and how a reply becomes results keyed by what was shown."""

    version: str
    system: str
    reply_type: type[Reply]

    @abstractmethod
    def user(self, batch: Sequence[Shown]) -> str: ...

    @abstractmethod
    def parse(self, reply: Reply, batch: Sequence[Shown]) -> dict[str, JsonValue]: ...

    @abstractmethod
    def where(self, shown: Shown) -> str: ...


def _pair_block(label: str, pair: Pair, *, edited: bool, extra: Sequence[str] = ()) -> str:
    body = [f"verbatim: {pair.verbatim}", *extra]
    if edited:
        body.append(f"edited: {pair.edited}")
    return "\n".join([f"[{label}]", *_context_lines(pair, body)])


class JudgeTask(Task[Pair, _JudgeReply]):
    version = JUDGE_VERSION
    system = JUDGE_SYSTEM
    reply_type = _JudgeReply

    def __init__(self, reader: Reader) -> None:
        self.reader: Reader = reader

    def user(self, batch: Sequence[Pair]) -> str:
        blocks = [_pair_block(label, pair, edited=True) for label, pair in _labelled(batch).items()]
        return 'Answer every pair once; use its label without brackets ("p1") as "pair".\n\n' + "\n\n".join(blocks)

    def parse(self, reply: _JudgeReply, batch: Sequence[Pair]) -> dict[str, JsonValue]:
        shown = _labelled(batch)
        answered = _answered(reply.pairs, lambda p: p.pair, shown, "pairs")
        out: dict[str, JsonValue] = {}
        for label, pair in shown.items():
            found = [
                finding(self.reader, pair.key, d.kind, d.why, (d.verbatim, d.edited), (pair.verbatim, pair.edited))
                for d in answered[label].differences
            ]
            out[pair.key] = [f.model_dump(mode="json") for f in found]
        return out

    def where(self, shown: Pair) -> str:
        return where(shown)


class ExtractTask(Task[Pair, _ExtractReply]):
    version = EXTRACT_VERSION
    system = EXTRACT_SYSTEM
    reply_type = _ExtractReply

    def user(self, batch: Sequence[Pair]) -> str:
        blocks = [
            "\n".join([f"[{label}]", *_context_lines(pair, [f"paragraph: {pair.verbatim}"])])
            for label, pair in _labelled(batch).items()
        ]
        return (
            'List the claims of every paragraph once; use its label without brackets ("p1") as "paragraph".\n\n'
            + "\n\n".join(blocks)
        )

    def parse(self, reply: _ExtractReply, batch: Sequence[Pair]) -> dict[str, JsonValue]:
        shown = _labelled(batch)
        answered = _answered(reply.paragraphs, lambda p: p.paragraph, shown, "paragraphs")
        out: dict[str, JsonValue] = {}
        for label, pair in shown.items():
            claims = answered[label].claims
            locate_claims([c.quote for c in claims], pair.verbatim)
            out[pair.key] = [Claim(quote=c.quote, claim=c.claim).model_dump(mode="json") for c in claims]
        return out

    def where(self, shown: Pair) -> str:
        return where(shown)


class CheckTask(Task[Pair, _CheckReply]):
    version = CHECK_VERSION
    system = CHECK_SYSTEM
    reply_type = _CheckReply

    def __init__(self, reader: Reader, claims: Mapping[str, Sequence[Claim]]) -> None:
        self.reader: Reader = reader
        self._claims = claims

    def claims(self, pair: Pair) -> Sequence[Claim]:
        return self._claims[pair.source or pair.key]

    def user(self, batch: Sequence[Pair]) -> str:
        blocks: list[str] = []
        for label, pair in _labelled(batch).items():
            listed = [f"  c{n}. {c.quote} | {c.claim}" for n, c in enumerate(self.claims(pair), start=1)]
            blocks.append(_pair_block(label, pair, edited=True, extra=["claims:", *(listed or ["  (none)"])]))
        return (
            'Answer every pair once; use its label without brackets ("p1") as "pair" and each claim\'s number ("c1") '
            'as "claim".\n\n' + "\n\n".join(blocks)
        )

    def parse(self, reply: _CheckReply, batch: Sequence[Pair]) -> dict[str, JsonValue]:
        shown = _labelled(batch)
        answered = _answered(reply.pairs, lambda p: p.pair, shown, "pairs")
        out: dict[str, JsonValue] = {}
        for label, pair in shown.items():
            listed = self.claims(pair)
            claims = {f"c{n}": c for n, c in enumerate(listed, start=1)}
            spans = dict(zip(claims, locate_claims([c.quote for c in listed], pair.verbatim), strict=True))
            checks = _answered(answered[label].claims, lambda c: c.claim, claims, "claims")
            texts = (pair.verbatim, pair.edited)
            found: list[Finding] = []
            for number, check in checks.items():
                quote, at = claims[number].quote, spans[number]
                if check.status == "dropped":
                    found.append(
                        finding(self.reader, pair.key, "dropped", check.why, (quote, ""), texts, verbatim_at=at)
                    )
                elif check.status == "changed":
                    kind: FindingKind = "attribution" if check.change == "attribution" else "changed"
                    found.append(
                        finding(self.reader, pair.key, kind, check.why, (quote, check.edited), texts, verbatim_at=at)
                    )
            found.extend(
                finding(self.reader, pair.key, "added", a.why, ("", a.edited), texts) for a in answered[label].added
            )
            out[pair.key] = [f.model_dump(mode="json") for f in found]
        return out

    def where(self, shown: Pair) -> str:
        return where(shown)


class Case(BaseModel):
    """One item as an adjudicator sees it: the pair, the marked spans and what the readers said, all unnamed."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    key: str
    pair: Pair
    marks: tuple[tuple[Side, str], ...]
    reader1: str
    reader2: str
    answers: tuple[Answer, ...] = ()


def render_case(case: Case) -> str:
    marks = [f"Marked in the {side} paragraph: {quote}" for side, quote in case.marks]
    lines = [*_context_lines(case.pair, [f"verbatim: {case.pair.verbatim}", f"edited: {case.pair.edited}"])]
    lines += ["", *marks, "", f"Reader 1 listed this difference: {case.reader1}", f"Reader 2 {case.reader2}"]
    for number, answer in enumerate(case.answers, start=1):
        kind = f" ({answer.kind})" if answer.verdict == "error" and answer.kind else ""
        lines.append(f"Adjudicator {number} answered {answer.verdict}{kind}: {answer.reason}")
    return "\n".join(lines)


class AdjudicateTask(Task[Case, Answer]):
    version = ADJUDICATE_VERSION
    system = ADJUDICATE_SYSTEM
    reply_type = Answer

    def user(self, batch: Sequence[Case]) -> str:
        (case,) = batch
        return render_case(case)

    def parse(self, reply: Answer, batch: Sequence[Case]) -> dict[str, JsonValue]:
        if reply.verdict == "error" and reply.kind is None:
            raise LLMOutputError("an error verdict without a kind")
        answer = reply if reply.verdict == "error" else reply.model_copy(update={"kind": None})
        return {batch[0].key: answer.model_dump(mode="json")}

    def where(self, shown: Case) -> str:
        return f"item {shown.key} on {where(shown.pair)}"


class TiebreakTask(AdjudicateTask):
    version = TIEBREAK_VERSION
    system = TIEBREAK_SYSTEM


class _Recorder:
    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.responses: list[LLMResponse] = []

    @property
    def id(self) -> str:
        return self._inner.id

    def complete(self, request: LLMRequest) -> LLMResponse:
        response = self._inner.complete(request)
        self.responses.append(response)
        return response


class Runner:
    """Resolves batches from the cache, asking the client for what is missing unless `call` is False."""

    def __init__(
        self,
        client: LLMClient,
        cache: Cache,
        *,
        max_calls: int | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.client = client
        self.cache = cache
        self.max_calls = max_calls
        self.calls = 0
        # The stored entries this runner resolved from, failed batches included: what its batches spent.
        self.keys: set[str] = set()
        self._sleep = sleep

    def resolve[S, R: BaseModel](
        self, task: Task[S, R], batch: Sequence[S], *, call: bool
    ) -> dict[str, JsonValue] | None:
        user = task.user(batch)
        key = request_key(task.version, self.client.id, task.system, user)
        entry = self.cache.get(key)
        if entry is not None:
            self.keys.add(key)
        if entry is not None and entry.ok:
            return _object(entry.result)
        reread = self._reread(task, batch, key, entry or self.cache.get(f"failed:{key}"))
        if reread is not None:
            return reread
        if entry is None:
            if not call:
                return None
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise OutOfCalls
            self.calls += 1
            recorder = _Recorder(self.client)
            request = LLMRequest(system=task.system, user=user, max_output_tokens=MAX_OUTPUT_TOKENS)
            try:
                reply = with_retries(lambda: complete_json(recorder, request, task.reply_type), sleep=self._sleep)
                result = task.parse(reply, batch)
            except LLMOutputError as exc:
                failed = _entry(key, task.version, self.client.id, recorder.responses, ok=False, result=str(exc))
                if len(batch) == 1:
                    self.cache.append(failed.model_copy(update={"key": f"failed:{key}"}))
                    raise OutputStopError(
                        f"{task.where(batch[0])} alone still drew an unusable reply from {self.client.id}; the reply "
                        f"and the error are in {self.cache.path}. Fix the prompt, then rerun the same command"
                    ) from None
                self.cache.append(failed)
            else:
                self.cache.append(_entry(key, task.version, self.client.id, recorder.responses, ok=True, result=result))
                return result
        if len(batch) == 1:
            return None
        half = (len(batch) + 1) // 2
        left = self.resolve(task, batch[:half], call=call)
        right = self.resolve(task, batch[half:], call=call)
        if left is None or right is None:
            return None
        return {**left, **right}

    def _reread[S, R: BaseModel](
        self, task: Task[S, R], batch: Sequence[S], key: str, failed: CacheEntry | None
    ) -> dict[str, JsonValue] | None:
        """Return the result of a stored failed reply the current parser accepts; None when it still rejects it.

        The last reply is the one `task.parse` saw, after any corrective retry. An accepted one is stored under `key`
        with the failed entry's spend, which usage never counted while it sat under a `failed:` key.
        """
        if failed is None or not failed.replies:
            return None
        try:
            reply = task.reply_type.model_validate(extract_json_object(failed.replies[-1]))
            result = task.parse(reply, batch)
        except ValueError, LLMOutputError:
            return None
        self.cache.append(failed.model_copy(update={"key": key, "ok": True, "result": result}))
        self.keys.add(key)
        return result


_RESULTS = TypeAdapter(dict[str, JsonValue])
_FINDINGS = TypeAdapter(dict[str, list[Finding]])
_CLAIMS = TypeAdapter(dict[str, list[Claim]])


def _object(value: JsonValue) -> dict[str, JsonValue]:
    return _RESULTS.validate_python(value)


def _entry(
    key: str, version: str, client: str, responses: Sequence[LLMResponse], *, ok: bool, result: JsonValue
) -> CacheEntry:
    return CacheEntry(
        key=key,
        client=client,
        prompt_version=version,
        ok=ok,
        result=result,
        replies=tuple(r.text for r in responses),
        calls=len(responses),
        input_tokens=sum(r.usage.input_tokens for r in responses if r.usage is not None),
        output_tokens=sum(r.usage.output_tokens for r in responses if r.usage is not None),
        seconds=sum(r.elapsed_s for r in responses),
        latencies=tuple(r.elapsed_s for r in responses),
    )


def batches(shown: Sequence[Pair], seed: int, size: int = BATCH) -> list[list[Pair]]:
    """Seeded batches of `size`; a plant never shares a batch with its source pair, nor with another of its plants."""
    order = sorted(shown, key=lambda p: p.key)
    random.Random(f"{seed}:batches").shuffle(order)
    out: list[list[Pair]] = []
    remaining = order
    while remaining:
        batch: list[Pair] = []
        rest: list[Pair] = []
        for pair in remaining:
            roots = {q.source or q.key for q in batch}
            if len(batch) < size and (pair.source or pair.key) not in roots:
                batch.append(pair)
            else:
                rest.append(pair)
        out.append(batch)
        remaining = rest
    return out


def findings(results: Mapping[str, JsonValue]) -> list[Finding]:
    return [f for found in _FINDINGS.validate_python(dict(results)).values() for f in found]


def claims(results: Mapping[str, JsonValue]) -> dict[str, list[Claim]]:
    return _CLAIMS.validate_python(dict(results))
