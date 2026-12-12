"""The eval's Opus instruments over the Anthropic Messages API, billed to an API key, as an opt-in transport.

`ANYVERBATIM_EVAL_OPUS_VIA` picks the transport: `claude-cli` (the default, the owner's claude.ai subscription) or
`anthropic-api`. The transport is the first part of the client id, so cached replies and reports always name it and
results of one transport never stand in for the other's. Nothing ever falls back from one transport to the other.

Failures fit the harness's classification. An overload, a server error or a 429 is transient, retried by
`RetryingClient` and then `with_retries`; its message avoids the stop markers, which on the CLI mean a plan limit, so
a 429 that outlasts both is a failure that outlived its retries, never a usage-limit stop. A
rejected key, a missing permission, an unbillable account or any other rejected request is a plain `LLMError`, which
`with_retries` turns into a `ProviderStopError` at once. A reply cut at `max_tokens` or refused is an
`LLMOutputError`, which halves the batch. The key is read only from `ANTHROPIC_API_KEY` and never appears in an id, a
repr or a message.
"""

import os
import time
from http import HTTPStatus
from typing import Literal

from anthropic import Anthropic, APIConnectionError, APIStatusError
from anthropic.types import Message

from anyverbatim.errors import ConfigError, LLMError, LLMOutputError, LLMUnavailableError
from anyverbatim.llm import LLMRequest, LLMResponse, Usage

OPUS_VIA_ENV = "ANYVERBATIM_EVAL_OPUS_VIA"
KEY_ENV = "ANTHROPIC_API_KEY"
PROVIDER = "anthropic-api"
type OpusVia = Literal["claude-cli", "anthropic-api"]
VIAS: tuple[OpusVia, ...] = ("claude-cli", "anthropic-api")
type Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")
# By status for a failed request; by error type for an error event mid-stream, which arrives under HTTP 200.
_TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504, 529})
_TRANSIENT_TYPES = frozenset({"rate_limit_error", "overloaded_error", "api_error", "timeout_error"})
# What a transient message says instead of the error type, which stays in `code`: "rate_limit_error" holds the stop
# marker "rate_limit", and a 429 here passes by itself, so it must reach `with_retries` as retryable.
_TRANSIENT_SAID = {
    "rate_limit_error": "throttled",
    "overloaded_error": "overloaded",
    "api_error": "server error",
    "timeout_error": "timed out",
}
_BILLING_MARKERS = ("credit balance", "billing")
_REDACTED = "[redacted]"


def _one_of[T: str](value: str, allowed: tuple[T, ...], what: str) -> T:
    for choice in allowed:
        if value == choice:
            return choice
    raise ConfigError(f"{what} must be one of: {', '.join(allowed)}; got {value!r}")


def opus_via() -> OpusVia:
    return _one_of(os.environ.get(OPUS_VIA_ENV) or "claude-cli", VIAS, OPUS_VIA_ENV)


class AnthropicAPIClient:
    """One streamed Messages call per request, thinking left to the model (Opus 5.5 always thinks adaptively)."""

    def __init__(self, *, model: str, effort: str, api_key: str, sdk: Anthropic | None = None) -> None:
        self._model = model
        self._effort = _one_of(effort, EFFORTS, "the anthropic-api effort")
        self._key = api_key
        self._sdk = sdk if sdk is not None else Anthropic(api_key=api_key)

    @classmethod
    def from_env(cls, *, model: str, effort: str, timeout_s: float) -> AnthropicAPIClient:
        key = os.environ.get(KEY_ENV)
        if not key:
            raise ConfigError(
                f"{OPUS_VIA_ENV}=anthropic-api needs {KEY_ENV} set to an Anthropic API key; "
                f"unset {OPUS_VIA_ENV} to use the claude CLI instead"
            )
        # A streamed call's timeout bounds each read, not the whole reply.
        return cls(model=model, effort=effort, api_key=key, sdk=Anthropic(api_key=key, timeout=timeout_s))

    @property
    def id(self) -> str:
        return f"{PROVIDER}:{self._model}@{self._effort}"

    def __repr__(self) -> str:
        return f"AnthropicAPIClient({self.id})"

    def complete(self, request: LLMRequest) -> LLMResponse:
        started = time.monotonic()
        try:
            with self._sdk.messages.stream(
                model=self._model,
                max_tokens=request.max_output_tokens,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                output_config={"effort": self._effort},
            ) as stream:
                message = stream.get_final_message()
        except APIStatusError as exc:
            raise self._failure(exc) from None
        except APIConnectionError as exc:
            # Not transient for `RetryingClient`, like a CLI timeout; `with_retries` still tries it again.
            raise LLMUnavailableError(self._scrub(f"{self.id}: {exc}")) from None
        return self._response(message, time.monotonic() - started)

    def _response(self, message: Message, elapsed_s: float) -> LLMResponse:
        u = message.usage
        usage = Usage(
            input_tokens=u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0),
            output_tokens=u.output_tokens,
        )
        if message.stop_reason == "max_tokens":
            raise LLMOutputError(f"{self.id}: the reply hit max_tokens and was cut off", responded=True, usage=usage)
        if message.stop_reason == "refusal":
            category = message.stop_details.category if message.stop_details is not None else None
            raise LLMOutputError(
                f"{self.id}: the model refused the request (category {category or 'unnamed'})",
                responded=True,
                usage=usage,
            )
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(text=text, usage=usage, elapsed_s=elapsed_s)

    def _failure(self, exc: APIStatusError) -> LLMError:
        kind = exc.type or "unknown error"
        detail = exc.api_message or ""
        request = f", request {exc.request_id}" if exc.request_id else ""
        where = f"HTTP {exc.status_code}, {kind}{request}"
        if exc.status_code in _TRANSIENT_HTTP or exc.type in _TRANSIENT_TYPES:
            said = f"HTTP {exc.status_code}, {_TRANSIENT_SAID.get(kind, 'transient')}{request}"
            return LLMUnavailableError(
                self._scrub(f"{self.id}: the API is overloaded or throttling ({said})"),
                code=exc.type,
                transient=True,
            )
        if exc.status_code == HTTPStatus.UNAUTHORIZED or exc.type == "authentication_error":
            fix = f"check {KEY_ENV}, or create a key in the Claude Console"
        elif exc.status_code == HTTPStatus.FORBIDDEN or exc.type == "permission_error":
            fix = f"give the key's workspace access to {self._model}"
        elif (
            exc.status_code == HTTPStatus.PAYMENT_REQUIRED
            or exc.type == "billing_error"
            or any(marker in detail.casefold() for marker in _BILLING_MARKERS)
        ):
            fix = "add credits or fix billing in the Claude Console"
        else:
            fix = "fix the request; retrying would repeat it"
        said = f": {detail}" if detail else ""
        return LLMError(
            self._scrub(
                f"{self.id}: the API refused the call ({where}){said}. {fix}, then rerun. No fallback was tried."
            ),
            code=exc.type,
        )

    def _scrub(self, message: str) -> str:
        return message.replace(self._key, _REDACTED)
