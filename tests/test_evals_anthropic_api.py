import json
from collections.abc import Callable, Sequence

import httpx2
import pytest
from anthropic import Anthropic, DefaultHttpxClient

from anyverbatim.errors import ConfigError, LLMError, LLMOutputError, LLMUnavailableError
from anyverbatim.llm import ClaudeCLIClient, LLMRequest, Usage, retry
from anyverbatim.llm.protocol import Readiness
from anyverbatim.llm.retry import RetryingClient
from evals import anthropic_api
from evals import edit_fidelity as ef
from evals import edit_fidelity_readers as readers
from evals.anthropic_api import KEY_ENV, OPUS_VIA_ENV, AnthropicAPIClient, opus_via
from evals.edit_fidelity_readers import ProviderStopError, with_retries
from evals.edit_fidelity_report import INSTRUMENTS, JUDGE_MODEL, client_id

KEY = "sk-ant-fake-0123456789"
REQUEST = LLMRequest(system="You judge.", user="Compare p1.", max_output_tokens=32000)
type Handler = Callable[[httpx2.Request], httpx2.Response]


def _sse(events: Sequence[dict[str, object]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _reply(
    texts: Sequence[str] = ('{"p1": ', "[]}"),
    *,
    stop_reason: str = "end_turn",
    stop_details: dict[str, object] | None = None,
    usage: dict[str, int] | None = None,
) -> bytes:
    start_usage = usage or {"input_tokens": 1200, "output_tokens": 1}
    events: list[dict[str, object]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": JUDGE_MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": start_usage,
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 0},
    ]
    for offset, text in enumerate(texts, start=1):
        events += [
            {"type": "content_block_start", "index": offset, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": offset, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": offset},
        ]
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
            "usage": {"output_tokens": 850},
        },
        {"type": "message_stop"},
    ]
    return _sse(events)


def _streamed(body: bytes) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _error(status: int, kind: str, message: str) -> httpx2.Response:
    body = {"type": "error", "error": {"type": kind, "message": message}}
    return httpx2.Response(status, headers={"request-id": "req_fake"}, json=body)


def _client(handler: Handler, seen: list[httpx2.Request] | None = None) -> AnthropicAPIClient:
    def record(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    sdk = Anthropic(api_key=KEY, max_retries=0, http_client=DefaultHttpxClient(transport=httpx2.MockTransport(record)))
    return AnthropicAPIClient(model=JUDGE_MODEL, effort="xhigh", api_key=KEY, sdk=sdk)


def test_the_request_streams_one_user_message_with_effort_and_no_thinking_or_sampling() -> None:
    seen: list[httpx2.Request] = []
    _client(lambda _r: _streamed(_reply()), seen).complete(REQUEST)

    (request,) = seen
    assert request.url.path == "/v1/messages"
    assert json.loads(request.content) == {
        "model": "claude-opus-5-5",
        "max_tokens": 32000,
        "system": "You judge.",
        "messages": [{"role": "user", "content": "Compare p1."}],
        "output_config": {"effort": "xhigh"},
        "stream": True,
    }


def test_the_reply_joins_the_text_blocks_and_counts_cached_input() -> None:
    usage = {
        "input_tokens": 1000,
        "cache_creation_input_tokens": 150,
        "cache_read_input_tokens": 50,
        "output_tokens": 1,
    }
    response = _client(lambda _r: _streamed(_reply(usage=usage))).complete(REQUEST)

    assert response.text == '{"p1": []}'
    assert response.usage == Usage(input_tokens=1200, output_tokens=850)
    assert response.elapsed_s >= 0


def test_a_reply_cut_at_max_tokens_is_an_output_error_with_its_usage() -> None:
    client = _client(lambda _r: _streamed(_reply(stop_reason="max_tokens")))

    with pytest.raises(LLMOutputError, match="hit max_tokens and was cut off") as raised:
        client.complete(REQUEST)
    assert raised.value.responded
    assert raised.value.usage == Usage(input_tokens=1200, output_tokens=850)


def test_a_refusal_is_an_output_error_naming_its_category() -> None:
    details: dict[str, object] = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    client = _client(lambda _r: _streamed(_reply((), stop_reason="refusal", stop_details=details)))

    with pytest.raises(LLMOutputError, match=r"refused the request \(category cyber\)"):
        client.complete(REQUEST)


@pytest.mark.parametrize(
    ("status", "kind", "message", "fix"),
    [
        (401, "authentication_error", "invalid x-api-key", "check ANTHROPIC_API_KEY"),
        (403, "permission_error", "not allowed", "give the key's workspace access"),
        (400, "invalid_request_error", "Your credit balance is too low to access the API.", "add credits"),
        (402, "billing_error", "payment required", "add credits"),
        (400, "invalid_request_error", "max_tokens: too large", "fix the request"),
    ],
)
def test_a_rejected_key_permission_or_billing_stops_the_run_at_once(
    status: int, kind: str, message: str, fix: str
) -> None:
    calls: list[httpx2.Request] = []
    slept: list[float] = []
    client = RetryingClient(_client(lambda _r: _error(status, kind, message), calls), sleep=slept.append)

    with pytest.raises(ProviderStopError, match=fix) as raised:
        with_retries(lambda: client.complete(REQUEST), sleep=slept.append)
    assert len(calls) == 1
    assert slept == []
    cause = raised.value.__cause__
    assert type(cause) is LLMError
    assert f"HTTP {status}, {kind}" in raised.value.message
    assert "No fallback was tried" in raised.value.message


@pytest.mark.parametrize(
    ("status", "kind"), [(429, "rate_limit_error"), (529, "overloaded_error"), (500, "api_error"), (503, "api_error")]
)
def test_throttling_overload_and_server_errors_are_transient(status: int, kind: str) -> None:
    client = _client(lambda _r: _error(status, kind, "Number of request tokens has exceeded your rate limit."))

    with pytest.raises(LLMUnavailableError) as raised:
        client.complete(REQUEST)
    assert raised.value.transient
    assert raised.value.code == kind


def test_a_429_is_retried_by_both_layers_and_not_taken_for_a_plan_limit() -> None:
    calls: list[httpx2.Request] = []
    replies = iter([_error(429, "rate_limit_error", "rate limited"), _streamed(_reply())])
    slept: list[float] = []
    client = RetryingClient(_client(lambda _r: next(replies), calls), sleep=slept.append)

    response = with_retries(lambda: client.complete(REQUEST), sleep=slept.append)

    assert response.text == '{"p1": []}'
    assert len(calls) == 2
    assert len(slept) == 1


def test_a_429_that_outlasts_both_layers_gives_up_as_a_failure_not_a_usage_limit_stop() -> None:
    calls: list[httpx2.Request] = []
    slept: list[float] = []
    throttled = _client(lambda _r: _error(429, "rate_limit_error", "rate limited"), calls)
    client = RetryingClient(throttled, sleep=slept.append)

    with pytest.raises(ProviderStopError) as raised:
        with_retries(lambda: client.complete(REQUEST), sleep=slept.append)

    attempts = (retry.RETRIES + 1) * (readers.RETRIES + 1)
    assert len(calls) == attempts
    assert f"(gave up after {readers.RETRIES + 1} attempts)" in raised.value.message
    assert [s for s in slept if s in readers.BACKOFF_S] == list(readers.BACKOFF_S), "with_retries backed off too"
    assert len(slept) == attempts - 1


@pytest.mark.parametrize(
    ("status", "kind"),
    [(429, "rate_limit_error"), (529, "overloaded_error"), (500, "api_error"), (504, "timeout_error"), (429, None)],
)
def test_a_transient_message_holds_no_stop_marker(status: int, kind: str | None) -> None:
    error = (
        _error(status, kind, "Number of request tokens has exceeded your rate limit.")
        if kind is not None
        else httpx2.Response(status, json={"error": "rate_limit"})
    )

    with pytest.raises(LLMUnavailableError) as raised:
        _client(lambda _r: error).complete(REQUEST)
    assert raised.value.transient
    assert not readers.stops(raised.value)
    assert f"HTTP {status}" in str(raised.value)


def test_an_overload_mid_stream_is_transient() -> None:
    body = _sse([{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}])

    with pytest.raises(LLMUnavailableError) as raised:
        _client(lambda _r: _streamed(body)).complete(REQUEST)
    assert raised.value.transient
    assert not readers.stops(raised.value)
    assert "overloaded" in str(raised.value)


def test_a_connection_failure_is_retried_by_the_eval_only() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError) as raised:
        _client(refuse).complete(REQUEST)
    assert not raised.value.transient


@pytest.mark.parametrize(("status", "kind"), [(401, "authentication_error"), (400, "invalid_request_error")])
def test_the_key_never_appears_in_a_message_or_repr(status: int, kind: str) -> None:
    client = _client(lambda _r: _error(status, kind, f"key {KEY} rejected"))

    with pytest.raises(LLMError) as raised:
        client.complete(REQUEST)
    assert KEY not in str(raised.value)
    assert "[redacted]" in str(raised.value)
    assert KEY not in repr(client)
    assert KEY not in client.id


def test_the_transport_defaults_to_the_claude_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPUS_VIA_ENV, raising=False)
    assert opus_via() == "claude-cli"
    assert client_id("opus", "xhigh", "gpt-sol-fake", opus_via()) == "claude-cli:claude-opus-5-5@xhigh"


def test_the_api_transport_names_itself_in_every_opus_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    assert client_id("opus", "xhigh", "gpt-sol-fake", opus_via()) == "anthropic-api:claude-opus-5-5@xhigh"
    assert client_id("sol", "max", "gpt-sol-fake", opus_via()) == "chatgpt:gpt-sol-fake@max"


def test_an_unknown_effort_is_an_error() -> None:
    with pytest.raises(ConfigError, match="effort must be one of"):
        AnthropicAPIClient(model=JUDGE_MODEL, effort="extreme", api_key=KEY, sdk=Anthropic(api_key=KEY))


def test_an_unknown_transport_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPUS_VIA_ENV, "bedrock")
    with pytest.raises(ConfigError, match="claude-cli, anthropic-api"):
        opus_via()
    with pytest.raises(ConfigError):
        ef.build_client("opus", "xhigh", "gpt-sol-fake")


def test_the_api_transport_without_a_key_fails_before_any_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    monkeypatch.delenv(KEY_ENV, raising=False)

    def no_sdk(**_kwargs: object) -> Anthropic:
        raise AssertionError("an SDK client was built without a key")

    monkeypatch.setattr(anthropic_api, "Anthropic", no_sdk)
    with pytest.raises(ConfigError, match="needs ANTHROPIC_API_KEY"):
        ef.build_client("opus", "xhigh", "gpt-sol-fake")


def test_build_client_follows_the_transport_and_never_checks_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_cli() -> object:
        raise AssertionError("the claude CLI was checked under the API transport")

    monkeypatch.setattr(ef.claude_cli, "readiness", no_cli)
    monkeypatch.setenv(OPUS_VIA_ENV, "anthropic-api")
    monkeypatch.setenv(KEY_ENV, KEY)

    client = ef.build_client("opus", "xhigh", "gpt-sol-fake")

    assert isinstance(client, RetryingClient)
    assert isinstance(client.inner, AnthropicAPIClient)
    assert client.id == "anthropic-api:claude-opus-5-5@xhigh"


def test_build_client_keeps_the_claude_cli_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPUS_VIA_ENV, raising=False)
    monkeypatch.setattr(ef.claude_cli, "readiness", lambda: Readiness(ready=True, detail="ok"))

    client = ef.build_client("opus", "xhigh", "gpt-sol-fake")

    assert isinstance(client, RetryingClient)
    assert isinstance(client.inner, ClaudeCLIClient)
    assert client.id == "claude-cli:claude-opus-5-5@xhigh"


def test_every_instrument_and_the_max_editor_has_a_measured_timeout() -> None:
    for key in {*((seat.model or seat.family, seat.effort) for seat in INSTRUMENTS.values()), ("sol", "max")}:
        assert key in ef.TIMEOUTS_S
