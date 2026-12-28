import os
import urllib.request

import pytest
from hypothesis import HealthCheck, settings
from hypothesis.internal.conjecture import providers
from no_network import (  # noqa: F401 -- pytest finds hooks and fixtures by imported name
    offline,
    offline_to_the_end,
    pytest_make_collect_report,
)

from anyverbatim import legacy
from anyverbatim.asr import capacity
from anyverbatim.llm import chatgpt_http

# A pull request must not turn red for a case it did not cause, so the examples are the same on every run.
# `--hypothesis-profile=default` draws fresh ones. No time limit either: a busy machine is not a failure.
settings.register_profile(
    "fixed", derandomize=True, database=None, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("fixed")
# Hypothesis also draws literals it finds in the source, which would move the examples with any edit there. It has no
# setting for that; `setattr` stops the whole run if the name goes.
_NO_SOURCE_LITERALS = providers.Constants()
pytest.MonkeyPatch().setattr(providers, "_get_local_constants", lambda: _NO_SOURCE_LITERALS)


@pytest.fixture(autouse=True)
def no_openai_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the real OpenAI opener raise, so no test can reach OpenAI even through a default argument."""

    def refuse(request: urllib.request.Request, *_args: object, **_kwargs: object) -> object:
        raise AssertionError(f"a test tried to contact {request.full_url}")

    monkeypatch.setattr(chatgpt_http._OPENER, "open", refuse)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME and the XDG roots at an empty directory and drop the app's variables.

    Every path lookup moves directories left under the old name, so a test reaching the real home could move the
    developer's own data.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    for name in list(os.environ):
        if name.startswith(("XDG_", legacy.ENV_PREFIX, legacy.LEGACY_ENV_PREFIX)):
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def every_engine_runs_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep what a test picks independent of this machine's memory, disk and model cache, and download nothing."""

    def runs(_definition: object, _memory_cap_bytes: int | None) -> None:
        return None

    monkeypatch.setattr(capacity, "why_not", runs)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int, config: pytest.Config) -> None:
    # The header that names the seed is not printed under -q.
    if exitstatus:
        terminalreporter.write_line(f"random order: --randomly-seed={config.getoption('randomly_seed')}")
