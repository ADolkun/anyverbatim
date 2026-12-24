import os
import urllib.request
from collections.abc import Iterator

import no_network
import pytest

from anyverbatim import legacy
from anyverbatim.llm import chatgpt_http

no_network.install()


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail the test that tried to reach another host, also when the code under test swallowed the refusal."""
    # A proxy on this machine would carry a request out through a loopback connection.
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("no_proxy", "*")
    yield
    if hosts := sorted(set(no_network.blocked)):
        no_network.blocked.clear()
        pytest.fail(f"the test tried to reach {', '.join(hosts)}")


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
