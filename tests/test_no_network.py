import socket
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import no_network
import pytest

pytest_plugins = ["pytester"]

_ADDRESS = ("192.0.2.1", 9)


def _udp(send: Callable[[socket.socket], object]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        send(udp)


def _tcp(connect: Callable[[socket.socket], object]) -> None:
    with socket.socket() as tcp:
        connect(tcp)


@pytest.mark.parametrize(
    ("attempt", "host"),
    [
        (lambda: _tcp(lambda tcp: tcp.connect(_ADDRESS)), "192.0.2.1"),
        (lambda: _tcp(lambda tcp: tcp.connect_ex(_ADDRESS)), "192.0.2.1"),
        (lambda: _udp(lambda udp: udp.sendto(b"x", _ADDRESS)), "192.0.2.1"),
        (lambda: _udp(lambda udp: udp.sendmsg([b"x"], [], 0, _ADDRESS)), "192.0.2.1"),
        (lambda: socket.getnameinfo(_ADDRESS, 0), "192.0.2.1"),
        (lambda: socket.getaddrinfo("example.invalid", 443), "example.invalid"),
        (lambda: socket.getaddrinfo(b"example.invalid", 443), "example.invalid"),
        (lambda: socket.gethostbyname("example.invalid"), "example.invalid"),
        (lambda: socket.gethostbyaddr("192.0.2.1"), "192.0.2.1"),
        (lambda: socket.create_connection(("2001:db8::1", 443), timeout=1), "2001:db8::1"),
    ],
    ids=[
        "connect",
        "connect_ex",
        "sendto",
        "sendmsg",
        "getnameinfo",
        "lookup",
        "bytes",
        "gethostbyname",
        "gethostbyaddr",
        "ipv6",
    ],
)
def test_reaching_another_host_is_refused_by_name_and_remembered(attempt: Callable[[], object], host: str) -> None:
    with pytest.raises(no_network.NetworkBlockedError, match=host):
        attempt()
    assert no_network.blocked == [host]
    no_network.blocked.clear()


@pytest.mark.parametrize("url", ["http://example.invalid/x", "https://example.invalid/x"])
def test_the_proxy_refuses_and_remembers_what_urllib_sends_it(url: str) -> None:
    with pytest.raises(urllib.error.URLError, match="403") as refused:
        urllib.request.urlopen(url, timeout=5)  # noqa: S310 -- fixed http and https URLs
    # Plain http answers with the proxy's response, which stays open until closed.
    if isinstance(refused.value, urllib.error.HTTPError):
        refused.value.close()
    assert no_network.blocked == ["example.invalid"]
    no_network.blocked.clear()


def test_a_child_process_is_refused_and_remembered() -> None:
    code = "import urllib.request; urllib.request.urlopen('http://example.invalid/', timeout=5)"
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert "403" in child.stderr
    assert no_network.blocked == ["example.invalid"]
    no_network.blocked.clear()


def test_loopback_and_unix_sockets_stay_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1]), timeout=5).close()
    socket.getaddrinfo("::1", 80)
    # A relative name: a Unix socket's path has a length limit that temporary directories pass.
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind("s")
        server.listen()
        client.connect("s")
    assert not no_network.blocked


SWALLOWED = """
import contextlib, socket

def test_swallows():
    with contextlib.suppress(Exception):
        socket.create_connection(("192.0.2.1", 9), timeout=1)

def test_innocent():
    pass
"""
IN_A_WIDER_TEARDOWN = """
import contextlib, socket, pytest

@pytest.fixture(scope="module")
def farewell():
    yield
    with contextlib.suppress(Exception):
        socket.create_connection(("192.0.2.1", 9), timeout=1)

def test_uses_it(farewell):
    pass

def test_innocent():
    pass
"""
AT_IMPORT = """
import contextlib, socket

with contextlib.suppress(Exception):
    socket.create_connection(("192.0.2.1", 9), timeout=1)

def test_innocent():
    pass
"""


# Where each report lands pins which of the guard's checks caught it; a wider teardown lands on the module's last test.
@pytest.mark.parametrize(
    ("planted", "blamed"),
    [
        (SWALLOWED, "ERROR *::test_swallows - *"),
        (IN_A_WIDER_TEARDOWN, "ERROR *::test_innocent - *"),
        (AT_IMPORT, "while importing test_a_swallowed_refusal_*"),
    ],
    ids=["test", "teardown", "import"],
)
@pytest.mark.parametrize("workers", [[], ["-n", "1"]], ids=["serial", "xdist"])
def test_a_swallowed_refusal_still_fails_the_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, planted: str, blamed: str, workers: list[str]
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    pytester.makeconftest("from no_network import offline, offline_to_the_end, pytest_make_collect_report\n")
    pytester.makepyfile(planted)
    result = pytester.runpytest_subprocess("-p", "no:randomly", "-rE", *workers)
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*tried to reach 192.0.2.1*"])
    result.stdout.fnmatch_lines([blamed])


def test_the_suite_has_the_guard_on(request: pytest.FixtureRequest) -> None:
    # The tests above build their own conftest; this pins that the real one still imports each part.
    assert {"offline", "offline_to_the_end"} <= set(request.fixturenames)
    plugins = request.config.pluginmanager.get_plugins()
    assert any(
        getattr(plugin, "pytest_make_collect_report", None) is no_network.pytest_make_collect_report
        for plugin in plugins
    )
