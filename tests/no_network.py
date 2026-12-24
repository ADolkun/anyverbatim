"""Refuse whatever would leave the machine, and fail the test that tried, naming the host.

Two guards, loaded by conftest.py. An audit hook refuses connections and name lookups in the test process. A proxy on
loopback that refuses everything covers child processes and C libraries such as libcurl. Both record the host, so a
swallowed refusal still fails the test.

Not covered: a child or C library that drops or ignores the proxy variables, a thread still running after the last test,
and the lookup Python makes for a host name passed straight to socket.connect or sendto, which happens before the hook
is called. urllib sends an http://[::1] URL to the proxy, which refuses it: serve on 127.0.0.1. (`[::1]` in no_proxy
would break the Anthropic SDK's client.)
"""

import ipaddress
import os
import socketserver
import sys
import threading
from collections.abc import Generator, Iterator
from typing import override
from urllib.parse import urlsplit

import pytest

# The audit events that name a peer: where in their arguments it is, and whether it is a socket address or a host.
_PEER = {
    "socket.connect": (1, True),
    "socket.sendto": (1, True),
    "socket.sendmsg": (1, True),
    "socket.getnameinfo": (0, True),
    "socket.getaddrinfo": (0, False),
    "socket.gethostbyname": (0, False),
    "socket.gethostbyaddr": (0, False),
}

blocked: list[str] = []


class NetworkBlockedError(RuntimeError):
    pass


def _is_local(host: str) -> bool:
    if host in {"", "localhost"}:
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _refuse(event: str, args: tuple[object, ...]) -> None:
    found = _PEER.get(event)
    if found is None:
        return
    index, is_address = found
    peer = args[index]
    if is_address:
        # An internet address is a (host, port, ...) tuple; a Unix socket's is a path, which stays on this machine.
        if not isinstance(peer, tuple):
            return
        peer = peer[0]
    host = peer.decode("ascii", "replace") if isinstance(peer, bytes | bytearray) else peer
    if isinstance(host, str) and not _is_local(host):
        blocked.append(host)
        msg = f"a test tried to reach {host}"
        raise NetworkBlockedError(msg)


class _RefusingProxy(socketserver.StreamRequestHandler):
    @override
    def handle(self) -> None:
        words = self.rfile.readline().decode("latin-1").split()
        if len(words) < 2:
            return
        # `CONNECT host:port` names a bare authority; every other method sends the whole URL.
        host = urlsplit(f"//{words[1]}" if words[0] == "CONNECT" else words[1]).hostname
        if host and not _is_local(host):
            blocked.append(host)
        # Read the headers first: closing with them unread would reset the connection before the reply arrives.
        while self.rfile.readline().strip():
            pass
        self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")


def _install() -> None:
    sys.addaudithook(_refuse)
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _RefusingProxy)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            del os.environ[name]
    proxy = f"http://127.0.0.1:{server.server_address[1]}"
    os.environ.update(http_proxy=proxy, https_proxy=proxy, all_proxy=proxy, no_proxy="localhost,127.0.0.1,::1")


# On import, so that nothing imported after this module can build a URL opener that keeps the machine's own proxies.
_install()


def _complaint() -> str:
    hosts = ", ".join(sorted(set(blocked)))
    blocked.clear()
    return f"the test tried to reach {hosts}" if hosts else ""


@pytest.fixture(autouse=True)
def offline() -> Iterator[None]:
    yield
    if complaint := _complaint():
        pytest.fail(complaint)


@pytest.fixture(autouse=True, scope="session")
def offline_to_the_end() -> Iterator[None]:
    """Catch what a wider fixture's teardown tried, after the last test's own check."""
    yield
    if complaint := _complaint():
        pytest.fail(complaint)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    report = yield
    if complaint := _complaint():
        report.outcome = "failed"
        report.longrepr = f"while importing {collector.nodeid}, {complaint}"
    return report
