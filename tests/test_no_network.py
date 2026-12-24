import contextlib
import socket
import urllib.request

import no_network
import pytest


def _send_datagram() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.sendto(b"x", ("192.0.2.1", 9))


@pytest.mark.parametrize(
    "attempt",
    [
        lambda: socket.create_connection(("192.0.2.1", 443), timeout=1),
        lambda: socket.getaddrinfo("192.0.2.1", 443),
        lambda: socket.gethostbyname("192.0.2.1"),
        _send_datagram,
        lambda: urllib.request.urlopen("http://192.0.2.1/", timeout=1),
    ],
    ids=["connect", "lookup", "gethostbyname", "datagram", "urllib"],
)
def test_reaching_another_host_is_refused_by_name_and_remembered(attempt: object) -> None:
    assert callable(attempt)
    with contextlib.suppress(Exception):
        attempt()
    assert no_network.blocked == ["192.0.2.1"]
    no_network.blocked.clear()


def test_loopback_stays_open() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1]), timeout=5).close()
    assert not no_network.blocked
