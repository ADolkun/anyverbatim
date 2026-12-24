"""Refuse connections and name lookups that leave the machine, and remember them.

Code under test may swallow the refusal, so conftest.py also fails the test from the record. Only this process is
covered: not child processes, and not sockets opened by C libraries such as libcurl.
"""

import ipaddress
import sys

# The audit events that name a peer, and where in their arguments it is.
_PEER = {
    "socket.connect": 1,
    "socket.sendto": 1,
    "socket.sendmsg": 1,
    "socket.getaddrinfo": 0,
    "socket.gethostbyname": 0,
    "socket.gethostbyaddr": 0,
    "socket.getnameinfo": 0,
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
    index = _PEER.get(event)
    if index is None:
        return
    peer = args[index]
    # An internet address is a (host, port, ...) tuple; a Unix socket's is a path, which stays on this machine.
    if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getnameinfo"}:
        if not isinstance(peer, tuple):
            return
        peer = peer[0]
    host = peer.decode("ascii", "replace") if isinstance(peer, bytes) else peer
    if isinstance(host, str) and not _is_local(host):
        blocked.append(host)
        msg = f"a test tried to reach {host}"
        raise NetworkBlockedError(msg)


def install() -> None:
    sys.addaudithook(_refuse)
