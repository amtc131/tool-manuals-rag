"""Makes "the tests never call OpenAI" something the suite enforces.

Without this it is a convention: every test passes a fake, and nothing stops
the next one from forgetting. It stopped being only a convention the moment
a .env appeared on the developer's machine, because `cli.main` reads it
through `get_settings()`; a `.env` holding `OPENAI_CHAT_MODEL=...` would have
been enough to make `test_cli.py` spend money on a real call.

Two layers:

- `install` makes any attempt to open a network connection, or to look up
  a name, fail loudly, whatever caused it. Resolution is guarded as well as
  connection: it happens first, so a guard on `connect` alone leaves the
  suite dependent on the machine it runs on - with no DNS it fails with
  `socket.gaierror` instead of the guard's own error, and with DNS it sends
  a real query to a real name server before anything stops it. Both
  resolvers are covered: `getaddrinfo`, which everything in this stack
  uses, and the legacy `gethostbyname`, which resolves on its own.
- `safe_settings_environment` sets the two switches that decide whether the
  application reaches the network, so a local `.env` cannot turn them on.
  Environment variables win over `.env` in pydantic-settings, which is what
  makes this work.

The second alone would not be enough: it fixes the known door, not the
unknown one. The first alone would turn a silent charge into a crash rather
than into correct behaviour. Together, the suite is both deterministic and
incapable of paying for a mistake.
"""

import socket
from typing import Any, NoReturn

#: Loopback is allowed: nothing of ours uses it, but a debugger might.
_ALLOWED_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class NetworkCallInTests(RuntimeError):
    """A test tried to open a network connection."""


def _address_host(address: Any) -> str:
    """The host part of whatever a socket was asked to connect to."""
    if isinstance(address, tuple) and address:
        return str(address[0])
    return str(address)


def install(monkeypatch: Any) -> None:
    """Make outbound connections and name lookups raise, for one test."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname

    def guard(self: socket.socket, address: Any) -> NoReturn | Any:
        if _address_host(address) in _ALLOWED_HOSTS:
            return real_connect(self, address)
        raise NetworkCallInTests(
            f"A test tried to connect to {_address_host(address)!r}. "
            "The suite runs offline: pass a fake model or fake embeddings. "
            "If this is the OpenAI SDK, something read a real model id from "
            "the environment or from .env."
        )

    def guard_ex(self: socket.socket, address: Any) -> Any:
        if _address_host(address) in _ALLOWED_HOSTS:
            return real_connect_ex(self, address)
        raise NetworkCallInTests(
            f"A test tried to connect to {_address_host(address)!r}."
        )

    def _refuse_lookup(host: Any) -> NoReturn:
        raise NetworkCallInTests(
            f"A test tried to look up {str(host)!r}. The suite runs offline "
            "and does not resolve names: pass a fake model or fake "
            "embeddings. If this is the OpenAI SDK, something read a real "
            "model id from the environment or from .env."
        )

    def guard_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if str(host) in _ALLOWED_HOSTS:
            return real_getaddrinfo(host, *args, **kwargs)
        _refuse_lookup(host)

    def guard_gethostbyname(host: Any) -> Any:
        """The legacy resolver does not go through getaddrinfo.

        Nothing in this stack calls it - httpx and anyio use getaddrinfo -
        but it is a C function that resolves on its own, so without this a
        single line would walk straight past the guard, and a guard that
        can be walked past is worth less than its reassurance.
        """
        if str(host) in _ALLOWED_HOSTS:
            return real_gethostbyname(host)
        _refuse_lookup(host)

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard_ex)
    # Patched on the module, which is what socket.create_connection,
    # gethostbyname and every HTTP client in the stack go through.
    monkeypatch.setattr(socket, "getaddrinfo", guard_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", guard_gethostbyname)
