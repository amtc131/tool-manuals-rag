"""Makes "the tests never call OpenAI" something the suite enforces.

Without this it is a convention: every test passes a fake, and nothing stops
the next one from forgetting. It stopped being only a convention the moment
a .env appeared on the developer's machine, because `cli.main` reads it
through `get_settings()`; a `.env` holding `OPENAI_CHAT_MODEL=...` would have
been enough to make `test_cli.py` spend money on a real call.

Two layers:

- `block_outbound_sockets` makes any attempt to open a network connection
  fail loudly, whatever caused it.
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
    """Make outbound connections raise, for the duration of one test."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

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

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket.socket, "connect_ex", guard_ex)
