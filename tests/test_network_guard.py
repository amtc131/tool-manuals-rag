"""Tests for the guard that keeps the suite offline.

A guard nobody tests is a guard that may already have stopped working. The
whole point of it is to fail when something reaches for the network, so the
only convincing test is one that reaches for the network on purpose.
"""

import socket

import pytest

from tool_manuals_rag.composition import build_chat_model, build_embeddings
from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.rag.embeddings import FakeEmbeddings
from tool_manuals_rag.services.fake_chat_model import FakeChatModel
from tests.network_guard import NetworkCallInTests


def test_an_outbound_connection_is_refused() -> None:
    """The real check: a plain socket to a real host must not open."""
    with pytest.raises(NetworkCallInTests):
        socket.create_connection(("api.openai.com", 443), timeout=1)


def test_the_error_names_the_host_it_stopped() -> None:
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkCallInTests, match="api.openai.com"):
            connection.connect(("api.openai.com", 443))
    finally:
        connection.close()


def test_connect_ex_is_guarded_too() -> None:
    """connect_ex returns an error code instead of raising, so a library
    using it would have slipped past a guard on connect alone."""
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkCallInTests):
            connection.connect_ex(("api.openai.com", 443))
    finally:
        connection.close()


def test_a_name_lookup_is_refused() -> None:
    """Resolution comes before connection, so a guard on connect alone is
    not enough: on a machine with no DNS the suite would fail with
    socket.gaierror, and on a machine with DNS it would quietly make a
    lookup to a real name server before being stopped. Either way the
    suite's behaviour depends on the network it is running on.
    """
    with pytest.raises(NetworkCallInTests):
        socket.getaddrinfo("api.openai.com", 443)


def test_the_lookup_error_names_the_host() -> None:
    with pytest.raises(NetworkCallInTests, match="api.openai.com"):
        socket.gethostbyname("api.openai.com")


def test_loopback_still_resolves() -> None:
    """Nothing here needs it, but blocking it would break a debugger and
    any future test that starts a real local server."""
    assert socket.getaddrinfo("127.0.0.1", 8000)
    assert socket.getaddrinfo("localhost", 8000)


# -- the settings half of the guard --------------------------------------


def test_a_local_env_file_cannot_switch_on_the_real_models() -> None:
    """`get_settings()` reads the developer's real .env, and it must not
    matter: the environment variables conftest pins win over the file."""
    settings = get_settings()

    assert settings.embedding_backend == "fake"
    assert not settings.openai_chat_model


def test_the_builders_hand_back_fakes_under_the_guard() -> None:
    """What the CLI tests get when they call `main()`."""
    settings: Settings = get_settings()

    assert isinstance(build_embeddings(settings), FakeEmbeddings)
    assert isinstance(build_chat_model(settings), FakeChatModel)


def test_the_chat_model_is_chosen_independently_of_the_embeddings() -> None:
    """Real embeddings with the fake chat model is a supported combination;
    it is what the retrieval comparison runs on."""
    from tests.settings_support import IsolatedSettings

    settings = IsolatedSettings(
        embedding_backend="openai", openai_chat_model=None, openai_api_key="unused"
    )

    assert isinstance(build_chat_model(settings), FakeChatModel)
