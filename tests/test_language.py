"""Tests for picking the language of the refusal message."""

import pytest

from tool_manuals_rag.agent.prompts import refusal_message
from tool_manuals_rag.language import detect_language


@pytest.mark.parametrize(
    "question",
    [
        "how often should I clean the chuck",
        "What is the maximum gap between the tool rest and the wheel?",
        "Can I use chrome hand sockets with the impact wrench?",
        "How long is the warranty and how do I claim it?",
    ],
)
def test_english_questions_are_detected(question: str) -> None:
    assert detect_language(question) == "en"


@pytest.mark.parametrize(
    "question",
    [
        "¿Cada cuántas horas hay que engrasar el yunque?",
        "¿A qué temperatura no debo cargar la batería del taladro?",
        "¿Cuándo debo reemplazar la muela del esmeril?",
        "¿Cuánto cuesta un repuesto del portabrocas y dónde lo compro?",
    ],
)
def test_spanish_questions_are_detected(question: str) -> None:
    assert detect_language(question) == "es"


def test_shared_technical_words_do_not_decide_it() -> None:
    """"torque" and "chuck" appear in both languages; function words do not."""
    assert detect_language("torque chuck 62 Nm") == "en"
    assert detect_language("¿cuál es el torque del chuck?") == "es"


@pytest.mark.parametrize("text", ["", "62", "!!!", "Nm"])
def test_text_with_no_function_words_falls_back_to_english(text: str) -> None:
    """English is the manuals' own language, so it is the safe default."""
    assert detect_language(text) == "en"


def test_the_refusal_is_written_in_each_language() -> None:
    assert "could not find" in refusal_message("en")
    assert "No encontré" in refusal_message("es")


def test_the_two_refusals_differ() -> None:
    assert refusal_message("en") != refusal_message("es")
