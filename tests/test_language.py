"""Tests for picking the language of the refusal message."""

import pytest

from tool_manuals_rag.agent.prompts import refusal_message
from tool_manuals_rag.language import (
    detect_language,
    is_wrong_language,
    written_in,
)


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


# -- another alphabet is not English --------------------------------------

#: Two answers gpt-5.6-luna actually returned to questions asked in English,
#: kept verbatim. Both were recorded as correct English answers by the
#: version of this module that only counted Latin function words, because
#: neither contains any, and the fall back was English.
BENGALI_ANSWER = "এটি থার্মাল শাটডাউন, ব্যাটারি খালি নয়। [1]"
ARABIC_ANSWER = (
    "لا، ليس آمنًا طحن الألمنيوم على العجلة الرمادية؛ فالمعدن اللين يسد "
    "مسامها وقد تتشقق أو تنفجر بسبب الحرارة الناتجة. [1]"
)


@pytest.mark.parametrize(
    ("answer", "script"),
    [(BENGALI_ANSWER, "bengali"), (ARABIC_ANSWER, "arabic")],
)
def test_an_answer_in_another_script_is_not_english(
    answer: str, script: str
) -> None:
    """The bug this guards against, with the exact text that revealed it."""
    assert written_in(answer) == "other", script


def test_a_question_in_another_script_still_gets_an_answer_language() -> None:
    """detect_language never returns None: something has to be replied even
    to a question this heuristic cannot read."""
    assert detect_language(ARABIC_ANSWER) == "en"


def test_a_citation_marker_does_not_make_a_foreign_answer_latin() -> None:
    """The [1] is punctuation and a digit, neither of which is a letter, so
    it cannot tip the count."""
    assert written_in("থার্মাল [1] [2] [3]") == "other"


def test_latin_text_is_still_read_as_one_of_the_two() -> None:
    assert written_in("Clean the chuck jaws every 50 hours of use. [1]") == "en"
    assert written_in("Limpia las mordazas cada 50 horas de uso. [1]") == "es"


def test_an_accented_latin_answer_counts_as_latin() -> None:
    """Spanish is mostly accented at the worst of times; the script test
    must not throw it out."""
    assert written_in("Según el manual, cada 100 horas. [1]") == "es"


# -- not knowing is not the same as English -------------------------------

#: Answers as short as the data the manuals hold: a number and a unit, with
#: no function word either way. All three were written for questions asked
#: in Spanish, and none of them is evidence of any language.
NOTHING_TO_COUNT = ["10 horas. [1]", "Rosca izquierda. [1]", "450 Nm [1]"]


@pytest.mark.parametrize("answer", NOTHING_TO_COUNT)
def test_an_answer_with_nothing_to_count_is_unknown(answer: str) -> None:
    """None, not "en". Falling back to English here is what made a correct
    Spanish answer look like an answer in the wrong language."""
    assert written_in(answer) is None


@pytest.mark.parametrize("answer", NOTHING_TO_COUNT)
def test_unknown_is_not_the_wrong_language(answer: str) -> None:
    """In either direction: there is no evidence to contradict."""
    assert not is_wrong_language(answer, "es")
    assert not is_wrong_language(answer, "en")


def test_clear_evidence_of_the_other_language_is_wrong() -> None:
    assert is_wrong_language("Limpia las mordazas cada 50 horas. [1]", "en")
    assert is_wrong_language("Clean the chuck jaws every 50 hours. [1]", "es")


def test_the_expected_language_is_never_wrong() -> None:
    assert not is_wrong_language("Clean the chuck jaws every hour. [1]", "en")
    assert not is_wrong_language("Limpia las mordazas cada hora. [1]", "es")


@pytest.mark.parametrize("expected", ["en", "es"])
def test_another_script_is_wrong_whatever_was_asked(expected: str) -> None:
    """The reason the unknown case cannot simply be "do not check": a script
    this heuristic cannot read is positive evidence, not missing evidence."""
    assert is_wrong_language(BENGALI_ANSWER, expected)  # type: ignore[arg-type]
    assert is_wrong_language(ARABIC_ANSWER, expected)  # type: ignore[arg-type]
