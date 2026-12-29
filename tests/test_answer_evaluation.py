"""The answer metric itself: does it score an answer the way a reader would?

Everything here runs on fakes, so none of it calls OpenAI. What is under
test is the checker, not the model: given an answer, does it reach the same
verdict a person reading that answer would reach? If the checker is wrong,
every number in the README is wrong, and the mistake is invisible because it
looks like a measurement.
"""

import json
from pathlib import Path
from typing import Sequence

import pytest

from tool_manuals_rag.rag.answer_evaluation import (
    AnswerReport,
    AnswerResult,
    answers_as_json,
    answers_as_markdown,
    normalise,
    run_answer_report,
    states_fact,
)
from tool_manuals_rag.errors import TruncatedAnswerError
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.evaluation import EvalQuestion, load_questions
from tool_manuals_rag.services.chat_model import Message
from tool_manuals_rag.services.chat_service import Answer, ChatService
from tests.fakes import ScriptedChatModel
from tests.rag_support import build_retriever

QUESTIONS_FILE = Path("data/eval/questions.json")


def question(**overrides: object) -> EvalQuestion:
    """An answerable question, with the fields a test cares about changed."""
    fields: dict[str, object] = {
        "id": "q",
        "language": "en",
        "question": "how often should I clean the chuck",
        "answerable": True,
        "expected_source": "drill.md",
        "expected_location_contains": "Maintenance",
        "expected_answer_contains": ["50 hours"],
    }
    fields.update(overrides)
    return EvalQuestion.model_validate(fields)


def answered(text: str, *citations: Chunk) -> Answer:
    return Answer(text=text, citations=list(citations), grounded=True)


def refused(text: str = "I could not find that in the manuals.") -> Answer:
    return Answer(text=text, citations=[], grounded=False)


MAINTENANCE = Chunk(
    source="drill.md", location="Drill > Maintenance", ordinal=0, text="..."
)
SAFETY = Chunk(source="drill.md", location="Drill > Safety", ordinal=1, text="...")
GRINDER = Chunk(
    source="grinder.md", location="Grinder > Maintenance", ordinal=0, text="..."
)


# -- matching one fact ---------------------------------------------------


def test_a_fact_is_found_whatever_the_case_and_spacing() -> None:
    assert states_fact("Clean it every  50   HOURS of use. [1]", ["50 hours"])


def test_a_number_is_not_found_inside_a_bigger_number() -> None:
    """The reason the match is bounded rather than a plain substring.

    "Do not charge above 40 degrees" must not count as having stated 0.
    """
    assert not states_fact("Do not charge the pack above 40 degrees.", ["0"])
    assert states_fact("Do not charge below 0 degrees.", ["0"])


def test_accents_do_not_decide_whether_a_fact_was_stated() -> None:
    """A model writes "dinamometrica" or "dinamométrica" interchangeably."""
    assert states_fact("Usa una llave dinamometrica.", ["dinamométrica"])
    assert states_fact("Usa una llave dinamométrica.", ["dinamometrica"])


def test_any_one_of_the_accepted_spellings_counts() -> None:
    spellings = ["torque wrench", "dinamométrica", "torquímetro"]
    assert states_fact("Termina con un torquímetro calibrado.", spellings)
    assert not states_fact("Usa la llave de impacto y listo.", spellings)


def test_an_inflected_word_is_not_matched_by_its_stem() -> None:
    """The limit of a literal check, recorded rather than hidden.

    "glaze" does not match "glazes", which is why the question file lists
    the inflections. A fact the file did not anticipate reads as a wrong
    answer, so the full answers are saved for a person to check.
    """
    assert not states_fact("The wheel glazes and can burst.", ["glaze"])
    assert states_fact("The wheel glazes and can burst.", ["glaze", "glazes"])


def test_normalise_is_the_same_on_both_sides() -> None:
    assert normalise("  Dinamométrica\tDE  ") == "dinamometrica de"


# -- the four checks on one answer ---------------------------------------


def test_a_good_answer_passes_all_four_checks() -> None:
    result = AnswerResult(
        question=question(),
        answer=answered("Clean the chuck jaws every 50 hours. [1]", MAINTENANCE),
    )
    assert (result.fact_correct, result.citation_correct) == (True, True)
    assert result.refusal_correct and result.language_correct
    assert result.passed
    assert result.failure is None


def test_the_right_datum_with_the_wrong_manual_is_not_a_pass() -> None:
    """A citation is what the reader checks; a wrong one is a wrong answer."""
    result = AnswerResult(
        question=question(),
        answer=answered("Clean the chuck jaws every 50 hours. [1]", GRINDER),
    )
    assert result.fact_correct is True
    assert result.citation_correct is False
    assert not result.passed
    assert "cites grinder.md" in (result.failure or "")


def test_the_right_manual_with_the_wrong_section_is_not_a_citation_hit() -> None:
    result = AnswerResult(
        question=question(),
        answer=answered("Clean the chuck jaws every 50 hours. [1]", SAFETY),
    )
    assert result.citation_correct is False


def test_a_wrong_datum_with_the_right_citation_fails_on_the_datum() -> None:
    result = AnswerResult(
        question=question(),
        answer=answered("Clean the chuck jaws every 20 hours. [1]", MAINTENANCE),
    )
    assert result.fact_correct is False
    assert result.citation_correct is True
    assert "does not state: 50 hours" in (result.failure or "")


def test_every_required_fact_has_to_be_stated() -> None:
    result = AnswerResult(
        question=question(expected_answer_contains=["thermal", "20 minutes"]),
        answer=answered("This is thermal shutdown. [1]", MAINTENANCE),
    )
    assert result.fact_correct is False
    assert result.missing_facts == [("20 minutes",)]


def test_refusing_an_answerable_question_fails_the_refusal_check() -> None:
    result = AnswerResult(question=question(), answer=refused())
    assert result.refusal_correct is False
    assert result.fact_correct is False
    assert "refused a question the manuals do answer" in (result.failure or "")


def test_a_refusal_is_never_credited_with_stating_a_fact() -> None:
    """The English refusal contains "not", which is a fact some questions
    require. Scoring facts on refusals would count a refusal as a correct
    answer to "can I use the drill as a mixer"."""
    result = AnswerResult(
        question=question(expected_answer_contains=[["no", "not", "never"]]),
        answer=refused("I could not find that in the manuals."),
    )
    assert result.fact_correct is False


def test_refusing_an_unanswerable_question_passes() -> None:
    result = AnswerResult(
        question=question(
            answerable=False,
            expected_source=None,
            expected_location_contains=None,
            expected_answer_contains=[],
        ),
        answer=refused(),
    )
    assert result.refusal_correct
    assert result.passed


def test_an_unanswerable_question_has_no_datum_and_no_citation_to_check() -> None:
    """Scored as n/a, not as correct: a question never tested on a datum
    must not add to the datum score."""
    result = AnswerResult(
        question=question(
            answerable=False,
            expected_source=None,
            expected_location_contains=None,
            expected_answer_contains=[],
        ),
        answer=refused(),
    )
    assert result.fact_correct is None
    assert result.citation_correct is None


def test_answering_an_unanswerable_question_fails() -> None:
    result = AnswerResult(
        question=question(
            answerable=False,
            expected_source=None,
            expected_location_contains=None,
            expected_answer_contains=[],
        ),
        answer=answered("The warranty lasts two years. [1]", MAINTENANCE),
    )
    assert result.refusal_correct is False
    assert "answered a question the manuals do not cover" in (result.failure or "")


def test_the_wrong_language_fails_even_when_everything_else_is_right() -> None:
    """The requirement is to answer in the language of the question, so a
    correct answer in the wrong language is still a failure."""
    result = AnswerResult(
        question=question(
            language="es",
            question="¿Cada cuántas horas limpio el portabrocas?",
        ),
        answer=answered(
            "The manual says to clean the chuck jaws every 50 hours. [1]",
            MAINTENANCE,
        ),
    )
    assert result.fact_correct is True
    assert result.citation_correct is True
    assert result.language_correct is False
    assert not result.passed
    assert "answered in en, question is in es" in (result.failure or "")


@pytest.mark.parametrize(
    "text", ["10 horas. [1]", "Rosca izquierda. [1]", "450 Nm [1]"]
)
def test_an_answer_with_nothing_to_count_is_not_a_language_failure(
    text: str,
) -> None:
    """The evaluation and the application must read an answer the same way.

    Scoring these as the wrong language would report a measurement failure
    as a model failure, which is the worst kind of wrong number: it looks
    like a result.
    """
    result = AnswerResult(
        question=question(
            language="es",
            question="¿Cada cuántas horas limpio el portabrocas?",
            expected_answer_contains=["10"],
        ),
        answer=answered(text, MAINTENANCE),
    )
    assert result.answered_in is None
    assert result.language_correct is True


def test_an_answer_in_another_script_is_still_a_language_failure() -> None:
    result = AnswerResult(
        question=question(),
        answer=answered("এটি থার্মাল শাটডাউন। [1]", MAINTENANCE),
    )
    assert result.answered_in == "other"
    assert result.language_correct is False
    assert "answered in other" in (result.failure or "")


def test_a_failed_call_is_recorded_and_not_counted_as_a_refusal() -> None:
    """A run that loses a call must not look like a run that refused."""
    result = AnswerResult(
        question=question(), answer=None, error="The model did not answer in time."
    )
    assert not result.refused
    assert not result.passed
    assert result.failure == "the call failed: The model did not answer in time."


# -- the report ----------------------------------------------------------


def _report() -> AnswerReport:
    return AnswerReport(
        results=[
            AnswerResult(
                question=question(id="good"),
                answer=answered("Every 50 hours. [1]", MAINTENANCE),
            ),
            AnswerResult(
                question=question(id="wrong-datum"),
                answer=answered("Every 20 hours. [1]", MAINTENANCE),
            ),
            AnswerResult(
                question=question(id="wrongly-refused"), answer=refused()
            ),
            AnswerResult(
                question=question(
                    id="refused-right",
                    answerable=False,
                    expected_source=None,
                    expected_location_contains=None,
                    expected_answer_contains=[],
                ),
                answer=refused(),
            ),
        ]
    )


def test_each_number_has_its_own_denominator() -> None:
    report = _report()
    assert len(report.answerable) == 3
    assert len(report.unanswerable) == 1
    assert report.facts_correct == 1
    assert report.citations_correct == 2
    assert report.wrongly_refused == 1
    assert report.refusals_correct == 1
    assert report.language_correct == 4
    assert report.passed_count == 2


def test_model_calls_excludes_the_answers_the_floor_refused() -> None:
    """The cost check: a refusal with no citations bought no completion."""
    assert _report().model_calls == 2


def test_the_json_holds_the_whole_answer_and_the_settings() -> None:
    payload = json.loads(
        answers_as_json(
            _report(),
            chat_model="test-model",
            embedding_model="fake-hashing-bow-256",
            min_score=0.36,
        )
    )
    assert payload["min_score"] == 0.36
    assert payload["chat_model"] == "test-model"
    assert [r["id"] for r in payload["results"]] == [
        "good",
        "wrong-datum",
        "wrongly-refused",
        "refused-right",
    ]
    first = payload["results"][0]
    assert first["answer"] == "Every 50 hours. [1]"
    assert first["citations"] == [
        {"source": "drill.md", "location": "Drill > Maintenance"}
    ]
    # Three-valued checks survive the round trip as null, not as false.
    assert payload["results"][3]["fact_correct"] is None


def test_the_markdown_contains_every_answer_in_full() -> None:
    text = answers_as_markdown(
        _report(),
        chat_model="test-model",
        embedding_model="fake-hashing-bow-256",
        min_score=0.36,
    )
    assert "Every 50 hours. [1]" in text
    assert "Every 20 hours. [1]" in text
    assert "**Failed:** does not state: 50 hours" in text


# -- end to end, on the project's own fake model --------------------------


@pytest.mark.anyio
async def test_the_report_runs_the_whole_service() -> None:
    """The fake model quotes excerpt 1, so the maintenance question is
    answered correctly and the bread question is refused by the floor."""
    service = ChatService(
        model=ScriptedChatModel(
            "Clean the chuck jaws every 50 hours of use. [1]"
        ),
        retriever=await build_retriever(),
        timeout_seconds=5.0,
        total_timeout_seconds=30.0,
        max_attempts=1,
        retry_backoff_seconds=0.0,
    )
    questions = [
        question(id="chuck"),
        question(
            id="unanswerable",
            question="how do I bake sourdough bread at home",
            answerable=False,
            expected_source=None,
            expected_location_contains=None,
            expected_answer_contains=[],
        ),
    ]

    report = await run_answer_report(service, questions)

    assert [r.passed for r in report.results] == [True, True]
    assert report.model_calls == 1


@pytest.mark.anyio
async def test_one_failed_question_does_not_lose_the_others() -> None:
    """A paid run must keep the answers it already bought."""
    service = ChatService(
        model=ScriptedChatModel("no citation here at all"),
        retriever=await build_retriever(),
        timeout_seconds=5.0,
        total_timeout_seconds=30.0,
        max_attempts=1,
        retry_backoff_seconds=0.0,
    )
    report = await run_answer_report(service, [question(), question(id="second")])
    assert len(report.results) == 2


# -- the question file itself --------------------------------------------


def test_every_answerable_question_names_the_datum_it_expects() -> None:
    """Without this the answer score silently measures nothing: a question
    with no required fact passes the datum check whatever it answers."""
    for item in load_questions(QUESTIONS_FILE):
        if item.answerable:
            assert item.required_facts, item.id
        else:
            assert not item.required_facts, item.id


def test_the_datum_of_every_spanish_question_can_be_stated_in_spanish() -> None:
    """The trap this guards against: the manuals are in English, so an
    expected datum copied out of the manual ("torque wrench") can be
    impossible to state in a correct Spanish answer, and the metric then
    reports a failure that is its own."""
    english_only = {"torque wrench", "left-hand", "left hand", "impact socket"}
    for item in load_questions(QUESTIONS_FILE):
        if item.language != "es":
            continue
        for fact in item.required_facts:
            assert any(
                spelling.lower() not in english_only for spelling in fact
            ), (item.id, fact)


# -- truncation is its own outcome ---------------------------------------


def test_a_truncated_answer_is_not_scored_as_a_wrong_datum() -> None:
    """The cap is the operator's setting, not the model's mistake."""
    result = AnswerResult(
        question=question(),
        answer=None,
        error="The answer was cut off at the 600-token output limit.",
        truncated=True,
    )
    assert result.fact_correct is None
    assert result.citation_correct is None
    assert result.language_correct is None
    assert not result.passed
    assert (result.failure or "").startswith("truncated:")


def test_truncated_answers_are_counted_and_kept_out_of_the_denominators() -> None:
    report = AnswerReport(
        results=[
            AnswerResult(
                question=question(id="good"),
                answer=answered("Every 50 hours. [1]", MAINTENANCE),
            ),
            AnswerResult(
                question=question(id="cut-off"),
                answer=None,
                error="cut off",
                truncated=True,
            ),
        ]
    )
    assert report.truncated == 1
    assert len(report.scored) == 1
    assert report.facts_correct == 1
    # The billed call still counts: a truncated answer was paid for.
    assert report.model_calls == 2
    assert report.language_correct == 1


@pytest.mark.anyio
async def test_a_truncated_call_does_not_stop_the_run() -> None:
    """A run that loses one answer to the output cap keeps the rest."""

    class TruncatingChatModel:
        @property
        def model_id(self) -> str:
            return "test-truncating"

        async def complete(self, messages: Sequence[Message], /) -> str:
            raise TruncatedAnswerError("cut off at the limit")

    service = ChatService(
        model=TruncatingChatModel(),
        retriever=await build_retriever(),
        timeout_seconds=5.0,
        total_timeout_seconds=30.0,
        max_attempts=3,
        retry_backoff_seconds=0.0,
    )

    report = await run_answer_report(service, [question(), question(id="second")])

    assert report.truncated == 2
    assert report.scored == []
    assert [r.failure for r in report.results] == [
        "truncated: cut off at the limit",
        "truncated: cut off at the limit",
    ]
