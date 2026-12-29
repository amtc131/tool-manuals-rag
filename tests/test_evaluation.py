"""Tests for the retrieval scorer, and for the question set itself."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.evaluation import (
    EvalQuestion,
    RetrievalReport,
    RetrievalResult,
    load_questions,
    report_as_json,
    run_retrieval_report,
)
from tool_manuals_rag.rag.retriever import RetrievedChunk
from tests.rag_support import build_retriever

QUESTIONS_FILE = Path("data/eval/questions.json")


def _hit(source: str, location: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(source=source, location=location, ordinal=0, text="text"),
        score=score,
    )


def _question(**overrides: object) -> EvalQuestion:
    base: dict[str, object] = {
        "id": "q",
        "language": "en",
        "question": "a question",
        "answerable": True,
        "expected_source": "drill.md",
        "expected_location_contains": "Maintenance",
    }
    base.update(overrides)
    return EvalQuestion.model_validate(base)


# -- scoring one question ------------------------------------------------


def test_the_expected_section_at_rank_one_passes() -> None:
    result = RetrievalResult(
        question=_question(),
        retrieved=[_hit("drill.md", "Drill > Maintenance", 0.5)],
    )

    assert result.passed
    assert result.file_found_at == 1
    assert result.section_found_at == 1
    assert result.failure is None


def test_the_expected_section_further_down_still_passes_but_is_ranked() -> None:
    """recall@1 is reported separately, so rank is worth keeping."""
    result = RetrievalResult(
        question=_question(),
        retrieved=[
            _hit("grinder.md", "Grinder > Safety", 0.6),
            _hit("drill.md", "Drill > Maintenance", 0.4),
        ],
    )

    assert result.passed
    assert result.file_found_at == 2
    assert result.section_found_at == 2


def test_the_right_file_but_the_wrong_section_is_reported_as_both() -> None:
    """The case that matters: the manual is reachable, the ranking is not.

    This is what "how often should I clean the chuck" actually does with
    the fake embeddings. Reported as one number it looks like a total miss;
    the two numbers say the manual came back first and the section second.
    """
    result = RetrievalResult(
        question=_question(),
        retrieved=[
            _hit("drill.md", "Drill > Safety", 0.5),
            _hit("drill.md", "Drill > Maintenance", 0.4),
        ],
    )

    assert result.file_found_at == 1  # right manual, straight away
    assert result.section_found_at == 2  # right section, one place down
    assert result.passed  # the section did come back


def test_the_right_file_without_the_section_at_all_fails() -> None:
    """A citation has to point at the part that holds the answer."""
    result = RetrievalResult(
        question=_question(),
        retrieved=[_hit("drill.md", "Drill > Specifications", 0.5)],
    )

    assert not result.passed
    assert result.found_the_file
    assert not result.found_the_section
    assert result.file_found_at == 1
    assert result.section_found_at is None
    failure = result.failure or ""
    assert "right manual at rank 1, wrong section" in failure
    assert "wanted drill.md (Maintenance)" in failure


def test_the_same_heading_in_another_manual_is_not_the_answer() -> None:
    """Every manual has a Maintenance section; only one holds the answer."""
    result = RetrievalResult(
        question=_question(),
        retrieved=[_hit("grinder.md", "Grinder > Maintenance", 0.5)],
    )

    assert not result.passed
    assert result.file_found_at is None
    assert result.section_found_at is None


def test_a_question_naming_no_section_only_needs_the_manual() -> None:
    result = RetrievalResult(
        question=_question(expected_location_contains=None),
        retrieved=[_hit("drill.md", "Drill > Anything", 0.5)],
    )

    assert result.passed
    assert result.file_found_at == 1
    assert result.section_found_at == 1


def test_retrieving_nothing_for_an_answerable_question_fails() -> None:
    result = RetrievalResult(question=_question(), retrieved=[])

    assert not result.passed
    assert not result.found_the_file
    assert "retrieved nothing at all" in (result.failure or "")


def test_an_unanswerable_question_passes_only_when_nothing_is_returned() -> None:
    """Scored inverted: silence is the correct outcome."""
    unanswerable = _question(
        answerable=False, expected_source=None, expected_location_contains=None
    )

    assert RetrievalResult(question=unanswerable, retrieved=[]).passed

    noisy = RetrievalResult(
        question=unanswerable,
        retrieved=[_hit("drill.md", "Drill > Specifications", 0.44)],
    )
    assert not noisy.passed
    assert "should have retrieved nothing" in (noisy.failure or "")


# -- the report ----------------------------------------------------------


def test_recall_counts_only_answerable_questions() -> None:
    report = RetrievalReport(
        results=[
            RetrievalResult(
                question=_question(id="a"),
                retrieved=[_hit("drill.md", "Drill > Maintenance", 0.5)],
            ),
            RetrievalResult(
                question=_question(id="b"),
                retrieved=[
                    _hit("grinder.md", "Grinder > Safety", 0.6),
                    _hit("drill.md", "Drill > Maintenance", 0.4),
                ],
            ),
            RetrievalResult(
                question=_question(
                    id="c",
                    answerable=False,
                    expected_source=None,
                    expected_location_contains=None,
                ),
                retrieved=[],
            ),
        ]
    )

    assert len(report.answerable) == 2
    assert len(report.unanswerable) == 1
    assert report.section_recall_at_1 == 0.5  # one of the two is rank 1
    assert report.file_recall_at_1 == 0.5
    assert report.passed_count == 3
    assert report.refusals_correct == 1


def test_the_json_report_lists_every_result_and_its_failure() -> None:
    report = RetrievalReport(
        results=[RetrievalResult(question=_question(id="a"), retrieved=[])]
    )

    payload = json.loads(report_as_json(report, "fake-hashing-bow-256"))

    assert payload["embedding_model"] == "fake-hashing-bow-256"
    assert payload["passed"] == 0
    assert payload["results"][0]["failure"]


@pytest.mark.anyio
async def test_the_report_runs_against_a_real_retriever() -> None:
    questions = [
        _question(id="chuck", question="how often do I clean the chuck"),
        _question(
            id="bread",
            question="how do I bake sourdough bread at home",
            answerable=False,
            expected_source=None,
            expected_location_contains=None,
        ),
    ]

    report = await run_retrieval_report(await build_retriever(), questions)

    assert report.passed_count == 2
    assert report.failures == []


# -- the question set shipped with the project ---------------------------


# The rest of what the question file has to satisfy - that every named
# manual and section exists, that every expected datum is really in that
# section, that the two sets are disjoint and that each holds both
# languages and an unanswerable question - is in tests/test_question_set.py,
# which checks the questions against the manuals themselves.
#
# Nothing here asserts a total. The set grows: a reserved question becomes
# a tuning question once its result has been seen, and new reserved ones
# are written to replace it. A test pinned to 16 questions fails on the
# next honest addition, which teaches people to edit the test.


def test_the_question_set_parses() -> None:
    """Pydantic validates it, so a malformed file fails here and not
    halfway through a paid run."""
    questions = load_questions(QUESTIONS_FILE)

    assert len(questions) >= 16
    assert load_questions(QUESTIONS_FILE, held_out=False)
    assert load_questions(QUESTIONS_FILE, held_out=True)


def test_a_question_in_an_unsupported_language_is_rejected(
    tmp_path: Path,
) -> None:
    """The application can only answer in two languages, so a third one in
    the question file is a mistake, not a feature. Caught at load time: a
    language nothing can satisfy would otherwise score every answer to that
    question as the wrong language, which reads as a model failure.
    """
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            {
                "description": "a question in a language the app cannot answer",
                "questions": [
                    {
                        "id": "q",
                        "language": "fr",
                        "question": "À quelle fréquence nettoyer le mandrin ?",
                        "answerable": True,
                        "held_out": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError) as raised:
        load_questions(path)

    # Rejected for the language, not for some other defect in the fixture.
    assert "language" in str(raised.value)


def test_the_tuning_set_has_the_required_mix() -> None:
    """Spanish questions, unanswerable ones, and the named example."""
    questions = load_questions(QUESTIONS_FILE, held_out=False)

    assert sum(1 for q in questions if q.language == "es") >= 3
    assert sum(1 for q in questions if not q.answerable) >= 2
    assert any(
        q.question == "how often should I clean the chuck" for q in questions
    )
