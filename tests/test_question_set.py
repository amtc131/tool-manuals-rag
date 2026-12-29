"""The question set checked against the manuals themselves.

A wrong question is the worst kind of bug in an evaluation, because it
looks like a result. If a question names a section the datum is not in, the
citation check fails for ever and the blame lands on the model; if it names
a datum worded differently from the manual, the fact check fails on a
correct answer. Both have happened in this project.

These tests chunk the real manuals with the real chunker and read the real
text. No embeddings, so no API key and no cost: locations and text come
out of the loader, and only the vectors would need a model.

Not checked here: whether retrieval finds the chunk, or whether the model
answers from it. Those are measurements and belong in the eval commands.
This file only asks whether the question is answerable at all from the
manual it names, which must be true before any measurement means anything.
"""

from pathlib import Path

import pytest

from tool_manuals_rag.config import Settings
from tool_manuals_rag.rag.answer_evaluation import states_fact
from tool_manuals_rag.rag.chunking import chunk_sections
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.evaluation import EvalQuestion, load_questions
from tool_manuals_rag.rag.loaders import load_sections

QUESTIONS_FILE = Path("data/eval/questions.json")
MANUALS_DIR = Path("data/manuals")


def _chunks() -> list[Chunk]:
    """Every chunk of every manual, as ingestion would build them."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    chunks: list[Chunk] = []
    for path in sorted(MANUALS_DIR.iterdir()):
        chunks.extend(
            chunk_sections(
                path.name,
                load_sections(path),
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        )
    return chunks


ALL_CHUNKS = _chunks()
ANSWERABLE = [q for q in load_questions(QUESTIONS_FILE) if q.answerable]
UNANSWERABLE = [q for q in load_questions(QUESTIONS_FILE) if not q.answerable]


def _matching(question: EvalQuestion) -> list[Chunk]:
    """The chunks a question says its answer is in."""
    wanted = (question.expected_location_contains or "").lower()
    return [
        chunk
        for chunk in ALL_CHUNKS
        if chunk.source == question.expected_source
        and wanted in chunk.location.lower()
    ]


@pytest.mark.parametrize("question", ANSWERABLE, ids=lambda q: q.id)
def test_the_named_manual_and_section_exist(question: EvalQuestion) -> None:
    """A typo in the location, like "Page 1" for "page 1", would make the
    citation check impossible to pass."""
    assert _matching(question), (
        f"{question.id} names {question.expected_source} "
        f"({question.expected_location_contains}), which no chunk matches"
    )


@pytest.mark.parametrize("question", ANSWERABLE, ids=lambda q: q.id)
def test_the_expected_datum_is_in_the_named_section(
    question: EvalQuestion,
) -> None:
    """The datum must be findable where the question says it is.

    Checked with the same matcher the evaluation uses, so a datum this
    accepts in the manual is a datum it will accept in an answer that
    quotes the manual. A yes/no question is exempt: its datum is the
    verdict ("no", "not", "never"), which is the answer's word and not
    necessarily the manual's.
    """
    text = "\n".join(chunk.text for chunk in _matching(question))
    verdicts = {"no", "not", "never"}

    for fact in question.required_facts:
        if set(spelling.lower() for spelling in fact) & verdicts:
            continue
        assert states_fact(text, fact), (
            f"{question.id} expects {fact}, which is not in "
            f"{question.expected_source} ({question.expected_location_contains})"
        )


@pytest.mark.parametrize("question", UNANSWERABLE, ids=lambda q: q.id)
def test_an_unanswerable_question_names_no_source(
    question: EvalQuestion,
) -> None:
    assert question.expected_source is None
    assert question.expected_location_contains is None
    assert question.required_facts == []


def test_the_two_sets_are_disjoint_and_both_are_populated() -> None:
    """A reserved question that is also a tuning question measures nothing."""
    questions = load_questions(QUESTIONS_FILE)
    tuning = {q.id for q in questions if not q.held_out}
    held_out = {q.id for q in questions if q.held_out}

    assert tuning and held_out
    assert not tuning & held_out
    assert len(tuning) + len(held_out) == len(questions)


def test_every_question_id_is_unique() -> None:
    """Both reports and the comparison line up by id."""
    ids = [q.id for q in load_questions(QUESTIONS_FILE)]
    assert len(ids) == len(set(ids))


def test_both_sets_hold_questions_in_both_languages() -> None:
    """A set with no Spanish question cannot measure the language rule,
    which is where this project's answers have failed most."""
    for held_out in (False, True):
        languages = {q.language for q in load_questions(QUESTIONS_FILE, held_out=held_out)}
        assert languages == {"en", "es"}, held_out


def test_both_sets_hold_a_question_the_manuals_do_not_cover() -> None:
    """Without one, a system that answers everything scores perfectly."""
    for held_out in (False, True):
        questions = load_questions(QUESTIONS_FILE, held_out=held_out)
        assert any(not q.answerable for q in questions), held_out
