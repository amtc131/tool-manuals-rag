"""Measuring whether retrieval finds the right manual excerpt.

Deliberately about retrieval only. If the right excerpt never reaches the
prompt, no model can answer correctly, so this is the first thing to
measure and the one thing that can be measured without spending anything on
a chat model. Whether the answer itself is right is stage 6.

Two things are measured separately, because they fail for different
reasons and are fixed in different places:

- **file**: did the right manual come back at all?
- **section**: did the part of that manual holding the answer come back?

Conflating them hides the most common interesting case. For "how often
should I clean the chuck" the fake embeddings return the drill manual's
Safety section first and its Maintenance section second. The answer is in
Maintenance. Scored as one number that looks like a near miss; scored
separately it is precise: the right file at rank 1, the right section at
rank 2. The first says the manual is reachable, the second says the
ranking inside it is wrong, and those have different remedies.

An unanswerable question is scored inverted: success means retrieval
returned nothing above the relevance floor, because that is what lets the
service refuse without a model call.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from pydantic import BaseModel, ConfigDict

from tool_manuals_rag.errors import InvalidRequestError
from tool_manuals_rag.language import Language
from tool_manuals_rag.rag.retriever import RetrievedChunk, Retriever


class EvalQuestion(BaseModel):
    """One question and what retrieval is expected to find for it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: One of the two languages the application can answer in. Validated
    #: here rather than left as a free string: a third language is a
    #: mistake in the file, and one that does not look like a mistake in
    #: the results - every answer to that question would be scored as the
    #: wrong language, which reads as a failure of the model.
    language: Language
    question: str
    answerable: bool
    expected_source: str | None = None
    expected_location_contains: str | None = None
    #: The data the answer itself must state, one entry per fact. An entry
    #: may list several spellings, any one of which counts as that fact:
    #: the manuals are in English and some questions are in Spanish, so the
    #: number is the same but the wording is not, and a word can be
    #: inflected ("glaze" does not match "glazes" on its own).
    expected_answer_contains: list[str | list[str]] = []
    #: Questions marked held_out are never used to tune anything. See the
    #: README: a threshold chosen on a question has already seen it.
    held_out: bool = False

    @property
    def required_facts(self) -> list[tuple[str, ...]]:
        """Every fact the answer must state, as its accepted spellings.

        The shorthand in the file is a bare string for the common case of a
        fact with one spelling; this is the single form the checker works
        with, so the checker has no shorthand to know about.
        """
        return [
            (fact,) if isinstance(fact, str) else tuple(fact)
            for fact in self.expected_answer_contains
        ]


class EvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str
    questions: list[EvalQuestion]


def load_questions(
    path: Path, *, held_out: bool | None = None
) -> list[EvalQuestion]:
    """The questions in a file.

    held_out=False gives the tuning set, True the held-out set, None all.
    """
    questions = EvalSet.model_validate_json(
        path.read_text(encoding="utf-8")
    ).questions
    if held_out is None:
        return questions
    return [q for q in questions if q.held_out is held_out]


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """How retrieval did on one question."""

    question: EvalQuestion
    retrieved: list[RetrievedChunk]

    @property
    def top_score(self) -> float | None:
        return self.retrieved[0].score if self.retrieved else None

    @property
    def file_found_at(self) -> int | None:
        """1-based rank of the first excerpt from the expected manual.

        Ignores which section it came from. None when the expected manual
        is absent from the results entirely.
        """
        if self.question.expected_source is None:
            return None
        for rank, item in enumerate(self.retrieved, start=1):
            if item.chunk.source == self.question.expected_source:
                return rank
        return None

    @property
    def section_found_at(self) -> int | None:
        """1-based rank of the first excerpt from the expected section.

        The section must be in the expected manual: the same heading name in
        a different manual is not the answer. When a question names no
        section, any excerpt from the right manual counts, so this is the
        same as file_found_at.
        """
        wanted = self.question.expected_location_contains
        if self.question.expected_source is None:
            return None
        if not wanted:
            return self.file_found_at
        for rank, item in enumerate(self.retrieved, start=1):
            if (
                item.chunk.source == self.question.expected_source
                and wanted.lower() in item.chunk.location.lower()
            ):
                return rank
        return None

    @property
    def found_the_file(self) -> bool:
        return self.file_found_at is not None

    @property
    def found_the_section(self) -> bool:
        return self.section_found_at is not None

    @property
    def passed(self) -> bool:
        """Whether retrieval did the right thing for this question.

        The strict reading: the section holding the answer has to be in the
        results. The right manual with the wrong section does not let the
        model answer, so it is not a pass; it is reported separately
        because it is a different, smaller problem.
        """
        if not self.question.answerable:
            # Nothing should clear the floor, so the service can refuse.
            return not self.retrieved
        return self.found_the_section

    @property
    def failure(self) -> str | None:
        """Why it failed, in one line, or None if it passed."""
        if self.passed:
            return None
        if not self.question.answerable:
            top = self.retrieved[0].chunk
            return (
                f"should have retrieved nothing, but got "
                f"{top.citation} at {self.retrieved[0].score:.4f} "
                f"(floor is lower than that)"
            )
        if not self.retrieved:
            return "retrieved nothing at all; everything was below the floor"
        got = ", ".join(
            f"{item.chunk.citation} {item.score:.4f}" for item in self.retrieved
        )
        wanted = self.question.expected_source or "nothing"
        if self.question.expected_location_contains:
            wanted = f"{wanted} ({self.question.expected_location_contains})"
        if self.found_the_file:
            # The distinction worth naming: the manual was reachable, the
            # ranking inside it was not good enough.
            return (
                f"right manual at rank {self.file_found_at}, wrong section; "
                f"wanted {wanted}; got {got}"
            )
        return f"wanted {wanted}; got {got}"


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    """Every result, plus the few numbers worth quoting."""

    results: list[RetrievalResult]

    @property
    def failures(self) -> list[RetrievalResult]:
        return [result for result in self.results if not result.passed]

    @property
    def passed_count(self) -> int:
        return len(self.results) - len(self.failures)

    @property
    def answerable(self) -> list[RetrievalResult]:
        return [r for r in self.results if r.question.answerable]

    @property
    def unanswerable(self) -> list[RetrievalResult]:
        return [r for r in self.results if not r.question.answerable]

    @property
    def file_hits(self) -> int:
        """Answerable questions whose manual came back at any rank."""
        return sum(1 for r in self.answerable if r.found_the_file)

    @property
    def section_hits(self) -> int:
        """Answerable questions whose section came back at any rank."""
        return sum(1 for r in self.answerable if r.found_the_section)

    @property
    def file_recall_at_1(self) -> float:
        """Share of answerable questions whose top hit is the right manual."""
        return self._share(lambda r: r.file_found_at == 1)

    @property
    def section_recall_at_1(self) -> float:
        """Share whose top hit is the right section of the right manual."""
        return self._share(lambda r: r.section_found_at == 1)

    @property
    def refusals_correct(self) -> int:
        """Unanswerable questions that correctly retrieved nothing."""
        return sum(1 for r in self.unanswerable if r.passed)

    def _share(self, predicate: Callable[[RetrievalResult], bool]) -> float:
        """Share of the answerable questions satisfying the predicate."""
        answerable = self.answerable
        if not answerable:
            return 0.0
        return sum(1 for r in answerable if predicate(r)) / len(answerable)


@dataclass(frozen=True, slots=True)
class Comparison:
    """Two runs of the same questions, lined up by question id.

    Built from the saved JSON rather than from two live retrievers, so the
    two sides need not be runnable at the same time: one may need a key the
    other does not, and a report keeps after the index has been rebuilt.
    """

    left_model: str
    right_model: str
    left: dict[str, dict[str, object]]
    right: dict[str, dict[str, object]]
    order: list[str]

    @classmethod
    def from_files(cls, left_path: Path, right_path: Path) -> "Comparison":
        left = json.loads(left_path.read_text(encoding="utf-8"))
        right = json.loads(right_path.read_text(encoding="utf-8"))

        left_by_id = {r["id"]: r for r in left["results"]}
        right_by_id = {r["id"]: r for r in right["results"]}
        shared = [rid for rid in left_by_id if rid in right_by_id]
        if not shared:
            raise InvalidRequestError(
                "The two reports have no question in common. They were "
                "probably run on different question sets."
            )
        return cls(
            left_model=str(left["embedding_model"]),
            right_model=str(right["embedding_model"]),
            left=left_by_id,
            right=right_by_id,
            order=shared,
        )

    @property
    def only_in_one(self) -> list[str]:
        """Question ids present in one report but not the other."""
        return sorted(set(self.left) ^ set(self.right))

    def moved(self, *, improved: bool) -> list[str]:
        """Questions that one side passes and the other does not."""
        return [
            rid
            for rid in self.order
            if bool(self.right[rid]["passed"]) is improved
            and bool(self.left[rid]["passed"]) is not improved
        ]


async def run_retrieval_report(
    retriever: Retriever, questions: Sequence[EvalQuestion]
) -> RetrievalReport:
    """Run every question through retrieval and collect the results."""
    results = [
        RetrievalResult(
            question=question, retrieved=await retriever.retrieve(question.question)
        )
        for question in questions
    ]
    return RetrievalReport(results=results)


def report_as_json(report: RetrievalReport, embedding_model: str) -> str:
    """The whole report, for comparing two runs later.

    Every question appears, passed or not: an average hides which ones
    moved, and which ones moved is the interesting part.
    """
    payload = {
        "embedding_model": embedding_model,
        "questions": len(report.results),
        "passed": report.passed_count,
        "answerable": len(report.answerable),
        "unanswerable": len(report.unanswerable),
        "file_hits": report.file_hits,
        "section_hits": report.section_hits,
        "file_recall_at_1": round(report.file_recall_at_1, 4),
        "section_recall_at_1": round(report.section_recall_at_1, 4),
        "refusals_correct": report.refusals_correct,
        "results": [
            {
                "id": result.question.id,
                "language": result.question.language,
                "question": result.question.question,
                "answerable": result.question.answerable,
                "held_out": result.question.held_out,
                "expected_source": result.question.expected_source,
                "expected_location_contains": (
                    result.question.expected_location_contains
                ),
                "passed": result.passed,
                "file_found_at": result.file_found_at,
                "section_found_at": result.section_found_at,
                "top_score": (
                    round(result.top_score, 4)
                    if result.top_score is not None
                    else None
                ),
                "failure": result.failure,
                "retrieved": [
                    {
                        "source": item.chunk.source,
                        "location": item.chunk.location,
                        "score": round(item.score, 4),
                    }
                    for item in result.retrieved
                ],
            }
            for result in report.results
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
