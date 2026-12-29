"""Measuring the answer, not just whether retrieval found the excerpt.

Retrieval can be perfect and the answer still wrong, so this is a separate
measurement with its own report. It is the one that costs money: every
answerable question whose retrieval returned something becomes a chat
completion.

Four things are measured separately, because an answer fails in four
different ways and each one is fixed somewhere else:

- **fact**: does the answer state the datum the manual gives ("50 hours")?
- **citation**: does it cite the manual and the section that datum is in?
- **refusal**: when the manuals do not cover the question, does it refuse?
- **language**: is it written in the language of the question?

Collapsing them into one score hides which of the four moved. An answer
with the right number and the wrong citation is not a correct answer with a
cosmetic defect: the citation is what the reader checks, and a wrong one
sends them to a page that does not say it. An answer in the wrong language
may be perfectly correct and still unusable.

How a fact is matched
---------------------
Literally, as a whole word or phrase, after lowercasing, stripping accents
and collapsing whitespace. Two consequences worth knowing before reading
the numbers:

* a fact must be spelled the way the question lists it, so the question
  file carries the alternatives ("2 mm" and "2mm", "glaze" and "glazes").
  A missed fact can therefore be a wording the file did not anticipate
  rather than a wrong answer, which is why the full answers are saved.
* whole-word matching is what keeps "0" from being found inside "40".

No model is used to judge another model here. A model judging a model is a
second thing to validate, and the questions in this set have one datum each,
which a literal check can look for and a reader can confirm.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from tool_manuals_rag.errors import AppError, TruncatedAnswerError
from tool_manuals_rag.language import Language, detect_language
from tool_manuals_rag.rag.evaluation import EvalQuestion
from tool_manuals_rag.services.chat_service import Answer, ChatService


def normalise(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace.

    Accents are stripped on both sides of the comparison because a model
    writes "dinamométrica" or "dinamometrica" depending on the day, and the
    difference is not an error in the answer.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(without_accents.lower().split())


def states_fact(text: str, spellings: Sequence[str]) -> bool:
    """Whether the text states this fact in any of its accepted spellings."""
    haystack = normalise(text)
    return any(
        re.search(rf"(?<!\w){re.escape(normalise(spelling))}(?!\w)", haystack)
        for spelling in spellings
    )


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """What one question produced, and which of the four checks it passed.

    `answer` is None only when the call itself failed; the error is kept so
    that one failure in the middle of a paid run does not throw away the
    answers already bought.
    """

    question: EvalQuestion
    answer: Answer | None
    error: str | None = None
    #: The answer hit the output limit. Its own outcome, scored on none of
    #: the four checks: the text that came back is an unfinished sentence,
    #: and calling it a wrong datum would blame the model for a cap set too
    #: low. It is still a call that was billed.
    truncated: bool = False

    @property
    def text(self) -> str:
        return self.answer.text if self.answer else ""

    @property
    def refused(self) -> bool:
        """Whether this is the application's refusal rather than an answer."""
        return self.answer is not None and not self.answer.grounded

    @property
    def refusal_correct(self) -> bool:
        """Refused exactly when the manuals do not cover the question."""
        if self.answer is None:
            return False
        return self.refused is not self.question.answerable

    @property
    def missing_facts(self) -> list[tuple[str, ...]]:
        """The required facts the answer does not state."""
        if self.answer is None or self.refused:
            # A refusal states none of them.
            return self.question.required_facts
        return [
            fact
            for fact in self.question.required_facts
            if not states_fact(self.text, fact)
        ]

    @property
    def fact_correct(self) -> bool | None:
        """Whether the answer states every required datum.

        None for an unanswerable question: there is no datum to state, and
        counting it as correct would inflate the score with questions that
        were never tested on it.

        Checked only on answers, never on refusals. The English refusal
        contains the word "not", so a refusal scored against a fact like
        "not" would count as correct, which is the opposite of the truth.
        """
        if not self.question.answerable or self.truncated:
            return None
        if self.answer is None or self.refused:
            return False
        return not self.missing_facts

    @property
    def citation_correct(self) -> bool | None:
        """Whether it cites the manual, and section, holding the answer.

        None for an unanswerable question: a correct refusal cites nothing.
        """
        if not self.question.answerable or self.truncated:
            return None
        if self.answer is None:
            return False
        wanted_location = self.question.expected_location_contains
        return any(
            chunk.source == self.question.expected_source
            and (
                not wanted_location
                or wanted_location.lower() in chunk.location.lower()
            )
            for chunk in self.answer.citations
        )

    @property
    def answered_in(self) -> Language | None:
        """The language the answer is written in, as the app detects it."""
        return detect_language(self.text) if self.answer else None

    @property
    def language_correct(self) -> bool | None:
        """Answered in the language of the question, refusals included.

        None when nothing usable came back: an empty string detects as
        English, which would count a lost call as a correct English answer.
        """
        if self.answer is None:
            return None
        return self.answered_in == self.question.language

    @property
    def passed(self) -> bool:
        """Every check that applies to this question."""
        return (
            self.answer is not None
            and self.refusal_correct
            and self.language_correct is True
            and self.fact_correct is not False
            and self.citation_correct is not False
        )

    @property
    def failure(self) -> str | None:
        """Which checks failed, in one line, or None if it passed."""
        if self.passed:
            return None
        if self.truncated:
            return f"truncated: {self.error}"
        if self.error is not None:
            return f"the call failed: {self.error}"

        reasons = []
        if not self.refusal_correct:
            reasons.append(
                "refused a question the manuals do answer"
                if self.question.answerable
                else "answered a question the manuals do not cover"
            )
        if self.fact_correct is False and not self.refused:
            missing = "; ".join(" / ".join(fact) for fact in self.missing_facts)
            reasons.append(f"does not state: {missing}")
        if self.citation_correct is False and not self.refused:
            wanted = self.question.expected_source or "nothing"
            if self.question.expected_location_contains:
                wanted = f"{wanted} ({self.question.expected_location_contains})"
            got = ", ".join(
                chunk.citation for chunk in (self.answer.citations if self.answer else [])
            )
            reasons.append(f"cites {got or 'nothing'}, not {wanted}")
        if self.language_correct is False:
            reasons.append(
                f"answered in {self.answered_in}, question is in "
                f"{self.question.language}"
            )
        return "; ".join(reasons)


@dataclass(frozen=True, slots=True)
class AnswerReport:
    """Every answer, plus the four numbers, each over its own denominator."""

    results: list[AnswerResult]

    @property
    def answerable(self) -> list[AnswerResult]:
        return [r for r in self.results if r.question.answerable]

    @property
    def unanswerable(self) -> list[AnswerResult]:
        return [r for r in self.results if not r.question.answerable]

    @property
    def failures(self) -> list[AnswerResult]:
        return [r for r in self.results if not r.passed]

    @property
    def passed_count(self) -> int:
        return len(self.results) - len(self.failures)

    @property
    def facts_correct(self) -> int:
        """Answerable questions whose answer states every required datum."""
        return sum(1 for r in self.answerable if r.fact_correct)

    @property
    def citations_correct(self) -> int:
        """Answerable questions citing the manual and section of the answer."""
        return sum(1 for r in self.answerable if r.citation_correct)

    @property
    def refusals_correct(self) -> int:
        """Unanswerable questions that were refused."""
        return sum(1 for r in self.unanswerable if r.refused)

    @property
    def wrongly_refused(self) -> int:
        """Answerable questions that were refused anyway.

        Reported next to the correct refusals because the two move
        together: anything that makes refusing easier raises both.
        """
        return sum(1 for r in self.answerable if r.refused)

    @property
    def scored(self) -> list[AnswerResult]:
        """The results an answer actually came back for.

        Truncated and failed calls are excluded: they were billed, but they
        produced nothing to score, so counting them in a denominator would
        read as a model that answered badly rather than a run that lost an
        answer.
        """
        return [r for r in self.results if r.answer is not None]

    @property
    def truncated(self) -> int:
        """Calls that hit the output limit."""
        return sum(1 for r in self.results if r.truncated)

    @property
    def language_correct(self) -> int:
        """Answers, refusals included, written in the question's language."""
        return sum(1 for r in self.results if r.language_correct)

    @property
    def model_calls(self) -> int:
        """How many answers came from the model rather than from the floor.

        A refusal with no citations is the application's own: retrieval
        returned nothing and no completion was bought. It is a lower bound,
        since the model can also refuse, and it is what makes the cost of a
        run checkable after the fact.
        """
        return sum(1 for r in self.results if not r.refused or r.error)

    @property
    def answerable_scored(self) -> list[AnswerResult]:
        """Answerable questions that produced something to score."""
        return [r for r in self.answerable if r.answer is not None]


async def run_answer_report(
    service: ChatService, questions: Sequence[EvalQuestion]
) -> AnswerReport:
    """Ask every question and collect the answers.

    One at a time, not gathered: these are billed calls, and running them
    in sequence keeps the order of spending visible, stays inside any rate
    limit, and makes a Ctrl-C stop after a known number of them.

    A domain error on one question is recorded and the run continues. The
    answers already bought are worth more than a tidy traceback.
    """
    results = []
    for question in questions:
        try:
            answer = await service.answer(question.question)
        except TruncatedAnswerError as exc:
            # Before the general case: a cut-off answer is not a failed
            # call, it is a billed call whose budget ran out.
            results.append(
                AnswerResult(
                    question=question,
                    answer=None,
                    error=exc.message,
                    truncated=True,
                )
            )
        except AppError as exc:
            results.append(
                AnswerResult(question=question, answer=None, error=exc.message)
            )
        else:
            results.append(AnswerResult(question=question, answer=answer))
    return AnswerReport(results=results)


def _result_as_dict(result: AnswerResult) -> dict[str, object]:
    question = result.question
    return {
        "id": question.id,
        "language": question.language,
        "question": question.question,
        "answerable": question.answerable,
        "held_out": question.held_out,
        "expected_source": question.expected_source,
        "expected_location_contains": question.expected_location_contains,
        "expected_answer_contains": [list(fact) for fact in question.required_facts],
        "passed": result.passed,
        "truncated": result.truncated,
        "fact_correct": result.fact_correct,
        "citation_correct": result.citation_correct,
        "refused": result.refused,
        "refusal_correct": result.refusal_correct,
        "answered_in": result.answered_in,
        "language_correct": result.language_correct,
        "missing_facts": [list(fact) for fact in result.missing_facts],
        "failure": result.failure,
        "error": result.error,
        # The whole answer, so the numbers above can be checked by reading.
        "answer": result.text,
        "citations": [
            {"source": chunk.source, "location": chunk.location}
            for chunk in (result.answer.citations if result.answer else [])
        ],
    }


def answers_as_json(
    report: AnswerReport, *, chat_model: str, embedding_model: str, min_score: float
) -> str:
    """The whole run, including every answer in full.

    The settings that produced it travel with it: the same questions on the
    same manuals give different answers at a different relevance floor, so a
    report without the floor cannot be compared with anything.
    """
    answerable = len(report.answerable)
    unanswerable = len(report.unanswerable)
    payload = {
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "min_score": min_score,
        "questions": len(report.results),
        "passed": report.passed_count,
        "answerable": answerable,
        "unanswerable": unanswerable,
        "facts_correct": report.facts_correct,
        "citations_correct": report.citations_correct,
        "refusals_correct": report.refusals_correct,
        "wrongly_refused": report.wrongly_refused,
        "language_correct": report.language_correct,
        "truncated": report.truncated,
        "scored": len(report.scored),
        "model_calls": report.model_calls,
        "results": [_result_as_dict(result) for result in report.results],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def answers_as_markdown(
    report: AnswerReport, *, chat_model: str, embedding_model: str, min_score: float
) -> str:
    """The same run, written to be read rather than parsed.

    The JSON holds the same text, but reading JSON to judge whether an
    answer is good is hostile. This file exists so the answers can be
    checked by a person, which is the only way to catch a literal fact
    check calling a good answer wrong.
    """
    lines = [
        "# Answers",
        "",
        f"- chat model: `{chat_model}`",
        f"- embeddings: `{embedding_model}`",
        f"- relevance floor: {min_score}",
        f"- questions: {len(report.results)}, passed: {report.passed_count}",
        f"- truncated: {report.truncated}",
        f"- model calls (lower bound): {report.model_calls}",
        "",
    ]
    for result in report.results:
        question = result.question
        held = " (held out)" if question.held_out else ""
        lines += [
            f"## {question.id}{held}",
            "",
            f"**{question.question}**",
            "",
            f"- language: {question.language}, answered in: "
            f"{result.answered_in or '-'}",
            f"- answerable: {question.answerable}, refused: {result.refused}",
            f"- fact: {_verdict(result.fact_correct)}, "
            f"citation: {_verdict(result.citation_correct)}, "
            f"refusal: {_verdict(result.refusal_correct)}, "
            f"language: {_verdict(result.language_correct)}",
            f"- expected datum: "
            f"{'; '.join(' / '.join(f) for f in question.required_facts) or '-'}",
            f"- expected source: {question.expected_source or '-'}"
            + (
                f" ({question.expected_location_contains})"
                if question.expected_location_contains
                else ""
            ),
            "",
            "```",
            result.text or f"<no answer: {result.error}>",
            "```",
            "",
            "Cited: "
            + (
                ", ".join(
                    chunk.citation
                    for chunk in (result.answer.citations if result.answer else [])
                )
                or "nothing"
            ),
            "",
        ]
        if result.failure:
            lines += [f"**Failed:** {result.failure}", ""]
    return "\n".join(lines)


def _verdict(value: bool | None) -> str:
    """How one check reads in the written report."""
    if value is None:
        return "n/a"
    return "ok" if value else "FAIL"


def load_answers(path: Path) -> dict[str, object]:
    """A saved answer report, for comparing two runs."""
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded
