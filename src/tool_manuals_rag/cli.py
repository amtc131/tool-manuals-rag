"""Command line for building, inspecting and evaluating the manual index.

Ingestion is a command, not an endpoint. It reads files from disk and, with
a real embedding model, spends money per call; exposing that over HTTP
without authentication would let anyone fill the index and run up the bill.

    uv run python -m tool_manuals_rag.cli ingest
    uv run python -m tool_manuals_rag.cli inspect --limit 3
    uv run python -m tool_manuals_rag.cli search "how often do I clean the chuck"
    uv run python -m tool_manuals_rag.cli ask "how often do I clean the chuck"
    uv run python -m tool_manuals_rag.cli eval-retrieval
    uv run python -m tool_manuals_rag.cli eval-retrieval --set held-out
    uv run python -m tool_manuals_rag.cli eval-answers --out run.json
    uv run python -m tool_manuals_rag.cli compare left.json right.json
    uv run python -m tool_manuals_rag.cli compare-answers left.json right.json
    uv run python -m tool_manuals_rag.cli models

`eval-answers` is the only command here that calls a chat model, so it is
the only one that costs money per question. It prints what it is about to
spend and stops unless --yes is given.

Nothing here imports FastAPI: the builders come from composition.py, which
the web application uses too.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from tool_manuals_rag.composition import (
    build_chat_model,
    build_embeddings,
    index_dir_for,
    require_api_key,
)
from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.errors import AppError, InvalidRequestError
from tool_manuals_rag.rag.answer_evaluation import (
    AnswerReport,
    Stability,
    answers_as_json,
    answers_as_markdown,
    load_answers,
    run_answer_report,
)
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.evaluation import (
    Comparison,
    RetrievalReport,
    load_questions,
    report_as_json,
    run_retrieval_report,
)
from tool_manuals_rag.rag.index import VectorIndex
from tool_manuals_rag.rag.retriever import Retriever
from tool_manuals_rag.services.chat_service import ChatService
from tool_manuals_rag.services.ingestion_service import IngestionService

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS = Path("data/eval/questions.json")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tool_manuals_rag.cli",
        description="Build, inspect and evaluate the tool manual index.",
    )

    # Shared options live on a parent parser rather than on the top-level
    # one, so they are written after the command (`ingest --index ...`),
    # the way git and docker do it, instead of before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--manuals", type=Path, default=None, help="Directory holding the manuals."
    )
    common.add_argument(
        "--index",
        type=Path,
        default=None,
        help="Index directory. Defaults to INDEX_DIR/<backend>.",
    )
    common.add_argument(
        "--embeddings",
        choices=("fake", "openai"),
        default=None,
        help="Embedding backend. Each one has its own index directory.",
    )
    common.add_argument(
        "--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR."
    )

    commands = parser.add_subparsers(dest="command", required=True)

    ingest_command = commands.add_parser(
        "ingest", parents=[common], help="Build or update the index."
    )
    ingest_command.add_argument(
        "--allow-empty",
        action="store_true",
        help="Ingest even with no manuals, removing every manual from the index.",
    )
    ingest_command.add_argument(
        "--rebuild",
        action="store_true",
        help="Discard the existing index and build it from scratch.",
    )

    inspect_command = commands.add_parser(
        "inspect", parents=[common], help="Print chunks and their metadata."
    )
    inspect_command.add_argument("--limit", type=int, default=3)
    inspect_command.add_argument(
        "--source", default=None, help="Only chunks from this manual."
    )

    search_command = commands.add_parser(
        "search", parents=[common], help="Search the index, without a model."
    )
    search_command.add_argument("query")
    search_command.add_argument("--limit", type=int, default=3)

    ask_command = commands.add_parser(
        "ask", parents=[common], help="Ask a question, end to end."
    )
    ask_command.add_argument("question")

    eval_command = commands.add_parser(
        "eval-retrieval",
        parents=[common],
        help="Score retrieval against the question set.",
    )
    eval_command.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    eval_command.add_argument(
        "--set",
        choices=("tuning", "held-out", "all"),
        default="tuning",
        help=(
            "Which questions to run. Defaults to the tuning set: the held-out "
            "questions are reserved for measuring and must not be used to "
            "choose a threshold."
        ),
    )
    eval_command.add_argument(
        "--json-out", type=Path, default=None, help="Also write the full report here."
    )

    answers_command = commands.add_parser(
        "eval-answers",
        parents=[common],
        help="Score the answers themselves. Calls the chat model; costs money.",
    )
    answers_command.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    answers_command.add_argument(
        "--set", choices=("tuning", "held-out", "all"), default="tuning"
    )
    answers_command.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Where to write the full report. A readable .md is written "
            "beside it with the same stem."
        ),
    )
    answers_command.add_argument(
        "--yes",
        action="store_true",
        help="Run it. Without this the command only prints what it would spend.",
    )

    compare_command = commands.add_parser(
        "compare",
        help="Put two saved eval reports side by side, question by question.",
    )
    compare_command.add_argument("left", type=Path, help="Baseline report.")
    compare_command.add_argument("right", type=Path, help="Report to compare.")

    compare_answers_command = commands.add_parser(
        "compare-answers",
        help="Put two saved answer reports side by side, question by question.",
    )
    compare_answers_command.add_argument("left", type=Path, help="Baseline report.")
    compare_answers_command.add_argument("right", type=Path, help="Report to compare.")

    stability_command = commands.add_parser(
        "stability",
        help="How often each question passed across repeated answer runs.",
    )
    stability_command.add_argument(
        "reports", type=Path, nargs="+", help="Two or more answer reports."
    )

    commands.add_parser(
        "models", parents=[common], help="List the models the API key can reach."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    args = _parser().parse_args(argv)
    settings = get_settings()

    # Not every command takes the shared options: `compare` works on two
    # saved reports and needs no index, no manuals and no backend.
    backend = getattr(args, "embeddings", None)
    if backend:
        settings = settings.model_copy(update={"embedding_backend": backend})

    logging.basicConfig(
        level=(getattr(args, "log_level", None) or settings.log_level).upper(),
        format="%(levelname)s %(name)s - %(message)s",
    )

    manuals_dir = getattr(args, "manuals", None) or settings.manuals_dir
    index_dir = getattr(args, "index", None) or index_dir_for(settings)

    try:
        if args.command == "ingest":
            return asyncio.run(
                _ingest(
                    settings,
                    manuals_dir,
                    index_dir,
                    allow_empty=args.allow_empty,
                    rebuild=args.rebuild,
                )
            )
        if args.command == "inspect":
            return _inspect(settings, index_dir, args.limit, args.source)
        if args.command == "search":
            return asyncio.run(_search(settings, index_dir, args.query, args.limit))
        if args.command == "ask":
            return asyncio.run(_ask(settings, index_dir, args.question))
        if args.command == "eval-retrieval":
            return asyncio.run(
                _eval_retrieval(
                    settings,
                    index_dir,
                    args.questions,
                    args.json_out,
                    question_set=args.set,
                )
            )
        if args.command == "eval-answers":
            return asyncio.run(
                _eval_answers(
                    settings,
                    index_dir,
                    args.questions,
                    args.out,
                    question_set=args.set,
                    confirmed=args.yes,
                )
            )
        if args.command == "compare":
            return _compare(args.left, args.right)
        if args.command == "compare-answers":
            return _compare_answers(args.left, args.right)
        if args.command == "stability":
            return _stability(args.reports)
        if args.command == "models":
            return asyncio.run(_models(settings))
    except AppError as exc:
        # A domain error is an expected outcome here, not a crash: report it
        # on stderr and exit non-zero so a script can react.
        print(f"error: {exc.message}", file=sys.stderr)
        return 1

    raise AssertionError(f"unhandled command {args.command!r}")


async def _ingest(
    settings: Settings,
    manuals_dir: Path,
    index_dir: Path,
    *,
    allow_empty: bool = False,
    rebuild: bool = False,
) -> int:
    embeddings = build_embeddings(settings)
    service = IngestionService(
        embeddings,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    print(f"Embedding model: {embeddings.model_id}")
    print(f"Manuals: {manuals_dir}")
    print(f"Index:   {index_dir}")
    print()

    report = await service.ingest(
        manuals_dir, index_dir, allow_empty=allow_empty, rebuild=rebuild
    )

    for label, names in (
        ("added", report.added),
        ("updated", report.updated),
        ("unchanged", report.unchanged),
        ("removed", report.removed),
    ):
        print(f"{label:>10}: {', '.join(names) if names else '-'}")
    print(f"{'chunks':>10}: {report.chunk_count}")
    if not report.changed:
        print("\nNothing changed; no embeddings were computed.")
    return 0


def _open_index(settings: Settings, index_dir: Path) -> VectorIndex:
    embeddings = build_embeddings(settings)
    return VectorIndex.load(
        index_dir,
        embedding_model=embeddings.model_id,
        dimensions=embeddings.dimensions,
    )


def _retriever_at(settings: Settings, index_dir: Path) -> Retriever:
    return Retriever(
        _open_index(settings, index_dir),
        build_embeddings(settings),
        limit=settings.retrieval_limit,
        min_score=settings.min_score,
    )


def _inspect(
    settings: Settings, index_dir: Path, limit: int, source: str | None
) -> int:
    index = _open_index(settings, index_dir)

    print(f"Embedding model: {index.embedding_model}")
    print(f"Sources: {', '.join(index.sources) or '-'}")
    print(f"Chunks:  {index.chunk_count}")
    print()

    names = [source] if source else index.sources
    shown = 0
    for name in names:
        for chunk in index.chunks_of(name):
            if shown >= limit:
                return 0
            _print_chunk(chunk)
            shown += 1
    return 0


async def _search(settings: Settings, index_dir: Path, query: str, limit: int) -> int:
    retriever = _retriever_at(settings, index_dir)
    results = await retriever.retrieve(query)

    print(f"Query: {query!r}")
    print(f"Relevance floor: {retriever.min_score}\n")
    if not results:
        print("Nothing cleared the floor.")
        return 0

    for item in results[:limit]:
        print(f"score {item.score:.4f}")
        _print_chunk(item.chunk)
    return 0


async def _ask(settings: Settings, index_dir: Path, question: str) -> int:
    """The whole path: retrieve, prompt the model, validate, answer."""
    service = ChatService(
        model=build_chat_model(settings),
        retriever=_retriever_at(settings, index_dir),
        timeout_seconds=settings.llm_timeout_seconds,
        total_timeout_seconds=settings.llm_total_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )

    answer = await service.answer(question)

    print(f"Question: {question}\n")
    print(answer.text)
    print()
    print(f"grounded: {answer.grounded}")
    for chunk in answer.citations:
        print(f"  source: {chunk.citation}")
    return 0


#: --set values mapped to the held_out filter load_questions takes.
QUESTION_SETS: dict[str, bool | None] = {
    "tuning": False,
    "held-out": True,
    "all": None,
}


async def _eval_retrieval(
    settings: Settings,
    index_dir: Path,
    questions_path: Path,
    json_out: Path | None,
    *,
    question_set: str = "tuning",
) -> int:
    """Score retrieval only. No chat model is called, so this costs nothing
    beyond embedding the questions themselves."""
    retriever = _retriever_at(settings, index_dir)
    questions = load_questions(
        questions_path, held_out=QUESTION_SETS[question_set]
    )
    if not questions:
        raise InvalidRequestError(
            f"No questions in {questions_path} for set {question_set!r}."
        )
    report = await run_retrieval_report(retriever, questions)
    embeddings = build_embeddings(settings)

    print(f"Embedding model: {embeddings.model_id}")
    print(f"Question set:    {question_set} ({len(questions)} questions)")
    print(f"Relevance floor: {settings.min_score}")
    print(f"Top-k:           {settings.retrieval_limit}")
    print()
    answerable = len(report.answerable)
    unanswerable = len(report.unanswerable)

    print(f"passed            : {report.passed_count}/{len(report.results)}")
    print()
    print(f"answerable        : {answerable} questions")
    print(
        f"  right manual    : {report.file_hits}/{answerable} found, "
        f"{report.file_recall_at_1:.0%} at rank 1"
    )
    print(
        f"  right section   : {report.section_hits}/{answerable} found, "
        f"{report.section_recall_at_1:.0%} at rank 1"
    )
    print(f"unanswerable      : {report.refusals_correct}/{unanswerable} refused")

    if report.failures:
        print(f"\nFailures ({len(report.failures)}):")
        for result in report.failures:
            held = " [held out]" if result.question.held_out else ""
            print(f"\n  [{result.question.id}]{held} {result.question.question}")
            print(f"    {result.failure}")
    else:
        print("\nNo failures.")

    _print_per_question(report)

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            report_as_json(report, embeddings.model_id) + "\n", encoding="utf-8"
        )
        print(f"\nFull report written to {json_out}")

    return 0 if not report.failures else 1


def _print_per_question(report: RetrievalReport) -> None:
    """One row per question: both ranks, side by side.

    An average cannot say which question moved, and which question moved is
    what a change to the embeddings or the floor has to be judged on.
    """
    print("\nPer question (rank of the right manual / of the right section):")
    print(f"  {'id':<24} {'lang':<5} {'manual':>7} {'section':>8} {'top':>8}  result")
    for result in report.results:
        question = result.question
        if question.answerable:
            manual = str(result.file_found_at or "-")
            section = str(result.section_found_at or "-")
        else:
            # Inverted: these should come back empty.
            manual = section = "n/a"
        top = f"{result.top_score:.4f}" if result.top_score is not None else "-"
        mark = "pass" if result.passed else "FAIL"
        held = " (held out)" if question.held_out else ""
        print(
            f"  {question.id:<24} {question.language:<5} {manual:>7} "
            f"{section:>8} {top:>8}  {mark}{held}"
        )


async def _eval_answers(
    settings: Settings,
    index_dir: Path,
    questions_path: Path,
    out: Path | None,
    *,
    question_set: str = "tuning",
    confirmed: bool = False,
) -> int:
    """Score the answers. The only command here that calls a chat model.

    Refuses to run without --yes, and prints what it would spend first. The
    check is deliberately in the command and not in the service: the service
    answers one question when a user asks it, which is the point of the
    application; running sixteen of them in a row to produce a number is an
    operator's decision about money.
    """
    questions = load_questions(questions_path, held_out=QUESTION_SETS[question_set])
    if not questions:
        raise InvalidRequestError(
            f"No questions in {questions_path} for set {question_set!r}."
        )

    chat_model = build_chat_model(settings)
    embeddings = build_embeddings(settings)

    print(f"Chat model:      {chat_model.model_id}")
    print(f"Embedding model: {embeddings.model_id}")
    print(f"Question set:    {question_set} ({len(questions)} questions)")
    print(f"Relevance floor: {settings.min_score}")
    print(f"Top-k:           {settings.retrieval_limit}")
    print()

    if not confirmed:
        # Say what it would cost, send nothing, and exit non-zero so a
        # script cannot mistake a dry run for a completed one.
        print(
            f"Dry run. This would make at most {len(questions)} chat "
            f"completions, one per question; questions whose retrieval "
            f"returns nothing are refused without a call.\n"
            f"Nothing was sent. Re-run with --yes to spend it."
        )
        return 2

    service = ChatService(
        model=chat_model,
        retriever=_retriever_at(settings, index_dir),
        timeout_seconds=settings.llm_timeout_seconds,
        total_timeout_seconds=settings.llm_total_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )
    report = await run_answer_report(service, questions)

    answerable = len(report.answerable)
    unanswerable = len(report.unanswerable)
    print(f"passed            : {report.passed_count}/{len(report.results)}")
    print(f"model calls (min) : {report.model_calls}")
    print(f"truncated         : {report.truncated}")
    print(f"wrong language x2 : {report.wrong_language}")
    print()
    print(f"answerable        : {answerable} questions")
    print(f"  right datum     : {report.facts_correct}/{answerable}")
    print(f"  right citation  : {report.citations_correct}/{answerable}")
    print(f"  wrongly refused : {report.wrongly_refused}/{answerable}")
    print(f"unanswerable      : {report.refusals_correct}/{unanswerable} refused")
    print("refusals by reason:")
    for reason in ("no_excerpts", "model_declined", "invalid_citation"):
        print(f"  {reason:<16}: {report.refused_because(reason)}")
    print(
        f"language          : {report.language_correct}/{len(report.scored)} "
        f"answered in the language of the question"
    )

    if report.failures:
        print(f"\nFailures ({len(report.failures)}):")
        for result in report.failures:
            held = " [held out]" if result.question.held_out else ""
            print(f"\n  [{result.question.id}]{held} {result.question.question}")
            print(f"    {result.failure}")
    else:
        print("\nNo failures.")

    _print_answers_per_question(report)

    if out:
        written = _write_answer_report(
            report,
            out,
            chat_model=chat_model.model_id,
            embedding_model=embeddings.model_id,
            min_score=settings.min_score,
        )
        for path in written:
            print(f"\nWritten to {path}")

    return 0 if not report.failures else 1


def _write_answer_report(
    report: AnswerReport,
    out: Path,
    *,
    chat_model: str,
    embedding_model: str,
    min_score: float,
) -> list[Path]:
    """Save the run twice: once to compare, once to read."""
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = out.with_suffix(".md")
    out.write_text(
        answers_as_json(
            report,
            chat_model=chat_model,
            embedding_model=embedding_model,
            min_score=min_score,
        )
        + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        answers_as_markdown(
            report,
            chat_model=chat_model,
            embedding_model=embedding_model,
            min_score=min_score,
        ),
        encoding="utf-8",
    )
    return [out, markdown_path]


def _print_answers_per_question(report: AnswerReport) -> None:
    """One row per question, one column per check.

    The four checks are kept apart here for the same reason the report keeps
    them apart: a single pass/fail column cannot say whether the answer was
    wrong, the citation was wrong, or only the language was.
    """
    print("\nPer question (datum / citation / refusal / language):")
    print(
        f"  {'id':<26} {'lang':<5} {'datum':>6} {'cite':>6} {'refuse':>7} "
        f"{'lang':>6}  result"
    )
    for result in report.results:
        question = result.question
        held = " (held out)" if question.held_out else ""
        print(
            f"  {question.id:<26} {question.language:<5} "
            f"{_verdict_cell(result.fact_correct):>6} "
            f"{_verdict_cell(result.citation_correct):>6} "
            f"{_verdict_cell(result.refusal_correct):>7} "
            f"{_verdict_cell(result.language_correct):>6}  "
            f"{'pass' if result.passed else 'FAIL'}{held}"
        )


def _verdict_cell(value: bool | None) -> str:
    """How one of the four checks reads in a table cell."""
    if value is None:
        return "n/a"
    return "ok" if value else "FAIL"


def _compare_answers(left_path: Path, right_path: Path) -> int:
    """Two answer runs of the same questions, lined up by id.

    Reads saved reports, so comparing two relevance floors costs nothing
    beyond the two runs that produced them.
    """
    left = load_answers(left_path)
    right = load_answers(right_path)
    left_by_id = {str(r["id"]): r for r in _results_of(left)}
    right_by_id = {str(r["id"]): r for r in _results_of(right)}
    shared = [rid for rid in left_by_id if rid in right_by_id]
    if not shared:
        raise InvalidRequestError(
            "The two reports have no question in common. They were probably "
            "run on different question sets."
        )

    print(
        f"left : floor {left['min_score']}  model {left['chat_model']}  "
        f"({left_path})"
    )
    print(
        f"right: floor {right['min_score']}  model {right['chat_model']}  "
        f"({right_path})"
    )
    print()
    header = (
        f"  {'id':<26} {'lang':<5} | {'datum':>5} {'cite':>5} {'result':>7} "
        f"| {'datum':>5} {'cite':>5} {'result':>7} | moved"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    fixed: list[str] = []
    broke: list[str] = []
    for question_id in shared:
        cells = []
        for side in (left_by_id[question_id], right_by_id[question_id]):
            cells.append(
                (
                    _verdict_cell(_as_bool(side["fact_correct"])),
                    _verdict_cell(_as_bool(side["citation_correct"])),
                    "pass" if side["passed"] else "FAIL",
                )
            )
        left_passed = bool(left_by_id[question_id]["passed"])
        right_passed = bool(right_by_id[question_id]["passed"])
        moved = ""
        if left_passed != right_passed:
            moved = "FIXED" if right_passed else "BROKE"
            (fixed if right_passed else broke).append(question_id)
        held = "*" if left_by_id[question_id].get("held_out") else " "
        print(
            f"{held} {question_id:<26} "
            f"{str(left_by_id[question_id]['language']):<5} "
            f"| {cells[0][0]:>5} {cells[0][1]:>5} {cells[0][2]:>7} "
            f"| {cells[1][0]:>5} {cells[1][1]:>5} {cells[1][2]:>7} | {moved}"
        )

    print("\n  * = held out (never used for tuning)")
    print(f"\nfixed by the right-hand run : {len(fixed)} {fixed}")
    print(f"broken by it                : {len(broke)} {broke}")
    only_in_one = sorted(set(left_by_id) ^ set(right_by_id))
    if only_in_one:
        print(f"only in one report          : {only_in_one}")
    return 0


def _stability(paths: list[Path]) -> int:
    """How often each question passed across repeated runs.

    Reads saved reports, so it costs nothing: the runs were already paid
    for. Exit code 1 when any question is unstable, because an unstable
    question means the other numbers carry an error bar nobody measured.
    """
    stability = Stability.from_files(paths)
    first = stability.reports[0]

    print(f"runs       : {stability.run_count}")
    print(f"chat model : {first['chat_model']}")
    print(f"floor      : {first['min_score']}")
    print()
    print(f"  {'id':<30} {'lang':<5} {'passed':>8}  per run")
    for question_id in stability.order:
        rows = {str(r["id"]): r for r in _results_of(first)}
        verdicts = stability.verdicts(question_id)
        marks = " ".join("ok" if passed else "--" for passed in verdicts)
        held = "*" if rows[question_id].get("held_out") else " "
        print(
            f"{held} {question_id:<30} {str(rows[question_id]['language']):<5} "
            f"{sum(verdicts):>3}/{stability.run_count:<4} {marks}"
        )

    print("\n  * = held out (never used for tuning)")
    print(f"\nalways passed : {len(stability.always)}")
    print(f"never passed  : {len(stability.never)} {stability.never}")
    print(f"unstable      : {len(stability.unstable)} {stability.unstable}")
    return 0 if not stability.unstable else 1


def _results_of(report: dict[str, object]) -> list[dict[str, object]]:
    """The per-question rows of a saved report, typed for the checker."""
    results = report["results"]
    assert isinstance(results, list)
    return [row for row in results if isinstance(row, dict)]


def _as_bool(value: object) -> bool | None:
    """A saved three-valued check, back from JSON."""
    return None if value is None else bool(value)


def _compare(left_path: Path, right_path: Path) -> int:
    """Two runs of the same questions, lined up.

    Reads saved reports rather than running anything, so it costs nothing
    and works when only one of the two backends is reachable.
    """
    comparison = Comparison.from_files(left_path, right_path)

    print(f"left : {comparison.left_model}  ({left_path})")
    print(f"right: {comparison.right_model}  ({right_path})")
    print()
    header = (
        f"  {'id':<26} {'lang':<5} | {'manual':>6} {'sect':>5} {'result':>7} "
        f"| {'manual':>6} {'sect':>5} {'result':>7} | moved"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for question_id in comparison.order:
        left = comparison.left[question_id]
        right = comparison.right[question_id]
        answerable = bool(left["answerable"])

        cells = []
        for side in (left, right):
            if answerable:
                manual = str(side["file_found_at"] or "-")
                section = str(side["section_found_at"] or "-")
            else:
                # Inverted: the only right answer is an empty result.
                manual = section = "n/a"
            verdict = "pass" if side["passed"] else "FAIL"
            cells.append((manual, section, verdict))

        if bool(left["passed"]) == bool(right["passed"]):
            moved = ""
        elif right["passed"]:
            moved = "FIXED"
        else:
            moved = "BROKE"

        held = "*" if left.get("held_out") else " "
        print(
            f"{held} {str(question_id):<26} {str(left['language']):<5} "
            f"| {cells[0][0]:>6} {cells[0][1]:>5} {cells[0][2]:>7} "
            f"| {cells[1][0]:>6} {cells[1][1]:>5} {cells[1][2]:>7} | {moved}"
        )

    print("\n  * = held out (never used for tuning)")

    fixed = comparison.moved(improved=True)
    broke = comparison.moved(improved=False)
    print(f"\nfixed by the right-hand run : {len(fixed)} {fixed}")
    print(f"broken by it                : {len(broke)} {broke}")
    if comparison.only_in_one:
        print(f"only in one report          : {comparison.only_in_one}")
    return 0


async def _models(settings: Settings) -> int:
    """List the models the key can reach.

    Metadata only: listing models consumes no tokens and costs nothing.
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=require_api_key(settings))
    listing = await client.models.list()
    for model in sorted(listing.data, key=lambda item: item.id):
        print(model.id)
    return 0


def _print_chunk(chunk: Chunk) -> None:
    """Print one chunk with its metadata, text last."""
    print(f"  source   : {chunk.source}")
    print(f"  location : {chunk.location}")
    print(f"  ordinal  : {chunk.ordinal}")
    print(f"  citation : {chunk.citation}")
    print(f"  chars    : {len(chunk.text)}")
    print("  text     : |")
    for line in chunk.text.splitlines():
        print(f"    {line}")
    print()


if __name__ == "__main__":
    raise SystemExit(main())
