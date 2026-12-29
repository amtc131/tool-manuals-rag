"""Tests for the command line.

Ingestion deliberately has no endpoint, so the command line is its only
entry point and is worth testing as one.
"""

import json
from pathlib import Path

import pytest

from tool_manuals_rag.cli import main
from tests.pdf_fixtures import build_pdf

MANUAL = """# Drill

## Maintenance

Clean the chuck jaws every 50 hours of use.
"""


@pytest.fixture
def manuals_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "manuals"
    directory.mkdir()
    (directory / "drill.md").write_text(MANUAL, encoding="utf-8")
    (directory / "wrench.pdf").write_bytes(
        build_pdf([["SAFETY", "Use impact sockets only."]])
    )
    return directory


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    return tmp_path / "index"


def _ingest(manuals_dir: Path, index_dir: Path) -> int:
    return main(
        ["ingest", "--manuals", str(manuals_dir), "--index", str(index_dir)]
    )


def test_ingest_then_inspect(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _ingest(manuals_dir, index_dir) == 0
    ingest_output = capsys.readouterr().out
    assert "drill.md" in ingest_output
    assert "wrench.pdf" in ingest_output

    assert main(["inspect", "--index", str(index_dir), "--limit", "2"]) == 0

    inspected = capsys.readouterr().out
    assert "source   :" in inspected
    assert "location :" in inspected
    assert "citation :" in inspected


def test_a_second_ingest_reports_no_work(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    _ingest(manuals_dir, index_dir)

    assert "no embeddings were computed" in capsys.readouterr().out


def test_search_finds_the_relevant_chunk(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "how often do I clean the chuck",
                "--index",
                str(index_dir),
                "--limit",
                "1",
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "drill.md" in output
    assert "Maintenance" in output


def test_inspect_without_an_index_fails_with_a_message(
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A domain error exits non-zero, it does not raise a traceback."""
    assert main(["inspect", "--index", str(index_dir)]) == 1

    assert "Run the ingest command first" in capsys.readouterr().err


def test_ingest_without_manuals_fails_with_a_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "ingest",
            "--manuals",
            str(tmp_path / "missing"),
            "--index",
            str(tmp_path / "index"),
        ]
    )

    assert exit_code == 1
    assert "No manuals directory" in capsys.readouterr().err


def test_an_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as raised:
        main(["frobnicate"])

    assert raised.value.code == 2


def test_ingest_with_no_manuals_leaves_the_index_alone(
    manuals_dir: Path,
    index_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()
    empty = tmp_path / "empty"
    empty.mkdir()

    exit_code = main(["ingest", "--manuals", str(empty), "--index", str(index_dir)])

    assert exit_code == 1
    assert "--allow-empty" in capsys.readouterr().err
    # The index still answers, so it was not emptied.
    assert main(["inspect", "--index", str(index_dir), "--limit", "1"]) == 0
    assert "drill.md" in capsys.readouterr().out


def test_allow_empty_clears_the_index(
    manuals_dir: Path,
    index_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()
    empty = tmp_path / "empty"
    empty.mkdir()

    exit_code = main(
        [
            "ingest",
            "--manuals",
            str(empty),
            "--index",
            str(index_dir),
            "--allow-empty",
        ]
    )

    assert exit_code == 0
    assert "drill.md" in capsys.readouterr().out  # listed as removed


def test_rebuild_reingests_everything(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    exit_code = main(
        [
            "ingest",
            "--manuals",
            str(manuals_dir),
            "--index",
            str(index_dir),
            "--rebuild",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "no embeddings were computed" not in output


def test_ask_answers_end_to_end(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The whole path from the command line: retrieve, prompt, validate."""
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    exit_code = main(
        ["ask", "how often do I clean the chuck", "--index", str(index_dir)]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "grounded: True" in output
    assert "drill.md" in output
    assert "50 hours" in output


def test_ask_refuses_what_the_manuals_do_not_cover(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    assert main(["ask", "how do I bake sourdough bread", "--index", str(index_dir)]) == 0

    output = capsys.readouterr().out
    assert "grounded: False" in output
    assert "could not find" in output


def test_eval_retrieval_reports_failures(
    manuals_dir: Path,
    index_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit code 1 on any failure, so CI can gate on it."""
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "description": "two questions, one of which retrieval cannot answer",
                "questions": [
                    {
                        "id": "ok",
                        "language": "en",
                        "question": "how often do I clean the chuck",
                        "answerable": True,
                        "expected_source": "drill.md",
                        "expected_location_contains": "Maintenance",
                        "expected_answer_contains": ["50 hours"],
                    },
                    {
                        "id": "impossible",
                        "language": "en",
                        "question": "how often do I clean the chuck",
                        "answerable": False,
                        "expected_source": None,
                        "expected_location_contains": None,
                        "expected_answer_contains": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    exit_code = main(
        [
            "eval-retrieval",
            "--index",
            str(index_dir),
            "--questions",
            str(questions),
            "--set",
            "all",
            "--json-out",
            str(tmp_path / "report.json"),
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "passed            : 1/2" in output
    assert "[impossible]" in output
    assert (tmp_path / "report.json").is_file()


def test_the_fake_and_openai_backends_use_different_index_directories() -> None:
    """Their vectors are not comparable, so they must not share a directory."""
    from tool_manuals_rag.composition import index_dir_for
    from tests.settings_support import IsolatedSettings

    fake = IsolatedSettings(embedding_backend="fake", index_dir=Path("data/index"))
    real = IsolatedSettings(embedding_backend="openai", index_dir=Path("data/index"))

    assert index_dir_for(fake) == Path("data/index/fake")
    assert index_dir_for(real) == Path("data/index/openai")
    assert index_dir_for(fake) != index_dir_for(real)


def test_eval_retrieval_runs_the_tuning_set_by_default(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The held-out questions must not be swept up by an ordinary run."""
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    main(["eval-retrieval", "--index", str(index_dir)])

    output = capsys.readouterr().out
    # The count is not asserted: the set grows as reserved questions are
    # promoted. What matters is which set ran.
    assert "Question set:    tuning (" in output
    assert "drill-bit-clicks" not in output


def test_eval_retrieval_can_run_the_held_out_set(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    main(["eval-retrieval", "--index", str(index_dir), "--set", "held-out"])

    output = capsys.readouterr().out
    assert "Question set:    held-out (" in output
    assert "drill-bit-clicks" in output
    assert "chuck-cleaning" not in output


def test_eval_retrieval_reports_file_and_section_separately(
    manuals_dir: Path,
    index_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two numbers, not one: the manual and the section inside it."""
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    main(["eval-retrieval", "--index", str(index_dir), "--set", "all"])

    output = capsys.readouterr().out
    assert "right manual" in output
    assert "right section" in output


ANSWER_QUESTIONS = {
    "description": "one answerable question and one the manuals do not cover",
    "questions": [
        {
            "id": "ok",
            "language": "en",
            "question": "how often do I clean the chuck",
            "answerable": True,
            "expected_source": "drill.md",
            "expected_location_contains": "Maintenance",
            "expected_answer_contains": ["50 hours"],
        },
        {
            "id": "unanswerable",
            "language": "en",
            "question": "how do I bake sourdough bread at home",
            "answerable": False,
            "expected_source": None,
            "expected_location_contains": None,
            "expected_answer_contains": [],
        },
    ],
}


@pytest.fixture
def answer_questions(tmp_path: Path) -> Path:
    path = tmp_path / "answer-questions.json"
    path.write_text(json.dumps(ANSWER_QUESTIONS), encoding="utf-8")
    return path


def test_eval_answers_sends_nothing_without_yes(
    manuals_dir: Path,
    index_dir: Path,
    answer_questions: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The money gate. Exit code 2, not 0: a dry run is not a completed run,
    and a script that treated it as one would report a score nobody measured.
    """
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()

    exit_code = main(
        [
            "eval-answers",
            "--index",
            str(index_dir),
            "--questions",
            str(answer_questions),
            "--set",
            "all",
        ]
    )

    assert exit_code == 2
    output = capsys.readouterr().out
    assert "Dry run" in output
    assert "at most 2 chat completions" in output
    assert "Nothing was sent" in output


def test_eval_answers_writes_the_answers_to_read_and_to_compare(
    manuals_dir: Path,
    index_dir: Path,
    answer_questions: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With the fake model this costs nothing, which is the point: the whole
    command is exercised without a key."""
    _ingest(manuals_dir, index_dir)
    capsys.readouterr()
    out = tmp_path / "answers.json"

    exit_code = main(
        [
            "eval-answers",
            "--index",
            str(index_dir),
            "--questions",
            str(answer_questions),
            "--set",
            "all",
            "--out",
            str(out),
            "--yes",
        ]
    )

    output = capsys.readouterr().out
    assert exit_code in (0, 1)
    assert "right datum" in output
    assert "right citation" in output
    assert "refused" in output
    assert "language" in output

    assert out.is_file()
    assert out.with_suffix(".md").is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["chat_model"] == "fake-first-excerpt"
    # The whole answer is in the report: the numbers can be checked by reading.
    assert saved["results"][0]["answer"]
    readable = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "## ok" in readable
    assert "## unanswerable" in readable


def test_compare_answers_needs_no_index_and_no_backend(
    manuals_dir: Path,
    index_dir: Path,
    answer_questions: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Comparing two saved runs reads files only, so it works with no key,
    no index and no network."""
    _ingest(manuals_dir, index_dir)
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    for out in (left, right):
        main(
            [
                "eval-answers",
                "--index",
                str(index_dir),
                "--questions",
                str(answer_questions),
                "--set",
                "all",
                "--out",
                str(out),
                "--yes",
            ]
        )
    capsys.readouterr()

    assert main(["compare-answers", str(left), str(right)]) == 0
    output = capsys.readouterr().out
    assert "ok" in output
    assert "fixed by the right-hand run : 0" in output
