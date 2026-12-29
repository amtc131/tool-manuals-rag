"""Tests for the command line.

Ingestion deliberately has no endpoint, so the command line is its only
entry point and is worth testing as one.
"""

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
