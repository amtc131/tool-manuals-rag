"""Tests for lining up two evaluation runs.

The comparison is how a change to the embeddings or the floor is judged, so
it has to be right about which questions moved. An average that improves
while two questions silently break is not an improvement worth having.
"""

import json
from pathlib import Path

import pytest

from tool_manuals_rag.cli import main
from tool_manuals_rag.errors import InvalidRequestError
from tool_manuals_rag.rag.answer_evaluation import Stability
from tool_manuals_rag.rag.evaluation import Comparison


def _report(model: str, results: list[dict[str, object]]) -> dict[str, object]:
    return {"embedding_model": model, "results": results}


def _result(
    question_id: str,
    *,
    passed: bool,
    answerable: bool = True,
    file_rank: int | None = 1,
    section_rank: int | None = 1,
    held_out: bool = False,
    language: str = "en",
) -> dict[str, object]:
    return {
        "id": question_id,
        "language": language,
        "answerable": answerable,
        "held_out": held_out,
        "passed": passed,
        "file_found_at": file_rank,
        "section_found_at": section_rank,
    }


@pytest.fixture
def written(tmp_path: Path) -> "Written":
    return Written(tmp_path)


class Written:
    """Writes report files and hands back their paths."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def __call__(self, name: str, payload: dict[str, object]) -> Path:
        path = self._directory / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path


def test_it_lines_the_two_runs_up_by_question_id(written: Written) -> None:
    left = written("left", _report("fake", [_result("a", passed=False)]))
    right = written("right", _report("real", [_result("a", passed=True)]))

    comparison = Comparison.from_files(left, right)

    assert comparison.left_model == "fake"
    assert comparison.right_model == "real"
    assert comparison.order == ["a"]


def test_it_names_the_questions_the_right_hand_run_fixed(
    written: Written,
) -> None:
    left = written(
        "left",
        _report(
            "fake",
            [
                _result("fixed-one", passed=False),
                _result("already-fine", passed=True),
            ],
        ),
    )
    right = written(
        "right",
        _report(
            "real",
            [
                _result("fixed-one", passed=True),
                _result("already-fine", passed=True),
            ],
        ),
    )

    comparison = Comparison.from_files(left, right)

    assert comparison.moved(improved=True) == ["fixed-one"]
    assert comparison.moved(improved=False) == []


def test_it_names_the_questions_the_right_hand_run_broke(
    written: Written,
) -> None:
    """The point of the comparison: a better average can still break things."""
    left = written(
        "left",
        _report(
            "fake", [_result("kept", passed=True), _result("regressed", passed=True)]
        ),
    )
    right = written(
        "right",
        _report(
            "real", [_result("kept", passed=True), _result("regressed", passed=False)]
        ),
    )

    comparison = Comparison.from_files(left, right)

    assert comparison.moved(improved=False) == ["regressed"]
    assert comparison.moved(improved=True) == []


def test_a_question_in_only_one_report_is_reported_not_ignored(
    written: Written,
) -> None:
    """Two runs on different sets would otherwise look comparable."""
    left = written(
        "left", _report("fake", [_result("shared", passed=True), _result("extra", passed=True)])
    )
    right = written("right", _report("real", [_result("shared", passed=True)]))

    comparison = Comparison.from_files(left, right)

    assert comparison.order == ["shared"]
    assert comparison.only_in_one == ["extra"]


def test_two_reports_with_nothing_in_common_are_refused(
    written: Written,
) -> None:
    left = written("left", _report("fake", [_result("a", passed=True)]))
    right = written("right", _report("real", [_result("z", passed=True)]))

    with pytest.raises(InvalidRequestError, match="no question in common"):
        Comparison.from_files(left, right)


def test_held_out_questions_are_marked(written: Written) -> None:
    """So a reader can tell at a glance which rows were used for tuning."""
    left = written(
        "left", _report("fake", [_result("reserved", passed=False, held_out=True)])
    )
    right = written(
        "right", _report("real", [_result("reserved", passed=True, held_out=True)])
    )

    comparison = Comparison.from_files(left, right)

    assert comparison.left["reserved"]["held_out"] is True


# -- the command itself ---------------------------------------------------


def test_the_compare_command_prints_both_sides(
    written: Written, capsys: pytest.CaptureFixture[str]
) -> None:
    from tool_manuals_rag.cli import main

    left = written(
        "left",
        _report("fake", [_result("q1", passed=False, section_rank=None, file_rank=None)]),
    )
    right = written("right", _report("real", [_result("q1", passed=True)]))

    assert main(["compare", str(left), str(right)]) == 0

    output = capsys.readouterr().out
    assert "fake" in output
    assert "real" in output
    assert "q1" in output
    assert "FIXED" in output


def test_the_compare_command_needs_no_index_or_backend(
    written: Written, capsys: pytest.CaptureFixture[str]
) -> None:
    """It reads saved files, so it works when neither backend is reachable
    and costs nothing to run."""
    from tool_manuals_rag.cli import main

    left = written("left", _report("fake", [_result("q1", passed=True)]))
    right = written("right", _report("real", [_result("q1", passed=True)]))

    assert main(["compare", str(left), str(right)]) == 0


# -- repeated runs of the same set ----------------------------------------


def _answer_report(
    path: Path, verdicts: dict[str, bool], *, floor: float = 0.36
) -> Path:
    """A saved answer report where these questions passed or failed."""
    path.write_text(
        json.dumps(
            {
                "chat_model": "gpt-test",
                "min_score": floor,
                "results": [
                    {
                        "id": question_id,
                        "language": "en",
                        "held_out": False,
                        "passed": passed,
                    }
                    for question_id, passed in verdicts.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_stability_counts_how_often_each_question_passed(tmp_path: Path) -> None:
    """One run is not a measurement: the same prompt was answered correctly
    twice and refused once in this project."""
    paths = [
        _answer_report(tmp_path / "1.json", {"a": True, "b": True, "c": False}),
        _answer_report(tmp_path / "2.json", {"a": True, "b": False, "c": False}),
        _answer_report(tmp_path / "3.json", {"a": True, "b": True, "c": False}),
    ]

    stability = Stability.from_files(paths)

    assert stability.run_count == 3
    assert stability.passes("a") == 3
    assert stability.passes("b") == 2
    assert stability.passes("c") == 0
    assert stability.always == ["a"]
    assert stability.unstable == ["b"]
    assert stability.never == ["c"]


def test_runs_at_different_floors_are_refused(tmp_path: Path) -> None:
    """Repeat runs must differ in nothing but the run, or the spread is not
    the model's variance but the setting's effect."""
    paths = [
        _answer_report(tmp_path / "1.json", {"a": True}, floor=0.36),
        _answer_report(tmp_path / "2.json", {"a": False}, floor=0.30),
    ]

    with pytest.raises(InvalidRequestError) as raised:
        Stability.from_files(paths)

    assert "min_score" in raised.value.message


def test_a_single_run_cannot_be_called_stable(tmp_path: Path) -> None:
    with pytest.raises(InvalidRequestError):
        Stability.from_files([_answer_report(tmp_path / "1.json", {"a": True})])


def test_the_stability_command_reports_the_unstable_question(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit code 1: an unstable question means every other number in the
    run carries an error bar nobody measured."""
    paths = [
        _answer_report(tmp_path / "1.json", {"a": True, "b": True}),
        _answer_report(tmp_path / "2.json", {"a": True, "b": False}),
    ]

    exit_code = main(["stability", *[str(p) for p in paths]])

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "unstable      : 1 ['b']" in output
