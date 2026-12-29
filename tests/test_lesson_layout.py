"""Check that Python experiment scripts can import their library code safely."""

import runpy
from pathlib import Path

import pytest

LESSONS = Path(__file__).resolve().parents[1] / "lessons"
EXPERIMENTS = sorted(LESSONS.glob("*/*.py"))


def test_all_numbered_experiments_are_present():
    assert [int(path.stem[:2]) for path in EXPERIMENTS] == list(range(1, 29))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_experiment_imports_without_running(path):
    # Do not execute main(): future model functions are intentionally unsolved.
    namespace = runpy.run_path(str(path), run_name="lesson_import_check")
    assert callable(namespace["main"])
