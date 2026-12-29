import json
import subprocess
import sys
from pathlib import Path

import pytest

from data.generate_tickets import ISSUES
from src.evaluate import round_down
from src.gate import find_failures

MINIMUMS = json.loads(Path("config/gate.json").read_text())


def scores(macro_f1=0.92, **recall):
    return {"macro_f1": macro_f1, "recall": {**{c: 0.9 for c in MINIMUMS["categories"]}, **recall}}


def run_gate(metrics_path):
    return subprocess.run([sys.executable, "src/gate.py", "--metrics", str(metrics_path)], capture_output=True, text=True)


def test_gate_covers_every_category():
    assert set(MINIMUMS["categories"]) == set(ISSUES)


def test_good_scores_pass():
    assert find_failures(scores(), MINIMUMS) == []


def test_scores_equal_to_the_minimum_pass():
    assert find_failures({"macro_f1": 0.85, "recall": {c: 0.80 for c in ISSUES}}, MINIMUMS) == []


def test_scores_are_never_rounded_up():
    assert round_down(0.84996) == 0.8499


def test_one_weak_category_is_rejected():
    assert find_failures(scores(Billing=0.79), MINIMUMS) == ["recall for Billing is 0.79, minimum is 0.8"]


@pytest.mark.parametrize("macro_f1", [0.84, None, float("nan"), 92])
def test_low_or_unusable_overall_score_is_rejected(macro_f1):
    assert len(find_failures(scores(macro_f1), MINIMUMS)) == 1


def test_missing_category_is_rejected():
    metrics = scores()
    del metrics["recall"]["Delivery"]
    assert find_failures(metrics, MINIMUMS) == ["recall for Delivery is missing"]


def test_rejection_stops_with_an_error(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(scores()))
    bad.write_text(json.dumps(scores(macro_f1=0.2)))
    assert run_gate(good).returncode == 0
    assert run_gate(bad).returncode == 1
    assert run_gate(tmp_path / "missing.json").returncode == 1
