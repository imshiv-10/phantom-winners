"""The saved runs must give the numbers printed in the paper."""

from pathlib import Path

import pytest

from phantom_winners.runs import final_accuracy
from phantom_winners.stats import bias_ratio, ct_did, paired_interval, seeds_needed

RESULTS = Path(__file__).parent.parent / "results"
FOLDERS = {
    "mismatched": RESULTS / "factorial",
    "matched": RESULTS / "factorial",
    "control_c": RESULTS / "control_c",
    "control_f": RESULTS / "control_f",
}


def lead(path):
    folder = FOLDERS[path]
    return final_accuracy(folder, path, "bas_grpo") - final_accuracy(
        folder, path, "dr_grpo"
    )


def bias(path):
    rules = ("bas_grpo", "dr_grpo")
    flawed = [final_accuracy(FOLDERS["mismatched"], "mismatched", rule) for rule in rules]
    clean = [final_accuracy(FOLDERS[path], path, rule) for rule in rules]
    return ct_did(*flawed, *clean)


def check(interval, mean, low, high):
    assert (interval.mean, interval.low, interval.high) == pytest.approx(
        (mean, low, high), abs=0.051
    )


def test_leads():
    check(paired_interval(lead("mismatched")), 17.9, 6.9, 29.0)
    check(paired_interval(lead("matched")), -1.7, -11.9, 8.5)
    check(paired_interval(lead("control_c")), 2.1, -5.8, 10.0)
    check(paired_interval(lead("control_f")), 2.0, -1.5, 5.6)


def test_differential_trainer_bias():
    check(paired_interval(bias("matched")), 19.6, 6.0, 33.3)
    check(paired_interval(bias("control_c")), 15.8, 5.2, 26.5)
    check(paired_interval(bias("control_f")), 15.9, 5.0, 26.8)


def test_bias_ratio():
    ratio = bias_ratio(bias("matched"), lead("mismatched"))
    assert (ratio.mean, ratio.low, ratio.high) == pytest.approx(
        (1.09, 0.50, 2.01), abs=0.006
    )


def test_seeds_needed():
    deviation = bias("matched").std(ddof=1)
    assert [seeds_needed(effect, deviation) for effect in (20, 10, 5)] == [15, 54, 210]
