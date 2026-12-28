"""Recompute the main results of the paper from the saved runs. No GPU needed.

python analyze.py
"""

import argparse

from scipy import stats

from phantom_winners.runs import final_accuracy
from phantom_winners.stats import bias_ratio, ct_did, paired_interval, seeds_needed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="results/factorial")
    parser.add_argument("--control-c", default="results/control_c")
    parser.add_argument("--control-f", default="results/control_f")
    args = parser.parse_args()

    folders = {
        "mismatched": args.runs,
        "matched": args.runs,
        "control_c": args.control_c,
        "control_f": args.control_f,
    }
    bas = {path: final_accuracy(f, path, "bas_grpo") for path, f in folders.items()}
    dr = {path: final_accuracy(f, path, "dr_grpo") for path, f in folders.items()}
    lead = {path: bas[path] - dr[path] for path in folders}

    print("Held-out accuracy after 40 updates (%), mean over seeds")
    print(f"{'':12}{'BAS-GRPO':>10}{'Dr.GRPO':>10}")
    for path in folders:
        print(f"{path:12}{bas[path].mean():10.1f}{dr[path].mean():10.1f}")

    print("\nLead of BAS-GRPO over Dr.GRPO, points with 95% interval")
    for path in folders:
        print(f"{path:12}{paired_interval(lead[path])}")

    print("\nDifferential trainer bias (DTB), mismatched path against each clean path")
    bias = {}
    for path in ("matched", "control_c", "control_f"):
        bias[path] = ct_did(bas["mismatched"], dr["mismatched"], bas[path], dr[path])
        p_value = stats.wilcoxon(bias[path]).pvalue
        print(f"{path:12}{paired_interval(bias[path])}   Wilcoxon p = {p_value:.3f}")

    print("\nGain of Dr.GRPO when the mismatch is removed")
    for path in ("matched", "control_c", "control_f"):
        print(f"{path:12}{paired_interval(dr[path] - dr['mismatched'])}")

    ratio = bias_ratio(bias["matched"], lead["mismatched"])
    print(f"\nTrainer bias ratio: {ratio.mean:.2f} [{ratio.low:.2f}, {ratio.high:.2f}]")

    deviation = bias["matched"].std(ddof=1)
    print(f"\nSeeds needed for 80% power (standard deviation {deviation:.1f} points)")
    for effect in (20, 10, 5):
        print(f"{effect:3d} points: {seeds_needed(effect, deviation)} seeds")


if __name__ == "__main__":
    main()
