"""Where runs are stored, and how to read them.

The published runs keep the short labels they were saved with. New runs from train.py
use the same labels, so analyze.py can read both.
"""

import json
from pathlib import Path

import numpy as np

SEEDS = range(401, 417)
EVALUATION_POINTS = (10, 20, 30, 40)

PATH_LABELS = {
    "mismatched": "adapter",
    "matched": "merged",
    "control_c": "hybrid",
    "control_f": "full",
}
RULE_LABELS = {"dr_grpo": "dr", "bas_grpo": "r24"}


def run_file(folder, path, rule, seed):
    return Path(folder) / f"{PATH_LABELS[path]}_{RULE_LABELS[rule]}_{seed}.json"


def save_run(filename, config, log, evaluations):
    accuracy = {update: sum(e) / len(e) for update, e in evaluations.items()}
    run = {
        "arm": RULE_LABELS[config.rule],
        "grad": PATH_LABELS[config.path],
        "lr": config.learning_rate,
        "seed": config.seed,
        "acc": accuracy,
        "per_q": evaluations,
        "log": log,
    }
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(json.dumps(run))


def accuracy_curves(folder, path, rule):
    """Held-out accuracy in percent: one row per seed, one column per evaluation."""
    curves = []
    for seed in SEEDS:
        run = json.loads(run_file(folder, path, rule, seed).read_text())
        curves.append([100 * run["acc"][str(update)] for update in EVALUATION_POINTS])
    return np.array(curves)


def final_accuracy(folder, path, rule):
    return accuracy_curves(folder, path, rule)[:, -1]
