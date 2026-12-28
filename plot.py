"""Draw the main result (Figure 1) and the learning curves (Figure 4).

python plot.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phantom_winners.runs import EVALUATION_POINTS, accuracy_curves, final_accuracy
from phantom_winners.stats import ct_did, paired_interval

FACTORIAL = "results/factorial"
CONTROL_C = "results/control_c"
CONTROL_F = "results/control_f"
OUTPUT = Path("figures")

ORANGE, BLUE, INK, GRID = "#f47230", "#257de0", "#191919", "#e4e4e4"
RULES = [("bas_grpo", "BAS-GRPO", ORANGE), ("dr_grpo", "Dr.GRPO", BLUE)]


def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#999999",
            "axes.axisbelow": True,
        }
    )
    OUTPUT.mkdir(exist_ok=True)
    main_result()
    learning_curves()


def main_result():
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7, 3.2), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.1}
    )
    draw_means(left)
    draw_contrasts(right)
    save(figure, "main_result")


def draw_means(axis):
    """Mean accuracy of each rule on the two paths."""
    for rule, name, color in RULES:
        means = [
            final_accuracy(FACTORIAL, path, rule).mean()
            for path in ("matched", "mismatched")
        ]
        axis.plot([0, 1], means, color=color, linewidth=2.2, marker="o", markersize=7)
        axis.text(1.08, means[1], f"{name}\n{means[1]:.1f}", va="center")
        nudge = 1.3 if rule == "dr_grpo" else -1.3  # the two labels would overlap
        axis.text(-0.08, means[0] + nudge, f"{means[0]:.1f}", va="center", ha="right")
    axis.set_xticks([0, 1], ["matched\n$g_0$", "mismatched\n$g_1$"])
    axis.set_xlim(-0.4, 1.8)
    axis.set_ylim(30, 62)
    axis.set_ylabel("Held-out accuracy (%)")
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.tick_params(length=0)


def draw_contrasts(axis):
    """The leads and the bias estimates, each with its 95% interval."""
    folders = {
        "mismatched": FACTORIAL,
        "matched": FACTORIAL,
        "control_c": CONTROL_C,
        "control_f": CONTROL_F,
    }
    bas = {path: final_accuracy(f, path, "bas_grpo") for path, f in folders.items()}
    dr = {path: final_accuracy(f, path, "dr_grpo") for path, f in folders.items()}

    def bias(path):
        return ct_did(bas["mismatched"], dr["mismatched"], bas[path], dr[path])

    # From top to bottom.
    rows = [
        (
            "Lead of BAS-GRPO, mismatched $g_1$",
            bas["mismatched"] - dr["mismatched"],
            ORANGE,
        ),
        ("Lead of BAS-GRPO, matched $g_0$", bas["matched"] - dr["matched"], ORANGE),
        ("Differential trainer bias (DTB)", bias("matched"), INK),
        ("DTB, control $g_\\mathrm{c}$", bias("control_c"), INK),
        ("DTB, control $g_\\mathrm{f}$", bias("control_f"), INK),
    ]
    for position, (label, values, color) in enumerate(rows):
        height = len(rows) - 1 - position
        interval = paired_interval(values)
        axis.plot([interval.low, interval.high], [height] * 2, color=color, linewidth=2)
        axis.plot(interval.mean, height, "o", markersize=8, color=color)
        axis.text(-13, height + 0.3, label, bbox={"fc": "white", "ec": "none", "pad": 0.6})
        axis.text(36, height, f"${interval.mean:+.1f}$", va="center")
    axis.axvline(0, color="#777777", linewidth=0.8, zorder=0)
    axis.set_xlim(-14, 42)
    axis.set_ylim(-0.4, len(rows) - 0.25)
    axis.set_xticks([-10, 0, 10, 20, 30])
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Percentage points")
    axis.grid(axis="x", color=GRID, linewidth=0.6)
    axis.tick_params(length=0)


def learning_curves():
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    titles = {"mismatched": "Mismatched path $g_1$", "matched": "Matched path $g_0$"}
    for axis, (path, title) in zip(axes, titles.items()):
        for rule, name, color in RULES:
            curves = accuracy_curves(FACTORIAL, path, rule)
            axis.plot(EVALUATION_POINTS, curves.T, color=color, alpha=0.2, linewidth=0.8)
            axis.plot(
                EVALUATION_POINTS,
                curves.mean(axis=0),
                color=color,
                linewidth=2.4,
                marker="o",
                label=name,
            )
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xticks(EVALUATION_POINTS)
        axis.set_xlabel("Training updates")
        axis.set_ylim(0, 85)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.tick_params(length=0)
    axes[0].set_ylabel("Held-out accuracy (%)")
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
    save(figure, "learning_curves")


def save(figure, name):
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / f"{name}.{extension}", bbox_inches="tight", dpi=200)
    plt.close(figure)
    print(f"saved {OUTPUT / name}.png and .pdf")


if __name__ == "__main__":
    main()
