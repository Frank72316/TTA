"""Show the paired interior advantage in each task's own units."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "summary.csv").open(encoding="utf8", newline="") as f:
        effects = {(r["metric"], r["term"]): r for r in csv.DictReader(f) if r["cohort"] == "all"}
    conditions = [("true_soft", "Aligned, attenuate"), ("shift_soft", "Shifted, attenuate"),
                  ("true_sharp", "Aligned, sharpen"), ("shift_sharp", "Shifted, sharpen")]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.35), sharey=True)
    fig.subplots_adjust(left=.20, right=.98, bottom=.22, top=.73, wspace=.2)
    for ax, metric, title, unit in zip(axs, ("mae_mm", "boundary_f1"),
                                      ("Metric depth", "Semantic boundaries"),
                                      ("MAE reduction (mm)", "F1 gain (percentage points)")):
        ax.axvline(0, lw=1, color=".55")
        for i, (condition, label) in enumerate(conditions):
            row = effects[metric, "core_advantage_" + condition]
            mean, lo, hi = [float(row[k]) for k in ("estimate", "ci_low", "ci_high")]
            color = "#006b70" if condition.startswith("true") else "#7a8490"
            ax.errorbar(mean, 3-i, xerr=[[mean-lo], [hi-mean]], fmt="o", capsize=3, color=color)
        ax.set_yticks([3, 2, 1, 0], labels=[label for _, label in conditions])
        ax.set_ylim(-.6, 3.6)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(unit, fontsize=10)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Interior versus contour edits  |  215 NYU rooms", fontsize=14, y=.98)
    fig.text(.5, .85, "Positive favors the interior; bars show paired 95% room intervals.",
             ha="center", fontsize=10)
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "paired_effects.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
