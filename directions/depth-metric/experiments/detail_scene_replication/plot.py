"""Plot MAE gains from the two room-disjoint NYU samples."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[3] / "P3/depth_detail_accuracy"
TEAL = "#006d71"
BLUE = "#3962a0"


def load_rooms(path):
    rooms = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            scene, policy = row["scene"], row["policy"]
            assert policy not in rooms.setdefault(scene, {})
            rooms[scene][policy] = float(row["mae_mm"])
    return rooms


def gain(rooms, policy):
    values = np.array([rooms[k]["O"] - rooms[k][policy] for k in sorted(rooms)])
    assert np.isfinite(values).all()
    return values


def main():
    old = load_rooms(PREVIOUS / "room_metrics.csv")
    new = load_rooms(HERE / "room_metrics.csv")
    assert (len(old), len(new)) == (84, 131) and not (old.keys() & new.keys())
    old_gains = gain(old, "incoherent_soft")
    fused = gain(new, "incoherent_soft")
    single = gain(new, "incoherent_single")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 5.1), width_ratios=(1.19, 1))
    fig.subplots_adjust(left=.108, right=.97, bottom=.19, top=.79, wspace=.32)
    fig.suptitle("NYU metric depth after suppressing low-coherence luminance detail",
                 x=.06, y=.97, ha="left", fontsize=16, fontweight="bold")
    fig.text(.06, .89, "Gain = original MAE minus tested MAE. Positive values mean lower error.", fontsize=11)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    ax.set_title("A   Gain with the two-view average", loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.axvline(0, color="#555555", lw=1)
    ax.grid(axis="x", alpha=.2)
    jitter = np.random.default_rng(42)
    for y, values, color in ((1, old_gains, BLUE), (0, fused, TEAL)):
        ax.scatter(values, y + jitter.uniform(-.11, .11, size=len(values)), color=color,
                   s=16, alpha=.56, edgecolors="none", zorder=2)
        ax.scatter(values.mean(), y - .19, marker="D", s=46, c=color, edgecolors="black",
                   linewidths=.65, zorder=3)
        ax.text(.015, y + .21, f"Mean {values.mean():+.2f} mm   ·   {int((values>0).sum())}/{len(values)} improved",
                transform=ax.get_yaxis_transform(), color=color, ha="left", va="bottom", fontsize=9)
    ax.set_ylim(-.38, 1.48)
    ax.set_yticks([1, 0], ["Initial\n84 rooms", "Replication\n131 rooms"])
    ax.set_xlabel("MAE gain per room (mm)")
    ax.text(0, -.19, "Each dot is one room. Diamonds mark sample means.", transform=ax.transAxes, fontsize=9)

    bx.set_title("B   One vs. two views in the replication", loc="left", fontsize=12, fontweight="bold", pad=12)
    extent = [min(single.min(), fused.min(), 0), max(single.max(), fused.max(), 0)]
    pad = .09 * max(1., extent[1] - extent[0])
    limits = (extent[0]-pad, extent[1]+pad)
    bx.axhline(0, color="#aaaaaa", lw=.8)
    bx.axvline(0, color="#aaaaaa", lw=.8)
    bx.plot(limits, limits, linestyle="--", color="#555555", lw=1, label="Equal MAE gain")
    bx.scatter(single, fused, s=20, alpha=.63, color=TEAL, linewidths=0, label="One room")
    bx.scatter(single.mean(), fused.mean(), marker="D", s=48, c="#111111",
               edgecolors="white", linewidths=.7, zorder=4, label="Sample mean")
    bx.set(xlim=limits, ylim=limits, aspect="equal", xlabel="Edited view alone: gain (mm)",
           ylabel="Original + edited average: gain (mm)")
    bx.legend(loc="upper left", fontsize=8, frameon=False)
    target = HERE / "figures/room_gains.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
