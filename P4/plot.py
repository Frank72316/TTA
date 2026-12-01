"""Draw held-out P4 risk–coverage curves from the archived CSV tables."""

import argparse
import csv
import math
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
COVERAGE = tuple(range(1, 101))
LAYERS = ("all", "boundary", "interior")
TRACKS = {
    "nyu": {
        "title": "NYU Depth V2 · Error risk and pixel coverage",
        "target": "absrel",
        "scale": 1,
        "risk_label": "Mean absolute relative error",
        "gain_label": "AbsRel reduction",
        "layers": ("All valid pixels", "Depth boundaries", "Interior"),
        "methods": (
            ("B", "B · Equal-budget baseline", "#AC4928", "--"),
            ("C", "C · Add flip disagreement", "#176388", "-"),
            ("S", "S · Single-image baseline", "#6E7786", "-."),
            ("oracle", "Oracle", "#344252", ":"),
        ),
    },
    "bdd": {
        "title": "BDD100K · Error risk and pixel coverage",
        "target": "error",
        "scale": 100,
        "risk_label": "Pixel error rate",
        "gain_label": "Error reduction (pp)",
        "layers": ("All valid pixels", "Semantic boundaries", "Interior"),
        "methods": (
            ("entropy", "Original entropy", "#AC4928", "--"),
            ("support_flip", "Original-class support across both views", "#176388", "-"),
            ("oracle", "Oracle", "#344252", ":"),
        ),
    },
}


def load_curves(path, track):
    methods = {method for method, *_ in track["methods"]}
    curves = {(layer, method): {} for layer in LAYERS for method in methods}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["layer"], row["method"])
            if row["domain"] != "all" or row["target"] != track["target"] or key not in curves:
                continue
            cover, risk = int(row["coverage_percent"]), float(row["risk"])
            if cover not in COVERAGE or cover in curves[key] or not math.isfinite(risk) or risk < 0:
                raise ValueError(f"{path}: invalid curve value for {key} at {cover}%")
            curves[key][cover] = risk * track["scale"]
    for key, values in curves.items():
        if set(values) != set(COVERAGE):
            raise ValueError(f"{path}: incomplete coverages for {key}")
    return {key: [values[cover] for cover in COVERAGE] for key, values in curves.items()}


def plot(curves, track, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    text = "#253343"
    guide = "#ADB9C4"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": text,
        "axes.labelcolor": text,
        "axes.titlecolor": text,
        "axes.edgecolor": "#C2CBD3",
        "xtick.color": text,
        "ytick.color": text,
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(12.0, 6.4), sharex="col", sharey="row",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    fig.subplots_adjust(left=.087, right=.985, bottom=.135, top=.755, wspace=.15, hspace=.24)
    fig.text(.087, .945, track["title"], fontsize=20, weight="bold", ha="left")
    fig.text(.087, .901, "Held-out images weighted equally within each layer", color="#56667A", ha="left")
    baseline, alternative = (method for method, *_ in track["methods"][:2])
    gain_color = track["methods"][1][2]
    reference_indices = [cover - 1 for cover in (70, 80, 90)]
    for column, (layer, title) in enumerate(zip(LAYERS, track["layers"])):
        risk_axis, gain_axis = axes[:, column]
        risk_axis.set_title(title, fontsize=12, weight="semibold", loc="left", pad=9)
        for method, label, color, line in track["methods"]:
            risk_axis.plot(COVERAGE, curves[layer, method], color=color, linestyle=line,
                           linewidth=2.0, label=label, zorder=3)
        gains = [
            a - b for a, b in zip(curves[layer, baseline], curves[layer, alternative])
        ]
        gain_axis.axhline(0, color="#536171", linewidth=1.0, zorder=2)
        gain_axis.plot(COVERAGE, gains, color=gain_color, linewidth=2.0, zorder=3)
        gain_axis.scatter(
            [COVERAGE[i] for i in reference_indices], [gains[i] for i in reference_indices],
            color=gain_color, edgecolor="white", s=23, linewidth=.55, zorder=4,
        )
        for axis in (risk_axis, gain_axis):
            axis.set_xlim(1, 100)
            axis.set_xticks((1, 20, 40, 60, 80, 100))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(axis="y", color="#E5EAF0", linewidth=.8, zorder=0)
            for coverage in (70, 80, 90):
                axis.axvline(coverage, color=guide, linewidth=.7, linestyle=":", zorder=1)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=3, color=guide)
        gain_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    risk_max = max(max(series) for series in curves.values())
    axes[0, 0].set_ylim(0, risk_max * 1.06 if risk_max > 0 else 1)
    if track["scale"] == 100:
        axes[0, 0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[0, 0].set_ylabel(track["risk_label"])
    axes[1, 0].set_ylabel(track["gain_label"])
    fig.supxlabel("Retained valid pixels (%)", y=.062, fontsize=11, color=text)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.08, .873),
               ncols=len(handles), frameon=False, columnspacing=1.5, handlelength=2.7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white", format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("curves", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packages", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("output must be a PNG file")
    if args.packages:
        sys.path.append(str(args.packages.resolve()))
    config_dir = HERE / "runtime" / "mplconfig"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(config_dir))
    track = TRACKS[args.track]
    plot(load_curves(args.curves, track), track, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
