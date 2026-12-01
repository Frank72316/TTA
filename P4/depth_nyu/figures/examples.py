"""Prepare and render three representative examples from the frozen NYU holdout."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
CACHE = STUDY / "runtime" / "cache"
DATA = STUDY / "runtime" / "example_maps.npz"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(args):
    import numpy as np
    from PIL import Image
    from scipy.ndimage import find_objects, label
    from scipy.stats import rankdata

    from P4.assessment import digest
    from P4.baseline import predict
    from P4.depth_nyu.evaluate import COLUMNS, read_maps
    from P4.risk import risk_groups, summarize_groups

    holdout = STUDY / "holdout"
    summary = json.loads((holdout / "summary.json").read_text(encoding="utf-8"))
    source_lock = json.loads((STUDY / "source_lock.json").read_text(encoding="utf-8"))
    identity = summary["identity"]
    manifest = STUDY / "split_manifest.csv"
    fit_path = STUDY / "fit.json"
    ledger_path = holdout / "holdout_prediction_files.csv"
    checks = (
        (manifest, identity["manifest_sha256"]),
        (fit_path, identity["fit_sha256"]),
        (ledger_path, identity["inference_run"]["prediction_files_sha256"]),
        (args.archive, source_lock["archive_sha256"]),
    )
    for path, expected in checks:
        if digest(path) != expected:
            raise ValueError(f"Frozen example input changed: {path}")
    models = json.loads(fit_path.read_text(encoding="utf-8"))["models"]
    source = {r["frame"]: dict(r, signature=identity["inference_signature"])
              for r in csv_rows(manifest) if r["split"] == "holdout"}
    ledger = {r["frame"]: r for r in csv_rows(ledger_path)}
    metrics = {frame: {} for frame in source}
    for row in csv_rows(holdout / "per_image.csv"):
        if row["target"] == "absrel" and row["layer"] == "all" and row["method"] in ("B", "C"):
            metrics[row["frame"]][row["method"]] = row
    gains = {frame: float(r["B"]["aurc"]) - float(r["C"]["aurc"]) for frame, r in metrics.items()}
    ordered = sorted(gains, key=lambda frame: (gains[frame], frame))
    indices = (-1, (len(ordered) - 1) // 2, 0)
    roles = ("Largest gain", "Lower median", "Smallest gain")
    arrays = {key: [] for key in ("rgb", "absrel", "B", "C", "outline")}
    cases = []

    with ZipFile(args.archive) as archive:
        for role, index in zip(roles, indices):
            frame = ordered[index]
            row = source[frame]
            if digest(CACHE / row["cache_file"]) != ledger[frame]["npz_sha256"]:
                raise ValueError(f"Prediction cache changed for {frame}")
            _, _, _, _, valid, loss, features, provenance = read_maps(row, CACHE)
            with Image.open(BytesIO(archive.read(row["rgb_member"]))) as image:
                rgb = np.asarray(image.convert("RGB"))
            if sha256(rgb.tobytes()).hexdigest() != provenance["rgb_sha256"]:
                raise ValueError(f"Original RGB identity changed for {frame}")
            arrays["rgb"].append(rgb[:, 26:614])
            arrays["absrel"].append(np.where(valid, loss, np.nan).astype(np.float32))
            copies = int(valid.sum())
            keep = (70 * copies + 99) // 100
            shared = valid & (loss > .2)
            for method in ("B", "C"):
                scores = predict(models[method], features[..., :len(COLUMNS[method])])[valid]
                aurc, curve = summarize_groups(*risk_groups(scores, loss[valid]))
                locked = metrics[frame][method]
                np.testing.assert_allclose([aurc, curve[69]], [float(locked["aurc"]), float(locked["risk70"])],
                                           rtol=0, atol=1e-8)
                threshold = np.partition(scores, keep - 1)[keep - 1]
                shared[valid] &= scores < threshold
                rank_map = np.full(valid.shape, np.nan, dtype=np.float32)
                rank_map[valid] = (rankdata(scores, method="average") - .5) / copies
                arrays[method].append(rank_map)
            labels, _ = label(shared)
            areas = np.bincount(labels.ravel())
            areas[0] = 0
            largest = int(areas.argmax())
            if not largest:
                raise ValueError(f"No shared high-error region in {frame}")
            yy, xx = find_objects(labels)[largest - 1]
            arrays["outline"].append(labels == largest)
            cases.append({"role": role, "frame": frame, "scene": row["scene"], "gain": gains[frame],
                          "shared_missed": int(shared.sum()), "largest_missed": int(areas[largest]),
                          "bbox_native_xyxy": [xx.start + 26, yy.start, xx.stop + 26, yy.stop]})
    args.maps.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.maps, **{name: np.stack(data) for name, data in arrays.items()},
                        cases=json.dumps(cases))
    print(json.dumps(cases, indent=2))


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    import numpy as np

    dark, muted, outline = "#253343", "#56667A", "#59F0FA"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": dark,
                         "axes.labelcolor": dark, "xtick.color": dark})
    with np.load(args.maps, allow_pickle=False) as maps:
        cases = json.loads(maps["cases"].item())
        fig = plt.figure(figsize=(13.2, 9.1), facecolor="white")
        grid = fig.add_gridspec(3, 5, left=.034, right=.985, top=.829, bottom=.157,
                               width_ratios=[.64, 1, 1, 1, 1], wspace=.035, hspace=.07)
        fig.text(.034, .945, "NYU Depth V2 · Representative error localization",
                 fontsize=20, weight="bold")
        fig.text(.034, .904, "Frozen holdout examples selected by the original-depth AURC gain (B − C).",
                 fontsize=11, color=muted)
        headings = ("Original RGB", "Original AbsRel", "B · Equal-budget risk", "C · Risk with flip disagreement")
        for i, case in enumerate(cases):
            labels = fig.add_subplot(grid[i, 0])
            labels.set_axis_off()
            labels.text(0, .79, case["role"], weight="bold", fontsize=11)
            labels.text(0, .64, case["frame"], fontsize=10.5)
            labels.text(0, .53, case["scene"], fontsize=9, color=muted)
            labels.text(0, .36, f'B − C  {case["gain"]:+.5f}', fontsize=10)
            labels.text(0, .22, f'{case["shared_missed"]:,} jointly missed', fontsize=8.8, color=muted)
            for j, key in enumerate(("rgb", "absrel", "B", "C")):
                axis = fig.add_subplot(grid[i, j + 1])
                if i == 0:
                    axis.set_title(headings[j], weight="semibold", fontsize=10.5, pad=8)
                if key == "rgb":
                    axis.imshow(maps[key][i])
                elif key == "absrel":
                    error_panel = axis.imshow(maps[key][i], cmap="magma", vmin=0, vmax=.8)
                else:
                    rank_panel = axis.imshow(maps[key][i], cmap="cividis", vmin=0, vmax=1)
                axis.contour(maps["outline"][i], levels=[.5], colors=[outline], linewidths=.8)
                axis.set_axis_off()
        error_bar = fig.colorbar(error_panel, cax=fig.add_axes([.412, .093, .18, .015]),
                                 orientation="horizontal", ticks=[0, .2, .4, .6, .8], extend="max")
        error_bar.set_label("Original absolute relative error")
        rank_bar = fig.colorbar(rank_panel, cax=fig.add_axes([.631, .093, .35, .015]),
                                orientation="horizontal", ticks=[0, .25, .5, .7, 1],
                                format=PercentFormatter(1))
        rank_bar.set_label("Within-image risk percentile")
        fig.legend([Line2D([0], [0], color=outline, linewidth=2, markeredgecolor=dark)],
                   ["Largest patch retained by both rankings at 70% coverage with original AbsRel > 0.2"],
                   loc="lower left", bbox_to_anchor=(.028, .007), frameon=False,
                   fontsize=10, handlelength=2.2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=155, facecolor="white")
        plt.close(fig)
    print(args.output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "render"))
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--archive", type=Path, default=STUDY / "runtime/data/nyu-depth-png.zip")
    parser.add_argument("--maps", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "error_localization.png")
    args = parser.parse_args()
    if args.packages:
        sys.path.append(str(args.packages.resolve()))
    (prepare if args.command == "prepare" else render)(args)


if __name__ == "__main__":
    main()
