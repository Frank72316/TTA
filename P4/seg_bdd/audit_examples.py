"""Select and render frozen BDD100K error-localization examples after scoring."""

import argparse
import csv
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
METHODS = ("entropy", "support_flip")


def retained_and_rank(scores):
    """Return fractional retention at the tie boundary and midrank percentiles."""
    count = len(scores)
    retained = (70 * count + 99) // 100
    _, inverse, size = np.unique(scores, return_inverse=True, return_counts=True)
    end = np.cumsum(size)
    start = end - size
    weight = np.clip((retained - start) / size, 0, 1)
    percentile = (start + end) / (2 * count)
    return weight[inverse], percentile[inverse]


def pick_examples(per_image, frame_ids):
    data = {}
    with per_image.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["target"] == "error" and row["layer"] == "all" and row["method"] in METHODS:
                metrics = data.setdefault(row["frame"], {})
                if row["method"] in metrics:
                    raise ValueError(f"Duplicate risk row for {row['frame']}")
                metrics[row["method"]] = {key: float(row[key]) for key in ("aurc", "risk70")}
    if set(data) != set(frame_ids) or any(set(row) != set(METHODS) for row in data.values()):
        raise ValueError("Expected two full-frame risk rows for every held-out image")
    gains = {frame: values[METHODS[0]]["aurc"] - values[METHODS[1]]["aurc"] for frame, values in data.items()}
    ordered = sorted(gains, key=lambda frame: (gains[frame], frame))
    return (
        ("Largest gain", ordered[-1], gains[ordered[-1]]),
        ("Median gain", ordered[(len(ordered) - 1) // 2], gains[ordered[(len(ordered) - 1) // 2]]),
        ("Smallest gain", ordered[0], gains[ordered[0]]),
        ("First held-out ID", min(frame_ids), gains[min(frame_ids)]),
    ), data


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with args.manifest.open(encoding="utf-8", newline="") as stream:
        records = [row for row in csv.DictReader(stream, delimiter="\t") if row["split"] == "val"]
    source = {row["frame_id"]: row for row in records}
    if len(source) != len(records):
        raise ValueError("Duplicate frame ID in the frozen holdout")
    run = json.loads((args.cache / "val_prepare.json").read_text(encoding="utf-8"))
    ledger_path = args.cache / "val_prediction_files.csv"
    if run["prediction_files_sha256"] != digest(ledger_path) or run["failures"]:
        raise ValueError("Incomplete or mismatched holdout inference")
    with ledger_path.open(encoding="utf-8", newline="") as stream:
        ledger = {r["frame"]: r for r in csv.DictReader(stream)}
    if set(ledger) != set(source):
        raise ValueError("Risk cache inventory does not cover the frozen holdout")
    cases, per_image = pick_examples(args.results / "per_image.csv", source.keys())
    args.out.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(4, 4, figsize=(13, 8.8), layout="constrained")
    titles = ("Original RGB", "Original errors", "Entropy risk percentile", "O+flip risk percentile")
    for axis, title in zip(axes[0], titles):
        axis.set_title(title, fontsize=10, fontweight="medium")
    diagnostics = []
    with ZipFile(args.rgb) as images:
        for index, (name, frame, gain) in enumerate(cases):
            row = source[frame]
            raw = images.read(row["image_path"])
            if sha256(raw).hexdigest() != row["image_sha256"]:
                raise ValueError(f"RGB identity changed for {frame}")
            with Image.open(BytesIO(raw)) as image:
                rgb = np.asarray(image.convert("RGB"))
            path = args.cache / "val" / (frame + ".npz")
            if digest(path) != ledger[frame]["sha256"]:
                raise ValueError(f"Prediction cache changed for {frame}")
            with np.load(path, allow_pickle=False) as cache:
                truth = cache["truth"]
                target = cache["error"]
                high_conf = cache["maxprob_risk"] <= 0.10
                raw_scores = {method: cache[method] for method in METHODS}
            valid = truth != 255
            error = valid & target
            confidence_error = error & high_conf
            ranks, retain = {}, {}
            for method, score in raw_scores.items():
                weight, percentile = retained_and_rank(score[valid])
                observed = float(np.average(target[valid], weights=weight))
                np.testing.assert_allclose(observed, per_image[frame][method]["risk70"], rtol=0, atol=1e-8)
                rank_map = np.full(valid.shape, np.nan)
                rank_map[valid] = percentile
                retain_map = np.zeros(valid.shape)
                retain_map[valid] = weight
                ranks[method] = rank_map
                retain[method] = retain_map
            missed = confidence_error & (retain["entropy"] == 1) & (retain["support_flip"] == 1)
            overlay = rgb.astype(np.float32) / 255
            overlay[error] = .35 * overlay[error] + .65 * np.array([.96, .45, .19])
            overlay[missed] = .15 * overlay[missed] + .85 * np.array([.83, .08, .54])
            axis_rgb, axis_error, axis_entropy, axis_support = axes[index]
            axis_rgb.imshow(rgb)
            axis_error.imshow(overlay)
            for axis, method in zip((axis_entropy, axis_support), METHODS):
                axis.imshow(ranks[method], cmap="cividis", vmin=0, vmax=1)
            for axis in axes[index]:
                axis.set(xticks=[], yticks=[])
                for spine in axis.spines.values():
                    spine.set_visible(False)
            axis_rgb.set_xlabel(f"{name} · {frame}\n{row['weather']} · entropy − O+flip AURC {gain:+.5f}",
                                fontsize=8)
            diagnostics.append({
                "role": name, "frame": frame, "cluster": row["cluster_id"], "weather": row["weather"],
                "gain_aurc": gain, "valid_pixels": int(valid.sum()), "original_errors": int(error.sum()),
                "high_confidence_errors": int(confidence_error.sum()),
                "high_confidence_errors_guaranteed_retained_by_both_at_70": int(missed.sum()),
                "metrics": per_image[frame],
            })
            np.savez_compressed(args.out / (frame + ".npz"), **raw_scores, truth=truth,
                                error=target, high_confidence=high_conf)
    figure.suptitle("BDD100K held-out error localization", fontsize=15, fontweight="medium")
    figure.supxlabel("Orange · original error     Magenta · high-confidence error retained by both methods at 70% coverage"
                     "     Brighter percentile · greater predicted risk", fontsize=9)
    figure.savefig(args.out / "error_localization.png", dpi=160, facecolor="white")
    plt.close(figure)
    metadata = {"cases": diagnostics, "selection": "AURC gain order, ID tie-break, first val ID fixed"}
    (args.out / "examples.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and plotted {len(diagnostics)} matchable risk examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "runtime" / "audit" / "split_manifest.tsv")
    parser.add_argument("--cache", type=Path, default=HERE / "runtime" / "cache")
    parser.add_argument("--rgb", type=Path, default=HERE / "runtime" / "data" / "bdd100k_images_10k.zip")
    parser.add_argument("--results", type=Path, default=HERE / "runtime" / "results")
    parser.add_argument("--out", type=Path, default=HERE / "runtime" / "examples")
    render(parser.parse_args())


if __name__ == "__main__":
    main()
