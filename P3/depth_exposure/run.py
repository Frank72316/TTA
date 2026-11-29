"""Evaluate paired Middlebury exposures with the P3 metric-depth TTA policy."""

import argparse
from itertools import combinations
import json
import platform
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parent
P3 = ROOT.parent
INVENTORY = P3 / "depth_occlusion_context/scenes.csv"
sys.path.insert(0, str(P3))
from analyze_study import ci, draw_indices
from budget import digest, read_csv, write_csv, write_json
from depth import MODEL, REVISION, VIEWS, make_translation, read_image


DEFAULT_EXPOSURE = {"2005": 1, "2006": 2}
DEVELOPMENT_CLUSTERS = frozenset({
    "2005/Art", "2005/Dolls", "2005/Moebius",
    "2006/Aloe", "2006/Bowling", "2006/Flowerpots", "2006/Midd", "2006/Rocks",
})
SUBSETS = np.array([(0, *directions) for directions in combinations(range(1, len(VIEWS)), 3)])


def sources():
    return sorted(
        (row for row in read_csv(INVENTORY)
         if row["year"] in DEFAULT_EXPOSURE and row["include"] == "1"),
        key=lambda row: (row["year"], row["id"]),
    )


def inputs(archives, scene):
    year, name = scene["year"], scene["id"]
    filename = f"{name}-2views-3illum-3exp.zip"
    url = f"https://vision.middlebury.edu/stereo/data/scenes{year}/ThirdSize/zip-2views/{filename}"
    path = archives / f"{year}-{filename}"
    with ZipFile(path) as archive:
        offset = int(archive.read(f"{name}/dmin.txt"))
        disparity = np.asarray(read_image(archive, f"{name}/disp1.png"))
        if disparity.ndim != 2 or disparity.dtype != np.uint8:
            raise ValueError(f"Unexpected disparity format in {path}")
        # ThirdSize stores the full-size disparity values and dmin.
        # Scaling focal length and corrected disparity together cancels in metric depth.
        denominator = disparity.astype(np.float64) + offset
        truth = np.full(disparity.shape, np.nan, np.float64)
        np.divide(0.160 * 3740, denominator, out=truth, where=(disparity > 0) & (denominator > 0))
        records, images = [], []
        for condition, index in (("short", 0), ("reference", DEFAULT_EXPOSURE[year])):
            prefix = f"{name}/Illum1/Exp{index}"
            member = f"{prefix}/view1.png"
            image = read_image(archive, member).convert("RGB")
            if truth.shape != (image.height, image.width):
                raise ValueError(f"RGB and disparity dimensions differ for {member}")
            luma = np.asarray(image.convert("L"))
            images.append(image)
            records.append({
                "year": year, "scene": name, "cluster": scene["cluster"],
                "split": "development" if scene["cluster"] in DEVELOPMENT_CLUSTERS else "holdout",
                "condition": condition, "member": member,
                "exposure_ms": float(archive.read(f"{prefix}/exposure_ms.txt")),
                "width": image.width, "height": image.height,
                "mean_luma": float(luma.mean()), "dark_fraction_32": float((luma <= 32).mean()),
                "valid_depth_pixels": int(((truth > 0) & (truth <= 10)).sum()),
                "archive_url": url, "archive_sha256": digest(path),
            })
    if not 0 < records[0]["exposure_ms"] < records[1]["exposure_ms"]:
        raise ValueError(f"Invalid exposure order in {path}")
    return records, images, truth


def predict_losses(image, truth, processor, model, torch, device):
    predictions, offsets = [], []
    for view in VIEWS:
        augmented, params = make_translation(image, view, 3)
        dx, dy = (0, 0) if view == "O" else tuple(int(p.split("=")[1]) for p in params.split(";"))
        with torch.inference_mode():
            tensor = processor(images=augmented, return_tensors="pt").to(device)
            prediction = model(**tensor).predicted_depth[:, None]
            resized = torch.nn.functional.interpolate(
                prediction, size=truth.shape, mode="bicubic", align_corners=False,
            )[0, 0].cpu().numpy()
        if not np.isfinite(resized).all():
            raise ValueError(f"Nonfinite prediction for {view}")
        predictions.append(resized)
        offsets.append((dx, dy))

    height, width = truth.shape
    edge_x = max(abs(dx) for dx, _ in offsets)
    edge_y = max(abs(dy) for _, dy in offsets)
    top, bottom, left, right = edge_y, height - edge_y, edge_x, width - edge_x
    reference = truth[top:bottom, left:right]
    valid = (reference > 0) & (reference <= 10)
    if not valid.any():
        raise ValueError("No valid depth in the common crop")
    residuals = np.array([
        prediction[top + dy:bottom + dy, left + dx:right + dx][valid] - reference[valid]
        for prediction, (dx, dy) in zip(predictions, offsets)
    ])
    gram = (residuals @ residuals.T) / valid.sum()
    losses = gram[SUBSETS[:, :, None], SUBSETS[:, None, :]].mean(axis=(1, 2))
    baseline = float(gram[0, 0])
    return {
        "common_valid_pixels": int(valid.sum()),
        "original_mse": baseline, "tta_mse": float(losses.mean()),
        "gain": baseline - float(losses.mean()),
        "subset_improve_rate": float((losses < baseline).mean()),
    }


def cluster_values(rows, column):
    return np.array([
        np.mean([row[column] for row in rows if row["cluster"] == cluster])
        for cluster in sorted({row["cluster"] for row in rows})
    ])


def estimate(values):
    return {"clusters": len(values), "mean": float(values.mean()),
            "ci95": ci(values, draw_indices(len(values)))}


def summarize(metrics, out):
    short = [row for row in metrics if row["condition"] == "short"]
    reference = [row for row in metrics if row["condition"] == "reference"]
    keys = ("year", "scene", "cluster", "split", "common_valid_pixels")
    if (len(short) != len(reference)
            or any(tuple(a[k] for k in keys) != tuple(b[k] for k in keys)
                   for a, b in zip(short, reference))):
        raise ValueError("Exposure pairing or common metric mask changed")
    paired = [{**a, "gain_difference": a["gain"] - b["gain"]} for a, b in zip(short, reference)]
    summary = {
        condition: {field: estimate(cluster_values(rows, field))
                    for field in ("original_mse", "tta_mse", "gain", "subset_improve_rate")}
        for condition, rows in (("short", short), ("reference", reference))
    }
    summary["short_minus_reference_gain"] = estimate(cluster_values(paired, "gain_difference"))

    development = [row for row in metrics if row["split"] == "development"]
    holdout = [row.copy() for row in metrics if row["split"] == "holdout"]
    boundaries = sorted({row["mean_luma"] for row in development})
    thresholds = [0, *((a + b) / 2 for a, b in zip(boundaries, boundaries[1:])), 256]

    def policy_rows(rows, threshold):
        for row in rows:
            use_tta = row["mean_luma"] >= threshold
            policy_mse = row["tta_mse"] if use_tta else row["original_mse"]
            yield {**row, "use_tta": int(use_tta), "policy_mse": policy_mse,
                   "gain_vs_original": row["original_mse"] - policy_mse,
                   "gain_vs_always_tta": row["tta_mse"] - policy_mse}

    threshold = min(thresholds, key=lambda value: (
        cluster_values(list(policy_rows(development, value)), "policy_mse").mean(), value,
    ))
    gated = list(policy_rows(holdout, threshold))
    summary["holdout_policy"] = {
        "threshold_luma": threshold,
        "tta_frames_by_condition": {
            condition: sum(r["use_tta"] for r in gated if r["condition"] == condition)
            for condition in ("short", "reference")
        },
        "mean_views": 1 + 3 * float(cluster_values(gated, "use_tta").mean()),
        **{field: estimate(cluster_values(gated, field)) for field in
           ("policy_mse", "gain_vs_original", "gain_vs_always_tta")},
    }
    write_csv(out / "holdout_policy.csv", gated)
    write_json(out / "summary.json", summary)


def infer(args, out):
    import torch
    import transformers
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    legacy_env = json.loads((P3 / "results/depth/depth_environment.json").read_text(encoding="utf-8"))
    hashes = {name: digest(args.model_dir / name) for name in legacy_env["model_sha256"]}
    if hashes != legacy_env["model_sha256"]:
        raise ValueError("Local model files do not match the P3 revision")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    processor = AutoImageProcessor.from_pretrained(args.model_dir, local_files_only=True, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(
        args.model_dir, local_files_only=True,
    ).eval().to(args.device)
    if model.config.depth_estimation_type != "metric":
        raise ValueError("P3 requires a metric model")
    metrics = []
    for scene in sources():
        records, images, truth = inputs(args.archives, scene)
        for record, image in zip(records, images):
            metrics.append({**record, **predict_losses(image, truth, processor, model, torch, args.device)})
        print(f"{len(metrics) // 2} {scene['year']}/{scene['id']}", flush=True)
    write_csv(out / "per_frame.csv", metrics)
    write_json(out / "environment.json", {
        "model": MODEL, "revision": REVISION, "model_sha256": hashes, "device": args.device,
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "threads": torch.get_num_threads(),
        "transformers": transformers.__version__, "processor": type(processor).__name__,
        "numpy": np.__version__, "pillow": pillow_version,
        "views": VIEWS, "tta_budget": 4, "subsets": len(SUBSETS),
        "source_sha256": digest(Path(__file__)), "scene_inventory_sha256": digest(INVENTORY),
        "per_frame_sha256": digest(out / "per_frame.csv"),
    })
    summarize(metrics, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "infer", "analyze"))
    parser.add_argument("--archives", type=Path, default=ROOT / "runtime/archives")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "runtime/model")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "audit":
        write_csv(args.out / "input_audit.csv",
                  [record for scene in sources() for record in inputs(args.archives, scene)[0]])
    elif args.action == "infer":
        infer(args, args.out)
    else:
        env = json.loads((args.out / "environment.json").read_text(encoding="utf-8"))
        if env["per_frame_sha256"] != digest(args.out / "per_frame.csv"):
            raise ValueError("Frame metrics differ from the inference metadata")
        metrics = read_csv(args.out / "per_frame.csv")
        for row in metrics:
            for field in ("mean_luma", "original_mse", "tta_mse", "gain", "subset_improve_rate"):
                row[field] = float(row[field])
        summarize(metrics, args.out)


if __name__ == "__main__":
    main()
