"""Prepare compact SegFormer caches and run grouped ACDC risk evaluation."""

import argparse
import csv
from contextlib import ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from P4 import assessment
from P4.baseline import fit_grouped, predict, read_fit
from .audit_inputs import EXPECTED, Inputs


HERE = Path(__file__).resolve().parent
BASE = ["entropy", "maxprob_risk", "margin_risk", "component_area", "contour_distance"]
COLUMNS = {"S": BASE, "B": BASE + ["support_flip"], "C": BASE + ["support_flip", "tv_flip"]}
FIXED = ["entropy", "maxprob_risk", "margin_risk", "support_flip", "tv_flip",
         "hard_flip", "mean_dist_risk_flip", "support_gamma", "tv_gamma",
         "brightness", "low_rgb_gradient"]
VIEWS = ("O", "F", "G")
COMPARISONS = [("entropy", "support_flip"), ("S", "C"), ("B", "C"), ("S", "B"),
               ("tv_gamma", "tv_flip"), ("support_gamma", "support_flip")]
PRIMARY = {"target": "error", "layer": "all", "baseline": "entropy", "alternative": "support_flip"}
CLASSES = 19
VOID = 255


def confusion(truth, pred, valid):
    counts = np.bincount(CLASSES * truth[valid].astype(np.int64) + pred[valid], minlength=CLASSES ** 2)
    if counts.sum() != valid.sum():
        raise ValueError("Confusion counts fail to conserve valid pixels")
    return counts.reshape(CLASSES, CLASSES).tolist()


def segmentation_layers(labels, obscured=None):
    if labels.ndim != 2 or not np.isin(labels, [*range(CLASSES), VOID]).all():
        raise ValueError("Expected Cityscapes train IDs 0–18 and void 255")
    valid = labels != VOID
    if not valid.any():
        raise ValueError("No labeled pixels")
    seeds = assessment.neighbors(valid, lambda a, b: labels[a] != labels[b])
    layers = assessment.parts(valid, seeds)
    if obscured is not None:
        if obscured.shape != labels.shape or not np.isin(obscured, [0, 1]).all():
            raise ValueError("Expected ACDC invIds 0 and 1 on the original label grid")
        layers.update(ambiguous=valid & (obscured == 1), visible=valid & (obscured == 0))
    return layers


def read_image(source, record, kind):
    raw = source.read(record[kind + "_path"])
    if sha256(raw).hexdigest() != record[kind + "_sha256"]:
        raise ValueError(f"{kind} differs from audited input")
    with Image.open(io.BytesIO(raw)) as image:
        pixels = np.asarray(image)
    expected = (int(record["input_height"]), int(record["input_width"]))
    if pixels.shape != ((*expected, 3) if kind == "image" else expected):
        raise ValueError(f"Input shape differs from native grid for {kind}")
    return pixels


def components(prediction):
    sizes = np.zeros_like(prediction, dtype=np.float32)
    for cls in np.unique(prediction):
        region = prediction == cls
        labels, _ = ndimage.label(region)
        counts = np.bincount(labels.ravel())
        sizes[region] = counts[labels[region]]
    seeds = assessment.neighbors(np.ones_like(prediction, dtype=bool),
                                 lambda a, b: prediction[a] != prediction[b])
    distance = ndimage.distance_transform_edt(~seeds) if seeds.any() else np.full(prediction.shape, max(prediction.shape))
    return sizes, distance.astype(np.float32)


def native_features(rgb, truth, obscured, predictions):
    layers = segmentation_layers(truth, obscured)
    by_view, timings = {}, {}
    for name, probabilities, stats in predictions:
        if name not in VIEWS or probabilities.shape != (CLASSES, *truth.shape):
            raise ValueError(f"Unexpected probability grid for {name}")
        if not np.all((probabilities >= 0) & (probabilities <= 1)):
            raise ValueError(f"Invalid probabilities in {name}")
        if not np.allclose(probabilities.sum(axis=0), 1, atol=1e-6, rtol=0):
            raise ValueError(f"Probabilities do not sum to one for {name}")
        timings[name] = stats
        if name == "O":
            original = probabilities
            original_pred = original.argmax(axis=0).astype(np.uint8)
            top2 = np.partition(original, -2, axis=0)[-2:]
            entropy = np.zeros(truth.shape, dtype=np.float64)
            for channel in original:
                entropy -= channel * np.log(np.maximum(channel, np.finfo(np.float32).tiny))
            entropy /= np.log(CLASSES)
            area, distance = components(original_pred)
            luminance = rgb.astype(np.float32) @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255
            gy, gx = np.gradient(luminance)
            features = {
                "entropy": entropy.astype(np.float32),
                "maxprob_risk": 1 - top2[1],
                "margin_risk": 1 - (top2[1] - top2[0]),
                "component_area": area,
                "contour_distance": distance,
                "brightness": 1 - luminance,
                "low_rgb_gradient": -np.hypot(gy, gx),
            }
            error = original_pred != truth
            by_view["original"] = {"confusion": confusion(truth, original_pred, layers["all"]),
                                   "corrected": 0, "broken": 0}
        else:
            if "O" not in timings:
                raise ValueError("Original view must arrive first")
            transform = "flip" if name == "F" else "gamma"
            mean = (original + probabilities) / 2
            averaged_pred = mean.argmax(axis=0).astype(np.uint8)
            mean_original_support = np.take_along_axis(mean, original_pred[None], axis=0)[0]
            features["support_" + transform] = 1 - mean_original_support
            features["tv_" + transform] = 0.5 * np.sum(np.abs(original - probabilities), axis=0)
            if name == "F":
                features["hard_flip"] = (probabilities.argmax(axis=0) != original_pred).astype(np.float32)
                features["mean_dist_risk_flip"] = 1 - mean.max(axis=0)
            errors = averaged_pred != truth
            valid = layers["all"]
            by_view["mean_" + transform] = {
                "confusion": confusion(truth, averaged_pred, valid),
                "corrected": int(np.count_nonzero(valid & error & ~errors)),
                "broken": int(np.count_nonzero(valid & ~error & errors)),
            }
    if list(timings) != list(VIEWS):
        raise ValueError("Expected one prediction per O/F/G view in that order")
    diagnostics = {"forward": by_view, "timings": timings, "void_pixels": int((truth == VOID).sum())}
    if obscured is not None:
        diagnostics["ambiguous_labeled_pixels"] = int(layers["ambiguous"].sum())
    arrays = {**features, "truth": truth, "error": error, "original_pred": original_pred,
              "diagnostics": np.asarray(json.dumps(diagnostics))}
    if obscured is not None:
        arrays["obscured"] = obscured
    return arrays


def get_identity(args):
    from . import infer

    audit = json.loads((args.audit / "audit.json").read_text(encoding="utf-8"))
    for name in ("split_manifest.tsv", "inputs.sha256"):
        if assessment.digest(args.audit / name) != audit[name.split(".")[0] + "_sha256"]:
            raise ValueError(f"{name} differs from the ACDC input audit")
    smoke = json.loads(args.smoke.read_text(encoding="utf-8"))
    dataset = "ACDC" if args.dataset == "acdc" else "BDD100K"
    if dataset == "BDD100K" and audit.get("dataset") != dataset:
        raise ValueError("Require the BDD100K audit and frozen adverse split")
    if smoke.get("scope") != f"{dataset} train" or smoke.get("geometry_smoke") != "passed":
        raise ValueError(f"Require numerical smoke on an audited {dataset} train frame")
    if smoke["manifest_sha256"] != audit["split_manifest_sha256"]:
        raise ValueError("Smoke manifest differs from the frozen input audit")
    trials = smoke["attempts"]
    ordered_edge = infer.SHORT_EDGES[:len(trials)]
    if (not trials or tuple(a["short_edge"] for a in trials) != ordered_edge
            or [a["status"] for a in trials] != ["out_of_memory"] * (len(trials) - 1) + ["passed"]
            or trials[-1]["short_edge"] != smoke["preprocess"]["short_edge"]):
        raise ValueError("Smoke did not use the frozen resolution order")
    for name in ("recorded_views", "same_device_repeat", "cpu_gpu"):
        if set(smoke.get(name, {})) != set(VIEWS):
            raise ValueError(f"Incomplete numerical smoke: {name}")
    model = infer.model_identity(args.model_dir)
    if model != smoke["model"]:
        raise ValueError("Smoke and scoring model identities differ")
    spec = infer.processor_specification(args.model_dir)
    preprocess = infer.preprocess_identity(smoke["preprocess"]["short_edge"], spec)
    if preprocess != smoke["preprocess"]:
        raise ValueError("Smoke and scoring preprocessing differ")
    records = assessment.read_records(args.audit / "split_manifest.tsv", "split", "cluster_id", "frame_id")
    if dataset == "ACDC":
        for (split, weather), expected in EXPECTED.items():
            actual = sum(r["split"] == split and r["weather"] == weather for r in records)
            if actual != expected:
                raise ValueError(f"Unexpected {split}/{weather} count {actual}, expected {expected}")
    else:
        for split in ("train", "val"):
            split_rows = [r for r in records if r["split"] == split]
            expected = audit["split_counts"][split]
            if len(split_rows) != expected["frames"] or len({r["cluster"] for r in split_rows}) != expected["clusters"]:
                raise ValueError(f"Input audit counts differ for {split}")
            if any(row["weather"] not in {"night", "rain", "snow", "fog"} for row in split_rows):
                raise ValueError(f"Out-of-scope condition in {split}")
    selected = next(r for r in records if r["split"] == "train")
    if selected["frame"] != smoke["input_id"] or selected["image_sha256"] != smoke["input_sha256"]:
        raise ValueError("Smoke must use the first frozen development frame by ID")
    return records, {
        "dataset": dataset,
        "audit_sha256": assessment.digest(args.audit / "audit.json"),
        "manifest_sha256": audit["split_manifest_sha256"],
        "model": model,
        "preprocess": preprocess,
        "smoke_sha256": assessment.digest(args.smoke),
        "environment": smoke["environment"],
        "evaluation_files_sha256": assessment.protocol_identity("seg_" + ("acdc" if dataset == "ACDC" else "bdd")),
    }


def file_record(path, row):
    return {"frame": row["frame"], "bytes": path.stat().st_size, "sha256": assessment.digest(path)}


def verified_cache(cache, records, identity):
    split = records[0]["split"]
    run_path = cache / (split + "_prepare.json")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    ledger = cache / (split + "_prediction_files.csv")
    if (run["identity"] != identity or run["frames"] != len(records) or run["failures"]
            or run["prediction_files_sha256"] != assessment.digest(ledger)):
        raise ValueError(f"Incomplete {split} preparation or mismatched cache identity")
    with ledger.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if [r["frame"] for r in rows] != [r["frame"] for r in records]:
        raise ValueError(f"Incorrect {split} prediction inventory")
    for row, locked in zip(records, rows):
        path, _ = cache_key(cache, row, identity)
        actual = file_record(path, row)
        if actual["sha256"] != locked["sha256"] or actual["bytes"] != int(locked["bytes"]):
            raise ValueError(f"Prediction cache failed verification for {row['frame']}")
    return {"prepare_sha256": assessment.digest(run_path), "run": run}


def prepare(args, records, identity):
    import torch

    from . import infer

    if args.split == "val":
        development = verified_cache(args.cache, train_records(args), identity)
        identity, _ = holdout_identity(args, identity, development, create=True)
    run_path = args.cache / (args.split + "_prepare.json")
    if run_path.exists():
        verified_cache(args.cache, records, identity)
        print(f"Verified completed {args.split} preparation", flush=True)
        return
    torch.set_num_threads(args.threads)
    actual_env = infer.environment_identity(args.device)
    if actual_env != identity["environment"]:
        raise ValueError("Scoring device or environment differs from numerical smoke")
    model, processor = infer.load_model(args.model_dir, args.device)
    with ExitStack() as stack:
        rgb = Inputs(args.rgb, stack)
        labels = Inputs(args.labels, stack)
        ledger, failures = [], []
        cached, forwards, warmup, elapsed, io_seconds = 0, 0, 0, 0.0, 0.0
        for i, row in enumerate(records, 1):
            path, key = cache_key(args.cache, row, identity)
            check = path.with_suffix(".sha.json")
            start = time.perf_counter()
            try:
                if path.is_file() and check.is_file():
                    archived = json.loads(check.read_text(encoding="utf-8"))
                    file = file_record(path, row)
                    if archived == {"identity": key, **file}:
                        cached += 1
                        ledger.append(file)
                        io_seconds += time.perf_counter() - start
                        continue
                image = read_image(rgb, row, "image")
                truth = read_image(labels, row, "label")
                obscured = read_image(labels, row, "semantic_mask") if args.dataset == "acdc" else None
                io_seconds += time.perf_counter() - start
                resolution = identity["preprocess"]["short_edge"]
                if not warmup:
                    for _, _, stats in infer.predict_frame(model, processor, image, resolution, args.device, views=("O",)):
                        warmup += stats["network_calls"]
                views = infer.predict_frame(model, processor, image, resolution, args.device)
                arrays = native_features(image, truth, obscured, views)
                forwards += len(VIEWS)
                write_started = time.perf_counter()
                assessment.save_arrays(path, {**arrays, "identity": np.asarray(key)}, compressed=False)
                file = file_record(path, row)
                assessment.write_json(check, {"identity": key, **file})
                ledger.append(file)
                io_seconds += time.perf_counter() - write_started
                elapsed += time.perf_counter() - start
            except Exception as exc:
                failures.append({"frame": row["frame"], "message": str(exc)})
            if i % 10 == 0 or i == len(records):
                print(f"Prepared {i}/{len(records)} {args.split} images, {len(failures)} failures", flush=True)
        run = {
            "identity": identity, "frames": len(records), "cache_hits": cached, "new_network_calls": forwards,
            "warmup_network_calls": warmup, "wall_seconds_new_frames": elapsed, "cache_and_input_io_seconds": io_seconds,
            "cache_bytes": sum(file["bytes"] for file in ledger), "failures": failures,
        }
        if failures:
            assessment.write_json(args.cache / (args.split + "_failures.json"), run)
            raise RuntimeError(f"{len(failures)} frames failed, see preparation failures")
        ledger_path = args.cache / (args.split + "_prediction_files.csv")
        run_path = args.cache / (args.split + "_prepare.json")
        assessment.write_csv(ledger_path, ledger)
        assessment.write_json(run_path, {**run, "prediction_files_sha256": assessment.digest(ledger_path)})


def train_records(args):
    records = assessment.read_records(args.audit / "split_manifest.tsv", "split", "cluster_id", "frame_id")
    return [row for row in records if row["split"] == "train"]


def fit_identity(identity, development):
    return {**identity, "development_run_sha256": development["prepare_sha256"]}


def holdout_identity(args, identity, development, *, create=False):
    frozen = fit_identity(identity, development)
    models = read_fit(args.fit, "seg", COLUMNS, frozen)
    val_identity = {**frozen, "fit_sha256": assessment.digest(args.fit)}
    path = args.cache / "val_freeze.json"
    if path.exists() or not create:
        if json.loads(path.read_text(encoding="utf-8")) != val_identity:
            raise ValueError("The holdout preparation already froze a different fit")
    else:
        assessment.write_json(path, val_identity)
    return val_identity, models


def cache_key(cache, record, identity):
    path = cache / record["split"] / (record["frame"] + ".npz")
    return path, assessment.cache_identity(record, identity)


def load_frame(cache, record, identity):
    path, key = cache_key(cache, record, identity)
    with np.load(path, allow_pickle=False) as data:
        if data["identity"].item() != key:
            raise ValueError("Prediction cache does not match input/model/preprocessing")
        return dict(data.items())


def load_fit_frame(cache, record, identity):
    data = load_frame(cache, record, identity)
    valid = data["truth"] != VOID
    return np.column_stack([data[name][valid] for name in COLUMNS["C"]]), data["error"][valid]


def score_frame(cache, record, models, identity):
    data = load_frame(cache, record, identity)
    layers = segmentation_layers(data["truth"], data.get("obscured"))
    features = np.stack([data[name] for name in COLUMNS["C"]], axis=-1)
    scores = {name: data[name] for name in FIXED}
    scores.update({name: predict(models[name], features[..., :len(columns)]) for name, columns in COLUMNS.items()})
    diagnostics = json.loads(data["diagnostics"].item())
    return layers, {"error": data["error"]}, scores, diagnostics


def aggregate_forward(frames):
    result = {}
    for name in ("original", "mean_flip", "mean_gamma"):
        values = [frame["forward"][name] for frame in frames]
        matrix = np.sum([v["confusion"] for v in values], axis=0)
        union = matrix.sum(axis=1) + matrix.sum(axis=0) - matrix.diagonal()
        iou = np.divide(matrix.diagonal(), union, out=np.full(CLASSES, np.nan), where=union > 0)
        views = ("O",) if name == "original" else ("O", "F") if name == "mean_flip" else ("O", "G")
        durations = [sum(f["timings"][view]["wall_seconds"] for view in views) for f in frames]
        peaks = [f["timings"][view]["peak_bytes"] for f in frames for view in views
                 if f["timings"][view]["peak_bytes"] is not None]
        result[name] = {
            "confusion": matrix.tolist(), "miou": float(np.nanmean(iou)),
            "iou_per_class": [float(x) if np.isfinite(x) else None for x in iou],
            "pixel_accuracy": float(matrix.trace() / matrix.sum()), "pixels": int(matrix.sum()),
            "corrected": sum(v["corrected"] for v in values), "broken": sum(v["broken"] for v in values),
            "latency_median_seconds": float(np.median(durations)), "latency_p90_seconds": float(np.percentile(durations, 90)),
            "peak_allocated_bytes": max(peaks) if peaks else None,
            "network_calls": sum(f["timings"][view]["network_calls"] for f in frames for view in views),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "fit", "score"):
        p = sub.add_parser(command)
        p.add_argument("--dataset", choices=("acdc", "bdd100k"), default="acdc")
        p.add_argument("--audit", type=Path, required=True)
        p.add_argument("--smoke", type=Path, required=True)
        p.add_argument("--model-dir", type=Path, default=HERE / "runtime" / "model")
        p.add_argument("--cache", type=Path, required=True)
        if command == "prepare":
            p.add_argument("--rgb", type=Path, required=True)
            p.add_argument("--labels", type=Path, required=True)
            p.add_argument("--split", choices=("train", "val"), required=True)
            p.add_argument("--fit", type=Path)
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--threads", type=int, default=4)
        else:
            p.add_argument("--out", type=Path, required=True)
            if command == "score":
                p.add_argument("--fit", type=Path, required=True)
    p = sub.add_parser("replay")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        assessment.replay(args.out, aggregate_forward)
        return
    records, identity = get_identity(args)
    if args.command == "prepare":
        if args.split == "val" and args.fit is None:
            parser.error("val preparation requires a frozen --fit")
        prepare(args, [r for r in records if r["split"] == args.split], identity)
    else:
        development = [r for r in records if r["split"] == "train"]
        dev_run = verified_cache(args.cache, development, identity)
        frozen = fit_identity(identity, dev_run)
        if args.command == "fit":
            if args.out.exists():
                read_fit(args.out, "seg", COLUMNS, frozen)
                print("Verified existing frozen development fit", flush=True)
                return
            if (args.cache / "val_freeze.json").exists():
                raise ValueError("Holdout was already frozen with a specific development fit")
            fit = fit_grouped(development, lambda r: load_fit_frame(args.cache, r, identity), COLUMNS, "seg")
            fit["identity"] = frozen
            assessment.write_json(args.out, fit)
        else:
            val_identity, models = holdout_identity(args, identity, dev_run)
            holdout = [r for r in records if r["split"] == "val"]
            val_run = verified_cache(args.cache, holdout, val_identity)
            assessment.evaluate(
                holdout, lambda r: score_frame(args.cache, r, models, val_identity), args.out,
                COMPARISONS, PRIMARY, {**val_identity, "holdout_run_sha256": val_run["prepare_sha256"],
                                       "inference_run": val_run["run"]}, aggregate_forward,
            )


if __name__ == "__main__":
    main()
