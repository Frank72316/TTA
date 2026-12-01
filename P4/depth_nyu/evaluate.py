"""Grouped development fitting and frozen NYU metric-depth scoring."""

import argparse
import csv
from hashlib import sha256
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from P4 import assessment
from P4.baseline import fit_grouped, predict, read_fit


HERE = Path(__file__).resolve().parent
STRUCTURE = ["log_depth", "log_gradient", "log_std5"]
COLUMNS = {
    "S": ["original_" + name for name in STRUCTURE],
    "B": ["original_" + name for name in STRUCTURE] + ["mean_" + name for name in STRUCTURE],
}
COLUMNS["C"] = COLUMNS["B"] + ["log_diff_flip"]
COMPARISONS = [("B", "C"), ("S", "C"), ("S", "B")]
PRIMARY = {"target": "absrel", "layer": "all", "baseline": "B", "alternative": "C"}


def structure(depth):
    log = np.log(depth)
    gy, gx = np.gradient(log)
    mean = uniform_filter(log, 5, mode="reflect")
    variance = uniform_filter(log ** 2, 5, mode="reflect") - mean ** 2
    return [log, np.hypot(gy, gx), np.sqrt(np.maximum(variance, 0))]


def read_maps(record, cache):
    path = cache / record["cache_file"]
    with np.load(path, allow_pickle=False) as data:
        provenance = json.loads(data["provenance"].item())
        expected = {key: record[key] for key in ("frame", "split", "rgb_member", "truth_member", "signature")}
        if any(provenance.get(key) != value for key, value in expected.items()):
            raise ValueError("Prediction provenance differs from frozen inputs")
        original, flip, gamma, truth = [
            np.asarray(data[name], dtype=np.float64) for name in ("original", "flip", "gamma", "truth")
        ]
        mask = np.asarray(data["mask"], dtype=bool) if "mask" in data else np.ones(truth.shape, dtype=bool)
    if truth.ndim != 2 or min(truth.shape) < 2 or any(
        value.shape != truth.shape for value in (original, flip, gamma, mask)
    ):
        raise ValueError("Depth and truth must share the fixed evaluation grid")
    valid = mask & np.isfinite(truth) & (truth > 0) & (truth <= 10)
    if not valid.any():
        raise ValueError("No valid ground truth on the shared mask")
    if not all(np.all(np.isfinite(value) & (value > 0)) for value in (original, flip, gamma)):
        raise ValueError("Nonfinite or nonpositive prediction on the frozen grid")
    loss = np.zeros_like(truth)
    loss[valid] = np.abs(original[valid] - truth[valid]) / truth[valid]
    difference = np.abs(np.log(original) - np.log(flip))
    features = np.stack([*structure(original), *structure((original + flip) / 2), difference], axis=-1)
    return original, flip, gamma, truth, valid, loss, features, provenance


def depth_layers(truth, valid):
    def jumps(a, b):
        with np.errstate(invalid="ignore"):
            return np.abs(truth[a] - truth[b]) >= 0.10 * np.minimum(truth[a], truth[b])

    seeds = assessment.neighbors(valid, jumps)
    near = np.zeros_like(valid)
    far = np.zeros_like(valid)
    unknown = valid.copy()
    unknown[1:-1, 1:-1] = valid[1:-1, 1:-1] & ~(
        valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
    )
    vertical, horizontal = ((slice(None, -1), slice(None)), (slice(None), slice(None, -1)))
    for a, b in ((vertical, (slice(1, None), slice(None))),
                 (horizontal, (slice(None), slice(1, None)))):
        jump = valid[a] & valid[b] & jumps(a, b)
        a_near = truth[a] < truth[b]
        near[a] |= jump & a_near
        near[b] |= jump & ~a_near
        far[a] |= jump & ~a_near
        far[b] |= jump & a_near
    return assessment.parts(valid, seeds, unknown), {
        "all": valid,
        "0_to_2m": valid & (truth <= 2),
        "2_to_4m": valid & (truth > 2) & (truth <= 4),
        "4_to_10m": valid & (truth > 4),
        "jump_near": near & ~far,
        "jump_far": far & ~near,
        "jump_both": near & far,
    }


def forward_totals(pred, truth, masks):
    result = {}
    for layer, mask in masks.items():
        target = truth[mask]
        estimate = pred[mask]
        delta = estimate - target
        result[layer] = {
            "pixels": int(mask.sum()), "absrel_sum": float(np.sum(np.abs(delta) / target)),
            "mae_m_sum": float(np.sum(np.abs(delta))), "mse_m2_sum": float(np.sum(delta ** 2)),
            "bias_m_sum": float(delta.sum()),
            "delta1_correct": int((np.maximum(estimate / target, target / estimate) < 1.25).sum()),
        }
    return result


def score_frame(record, cache, models):
    original, flip, gamma, truth, valid, loss, features, provenance = read_maps(record, cache)
    layers, forward_layers = depth_layers(truth, valid)
    scores = {name: predict(models[name], features[..., :len(columns)]) for name, columns in COLUMNS.items()}
    scores.update(log_diff_flip=features[..., -1], meters_diff_flip=np.abs(original - flip),
                  log_diff_gamma=np.abs(np.log(original) - np.log(gamma)))
    predictions = {"original": original}
    for name, other in [("flip", flip), ("gamma", gamma)]:
        predictions[name + "_arithmetic"] = (original + other) / 2
        predictions[name + "_geometric"] = np.sqrt(original * other)
        predictions[name + "_harmonic"] = 2 * original * other / (original + other)
    diagnostics = {
        "native_pixels": int(truth.size),
        "valid_pixels": int(valid.sum()),
        "invalid_truth_pixels": int(truth.size - valid.sum()),
        "views": provenance["views"],
        "forward": {name: forward_totals(values, truth, forward_layers)
                    for name, values in predictions.items()},
    }
    return layers, {"absrel": loss, "absrel_gt_0_2": loss > 0.2}, scores, diagnostics


def aggregate_forward(frames):
    combined = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for frame in frames:
        for method, layers in frame["forward"].items():
            for layer, counts in layers.items():
                for key, value in counts.items():
                    combined[method][layer][key] += value
    result = {}
    for method, layers in combined.items():
        result[method] = {}
        for layer, totals in layers.items():
            count = int(totals["pixels"])
            result[method][layer] = {"pixels": count}
            if count:
                result[method][layer].update({
                    key: totals[key + "_sum"] / count for key in ("absrel", "mae_m", "mse_m2", "bias_m")
                })
                result[method][layer]["delta1"] = totals["delta1_correct"] / count
                result[method][layer]["delta1_correct"] = int(totals["delta1_correct"])
    timing = {}
    for method, view in (("original", None), ("original_flip", "flip"), ("original_gamma", "gamma")):
        names = {"original"} if view is None else {"original", view}
        durations = [sum(v["end_to_end_ms"] for v in frame["views"] if v["view"] in names) for frame in frames]
        timing[method] = {
            "median_ms": float(np.median(durations)), "p90_ms": float(np.percentile(durations, 90)),
            "network_calls": sum(v["forward_calls"] for frame in frames for v in frame["views"] if v["view"] in names),
        }
    return {"aggregation": result, "timing": timing}


def load_fit_frame(record, cache):
    _, _, _, _, valid, loss, features, _ = read_maps(record, cache)
    return features[valid], loss[valid]


def verified_rows(cache, records, split, signature):
    run_path = cache / (split + "_run.json")
    ledger_path = cache / (split + "_prediction_files.csv")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if (run["signature"] != signature or run["frames"] != len(records)
            or run["prediction_failures"] or run["prediction_files_sha256"] != assessment.digest(ledger_path)):
        raise ValueError(f"Incomplete or mismatched {split} prediction run")
    with ledger_path.open(newline="", encoding="utf-8") as file:
        ledger = list(csv.DictReader(file))
    lookup = {row["frame"]: row for row in ledger}
    if len(ledger) != len(records) or set(lookup) != {row["frame"] for row in records}:
        raise ValueError(f"Incorrect inventory of {split} prediction files")
    for row in records:
        locked = lookup[row["frame"]]
        path = cache / row["cache_file"]
        if (any(locked[key] != row[key] for key in ("split", "scene", "cache_file"))
                or path.stat().st_size != int(locked["bytes"])
                or assessment.digest(path) != locked["npz_sha256"]):
            raise ValueError(f"Prediction cache failed verification: {path}")
        row["signature"] = signature
    return run


def identity_for(args):
    env_path = args.inference_lock or args.cache / "environment.json"
    environment = json.loads(env_path.read_text(encoding="utf-8"))
    manifest_sha = assessment.digest(args.manifest)
    if environment["manifest_sha256"] != manifest_sha:
        raise ValueError("The NYU manifest differs from the frozen inference environment")
    signature = sha256((json.dumps(environment, sort_keys=True, indent=2, allow_nan=False) + "\n")
                       .encode("utf-8")).hexdigest()
    return {
        "manifest_sha256": manifest_sha,
        "inference_lock_sha256": assessment.digest(env_path),
        "inference_signature": signature,
        "development_run_sha256": assessment.digest(args.cache / "dev_run.json"),
        "evaluation_files_sha256": assessment.protocol_identity("depth_nyu"),
    }


def review_identity(identity, fit_path):
    keys = ("development_run_sha256", "manifest_sha256", "inference_signature")
    return {**{key: identity[key] for key in keys}, "fit_sha256": assessment.digest(fit_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "lock", "score"):
        p = sub.add_parser(command)
        p.add_argument("--manifest", type=Path, default=HERE / "split_manifest.csv")
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--inference-lock", type=Path, help="default: CACHE/environment.json")
        p.add_argument("--out", type=Path, required=True)
        if command != "fit":
            p.add_argument("--fit", type=Path, required=True)
        if command == "score":
            p.add_argument("--review-lock", type=Path, required=True)
    p = sub.add_parser("replay")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        assessment.replay(args.out, aggregate_forward)
        return
    identity = identity_for(args)
    records = assessment.read_records(args.manifest, "split", "scene")
    dev = [row for row in records if row["split"] == "dev"]
    test = [row for row in records if row["split"] == "holdout"]
    if (len(dev), len({row["cluster"] for row in dev}), len(test),
            len({row["cluster"] for row in test}), len(records)) != (128, 95, 218, 84, 346):
        raise ValueError("Require the frozen 128/95 development and 218/84 holdout splits")
    if args.command == "fit":
        verified_rows(args.cache, dev, "dev", identity["inference_signature"])
        if (args.cache / "holdout_run.json").exists():
            raise ValueError("Holdout inference already used a specific development fit")
        if args.out.exists():
            read_fit(args.out, "depth", COLUMNS, identity)
            print("Verified existing frozen development fit", flush=True)
            return
        fit = fit_grouped(dev, lambda row: load_fit_frame(row, args.cache), COLUMNS, "depth")
        fit["identity"] = identity
        assessment.write_json(args.out, fit)
        print("Frozen NYU development baselines", {name: model["penalty"] for name, model in fit["models"].items()})
    elif args.command == "lock":
        verified_rows(args.cache, dev, "dev", identity["inference_signature"])
        read_fit(args.fit, "depth", COLUMNS, identity)
        review = review_identity(identity, args.fit)
        if args.out.exists():
            if json.loads(args.out.read_text(encoding="utf-8")) != review:
                raise ValueError("Existing holdout lock differs from this fit")
        else:
            assessment.write_json(args.out, review)
    else:
        models = read_fit(args.fit, "depth", COLUMNS, identity)
        holdout = verified_rows(args.cache, test, "holdout", identity["inference_signature"])
        if (json.loads(args.review_lock.read_text(encoding="utf-8")) != review_identity(identity, args.fit)
                or assessment.digest(args.review_lock) != holdout["review_lock_sha256"]):
            raise ValueError("The review lock differs from the completed holdout inference")
        assessment.evaluate(
            test, lambda row: score_frame(row, args.cache, models), args.out,
            COMPARISONS, PRIMARY,
            {**identity, "fit_sha256": assessment.digest(args.fit),
             "holdout_run_sha256": assessment.digest(args.cache / "holdout_run.json"),
             "inference_run": holdout}, aggregate_forward,
        )


if __name__ == "__main__":
    main()
