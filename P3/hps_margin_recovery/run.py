"""Recover held-out HPS margins from four transformed views without the original score."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze_study import ci, draw_indices
from budget import FULL_DIRECTIONS, REPLICATION, ROOT, digest, load_pairs, load_scores, write_csv, write_json

VIEWS = ("O", *FULL_DIRECTIONS)
SUBSETS = np.array(list(combinations(range(len(FULL_DIRECTIONS)), 4)))
FACTORS = (0.125, 0.25, 0.5, 1, 2)
METHODS = ("raw_mean", "calibrated_mean", "gaussian", "empirical")
METRICS = ("mae", "original_agreement_pct", "human_accuracy_pct")
RESULTS = ROOT / "results"


def load_run(pairs_path, run_dir, count):
    score_path = run_dir / "scores.csv"
    env_path = run_dir / "environment.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    expected = {"pairs_sha256": digest(pairs_path), "scores_sha256": digest(score_path),
                "amplitude_pct": 3, "scorer": "hps"}
    if any(env[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected cache metadata in {run_dir}")
    pairs = load_pairs(pairs_path)
    if len(pairs) != count:
        raise ValueError(f"Expected {count} pairs, found {len(pairs)}")
    rows = load_scores(score_path, pairs, FULL_DIRECTIONS)
    margins = np.array([
        [float(rows[p["pair_id"], "A", v]["score"]) - float(rows[p["pair_id"], "B", v]["score"])
         for v in VIEWS]
        for p in pairs
    ])
    ids = {
        field: {p[field] for p in pairs} for field in ("prompt_id", "normalized_prompt")
    }
    ids["candidate_path"] = {p[f"image_{side}"] for p in pairs for side in ("A", "B")}
    ids["original_pixels"] = {
        rows[p["pair_id"], side, "O"]["input_pixels_sha"] for p in pairs for side in ("A", "B")
    }
    source = {**expected, "environment_sha256": digest(env_path), "model": env["model"],
              "weights": env["pinned_weights"], "preprocess": env["preprocess"]}
    return pairs, margins, ids, source


def distribution_estimates(observed, shifts, bandwidth, method, grid_divisor=5):
    """Evaluate one pair's per-view curves once and reuse them across subsets."""
    step = bandwidth / grid_divisor
    centers = observed[:, None] - shifts.T
    lo = int(np.floor(centers.min() / step))
    hi = int(np.ceil(centers.max() / step))
    grid = np.arange(lo, hi + 1) * step
    support = distribution_support(grid, centers, shifts.var(axis=0), bandwidth, method)
    # The shared grid can extend beyond a particular subset's support region.
    # Each selected view's curve is monotone outside that region, so the
    # additional grid points cannot change the subset's maximizer.
    return grid[support[SUBSETS].sum(axis=1).argmax(axis=-1)]


def distribution_support(grid, centers, variance, bandwidth, method):
    """Evaluate per-view empirical or moment-matched support on a shared grid."""
    if method == "empirical":
        scaled = (grid[:, None] - centers[..., None, :]) / bandwidth
        return np.exp(-0.5 * np.square(scaled)).mean(axis=-1)
    if method == "gaussian":
        sigma = np.sqrt(variance + bandwidth**2)[..., None]
        scaled = (grid - centers.mean(axis=-1)[..., None]) / sigma
        return (bandwidth / sigma) * np.exp(-0.5 * np.square(scaled))
    raise ValueError(f"Unknown distribution method: {method}")


def recover(observed, shifts, bandwidth, method, grid_divisor=5):
    if method == "raw_mean":
        return observed[:, SUBSETS].mean(axis=-1)
    if method == "calibrated_mean":
        return (observed - shifts.mean(axis=0))[:, SUBSETS].mean(axis=-1)
    return np.array([
        distribution_estimates(pair, shifts, bandwidth, method, grid_divisor)
        for pair in observed
    ])


def select_bandwidth(pairs, margins):
    order = sorted(range(len(pairs)), key=lambda i: sha256(pairs[i]["prompt_id"].encode()).digest())
    fit, tune = margins[order[:192]], margins[order[192:]]
    shifts = fit[:, 1:] - fit[:, :1]
    q25, q75 = np.quantile(shifts, [0.25, 0.75], axis=0)
    scale = float(np.median((q75 - q25) / 1.349))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Calibration shifts must have a positive finite bandwidth scale")
    trials = []
    for factor in FACTORS:
        bandwidth = factor * scale
        predicted = recover(tune[:, 1:], shifts, bandwidth, "empirical")
        mae = float(np.abs(predicted - tune[:, :1]).mean())
        trials.append({"factor": factor, "bandwidth": bandwidth, "tune_mae": mae})
    choice = min(trials, key=lambda trial: (trial["tune_mae"], -trial["bandwidth"]))
    return choice["bandwidth"], {
        "initial_scale": scale, "trials": trials, "selected": choice,
        "fit_pair_ids": [pairs[i]["pair_id"] for i in order[:192]],
        "tuning_pair_ids": [pairs[i]["pair_id"] for i in order[192:]],
    }


def metrics(predicted, reference, human):
    sign = np.sign(predicted)
    return {
        "mae": np.abs(predicted - reference).mean(axis=1),
        "original_agreement_pct": 100 * (sign == np.sign(reference)).mean(axis=1),
        "human_accuracy_pct": 100 * (sign == human).mean(axis=1),
        "tie_pct": 100 * (sign == 0).mean(axis=1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()

    development, dev_margins, dev_ids, dev_source = load_run(
        REPLICATION / "pairs_frozen.csv", RESULTS / "development-3", 256,
    )
    bandwidth, tuning = select_bandwidth(development, dev_margins)
    shifts = dev_margins[:, 1:] - dev_margins[:, :1]

    holdout, holdout_margins, holdout_ids, holdout_source = load_run(
        RESULTS / "holdout/pairs.csv", RESULTS / "holdout-hps", 88,
    )
    for field in dev_ids:
        if dev_ids[field] & holdout_ids[field]:
            raise ValueError(f"Overlapping development and holdout {field}")
    for field in ("model", "weights", "preprocess"):
        if dev_source[field] != holdout_source[field]:
            raise ValueError(f"Development and holdout {field} differ")
    reference = holdout_margins[:, :1]
    observed = holdout_margins[:, 1:]
    human = np.array([1 if p["human_winner_P0"] == "A" else -1 for p in holdout])[:, None]
    predictions = {
        method: recover(observed, shifts, bandwidth, method) for method in METHODS
    }
    scores = {method: metrics(v, reference, human) for method, v in predictions.items()}
    scores["original"] = metrics(reference, reference, human)

    indices = draw_indices(len(holdout))
    comparisons = [
        (method, baseline, field)
        for baseline, methods, fields in (
            ("raw_mean", METHODS[1:], METRICS),
            ("gaussian", ("empirical",), METRICS),
            ("original", METHODS, ("human_accuracy_pct",)),
        )
        for method in methods for field in fields
    ]
    contrasts = []
    for method, baseline, field in comparisons:
        delta = scores[method][field] - scores[baseline][field]
        contrasts.append({"method": method, "baseline": baseline, "metric": field,
                          "delta": float(delta.mean()), "ci95": ci(delta, indices)})

    finer = {}
    for method in ("gaussian", "empirical"):
        refined = recover(observed, shifts, bandwidth, method, grid_divisor=10)
        refined_scores = metrics(refined, reference, human)
        finer[method] = {
            "sign_changed_pct": float(100 * (np.sign(refined) != np.sign(predictions[method])).mean()),
            **{f"{field}_delta": float((refined_scores[field] - scores[method][field]).mean())
               for field in METRICS},
        }
    pairs = [
        {"pair_id": pair["pair_id"], "original_margin": float(reference[i, 0]),
         "human_winner": pair["human_winner_P0"], "method": method,
         **{field: float(values[i]) for field, values in group.items()}}
        for i, pair in enumerate(holdout) for method, group in scores.items()
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_pair.csv", pairs)
    write_json(args.out / "summary.json", {
        "development": dev_source,
        "holdout": holdout_source,
        "pairs": len(holdout),
        "views_per_image": len(SUBSETS[0]),
        "combinations_per_pair": len(SUBSETS),
        "calibration": tuning,
        "offsets": {direction: {
            "mean": float(shifts[:, j].mean()), "std": float(shifts[:, j].std()),
        } for j, direction in enumerate(FULL_DIRECTIONS)},
        "holdout_metrics": {method: {field: float(value.mean()) for field, value in group.items()}
                            for method, group in scores.items()},
        "contrasts": contrasts,
        "finer_grid": finer,
    })


if __name__ == "__main__":
    main()
