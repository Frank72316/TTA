"""Recover original CUB HPS margins using species-held-out crop calibration."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from dataset import HERE, QUERIES, VIEWS, load_archive, make_splits, verify_inputs

sys.path.insert(0, str(HERE.parent))
from hps_margin_recovery.run import FACTORS, distribution_support
from pilot_io import write_csv, write_json

MODELS = ("view", "view_query")
ESTIMATORS = ("calibrated_mean", "gaussian", "empirical")
DISTRIBUTIONS = ("gaussian", "empirical")
MIN_GROUP = 12
SEED = 20261130
RESAMPLES = 10_000
METRICS = ("mae", "original_agreement_pct", "attribute_accuracy_pct", "tie_pct")
PRIMARY = ("view_query_empirical", "view_empirical")


def fit_offsets(shifts, queries):
    pooled = shifts.T
    groups = {}
    for query in QUERIES:
        subset = shifts[queries == query].T
        groups[query] = subset if subset.shape[1] >= MIN_GROUP else pooled
    return pooled, groups


def shift_grid(observed, pooled, bandwidth, divisor):
    centers = observed[:, None] - pooled
    step = bandwidth / divisor
    lo = int(np.floor(centers.min() / step))
    hi = int(np.ceil(centers.max() / step))
    return step * np.arange(lo, hi + 1)


def predict(observations, queries, offsets, bandwidth, divisor, estimators):
    pooled, groups = offsets
    output = {f"{group}_{method}": [] for group in MODELS for method in estimators}
    for observed, query in zip(observations, queries, strict=True):
        grid = shift_grid(observed, pooled, bandwidth, divisor)
        for group, shifts in zip(MODELS, (pooled, groups[query]), strict=True):
            centers = observed[:, None] - shifts
            variance = shifts.var(axis=1)
            for method in estimators:
                if method == "calibrated_mean":
                    value = centers.mean(axis=1).mean()
                else:
                    support = distribution_support(grid, centers, variance, bandwidth, method)
                    value = grid[support.sum(axis=0).argmax()]
                output[f"{group}_{method}"].append(value)
    return {key: np.array(values) for key, values in output.items()}


def select_bandwidth(observed, reference, queries, fit, tune):
    offsets = fit_offsets(observed[fit] - reference[fit, None], queries[fit])
    q25, q75 = np.quantile(offsets[0], [0.25, 0.75], axis=1)
    scale = float(np.median((q75 - q25) / 1.349))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Calibration shifts must have a positive finite bandwidth scale")
    trials = []
    for factor in FACTORS:
        bandwidth = factor * scale
        estimates = predict(observed[tune], queries[tune], offsets, bandwidth, 5, ("empirical",))
        errors = {f"{key}_mae": float(np.abs(values - reference[tune]).mean())
                  for key, values in estimates.items()}
        trials.append({"factor": factor, "bandwidth": bandwidth, **errors,
                       "mean_mae": sum(errors.values()) / len(errors)})
    selected = min(trials, key=lambda row: (row["mean_mae"], -row["bandwidth"]))
    return selected["bandwidth"], {"scale": scale, "trials": trials, "selected": selected}


def group_rows(fold, stage, offsets, queries, views=VIEWS):
    pooled, groups = offsets
    rows = []
    for query, shifts in (("all", pooled), *groups.items()):
        eligible = len(queries) if query == "all" else int(np.count_nonzero(queries == query))
        for view, values in zip(views, shifts, strict=True):
            rows.append({"outer_fold": fold, "stage": stage, "view": view, "query_group": query,
                         "eligible_questions": eligible, "used_questions": len(values),
                         "pooled_fallback": int(query != "all" and eligible < MIN_GROUP),
                         "mean_offset": float(values.mean()), "std_offset": float(values.std())})
    return rows


def run_outer(observed, reference, queries, splits):
    predictions = {"raw_mean": observed.mean(axis=1)}
    finer, calibrations, group_counts = {}, [], []
    for fold, partition in enumerate(splits):
        test = partition["holdout"]
        dev = ~test
        # Only this slice contains reference scores passed to the fitting and tuning functions.
        fit, tune = (partition[role][dev] for role in ("fit", "tune"))
        dev_observed, dev_reference, dev_queries = observed[dev], reference[dev], queries[dev]
        shifts = dev_observed - dev_reference[:, None]
        bandwidth, tuning = select_bandwidth(dev_observed, dev_reference, dev_queries, fit, tune)
        calibrations.append({"outer_fold": fold, **tuning})
        offsets = fit_offsets(shifts, dev_queries)
        group_counts.extend(group_rows(fold, "inner_fit", fit_offsets(shifts[fit], dev_queries[fit]),
                                       dev_queries[fit]))
        group_counts.extend(group_rows(fold, "outer_refit", offsets, dev_queries))
        for target, divisor, methods in ((predictions, 5, ESTIMATORS), (finer, 10, DISTRIBUTIONS)):
            estimated = predict(observed[test], queries[test], offsets, bandwidth, divisor, methods)
            for key, values in estimated.items():
                target.setdefault(key, np.full(len(queries), np.nan))[test] = values
    if not all(np.isfinite(values).all() for values in (*predictions.values(), *finer.values())):
        raise ValueError("Incomplete fold-out coverage")
    return predictions, finer, calibrations, group_counts


def metrics(estimates, reference, winners):
    sign = np.sign(estimates)
    return dict(zip(METRICS, (np.abs(estimates - reference),
                              100.0 * (sign == np.sign(reference)),
                              100.0 * (sign == winners), 100.0 * (sign == 0)), strict=True))


def cluster_weights(species):
    groups, membership = np.unique(np.asarray(species, dtype=int), return_inverse=True)
    draws = np.random.default_rng(SEED).integers(0, len(groups), (RESAMPLES, len(groups)))
    multiplicity = np.array([np.bincount(row, minlength=len(groups)) for row in draws])
    weights = multiplicity[:, membership]
    return weights / weights.sum(axis=1, keepdims=True)


def contrast(scores, method, baseline, metric, weights):
    difference = scores[method][metric] - scores[baseline][metric]
    per_pair = difference.reshape(-1, len(QUERIES)).mean(axis=1)
    return {"method": method, "baseline": baseline, "metric": metric,
            "delta": float(per_pair.mean()),
            "ci95": np.percentile(weights @ per_pair, [2.5, 97.5]).tolist()}


def shuffled_query_check(observed, reference, queries, splits, actual):
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(199):
        errors = []
        for partition in splits:
            test = partition["holdout"]
            dev = ~test
            fit, tune = (partition[role][dev] for role in ("fit", "tune"))
            obs, ref = observed[dev], reference[dev]
            paired = queries[dev].reshape(-1, len(QUERIES)).copy()
            flip = rng.integers(0, 2, len(paired)).astype(bool)
            paired[flip] = paired[flip, ::-1]
            shuffled = paired.ravel()
            bandwidth, _ = select_bandwidth(obs, ref, shuffled, fit, tune)
            offsets = fit_offsets(obs - ref[:, None], shuffled)
            estimated = predict(observed[test], queries[test], offsets, bandwidth, 5, ("empirical",))
            method, baseline = (np.abs(estimated[key] - reference[test]) for key in PRIMARY)
            errors.extend(method - baseline)
        deltas.append(float(np.mean(errors)))
    return {"deltas": deltas, "fraction_at_least_as_favorable":
            (1 + sum(delta <= actual for delta in deltas)) / (1 + len(deltas))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    manifest = verify_inputs()
    metadata, observed, reference, winners, visible = load_archive()
    queries = np.array([row["query"] for row in metadata])
    folds, splits, roles = make_splits(metadata)
    predictions, finer, bandwidths, group_counts = run_outer(observed, reference, queries, splits)

    scores = {key: metrics(values, reference, winners)
              for key, values in {**predictions, "original": reference}.items()}
    finer_scores = {key: metrics(values, reference, winners) for key, values in finer.items()}
    weights = cluster_weights([row["species"] for row in metadata[::len(QUERIES)]])
    comparisons = [(key, "raw_mean") for key in predictions if key != "raw_mean"]
    comparisons += [(f"view_query_{method}", f"view_{method}") for method in ESTIMATORS]
    comparisons += [(f"{group}_empirical", f"{group}_gaussian") for group in MODELS]
    comparisons += [(key, "original") for key in predictions]
    paired = [contrast(scores, method, baseline, metric, weights)
              for method, baseline in comparisons
              for metric in (("attribute_accuracy_pct",) if baseline == "original" else METRICS)]
    primary = next(item for item in paired if (item["method"], item["baseline"], item["metric"])
                   == (*PRIMARY, "mae"))
    fine_primary = contrast(finer_scores, *PRIMARY, "mae", weights)
    shuffled = {"triggered": primary["ci95"][1] < 0 and fine_primary["delta"] < 0}
    if shuffled["triggered"]:
        shuffled.update(shuffled_query_check(observed, reference, queries, splits, primary["delta"]))

    args.out.mkdir(parents=True, exist_ok=True)
    identities = [{**row, "outer_fold": int(fold)} for row, fold in zip(metadata, folds, strict=True)]
    write_csv(args.out / "folds.csv", identities)
    write_csv(args.out / "inner_splits.csv", roles)
    write_csv(args.out / "evaluation.csv", [
        {**row, "original_A_minus_B": float(reference[i]), "attribute_winner": "A" if winners[i] > 0 else "B"}
        for i, row in enumerate(identities)
    ])
    write_csv(args.out / "predictions.csv", [
        {**row, **{f"{view}_A_minus_B": float(observed[i, j]) for j, view in enumerate(VIEWS)},
         **{key: float(values[i]) for key, values in predictions.items()},
         **{f"{key}_finer": float(values[i]) for key, values in finer.items()}}
        for i, row in enumerate(identities)
    ])
    write_csv(args.out / "per_pair.csv", [
        {**{key: value for key, value in row.items() if key != "query"}, "method": method,
         **{metric: float(values[i:i + len(QUERIES)].mean()) for metric, values in result.items()}}
        for i, row in enumerate(identities) if row["query"] == QUERIES[0]
        for method, result in scores.items()
    ])
    write_csv(args.out / "calibration_groups.csv", group_counts)
    scopes = {"all": np.ones(len(queries), dtype=bool), **{q: queries == q for q in QUERIES}}
    write_json(args.out / "summary.json", {
        "inputs_sha256": manifest,
        "coverage": {"pairs": len(metadata) // len(QUERIES), "questions": len(metadata), "fraction": 1.0,
                     "views_per_question_per_image": len(VIEWS), "shared_visual_forwards_per_image": len(VIEWS)},
        "folds": [{"outer_fold": i, **{
            role: {"species": sum(row["outer_fold"] == i and row["role"] == role for row in roles),
                   "pairs": int(mask.sum()) // len(QUERIES)} for role, mask in partition.items()}}
            for i, partition in enumerate(splits)],
        "visible_keypoints_in_both_crops": {q: dict(sorted(Counter(visible[queries == q].tolist()).items()))
                                          for q in QUERIES},
        "bandwidth_by_fold": bandwidths,
        "metrics": {scope: {key: {metric: float(values[mask].mean()) for metric, values in result.items()}
                            for key, result in scores.items()} for scope, mask in scopes.items()},
        "primary": primary,
        "paired_contrasts": paired,
        "finer_grid": {"primary": fine_primary, "methods": {
            key: {"sign_changed_pct": float(100 * (np.sign(values) != np.sign(predictions[key])).mean()),
                  **{f"{metric}_delta": float((data - scores[key][metric]).mean())
                     for metric, data in finer_scores[key].items()}}
            for key, values in finer.items()
        }},
        "shuffled_query_check": shuffled,
    })


if __name__ == "__main__":
    main()
