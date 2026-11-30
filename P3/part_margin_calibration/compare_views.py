"""Compare same-part and heterogeneous CUB crops on the frozen AMD holdout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from dataset import HERE, QUERIES, SOURCE, VIEWS, load_archive, make_splits, read_unique, verify_inputs
from pilot_io import digest, read_csv, write_csv, write_json
from run import (DISTRIBUTIONS, ESTIMATORS, METRICS, MODELS, cluster_weights, contrast, fit_offsets,
                 group_rows, metrics, predict, select_bandwidth)

PART_POSITIONS = ("left", "center", "right")
HOLDOUT_FOLD = 1
PRIMARY = ("same_part_raw_mean", "heterogeneous_raw_mean")
ARTIFACTS = ("environment.json", "legacy_scores.csv", "same_part_scores.csv", "same_part_geometry.csv")


def load_scores(path, names_for_query, original_inputs, legacy):
    scores = {}
    for row in read_csv(path):
        image, view, query = (row[field] for field in ("image_id", "view", "query"))
        key = image, view, query
        original = original_inputs[image,]
        cached = legacy[image, "original", query]
        score = float(row["score"])
        if (key in scores or not math.isfinite(score) or view not in names_for_query[query]
                or any(original[field] != row[field] for field in ("pair_id", "side", "jpeg_sha256"))
                or any(cached[field] != row[field] for field in ("prompt", "token_sha256"))):
            raise ValueError(f"Unexpected score: {path.name}, {key}")
        scores[key] = row
    expected = {(image, view, query) for image, in original_inputs
                for query, views in names_for_query.items() for view in views}
    if scores.keys() != expected:
        raise ValueError(f"Incomplete score coverage in {path.name}")
    return scores


def margin_array(scores, metadata, names_for_query):
    return np.array([
        [float(scores[row["image_A"], view, row["query"]]["score"])
         - float(scores[row["image_B"], view, row["query"]]["score"])
         for view in names_for_query[row["query"]]]
        for row in metadata
    ])


def load_full_run(path, metadata):
    environment = json.loads((path / "environment.json").read_text(encoding="utf-8"))
    timing = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if timing.get("artifact_sha256") != {name: digest(path / name) for name in ARTIFACTS}:
        raise ValueError("GPU results failed the completed run's artifact hashes")
    historical = json.loads((SOURCE / "environment.json").read_text(encoding="utf-8"))
    if (environment["backend"] != "rocm" or not environment["hip"]
            or any(environment[key] != historical[key] for key in ("weights", "preprocess", "scorer_sha",
                                                                   "inputs_sha256"))):
        raise ValueError("Expected a full ROCm run with frozen model and preprocessing")
    inputs = read_unique("inputs.csv", ("image_id",))
    reference_names = {query: ("original",) for query in QUERIES}
    old_names = {query: ("original", *VIEWS) for query in QUERIES}
    new_names = {query: tuple(f"{query}_{pos}" for pos in PART_POSITIONS) for query in QUERIES}
    legacy = read_unique("scores.csv", ("image_id", "view", "query"))
    old = load_scores(path / "legacy_scores.csv", old_names, inputs, legacy)
    new = load_scores(path / "same_part_scores.csv", new_names, inputs, legacy)
    expected_run = {"pairs": sorted({row["pair_id"] for row in metadata}), "photos": len(inputs),
                    "legacy_scores": len(old), "same_part_scores": len(new)}
    if any(timing[key] != value for key, value in expected_run.items()):
        raise ValueError("GPU run metadata does not cover the full frozen sample")
    for (image, view, query), row in new.items():
        if view == f"{query}_center" and any(row[key] != old[image, query, query][key]
                                             for key in ("tensor_sha256", "score")):
            raise ValueError(f"Centered crop did not reproduce the old part window for {image}/{query}")
    reference = margin_array(old, metadata, reference_names).ravel()
    suites = {"heterogeneous": (margin_array(old, metadata, {q: VIEWS for q in QUERIES}), VIEWS),
              "same_part": (margin_array(new, metadata, new_names), PART_POSITIONS)}
    return reference, suites, environment, timing


def calibrate(suites, reference, queries, partition):
    test = partition["holdout"]
    dev = ~test
    fit, tune = (partition[role][dev] for role in ("fit", "tune"))
    predictions, finer, bandwidths, counts = {}, {}, {}, []
    for suite, (margins, views) in suites.items():
        observed, dev_reference, dev_queries = margins[dev], reference[dev], queries[dev]
        bandwidth, bandwidths[suite] = select_bandwidth(observed, dev_reference, dev_queries, fit, tune)
        shifts = observed - dev_reference[:, None]
        offsets = fit_offsets(shifts, dev_queries)
        counts.extend({"suite": suite, **row} for row in (
            group_rows(HOLDOUT_FOLD, "inner_fit", fit_offsets(shifts[fit], dev_queries[fit]), dev_queries[fit], views)
            + group_rows(HOLDOUT_FOLD, "outer_refit", offsets, dev_queries, views)
        ))
        predictions[f"{suite}_raw_mean"] = margins[test].mean(axis=1)
        for target, divisor, methods in ((predictions, 5, ESTIMATORS), (finer, 10, DISTRIBUTIONS)):
            estimates = predict(margins[test], queries[test], offsets, bandwidth, divisor, methods)
            target.update({f"{suite}_{key}": value for key, value in estimates.items()})
    return predictions, finer, bandwidths, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = verify_inputs()
    metadata, _, _, winners, _ = load_archive()
    reference, suites, environment, timing = load_full_run(args.input, metadata)
    queries = np.array([row["query"] for row in metadata])
    _, splits, _ = make_splits(metadata)
    partition = splits[HOLDOUT_FOLD]
    test = partition["holdout"]
    predictions, finer, bandwidths, counts = calibrate(suites, reference, queries, partition)
    identities = [row for row, keep in zip(metadata, test, strict=True) if keep]
    target, winner = reference[test], winners[test]
    weights = cluster_weights([row["species"] for row in identities if row["query"] == QUERIES[0]])

    methods = ("raw_mean", *(f"{g}_{m}" for g in MODELS for m in ESTIMATORS))
    comparisons = [(f"same_part_{method}", f"heterogeneous_{method}") for method in methods]
    for suite in suites:
        comparisons.extend((f"{suite}_{method}", f"{suite}_raw_mean") for method in methods[1:])
        comparisons.extend((f"{suite}_view_query_{m}", f"{suite}_view_{m}") for m in ESTIMATORS)
        comparisons.extend((f"{suite}_{g}_empirical", f"{suite}_{g}_gaussian") for g in MODELS)
    result = {}
    for name, estimates in (("protocol_grid", predictions), ("finer_grid", {**predictions, **finer})):
        scores = {key: metrics(values, target, winner) for key, values in {**estimates, "original": target}.items()}
        result[name] = {
            "metrics": {key: {metric: float(values.mean()) for metric, values in fields.items()}
                        for key, fields in scores.items()},
            "paired_contrasts": [contrast(scores, method, baseline, metric, weights)
                                 for method, baseline in comparisons for metric in METRICS],
            "primary": contrast(scores, *PRIMARY, "mae", weights),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "calibration_groups.csv", counts)
    write_csv(args.out / "evaluation.csv", [
        {**row, "original_A_minus_B": float(target[i]), "attribute_winner": "A" if winner[i] > 0 else "B"}
        for i, row in enumerate(identities)
    ])
    write_csv(args.out / "predictions.csv", [
        {**row, **{key: float(values[i]) for key, values in predictions.items()},
         **{f"{key}_finer": float(values[i]) for key, values in finer.items()}}
        for i, row in enumerate(identities)
    ])
    write_json(args.out / "summary.json", {
        "holdout_fold": HOLDOUT_FOLD, "holdout_questions": len(identities),
        "holdout_pairs": len(identities) // len(QUERIES), "holdout_species": len({r["species"] for r in identities}),
        "views_per_question_per_image": len(VIEWS), "coverage": 1.0,
        "frozen_input_sha256": manifest,
        "scored_input_sha256": {**timing["artifact_sha256"], "run.json": digest(args.input / "run.json")},
        "scorer": environment, "inference": timing, "bandwidths": bandwidths, **result,
    })


if __name__ == "__main__":
    main()
