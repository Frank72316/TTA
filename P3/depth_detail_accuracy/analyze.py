"""Recompute room-level metric-depth accuracy and paired improvements from pixel sums."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "spatial_tta" / "cue_selectivity" / "depth"
POLICIES = ("O", "incoherent_soft", "coherent_soft")
COMPARISONS = (("O", "incoherent_soft"), ("O", "coherent_soft"), ("coherent_soft", "incoherent_soft"))
METRICS = ("mae_mm", "rmse_mm", "absrel", "delta1_percent")
SEED = 20261202


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(row):
    n = int(row["n"])
    n_delta1 = int(row["delta1_count"])
    assert n > 0 and 0 <= n_delta1 <= n
    abs_m, sq_m2, absrel = (float(row[k]) for k in ("sum_abs_m", "sum_sq_m2", "sum_absrel"))
    assert all(np.isfinite(v) and v >= 0 for v in (abs_m, sq_m2, absrel))
    mae = 1000 * abs_m / n
    rmse = 1000 * np.sqrt(sq_m2 / n)
    assert rmse >= mae - 1e-9
    return dict(mae_mm=mae, rmse_mm=rmse, absrel=absrel / n, delta1_percent=100 * n_delta1 / n)


def summarize(values, draws):
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return dict(estimate=values.mean(), ci_low=lo, ci_high=hi)


def analyze():
    frames = read(REFERENCE / "frames.csv")
    expected = {r["key"]: r["scene"] for r in frames}
    assert len(expected) == len(set(expected.values())) == len(frames) == 84
    previous = [r for r in read(REFERENCE / "per_frame.csv") if (r["view"], r["policy"]) == ("O", "single")]
    old = {r["key"]: r for r in previous}
    assert expected == {r["key"]: r["scene"] for r in previous} and len(previous) == len(expected)

    sums_path = HERE / "per_frame.csv"
    cells = {}
    discrepancies = []
    for r in read(sums_path):
        key, scene, policy = r["key"], r["scene"], r["policy"]
        assert policy in POLICIES and expected[key] == scene and (key, policy) not in cells
        n = int(r["n"])
        assert n == int(old[key]["valid"]), (key, policy, n, old[key]["valid"])
        values = metrics(r)
        cells[key, policy] = dict(key=key, scene=scene, policy=policy, n=n, **values)
        if policy == "O":
            discrepancies.append(abs(values["mae_mm"] - float(old[key]["mae_mm"])))
    keys = sorted(expected)
    assert set(cells) == {(key, policy) for key in keys for policy in POLICIES}
    assert len(discrepancies) == 84 and max(discrepancies) < 1e-6, max(discrepancies)
    write(HERE / "room_metrics.csv", [cells[key, p] for key in keys for p in POLICIES])
    draws = np.random.default_rng(SEED).integers(len(keys), size=(10000, len(keys)))
    summaries = []
    for metric in METRICS:
        arrays = {p: np.array([cells[key, p][metric] for key in keys], dtype=np.float64) for p in POLICIES}
        for p, values in arrays.items():
            summaries.append(dict(metric=metric, quantity="absolute", reference="", policy=p, rooms=len(keys),
                                  **summarize(values, draws), improved="", worsened="", tied=""))
        for ref, new in COMPARISONS:
            # Express all paired gains so that positive means a better estimate.
            gain = arrays[new] - arrays[ref] if metric == "delta1_percent" else arrays[ref] - arrays[new]
            good, bad, ties = int((gain > 0).sum()), int((gain < 0).sum()), int((gain == 0).sum())
            assert good + bad + ties == len(keys)
            summaries.append(dict(metric=metric, quantity="gain", reference=ref, policy=new, rooms=len(keys),
                                  **summarize(gain, draws), improved=good, worsened=bad, tied=ties))
    write(HERE / "summary.csv", summaries)
    audit = dict(rooms=len(keys), frame_policy_cells=len(cells), unique_valid_pixels=sum(int(r["valid"]) for r in previous),
                 matched_historical_baselines=len(discrepancies), max_baseline_mae_difference_mm=max(discrepancies),
                 per_frame_sha256=hashlib.sha256(sums_path.read_bytes()).hexdigest(), bootstrap_unit="room",
                 bootstrap_samples=len(draws), seed=SEED)
    with (HERE / "verification.json").open("w", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(audit, indent=2) + "\n")
    print(audit)
    for r in summaries:
        if r["metric"] == "mae_mm":
            print(r)


if __name__ == "__main__":
    analyze()
