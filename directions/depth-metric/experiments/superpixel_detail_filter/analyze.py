"""Paired scene bootstrap for the preregistered superpixel location comparison."""
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
POLICIES = ("O", "slic_low", "shifted_low", "grid_low", "pixel_low", "slic_high",
            "slic_sharp", "shifted_sharp")
METRICS = ("mae_mm", "rmse_mm", "absrel", "delta1")
SEED = 20261210
DRAWS = 10000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def collect():
    sources = (
        ("old84", ROOT / "P3/depth_detail_accuracy/frames.csv", 84),
        ("new131", HERE.parent / "detail_scene_replication/frames.csv", 131),
    )
    previous = {}
    for cohort, path, count in sources:
        frames = read_csv(path)
        assert len(frames) == count
        for row in frames:
            assert row["key"] not in previous
            previous[row["key"]] = (row["scene"], cohort)
    frames = read_csv(HERE / "frames.csv")
    expected = {r["key"]: (r["scene"], r["cohort"]) for r in frames}
    assert expected == previous and len(frames) == len(expected) == 215
    assert len({scene for scene, _ in expected.values()}) == len(expected)

    cells, valid_counts = {}, {}
    for r in read_csv(HERE / "per_frame.csv"):
        key, policy = r["key"], r["policy"]
        assert expected[key] == (r["scene"], r["cohort"]) and policy in POLICIES
        assert (key, policy) not in cells
        n = int(r["n"])
        assert 0 < n <= 480 * 640 and valid_counts.setdefault(key, n) == n
        v = np.array([float(r[metric]) for metric in METRICS], dtype=np.float64)
        assert np.isfinite(v).all() and np.all(v >= 0)
        assert v[0] <= v[1] + 1e-8 and v[3] <= 1
        cells[key, policy] = v
    assert len(cells) == len(frames) * len(POLICIES)
    return expected, cells


def contrasts():
    # Coefficients express a reduction of loss (or the opposite for delta1).
    comparisons = [("shifted_low_minus_slic_low", {"shifted_low": 1, "slic_low": -1})]
    comparisons.extend((f"O_minus_{p}", {"O": 1, p: -1}) for p in POLICIES if p != "O")
    comparisons.extend((f"{p}_minus_slic_low", {p: 1, "slic_low": -1})
                       for p in ("grid_low", "pixel_low", "slic_high"))
    comparisons.extend((
        ("shifted_sharp_minus_slic_sharp", {"shifted_sharp": 1, "slic_sharp": -1}),
        ("slic_sharp_minus_slic_low", {"slic_sharp": 1, "slic_low": -1}),
        ("soft_location_gain_minus_sharp_location_gain",
         {"shifted_low": 1, "slic_low": -1, "shifted_sharp": -1, "slic_sharp": 1}),
    ))
    return comparisons


def summarize(values, draws):
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return dict(estimate=np.mean(values), ci_low=low, ci_high=high)


def main():
    expected, cells = collect()
    rows = []
    for cohort in ("all", "old84", "new131"):
        keys = sorted(k for k in expected if cohort == "all" or expected[k][1] == cohort)
        draws = np.random.default_rng(SEED).integers(len(keys), size=(DRAWS, len(keys)))
        policy_values = {p: np.stack([cells[k, p] for k in keys]) for p in POLICIES}
        for col, metric in enumerate(METRICS):
            percentage = metric in ("absrel", "delta1")
            multiplier = 100 if percentage else 1
            values = {p: v[:, col] * multiplier for p, v in policy_values.items()}
            common = dict(cohort=cohort, rooms=len(keys), metric=metric)
            for policy in POLICIES:
                rows.append(dict(**common, quantity="absolute", term=policy,
                                 role="descriptive", unit="%" if percentage else "mm",
                                 **summarize(values[policy], draws),
                                 improved="", worsened="", tied=""))
            for term, coefficients in contrasts():
                gain = sum(c * values[p] for p, c in coefficients.items())
                if metric == "delta1":
                    gain = -gain
                primary = (cohort, metric, term) == ("all", "mae_mm", "shifted_low_minus_slic_low")
                rows.append(dict(**common, quantity="gain", term=term,
                                 role="primary" if primary else "exploratory",
                                 unit="pp" if percentage else "mm",
                                 **summarize(gain, draws),
                                 improved=int((gain > 0).sum()), worsened=int((gain < 0).sum()),
                                 tied=int((gain == 0).sum())))
    primary, = (r for r in rows if r["role"] == "primary")
    with (HERE / "summary.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(primary)


if __name__ == "__main__":
    main()
