"""Reconstruct the two paired location effects, verify NYU raw predictions and quantify dose matching."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "superpixel_rim_core"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def verify_nyu(current):
    prior = {(r["key"], r["policy"]): r for r in read(PRIOR / "per_depth.csv")}
    total = 0
    largest = 0.0
    for row in current:
        if row["policy"] != "O" and not row["policy"].endswith("_raw"):
            continue
        policy = row["policy"].replace("_raw", "_sharp")
        original = prior[row["key"], policy]
        for col in ("input_sha", "pred_sha", "n"):
            if row[col] != original[col]:
                raise ValueError(f"NYU {col} differs for {row['key']} / {policy}")
        difference = abs(float(row["mae_mm"]) - float(original["mae_mm"]))
        largest = max(largest, difference)
        total += 1
    assert total == 215 * 5 and largest < 1e-8
    return {"raw_inputs_and_predictions_matched": total, "max_abs_mae_difference_mm": largest}


def analyze(dataset, folder):
    manifest = {r["key"]: r for r in read(folder / "frames.csv")}
    rows = read(folder / "per_depth.csv")
    index = {(r["key"], r["policy"]): float(r["mae_mm"]) for r in rows}
    assert len(index) == len(rows) == 9 * len(manifest)
    grouped = defaultdict(list)
    for key, row in manifest.items():
        gains = []
        for mode in ("raw", "matched"):
            gains.append(index[key, f"true_rim_{mode}"] - index[key, f"true_core_{mode}"])
        grouped[row.get("cluster") or row["scene"]].append([*gains, gains[1] - gains[0]])
    effects = np.array([np.mean(grouped[k], axis=0) for k in sorted(grouped)], dtype=np.float64)
    cluster_count = len(effects)
    rng = np.random.default_rng(20261210)
    boot = effects[rng.integers(cluster_count, size=(10000, cluster_count))].mean(axis=1)
    frame_mean = np.vstack(list(grouped.values())).mean(axis=0)
    result = []
    for j, term in enumerate(("raw_rim_minus_core", "matched_rim_minus_core", "matched_minus_raw_effect")):
        lo, hi = np.quantile(boot[:, j], [.025, .975])
        result.append(dict(dataset=dataset, rooms_or_types=cluster_count, images=len(manifest),
                           contrast=term, mean_mm=effects[:, j].mean(), ci_low_mm=lo, ci_high_mm=hi,
                           image_weighted_mean_mm=frame_mean[j]))
    return result, rows


if __name__ == "__main__":
    ext, _ = analyze("iBims-1", HERE)
    dev, dev_rows = analyze("NYU development", HERE / "nyu_bridge")
    checks = verify_nyu(dev_rows)
    write(HERE / "dose_comparison.csv", ext + dev)
    (HERE / "nyu_bridge" / "history_audit.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(checks)
