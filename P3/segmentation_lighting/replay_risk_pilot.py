"""Reproduce the archived LISU pilot summary from its per-image risk table."""
import csv
import json
from pathlib import Path

import numpy as np


def main():
    directory = Path(__file__).parent / "results" / "risk_pilot"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    columns = summary["columns"]
    with (directory / "per_image.csv").open(encoding="utf-8", newline="") as file:
        records = {}
        for row in csv.DictReader(file):
            key = row["condition"], row["area"], row["method"], int(row["id"])
            if key in records:
                raise ValueError(f"Duplicate observation {key}")
            records[key] = [float(row[column]) for column in columns]

    seen = set()
    contrasts = 0
    for name, stratum in summary["by_stratum"].items():
        condition, area = name.split()
        methods = {}
        image_ids = sorted(key[3] for key in records if key[:3] == (condition, area, "entropy"))
        if len(image_ids) != 100:
            raise ValueError(f"Expected 100 images for {name}")
        draws = np.random.default_rng(20261130).integers(0, len(image_ids), size=(10000, len(image_ids)))
        for method, expected in stratum["summary"].items():
            keys = [(condition, area, method, sample_id) for sample_id in image_ids]
            values = np.asarray([records[key] for key in keys])
            seen.update(keys)
            np.testing.assert_allclose(np.nanmean(values, axis=0), expected, rtol=0, atol=1e-12)
            methods[method] = values

        for contrast, expected in stratum["differences"].items():
            left, right = contrast.split(" minus ")
            difference = methods[left] - methods[right]
            point = np.nanmean(difference, axis=0)
            ci = np.nanpercentile(np.nanmean(difference[draws, 0], axis=1), [2.5, 97.5])
            np.testing.assert_allclose(point, expected["point"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(ci, expected["ci_aurc"], rtol=0, atol=1e-12)
            contrasts += 1

    if seen != set(records):
        raise ValueError("Unmatched rows in the per-image table")
    print(f"Verified {len(seen)} per-image rows and {contrasts} paired bootstrap intervals")


if __name__ == "__main__":
    main()
