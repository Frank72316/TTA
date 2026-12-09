"""Exploratory edit coverage, delivered perturbation and regional metric-depth checks."""
import csv
from pathlib import Path

import numpy as np

from analyze import HERE, N_BOOT, POLICIES, SEED, describe, read

LOCATIONS = ("true_rim", "true_core", "shift_rim", "shift_core")


def regional_mae(row, region):
    n, band = int(row["n"]), int(row["n_jump_band"])
    absolute, band_absolute = float(row["sum_abs_m"]), float(row["jump_sum_abs_m"])
    count, total = {"all": (n, absolute), "jump": (band, band_absolute),
                    "other": (n-band, absolute-band_absolute)}[region]
    return 1000 * total / count if count else np.nan


def main():
    keys = sorted(row["key"] for row in read(HERE / "frames.csv"))
    assert len(keys) == len(set(keys)) == 215
    out = []
    draw_cache = {}

    def record(metric, term, values, unit):
        values = np.asarray(values, dtype=np.float64)
        assert len(values) == len(keys)
        valid = values[np.isfinite(values)]
        n = len(valid)
        if not n:
            return
        if n not in draw_cache:
            draw_cache[n] = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
        out.append(dict(metric=metric, term=term, unit=unit, rooms=n,
                        **describe(valid, draw_cache[n])))

    for task in ("depth", "seg"):
        dose = {r["key"]: r for r in read(HERE / f"dose_{task}.csv")}
        cells = {(r["key"], r["policy"]): r for r in read(HERE / f"per_{task}.csv")}
        assert set(keys) == set(dose) and len(cells) == len(keys)*len(POLICIES)
        edited_fraction = {}
        for location in LOCATIONS:
            fractions = []
            for key in keys:
                room = dose[key]
                denominator, numerator = (int(room[location + field]) for field in ("_edited_n", "_gt_band_n"))
                assert 0 <= numerator <= denominator == int(room["pixels_per_arm"])
                fractions.append(100*numerator/denominator if denominator else np.nan)
            edited_fraction[location] = np.array(fractions)
            record(task+"_edited_pixels_in_gt_band", location, fractions, "%")
        for placement in ("true", "shift"):
            diff = edited_fraction[placement+"_rim"] - edited_fraction[placement+"_core"]
            record(task+"_edited_pixels_in_gt_band", placement+"_rim_minus_core", diff, "pp")
        for p in POLICIES:
            record(task+"_processor_delta_rms", p, [float(cells[k,p]["processor_delta_rms"]) for k in keys],
                   "normalized_input")
        if task == "depth":
            record("source_rgb_delta_rms", "all_eight_edits", [float(dose[k]["rms"]) for k in keys], "RGB8")
            record("source_rgb_modified", "all_eight_edits", [int(dose[k]["pixels_per_arm"]) for k in keys], "pixels")
            for region in ("all", "jump", "other"):
                values = {p: np.array([regional_mae(cells[k,p], region) for k in keys]) for p in POLICIES}
                for action in ("soft", "sharp"):
                    for placement in ("true", "shift"):
                        diff = values[f"{placement}_rim_{action}"] - values[f"{placement}_core_{action}"]
                        record("mae_"+region, f"{placement}_{action}_rim_minus_core", diff, "mm")
    with (HERE/"diagnostics.csv").open("w", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
