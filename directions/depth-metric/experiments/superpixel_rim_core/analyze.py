"""CPU replay of room-paired depth and class-boundary effects from sufficient statistics."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "superpixel_detail_filter"
POLICIES = ("O", *(f"{placement}_{location}_{action}"
                   for placement in ("true", "shift")
                   for location in ("rim", "core") for action in ("soft", "sharp")))
SEED = 20261210
N_BOOT = 10_000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hash(value):
    assert len(value) == 64 and set(value) <= set("0123456789abcdef")
    return value


def rgb_hash(row):
    return check_hash(row.get("rgb_sha", row.get("rgb_sha256", "")))


def index_table(name, frames):
    cells = {}
    for row in read(HERE / name):
        key, policy = row["key"], row["policy"]
        assert (row["scene"], row["cohort"]) == frames[key]
        assert policy in POLICIES and (key, policy) not in cells
        rgb_hash(row)
        check_hash(row["input_sha"])
        check_hash(row["pred_sha"])
        cells[key, policy] = row
    assert len(cells) == len(frames) * len(POLICIES)
    return cells


def check_depth(row, original):
    n = int(row["n"])
    assert 0 < n == int(original["n"]) <= 640 * 480
    assert check_hash(row["valid_sha"]) == original["valid_sha"]
    absolute, squared, relative = (float(row[f]) for f in ("sum_abs_m", "sum_sq_m2", "sum_absrel"))
    delta_count = int(row["delta1_count"])
    assert min(absolute, squared, relative) >= 0 and 0 <= delta_count <= n
    raw = np.array([1000*absolute/n, 1000*np.sqrt(squared/n), relative/n, delta_count/n])
    published = np.array([float(row[f]) for f in ("mae_mm", "rmse_mm", "absrel", "delta1")])
    assert np.all(np.isfinite(published)) and published[0] <= published[1] + 1e-8
    np.testing.assert_allclose(published, raw, rtol=1e-10, atol=1e-10)
    band_n = int(row["n_jump_band"])
    band_abs = float(row["jump_sum_abs_m"])
    assert 0 <= band_n == int(original["n_jump_band"]) <= n
    assert 0 <= band_abs <= absolute + 1e-10
    return {"mae_mm": raw[0], "rmse_mm": raw[1], "absrel": 100*raw[2], "delta1": 100*raw[3],
            "jump_mae_mm": 1000*band_abs/band_n if band_n else np.nan}


def check_seg(row, original):
    gt, pred, mp, mg = (int(row[f]) for f in ("gt_edge", "pred_edge", "matched_pred", "matched_gt"))
    valid = int(row["valid_pixels"])
    assert 0 <= gt == int(original["gt_edge"]) <= valid and 0 <= pred <= valid <= 640 * 480
    assert valid == int(original["valid_pixels"]) and check_hash(row["gt_sha"]) == original["gt_sha"]
    assert 0 <= mp <= pred and 0 <= mg <= gt
    if gt == 0:
        assert row["bf1"] in ("", "nan")
        return np.nan
    denominator = mp*gt + mg*pred
    f1 = 200*mp*mg/denominator if denominator else 0.
    np.testing.assert_allclose(float(row["bf1"]), f1, rtol=1e-10, atol=1e-10)
    return f1


def comparisons(metric):
    """Coefficients act on metric utilities; all positive estimates favor the named side."""
    contrasts = [(f"{p}_gain_vs_O", {p: 1, "O": -1}, p) for p in POLICIES[1:]]
    for sign in ("soft", "sharp"):
        for placement in ("true", "shift"):
            core, rim = f"{placement}_core_{sign}", f"{placement}_rim_{sign}"
            contrasts.append((f"core_advantage_{placement}_{sign}", {core: 1, rim: -1}, core))
        for loc in ("core", "rim"):
            t, s = f"true_{loc}_{sign}", f"shift_{loc}_{sign}"
            contrasts.append((f"true_advantage_{loc}_{sign}", {t: 1, s: -1}, t))
        contrasts.append((f"core_advantage_true_minus_shift_{sign}",
                          {f"true_core_{sign}": 1, f"true_rim_{sign}": -1,
                           f"shift_core_{sign}": -1, f"shift_rim_{sign}": 1},
                          "larger core advantage with aligned superpixels"))
    if metric == "boundary_f1":
        contrasts.append(("predicted_rim_advantage_true_sharp", {"true_rim_sharp": 1, "true_core_sharp": -1},
                          "true_rim_sharp"))
    return contrasts


def describe(values, draws):
    lo, hi = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return dict(estimate=values.mean(), ci_low=lo, ci_high=hi)


def analyze():
    assert sha(HERE / "frames.csv") == sha(PRIOR / "frames.csv")
    manifest = read(HERE / "frames.csv")
    frames = {r["key"]: (r["scene"], r["cohort"]) for r in manifest}
    assert len(frames) == len(manifest) == len({r[0] for r in frames.values()}) == 215
    assert sum(r[1] == "old84" for r in frames.values()) == 84
    assert sum(r[1] == "new131" for r in frames.values()) == 131
    depth, seg = (index_table(name, frames) for name in ("per_depth.csv", "per_seg.csv"))
    metrics = {}
    for key, p in depth:
        d, s = depth[key, p], seg[key, p]
        assert rgb_hash(d) == rgb_hash(s)
        values = check_depth(d, depth[key, "O"])
        values["boundary_f1"] = check_seg(s, seg[key, "O"])
        metrics[key, p] = values
    summaries = []
    for metric in metrics[next(iter(metrics))]:
        higher_is_better = metric in ("delta1", "boundary_f1")
        eligible = sorted(k for k in frames if np.isfinite(metrics[k, "O"][metric]))
        for k in frames:
            assert all(np.isfinite(metrics[k, p][metric]) == (k in eligible) for p in POLICIES)
        if not eligible:
            continue
        cohorts = ("all", "old84", "new131") if metric == "mae_mm" else ("all",)
        for cohort in cohorts:
            keys = [k for k in eligible if cohort == "all" or frames[k][1] == cohort]
            size = len(keys)
            rng = np.random.default_rng(SEED)
            draws = rng.integers(size, size=(N_BOOT, size))
            scores = {p: np.array([metrics[k,p][metric] for k in keys]) for p in POLICIES}
            unit = "mm" if metric.endswith("_mm") else "%"
            base = dict(cohort=cohort, rooms=size, metric=metric)
            if cohort == "all":
                for p, values in scores.items():
                    summaries.append(dict(**base, kind="absolute", term=p, role="descriptive", positive_favors="",
                                          unit=unit, **describe(values, draws), improved="", worsened="", tied=""))
            for term, coeffs, favors in comparisons(metric):
                if cohort != "all" and term != "core_advantage_true_soft":
                    continue
                raw = sum(c*scores[p] for p,c in coeffs.items())
                gain = raw if higher_is_better else -raw
                primary = (metric, term, cohort) == ("mae_mm", "core_advantage_true_soft", "all")
                summaries.append(dict(**base, kind="paired_gain", term=term, role="primary" if primary else "exploratory",
                                      positive_favors=favors, unit="pp" if unit=="%" else "mm",
                                      **describe(gain, draws), improved=int(sum(gain>0)), worsened=int(sum(gain<0)),
                                      tied=int(sum(gain==0))))
    primary, = (r for r in summaries if r["role"] == "primary")
    assert primary["rooms"] == 215
    with (HERE/"summary.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    info = dict(rooms=len(frames), depth_cells=len(depth), seg_cells=len(seg), cross_task_rgb_matches=len(depth),
                valid_depth_pixels=sum(int(depth[k,"O"]["n"]) for k in frames),
                no_depth_jump_rooms=sorted(k for k in frames if not int(depth[k,"O"]["n_jump_band"])),
                no_semantic_edge_rooms=sorted(k for k in frames if not int(seg[k,"O"]["gt_edge"])),
                bootstrap=dict(unit="whole room", replicates=N_BOOT, seed=SEED), primary=primary,
                checked="Room identity, RGB equality, valid pixel and boundary support, 4 depth metrics and BF1 from counts",
                files={f: sha(HERE/f) for f in ("frames.csv","per_depth.csv","per_seg.csv","summary.csv")})
    (HERE/"verification.json").write_bytes((json.dumps(info, indent=2) + "\n").encode())
    print(primary)


if __name__ == "__main__":
    analyze()
