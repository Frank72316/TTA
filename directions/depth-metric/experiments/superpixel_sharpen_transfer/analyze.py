"""Recompute paired depth effects from per-image error sums, with equal cluster weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SITES = ("true_rim", "true_core", "shift_rim", "shift_core")
POLICIES = ["O"] + [f"{site}_{arm}" for arm in ("raw", "matched") for site in SITES]
METRICS = ("mae_mm", "rmse_mm", "absrel")
SEED = 20261210
BOOT = 10_000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_hash(value):
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Malformed SHA256: {value!r}")


def get_views(rows, frames):
    cells = {(r["key"], r["policy"]): r for r in rows}
    expected = {(k, p) for k in frames for p in POLICIES}
    if len(cells) != len(rows) or set(cells) != expected:
        raise ValueError(f"Expected {len(expected)} distinct image/policy cells, received {len(rows)} rows")
    scores, doses, reused = {}, [], {}
    max_residual = 0.
    for k in frames:
        baseline = cells[k, "O"]
        counts = int(baseline["n"])
        assert counts > 0
        raw_doses = [float(cells[k, s+"_raw"]["actual_rms"]) for s in SITES]
        target = min(raw_doses)
        assert target >= 0
        assert len({int(cells[k,p]["edited_rgb_pixels"]) for p in POLICIES if p != "O"}) == 1
        assert int(baseline["edited_rgb_pixels"]) == 0
        preds = {}
        dose_row = {"key": k, "cluster": frames[k], "target_rms": target}
        for p in POLICIES:
            r = cells[k, p]
            assert r["cluster"] == frames[k]
            assert int(r["n"]) == counts and r["mask_sha"] == baseline["mask_sha"]
            assert r["gt_sha"] == baseline["gt_sha"]
            for col in ("mask_sha", "gt_sha", "input_sha", "rgb_sha", "pred_sha"):
                validate_hash(r[col])
            same_input = r["input_sha"] in preds
            assert int(r["tensor_reuse"]) in (0, 1)
            # Input equality determines output equality. Enumeration order differs from inference order.
            if same_input:
                assert preds[r["input_sha"]] == r["pred_sha"]
            preds[r["input_sha"]] = r["pred_sha"]
            a, s, rel = (float(r[col]) for col in ("abs_sum_m", "sq_sum_m2", "absrel_sum"))
            assert min(a, s, rel) >= 0 and all(np.isfinite([a, s, rel]))
            raw = (1000*a/counts, 1000*np.sqrt(s/counts), rel/counts)
            assert raw[1] + 1e-8 >= raw[0]
            np.testing.assert_allclose(raw, [float(r[col]) for col in METRICS], rtol=1e-10, atol=1e-10)
            scores[k,p] = raw
            actual = float(r["actual_rms"])
            if p == "O":
                assert actual == 0
            elif p.endswith("_matched"):
                site = p.rsplit("_", 1)[0]
                counterpart = cells[k, site+"_raw"]
                raw_rms = float(counterpart["actual_rms"])
                assert r["rgb_sha"] == counterpart["rgb_sha"]
                np.testing.assert_allclose(float(r["raw_rms"]), raw_rms, rtol=1e-10)
                np.testing.assert_allclose(float(r["target_rms"]), target, rtol=1e-10)
                g = float(r["gain"])
                assert 0 <= g <= 1
                np.testing.assert_allclose(g*raw_rms, target, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(actual, target, rtol=1e-6, atol=1e-7)
                max_residual = max(max_residual, abs(actual-target))
                dose_row[site+"_raw_rms"] = raw_rms
                dose_row[site+"_matched_rms"] = actual
                dose_row[site+"_gain"] = g
        doses.append(dose_row)
        reused[k] = len(POLICIES) - len(preds)
        assert reused[k] >= 1 and sum(int(cells[k,p]["tensor_reuse"]) for p in POLICIES) == reused[k]
    return scores, doses, reused, max_residual


def contrasts(scores):
    # All three outcomes are errors. Positive paired effects favor the named alternative.
    out = {p+"_gain_vs_O": scores["O"]-scores[p] for p in POLICIES[1:]}
    for arm in ("raw", "matched"):
        for site in ("true", "shift"):
            out[f"core_advantage_{site}_{arm}"] = scores[f"{site}_rim_{arm}"]-scores[f"{site}_core_{arm}"]
        out[f"specificity_{arm}"] = out["core_advantage_true_"+arm]-out["core_advantage_shift_"+arm]
    out["matched_minus_raw_core_advantage"] = out["core_advantage_true_matched"]-out["core_advantage_true_raw"]
    return out


def summary_for(values, clusters, counts, draws, paired):
    means = np.bincount(clusters, weights=values, minlength=len(counts)) / counts
    lo, hi = np.percentile(means[draws].mean(axis=1), [2.5, 97.5])
    return dict(estimate=float(means.mean()), ci_low=float(lo), ci_high=float(hi),
                improved_frames=int(sum(values > 0)) if paired else "",
                worsened_frames=int(sum(values < 0)) if paired else "",
                tied_frames=int(sum(values == 0)) if paired else "",
                improved_clusters=int(sum(means > 0)) if paired else "",
                worsened_clusters=int(sum(means < 0)) if paired else "",
                tied_clusters=int(sum(means == 0)) if paired else "")


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = {r["term"]: r for r in rows if r["metric"] == "mae_mm"}
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    labels = ("Aligned: interior vs. contour", "Shifted: interior vs. contour",
              "Aligned minus shifted", "Aligned interior vs. original")
    for arm, off, color in [("matched", .11, "#007672"), ("raw", -.11, "#888888")]:
        names = [f"core_advantage_true_{arm}", f"core_advantage_shift_{arm}", f"specificity_{arm}",
                 f"true_core_{arm}_gain_vs_O"]
        for j, name in enumerate(names):
            r = main[name]
            y = 3-j+off
            ax.plot([r["ci_low"], r["ci_high"]], [y,y], lw=2.1, color=color)
            ax.plot(r["estimate"], y, "o", ms=5, color=color, label=arm.capitalize() if j==0 else None)
    ax.axvline(0, color="#444444", linewidth=.8, zorder=0)
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_xlabel("Paired MAE reduction (mm), 95% cluster interval")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.19), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def analyze(inputs, out, figure=False):
    out.mkdir(parents=True, exist_ok=True)
    manifest = read(inputs / "frames.csv")
    frames = {r["key"]: r.get("cluster") or r["scene"] for r in manifest}
    assert frames and len(frames) == len(manifest) and all(frames.values())
    keys = sorted(frames)
    scenes, clusters, counts = np.unique([frames[k] for k in keys], return_inverse=True, return_counts=True)
    rows = read(inputs / "per_depth.csv")
    scores, doses, reused, residual = get_views(rows, frames)
    draws = np.random.default_rng(SEED).integers(len(scenes), size=(BOOT, len(scenes)))
    summaries, per_image = [], {k: {"key": k, "cluster": frames[k]} for k in keys}
    for i, m in enumerate(METRICS):
        vals = {p: np.array([scores[k,p][i] for k in keys]) for p in POLICIES}
        effects = contrasts(vals)
        for kind, terms in (("absolute", vals), ("paired", effects)):
            for term, values in terms.items():
                primary = (m, term) == ("mae_mm", "core_advantage_true_matched")
                summaries.append(dict(metric=m, unit="mm" if m.endswith("_mm") else "ratio",
                                      term=term, kind=kind, role="primary" if primary else "secondary",
                                      frames=len(keys), clusters=len(scenes),
                                      **summary_for(values, clusters, counts, draws, kind=="paired")))
                if m == "mae_mm":
                    for k, v in zip(keys, values):
                        per_image[k][term] = v
    write(out / "summary.csv", summaries)
    write(out / "per_image_mae.csv", list(per_image.values()))
    write(out / "input_strength.csv", doses)
    primary, = [r for r in summaries if r["role"] == "primary"]
    info = dict(frames=len(frames), clusters=len(scenes), cells=len(rows), metric="mean L1 per frame in mm",
                cluster_size_range=[int(counts.min()), int(counts.max())],
                valid_pixels=sum(int(r["n"]) for r in rows if r["policy"] == "O"),
                policies_per_frame=len(POLICIES), identical_tensors_within_frames=sum(reused.values()),
                max_abs_matched_rms_residual=residual, bootstrap_replicates=BOOT, bootstrap_seed=SEED,
                aggregation="average frames within cluster, then equal clusters; paired draws",
                primary=primary, inputs={f:sha(inputs/f) for f in ("frames.csv", "per_depth.csv")},
                result_sha=sha(out/"summary.csv"))
    (out / "verification.json").write_bytes((json.dumps(info, indent=2)+"\n").encode())
    if figure:
        plot(summaries, out / "figures" / "paired_transfer.png")
    print(json.dumps(primary, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=HERE)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--figure", action="store_true", help="also regenerate the paired-effect figure using Matplotlib")
    args = ap.parse_args()
    analyze(args.input_dir, args.out_dir or args.input_dir, args.figure)
