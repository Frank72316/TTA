"""Independent CPU replay of the published count tables and primary interval."""
import csv
import argparse
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOFT = ("slic_low", "shifted_low", "grid_low", "pixel_low", "slic_high")
SEG = ("O", "slic_low", "shifted_low", "slic_sharp", "shifted_sharp")
DEPTH = tuple(dict.fromkeys((*SEG, *SOFT)))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(rows, *cols):
    ret = {tuple(r[k] for k in cols): r for r in rows}
    assert len(ret) == len(rows)
    return ret


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def replay_inputs():
    """Audit delivered signed RGB changes and GT band coverage from the RGB-D archive."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    from views import render

    dose = keyed(read(HERE/"dose.csv"), "key")
    depth = keyed(read(HERE/"per_frame.csv"), "key", "policy")
    frames = read(HERE/"frames.csv")
    source = Path(os.environ.get("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))/"nyu-depth-png.zip"
    py, px = np.ogrid[-3:4, -3:4]
    kernel = px**2 + py**2 <= 9
    band_total = 0
    overlap = []
    with ZipFile(source) as z:
        for row in frames:
            key = row["key"]
            with Image.open(io.BytesIO(z.read(row["frame"]))) as img:
                rgb = np.asarray(img.convert("RGB"))
            with Image.open(io.BytesIO(z.read(row["truth"]))) as img:
                gt = np.asarray(img, dtype=np.float64)/1000
            valid = (gt>0) & (gt<=10)
            mid = gt[1:-1,1:-1]
            neigh = np.stack([gt[2:,1:-1],gt[:-2,1:-1],gt[1:-1,2:],gt[1:-1,:-2]])
            defined = np.zeros_like(valid)
            defined[1:-1,1:-1] = valid[1:-1,1:-1] & np.all((neigh>0)&(neigh<=10),axis=0)
            jumps = np.zeros_like(valid)
            # Use the frozen strict log threshold to retain its exact tie convention.
            diff = np.log(np.where(neigh>0,neigh,1)) - np.log(np.where(mid>0,mid,1))
            jumps[1:-1,1:-1] = np.any(abs(diff)>np.log(1.1),axis=0)
            band = binary_dilation(jumps & defined, structure=kernel) & defined
            band_total += int(band.sum())
            sample = dose[key,]
            assert int(sample["band_n"]) == band.sum() and int(sample["gt_valid_n"]) == valid.sum()
            views, _, masks = render(rgb, key)
            histograms = []
            for p in DEPTH:
                assert hashlib.sha256(views[p].tobytes()).hexdigest() == depth[key,p]["rgb_sha256"]
                if p not in SOFT:
                    continue
                delta = views[p].astype(np.int16) - rgb
                scalar = delta[:,:,0]
                assert np.array_equal(delta[:,:,1],scalar) and np.array_equal(delta[:,:,2],scalar)
                changed = scalar != 0
                assert np.array_equal(changed, masks[p]) and int(sample[p+"_jump_n"]) == (changed & band).sum()
                histograms.append(np.bincount(scalar.ravel()+12,minlength=25))
                if p in ("slic_low","shifted_low"):
                    rev = views[p.replace("_low","_sharp")].astype(np.int16) - rgb
                    assert np.array_equal(-delta,rev)
            assert all(np.array_equal(hist, histograms[0]) for hist in histograms)
            anchor = masks["slic_low"]
            matches = {name: int((anchor & masks[name]).sum()) for name in ("shifted_low","grid_low","pixel_low")}
            overlap.append(dict(key=key, scene=row["scene"], edited_per_arm=int(anchor.sum()), **matches))
    with (HERE/"mask_overlap.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(overlap[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(overlap)
    fraction = {p: np.array([r[p]/r["edited_per_arm"] for r in overlap]) for p in matches}
    result = dict(rooms=len(frames), recomputed_source_view_hashes=len(frames)*len(DEPTH),
                  depth_jump_band_pixels=band_total, verified_mask_band_overlaps=len(frames)*len(SOFT),
                  all_five_actual_signed_histograms_match_in_every_room=True,
                  opposite_sharpening_verified=len(frames)*2, added_model_forwards=0,
                  slic_low_mask_overlap_fraction={p:dict(mean=v.mean(),median=np.median(v),
                      q25=np.quantile(v,.25),q75=np.quantile(v,.75)) for p,v in fraction.items()})
    (HERE/"input_replay.json").write_bytes((json.dumps(result, indent=2)+"\n").encode())
    print(result)


def verify_runtime(task, full_path, smoke_path, viewset, frames):
    full = json.loads((HERE/full_path).read_bytes())
    smoke = json.loads((HERE/smoke_path).read_bytes())
    name = "per_frame.csv" if task == "depth" else "per_frame_seg.csv"
    trial = keyed(read(HERE / ("smoke_" + name)), "key", "policy")
    all_rows = keyed(read(HERE/name), "key", "policy")
    assert set(trial) == {(r["key"], p) for r in frames[:2] for p in viewset}
    assert set(all_rows) == {(r["key"], p) for r in frames for p in viewset}
    for phase, wanted_rooms in ((smoke, 2), (full, len(frames))):
        assert phase["rooms"] == wanted_rooms and phase["seconds"] > 0
        assert phase["new_forwards"] + phase["resume_hits"] == wanted_rooms * len(viewset)
    assert full["resume_hits"] >= len(trial) and smoke["cache"] == full["cache"]
    for k,r in trial.items():
        assert all(r[field] == all_rows[k][field] for field in ("input_sha", "rgb_sha256", "pred_sha"))
    return dict(unique_predictions=len(all_rows), added_forwards=smoke["new_forwards"]+full["new_forwards"],
                smoke_cache_hits=smoke["resume_hits"], full_cache_hits=full["resume_hits"],
                other_preexisting_hits=smoke["resume_hits"]+full["resume_hits"]-len(trial),
                verified_smoke_hashes=len(trial), gpu_uuid=full["gpu_uuid"])


def main():
    lock = json.loads((HERE/"freeze.json").read_bytes())
    assert all(hashlib.sha256((HERE / f).read_bytes()).hexdigest() == sha for f,sha in lock["files"].items())
    frames = read(HERE/"frames.csv")
    expect = keyed(frames, "key")
    assert len(frames) == len({r["scene"] for r in frames}) == 215
    assert Counter(r["cohort"] for r in frames) == {"old84":84, "new131":131}
    dep = keyed(read(HERE/"per_frame.csv"), "key", "policy")
    seg = keyed(read(HERE/"per_frame_seg.csv"), "key", "policy")
    doses = keyed(read(HERE/"dose.csv"), "key")
    assert set(doses) == set(expect)
    staging = dict(depth=verify_runtime("depth", "run_full.json", "run_smoke.json", DEPTH, frames),
                   segmentation=verify_runtime("seg", "runtime_seg.json", "smoke_runtime_seg.json", SEG, frames))
    matched_rgb = 0
    baseline_deltas, gain = [], []
    segmentation_missing = []
    bf_gain = []
    old_dirs = (ROOT/"P3/depth_detail_accuracy", HERE.parent/"detail_scene_replication")
    old_mae = {r["key"]:r for d in old_dirs for r in read(d/"room_metrics.csv") if r["policy"] == "O"}
    old_audit = {r["key"]:r for d in old_dirs for r in read(d/"audit.csv") if r["view"] == "O"}
    assert len(old_mae) == len(old_audit) == 215
    for (key,), frame in sorted(expect.items()):
        o = dep[key,"O"]
        d = doses[key,]
        n = int(o["n"])
        assert o["input_sha"] == old_audit[key]["input_sha"]
        assert n == int(old_mae[key]["n"]) == int(d["gt_valid_n"])
        baseline_deltas.append(float(o["mae_mm"]) - float(old_mae[key]["mae_mm"]))
        for policy in DEPTH:
            r = dep[key,policy]
            assert int(r["n"]) == n and r["valid_sha"] == o["valid_sha"]
            assert (r["scene"],r["cohort"]) == (frame["scene"],frame["cohort"])
            measured = [float(r[c]) for c in ("mae_mm","rmse_mm","absrel","delta1")]
            raw = [1e3*float(r["sum_abs_m"])/n, 1e3*np.sqrt(float(r["sum_sq_m2"])/n),
                   float(r["sum_absrel"])/n, int(r["delta1_count"])/n]
            close(measured, raw)
            assert 0 <= float(r["jump_sum_abs_m"]) <= float(r["sum_abs_m"])
            assert int(r["n_jump_band"]) == int(d["band_n"]) <= n
            if policy in SOFT:
                count = int(d[policy+"_selected_n"])
                nj = int(d[policy+"_jump_n"])
                assert count == int(d[policy+"_edited_n"]) == int(d["pixels_per_arm"]) > 0
                assert 0 <= nj <= min(count, int(d["band_n"]))
                close(float(d[policy+"_jump_fraction"]), nj/count)
        gain.append(float(dep[key,"shifted_low"]["mae_mm"]) - float(dep[key,"slic_low"]["mae_mm"]))
        gt_edge = int(seg[key,"O"]["gt_edge"])
        for policy in SEG:
            r = seg[key,policy]
            assert (r["scene"],r["cohort"]) == (frame["scene"],frame["cohort"])
            assert r["rgb_sha256"] == dep[key,policy]["rgb_sha256"]
            matched_rgb += 1
            assert r["gt_sha"] == seg[key,"O"]["gt_sha"] and int(r["gt_edge"]) == gt_edge
            pred, mp, mg = (int(r[k]) for k in ("pred_edge","matched_pred","matched_gt"))
            assert 0 <= mp <= pred and 0 <= mg <= gt_edge
            if gt_edge:
                denom = mp*gt_edge + mg*pred
                close(float(r["bf1"]), 200*mp*mg/denom if denom else 0.)
            else:
                assert not r["bf1"]
        if gt_edge:
            bf_gain.append(float(seg[key,"slic_low"]["bf1"]) - float(seg[key,"shifted_low"]["bf1"]))
        else:
            segmentation_missing.append(key)
    def replay(values, summary):
        values = np.array(values, np.float64)
        rng = np.random.default_rng(20261210)
        # Generate room multiplicities explicitly rather than copying whole policy arrays.
        samples = []
        for _ in range(10000):
            weight = np.bincount(rng.integers(len(values),size=len(values)), minlength=len(values))
            samples.append(weight @ values / len(values))
        lo,hi = np.quantile(samples, [.025,.975])
        numbers = [values.mean(),lo,hi]
        close(numbers, [float(summary[c]) for c in ("estimate","ci_low","ci_high")])
        assert int(summary["rooms"]) == len(values)
        assert [int(summary[c]) for c in ("improved","worsened","tied")] == [
            int((values > 0).sum()),int((values < 0).sum()),int((values == 0).sum())]
        return dict(rooms=len(values), point=numbers[0], low=lo, high=hi)
    primary, = [r for r in read(HERE/"summary.csv") if r["role"]=="primary"]
    sem, = [r for r in read(HERE/"summary_seg.csv") if r["reference"]=="shifted_low" and r["policy"]=="slic_low"]
    assert int(sem["excluded_rooms"]) == len(segmentation_missing)
    delta = np.asarray(baseline_deltas)
    out = dict(verified_room_count=215, verified_depth_metric_rows=len(dep), verified_boundary_count_rows=len(seg),
               source_rgb_hash_matches=matched_rgb, mask_dose_count_checks=len(SOFT)*len(frames),
               verified_frozen_files=len(lock["files"]), primary_interval=replay(gain,primary),
               secondary_segmentation_interval=replay(bf_gain,sem), segmentation_missing_reference_edges=segmentation_missing,
               baseline_original_processor_hash_matches=len(delta), baseline_GPU_minus_prior_CPU_MAE_mm=dict(
                   mean=delta.mean(), median_abs=np.median(abs(delta)), max_abs=abs(delta).max()),
               actual_runs=staging, added_model_forwards_in_replay=0)
    (HERE/"verification.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-inputs", action="store_true", help="Rerender full RGB data; requires NYU archive and frozen dependencies")
    if parser.parse_args().replay_inputs:
        replay_inputs()
    else:
        main()
