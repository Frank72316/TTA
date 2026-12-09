"""Exploratory NYU40 class-agnostic boundary accuracy on the same edited RGBs."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from spatial_tta.cue_selectivity.seg import run as old

POLICIES = ("O", "slic_low", "shifted_low", "slic_sharp", "shifted_sharp")
SEED = 20261210


def evaluate(pred, gt, ref, near, valid, subset, tolerance):
    # The prior evaluator contains an optional ADE->NYU25 accuracy. It needs a
    # nonempty subset denominator; boundary F1 itself uses all labeled pixels.
    if subset.any():
        return old.evaluate(pred, gt, ref, near, valid, subset, tolerance)
    safe = np.zeros_like(subset)
    safe.flat[0] = True
    data = old.evaluate(pred, gt, ref, near, valid, safe, tolerance)
    data.update(mapped_acc="", mapped_valid=0, mapped_correct=0)
    return data


def summarize():
    rows = old.read(HERE / "per_frame_seg.csv")
    manifest = old.read(HERE / "frames.csv")
    expected = {r["key"]: r["scene"] for r in manifest}
    assert len(expected) == len(set(expected.values())) == 215
    data = {}
    for r in rows:
        key, policy = r["key"], r["policy"]
        assert expected[key] == r["scene"] and policy in POLICIES and (key, policy) not in data
        value = float(r["bf1"]) if int(r["gt_edge"]) > 0 else np.nan
        if int(r["gt_edge"]) > 0:
            assert 0 <= value <= 100
        data[key, policy] = value
    assert len(data) == 215 * len(POLICIES)
    keys = []
    for key in sorted(expected):
        ok = np.isfinite([data[key, p] for p in POLICIES])
        assert ok.all() or not ok.any()
        if ok.all():
            keys.append(key)
    assert keys, "No rooms with valid labeled boundaries"
    draws = np.random.default_rng(SEED).integers(len(keys), size=(10000, len(keys)))
    values = {p: np.array([data[k, p] for k in keys]) for p in POLICIES}
    summary = []

    def add(kind, reference, policy, vals):
        low, high = np.percentile(vals[draws].mean(axis=1), [2.5, 97.5])
        summary.append(dict(metric="boundary_F1", quantity=kind, reference=reference, policy=policy,
                            role="exploratory", rooms=len(keys), excluded_rooms=len(expected)-len(keys),
                            unit="pp" if reference else "%", estimate=vals.mean(), ci_low=low, ci_high=high,
                            improved=int((vals>0).sum()) if reference else "",
                            worsened=int((vals<0).sum()) if reference else "",
                            tied=int((vals==0).sum()) if reference else ""))
    for p in POLICIES:
        add("absolute", "", p, values[p])
        if p != "O":
            add("gain", "O", p, values[p] - values["O"])
    for reference, policy in (("shifted_low", "slic_low"), ("shifted_sharp", "slic_sharp"),
                              ("slic_low", "slic_sharp")):
        add("gain", reference, policy, values[policy] - values[reference])
    add("interaction", "sharp_location_gain", "soft_location_gain",
        (values["slic_low"]-values["shifted_low"])-(values["slic_sharp"]-values["shifted_sharp"]))
    old.write(HERE / "summary_seg.csv", summary)
    depth_path = HERE / "per_frame.csv"
    if depth_path.is_file():
        depth = {(r["key"], r["policy"]): r["rgb_sha256"] for r in old.read(depth_path)}
        for r in rows:
            assert depth[r["key"], r["policy"]] == r["rgb_sha256"]
        print("Verified cross-task RGB hashes:", len(rows))


def score(smoke):
    import torch
    import transformers
    from scipy.io import loadmat
    from scipy.ndimage import distance_transform_edt
    from torch.nn.functional import interpolate
    from PIL import Image
    from views import render

    start = time.perf_counter()
    lock = json.loads((HERE / "freeze.json").read_text(encoding="utf8"))
    assert all(old.digest(HERE/k) == v for k,v in lock["files"].items())
    prior = json.loads((ROOT / "spatial_tta/cue_selectivity/seg/freeze.json").read_text(encoding="utf8"))
    assert old.digest(old.LABELS) == prior["labels_sha"] and old.digest(old.RGBZIP) == prior["rgb_zip_sha"]
    assert all(old.digest(old.MODEL/f) == sha for f, sha in prior["weights"].items())
    assert old.digest(ROOT/"spatial_tta/cue_selectivity/seg/run.py") == prior["sha"]["run.py"]
    uuid = os.getenv("CUDA_VISIBLE_DEVICES", "")
    assert uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    env = dict(gpu_uuid=uuid, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               cuda=torch.version.cuda, transformers=transformers.__version__, model=prior["model"],
               revision=prior["revision"], weights=prior["weights"], labels_sha=prior["labels_sha"],
               freeze_sha=old.digest(HERE/"freeze.json"), precision="FP32", tf32=False)
    signature = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    cache = Path(os.getenv("SUPERPIXEL_SEG_CACHE", HERE/"runtime"/"segmentation")) / signature
    cache.mkdir(exist_ok=True, parents=True)
    proc = transformers.AutoImageProcessor.from_pretrained(old.MODEL, local_files_only=True)
    model = transformers.AutoModelForSemanticSegmentation.from_pretrained(old.MODEL, local_files_only=True).eval().float().cuda()
    masks = loadmat(old.LABELS)["labels40"]
    assert masks.shape == (480,640,1449)
    frames = old.read(HERE/"frames.csv")
    assert len(frames) == len({r["scene"] for r in frames}) == len({r["key"] for r in frames}) == 215
    if smoke:
        frames = frames[:2]
    rows, hits, new = [], 0, 0
    with ZipFile(old.RGBZIP) as archive, torch.inference_mode():
        for i, r in enumerate(frames, 1):
            key = r["key"]
            checkpoint = cache / (key + ".json")
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                assert saved["signature"] == signature and [s["policy"] for s in saved["rows"]] == list(POLICIES)
                assert all(s["key"] == key and s["scene"] == r["scene"] for s in saved["rows"])
                hits += len(POLICIES)
                rows.extend(saved["rows"])
                continue
            rgb = old.rgb_from(archive, r["frame"])
            idx = int(key.split("_")[1])
            assert Path(r["frame"]).stem == key and 0 <= idx < masks.shape[-1]
            # The 0-based archive serial is one less than the MATLAB image ID.
            gt = masks[:,:,idx]
            assert rgb.shape[:2] == gt.shape == (480,640) and gt.min() >= 0 and gt.max() <= 40
            views, _, _ = render(rgb, key)
            valid = gt > 0
            subset = np.isin(gt, list(old.MAP))
            ref = old.edge(gt, valid)
            tol = max(1, int(np.floor(.005 * min(gt.shape) + .5)))
            near = distance_transform_edt(~ref) <= tol if ref.any() else ref
            room_rows = []
            for policy in POLICIES:
                view = views[policy]
                x = proc(images=Image.fromarray(view), return_tensors="pt").pixel_values
                logits = model(pixel_values=x.cuda()).logits
                probs = interpolate(logits, size=gt.shape, mode="bilinear", align_corners=False)[0].softmax(0)
                pred = probs.argmax(0).cpu().numpy()
                stats = evaluate(pred, gt, ref, near, valid, subset, tol)
                if not ref.any():
                    stats["bf1"] = ""
                room_rows.append(dict(key=key, scene=r["scene"], cohort=r["cohort"], policy=policy,
                                      matlab_id=idx+1, gt_sha=old.digest_data(gt), tol_px=tol,
                                      rgb_sha256=old.digest_data(view), input_sha=old.digest_data(x.numpy()),
                                      pred_sha=old.digest_data(pred), **stats))
            tmp = checkpoint.with_suffix(".tmp")
            old.save(tmp, dict(signature=signature, rows=room_rows))
            tmp.replace(checkpoint)
            rows.extend(room_rows)
            new += len(POLICIES)
            if i % 25 == 0:
                print(f"Segmentation {i}/{len(frames)} rooms", flush=True)
    assert len(rows) == hits + new == len(frames) * len(POLICIES)
    prefix = "smoke_" if smoke else ""
    old.write(HERE/(prefix+"per_frame_seg.csv"), rows)
    old.save(HERE/(prefix+"runtime_seg.json"), dict(**env, rooms=len(frames), new_forwards=new, resume_hits=hits,
             seconds=time.perf_counter()-start, peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20, cache=str(cache)))
    if not smoke:
        summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    for flag in ("smoke", "full", "analyze"):
        stage.add_argument("--"+flag, action="store_true")
    opts = parser.parse_args()
    if opts.analyze:
        summarize()
    else:
        score(opts.smoke)
