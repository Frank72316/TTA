"""Evaluate the frozen single-view depth and class-boundary policies on Asus."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import scipy
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
import skimage
import torch
from torch.nn.functional import interpolate
import transformers

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "superpixel_detail_filter"
ROOT = HERE.parents[3]
from views import render
sys.path.insert(0, str(ROOT))
from P3.depth_bias_regions.measure import zones
from spatial_tta.cue_selectivity.seg import run as semantic

LOCATIONS = ("true_rim", "true_core", "shift_rim", "shift_core")
POLICIES = ("O", *(loc + "_" + op for loc in LOCATIONS for op in ("soft", "sharp")))


def depth_evaluator(gt):
    valid = (gt > 0) & (gt <= 10)
    band = zones(gt, valid)["boundary"]
    truth = gt[valid]
    assert len(truth) and np.all(~band | valid)
    valid_sha = semantic.digest_data(valid)
    def evaluate(output):
        pred = interpolate(output.predicted_depth[:, None], gt.shape, mode="bicubic",
                           align_corners=False)[0, 0].cpu().numpy()
        assert pred.dtype == np.float32 and np.isfinite(pred).all()
        depth = pred[valid].astype(np.float64)
        err = depth - truth
        absolute = np.abs(err)
        a, s, r = float(absolute.sum()), float(np.square(err).sum()), float((absolute / truth).sum())
        hits = int(((depth > truth / 1.25) & (depth < 1.25 * truth)).sum())
        n, nb = len(err), int(band.sum())
        jump = float(absolute[band[valid]].sum())
        return pred, dict(n=n, mae_mm=1000*a/n, rmse_mm=1000*np.sqrt(s/n), absrel=r/n, delta1=hits/n,
                          sum_abs_m=a, sum_sq_m2=s, sum_absrel=r, delta1_count=hits, valid_sha=valid_sha,
                          n_jump_band=nb, jump_sum_abs_m=jump, jump_mae_mm=1000*jump/nb if nb else "")
    return band, evaluate


def segmentation_evaluator(gt):
    valid = gt > 0
    edges = semantic.edge(gt, valid)
    near = (distance_transform_edt(~edges) <= 2) if edges.any() else edges
    subset = np.isin(gt, list(semantic.MAP))
    safe_subset = subset.copy()
    if not subset.any():
        safe_subset.flat[0] = True
    gt_sha = semantic.digest_data(gt)
    def evaluate(output):
        probs = interpolate(output.logits, gt.shape, mode="bilinear", align_corners=False)[0].softmax(0)
        pred = probs.argmax(0).cpu().numpy()
        stats = semantic.evaluate(pred, gt, edges, near, valid, safe_subset, 2)
        if not subset.any():
            stats.update(mapped_acc="", mapped_correct=0, mapped_valid=0)
        if not edges.any():
            stats["bf1"] = ""
        return pred, dict(gt_sha=gt_sha, tol_px=2, **stats)
    return near & valid, evaluate


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, default=lambda v: v.item()).encode()


def save_checkpoint(path, payload):
    signature = hashlib.sha256(json_bytes(payload)).hexdigest()
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp.write(json_bytes(dict(payload=payload, checksum=signature)))
    Path(tmp.name).replace(path)


def check_baseline(row, reference, task):
    for col in ("scene", "cohort", "input_sha", "pred_sha"):
        assert row[col] == reference[col], (row["key"], col)
    assert row["rgb_sha"] == reference["rgb_sha256"]
    columns = ("mae_mm", "n") if task == "depth" else ("gt_edge", "matched_gt", "matched_pred", "pred_edge")
    for col in columns:
        assert np.isclose(float(row[col]), float(reference[col]), rtol=0, atol=1e-9), (row["key"], col)


def run(task, smoke):
    start = perf_counter()
    uuid = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one GPU UUID")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    lock = json.loads((HERE / "freeze.json").read_bytes())
    for name, expected in lock["files"].items():
        assert semantic.digest(HERE / name) == expected, name
    data = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))
    archive = data / "nyu-depth-png.zip"
    assert semantic.digest(archive) == lock["archive_sha"]
    depth_task = task == "depth"
    model_path = data / "model" if depth_task else semantic.MODEL
    prefix = "" if depth_task else "seg_"
    for name, expected in lock[prefix + "weights"].items():
        assert semantic.digest(model_path / name) == expected, name
    labels = None
    if not depth_task:
        assert semantic.digest(semantic.LABELS) == lock["labels_sha"]
        labels = loadmat(semantic.LABELS)["labels40"]
        assert labels.shape == (480, 640, 1449)
    prior_file = "per_frame.csv" if depth_task else "per_frame_seg.csv"
    baseline = {r["key"]: r for r in semantic.read(PRIOR / prior_file) if r["policy"] == "O"}
    frames = semantic.read(HERE / "frames.csv")
    assert len(frames) == len(baseline) == len({r["scene"] for r in frames}) == 215
    assert set(baseline) == {r["key"] for r in frames}
    assert Counter(r["cohort"] for r in frames) == {"old84": 84, "new131": 131}
    if smoke:
        frames = frames[:2]
    env = dict(task=task, freeze_sha=semantic.digest(HERE/"freeze.json"), model=lock[prefix+"model"],
               revision=lock[prefix+"revision"], gpu_uuid=uuid, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               transformers=transformers.__version__, numpy=np.__version__, cv2=cv2.__version__,
               skimage=skimage.__version__, scipy=scipy.__version__, python=platform.python_version(),
               precision="FP32", tf32=False)
    cache_key = hashlib.sha256(json_bytes(env)).hexdigest()
    cache = Path(os.getenv("RIM_CORE_CACHE", HERE / "runtime" / "predictions")) / cache_key
    cache.mkdir(exist_ok=True, parents=True)
    processor = transformers.AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    cls = transformers.AutoModelForDepthEstimation if depth_task else transformers.AutoModelForSemanticSegmentation
    model = cls.from_pretrained(model_path, local_files_only=True).eval().float().cuda()
    all_rows, all_dose = [], []
    hits = 0
    with ZipFile(archive) as z, torch.inference_mode():
        for i, frame in enumerate(frames, 1):
            key = frame["key"]
            file = cache / (key + ".json")
            ident = {k: frame[k] for k in ("key", "scene", "cohort")}
            if file.exists():
                saved = json.loads(file.read_bytes())
                payload = saved["payload"]
                assert hashlib.sha256(json_bytes(payload)).hexdigest() == saved["checksum"]
                assert payload["signature"] == cache_key
                rows, dose = payload["rows"], payload["dose"]
                hits += len(rows)
            else:
                rgb = semantic.rgb_from(z, frame["frame"])
                assert rgb.shape == (480, 640, 3)
                views, diagnostics, masks = render(rgb, key)
                assert set(views) == set(POLICIES) and set(masks) == set(LOCATIONS)
                if depth_task:
                    with Image.open(io.BytesIO(z.read(frame["truth"]))) as image:
                        gt = np.array(image, dtype=np.float64)/1000.
                    band, evaluate = depth_evaluator(gt)
                else:
                    index = int(key.split("_")[1])
                    assert Path(frame["frame"]).stem == key and 0 <= index < labels.shape[-1]
                    gt = labels[:, :, index]
                    assert gt.min() >= 0 and gt.max() <= 40
                    band, evaluate = segmentation_evaluator(gt)
                assert gt.shape == rgb.shape[:2]
                rows = []
                dose = dict(**ident, **diagnostics)
                dose["gt_band_n"] = int(band.sum())
                for loc in LOCATIONS:
                    mask = masks[loc]
                    n = int(mask.sum())
                    dose[loc+"_mask_sha"] = semantic.digest_data(mask)
                    dose[loc+"_edited_n"] = n
                    dose[loc+"_gt_band_n"] = int((mask & band).sum())
                    dose[loc+"_gt_band_fraction"] = dose[loc+"_gt_band_n"]/n if n else ""
                for policy in POLICIES:
                    view = views[policy]
                    x = processor(images=Image.fromarray(view), return_tensors="pt").pixel_values
                    values = x.numpy()
                    assert x.dtype == torch.float32
                    if policy == "O":
                        original = values.copy()
                    rms = float(np.sqrt(np.square(values.astype(np.float64) - original).mean()))
                    pred, metrics = evaluate(model(pixel_values=x.cuda()))
                    rgb_sha = semantic.digest_data(view)
                    rows.append(dict(**ident, policy=policy, rgb_sha=rgb_sha, input_sha=semantic.digest_data(values),
                                     pred_sha=semantic.digest_data(pred), processor_delta_rms=rms, **metrics))
                check_baseline(rows[0], baseline[key], task)
                save_checkpoint(file, dict(signature=cache_key, rows=rows, dose=dose))
            assert [r["policy"] for r in rows] == list(POLICIES)
            assert all(all(r[k] == v for k, v in ident.items()) for r in [*rows, dose])
            check_baseline(rows[0], baseline[key], task)
            all_rows.extend(rows)
            all_dose.append(dose)
            if i % 25 == 0:
                print(f"{task}: {i}/{len(frames)}", flush=True)
    out = "smoke_" if smoke else ""
    semantic.write(HERE/f"{out}per_{task}.csv", all_rows)
    semantic.write(HERE/f"{out}dose_{task}.csv", all_dose)
    info = dict(**env, rooms=len(frames), unique_views=len(all_rows), resume_hits=hits,
                new_forwards=len(all_rows)-hits, baseline_reproduced=len(frames),
                seconds=perf_counter()-start, cache=str(cache), peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20)
    semantic.save(HERE/f"{out}run_{task}.json", info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("depth", "seg"))
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run(args.task, args.smoke)
