"""Frozen DA-V2 metric-depth evaluation of RGB-only superpixel detail edits."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import scipy
import skimage
import torch
import transformers
from PIL import Image
from torch.nn.functional import interpolate

from views import render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from P3.depth_bias_regions.measure import zones

SOFT = ("slic_low", "shifted_low", "grid_low", "pixel_low", "slic_high")
POLICIES = ("O", *SOFT, "slic_sharp", "shifted_sharp")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def estimate(path, x, input_hash, shape, model):
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            pred = cache["depth"]
            assert str(cache["input_sha"]) == input_hash and str(cache["output_sha"]) == array_sha(pred)
        source = "resume"
    else:
        output = model(pixel_values=x.to("cuda:0")).predicted_depth
        pred = interpolate(output[:, None], size=shape, mode="bicubic",
                           align_corners=False)[0, 0].cpu().numpy()
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            np.savez(tmp, depth=pred, input_sha=input_hash, output_sha=array_sha(pred))
        Path(tmp.name).replace(path)
        source = "inference"
    assert pred.shape == shape and pred.dtype == np.float32 and np.isfinite(pred).all()
    return pred, source


def metrics(pred, gt, valid, band):
    truth = gt[valid]
    depth = pred[valid].astype(np.float64)
    err = depth - truth
    absolute = np.abs(err)
    n = len(err)
    sum_abs = absolute.sum()
    sum_sq = np.square(err).sum()
    sum_rel = (absolute / truth).sum()
    hits = int(np.count_nonzero((depth > truth / 1.25) & (depth < 1.25 * truth)))
    return dict(n=n, mae_mm=1000 * sum_abs / n, rmse_mm=1000 * np.sqrt(sum_sq / n),
                absrel=sum_rel / n, delta1=hits / n, sum_abs_m=sum_abs, sum_sq_m2=sum_sq,
                sum_absrel=sum_rel, delta1_count=hits, n_jump_band=int(band.sum()),
                jump_sum_abs_m=absolute[band[valid]].sum())


def mask_audit(rgb, views, masks, band, dose):
    assert set(views) == set(POLICIES) and set(masks) >= set(SOFT)
    assert np.array_equal(views["O"], rgb)
    for policy in SOFT:
        mask = masks[policy]
        assert mask.shape == band.shape and mask.dtype == bool
        changed = np.any(views[policy] != rgb, axis=2)
        assert not np.any(changed & ~mask) and mask.any() and changed.any()
        dose[f"{policy}_selected_n"] = int(mask.sum())
        dose[f"{policy}_edited_n"] = int(changed.sum())
        dose[f"{policy}_jump_n"] = int((mask & band).sum())
        dose[f"{policy}_jump_fraction"] = dose[f"{policy}_jump_n"] / mask.sum()
        dose[f"{policy}_mask_sha"] = array_sha(mask)
    return dose


def run(smoke):
    started = perf_counter()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or torch.cuda.device_count() != 1:
        raise RuntimeError("Bind exactly one available GPU by UUID via CUDA_VISIBLE_DEVICES")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    freeze = json.loads((HERE / "freeze.json").read_text(encoding="utf8"))
    for name, sha in freeze["files"].items():
        assert file_sha(HERE / name) == sha, name
    frozen_prior = json.loads((ROOT / "P3/depth_detail_accuracy/freeze.json").read_text(encoding="utf8"))
    data = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))
    archive = data / "nyu-depth-png.zip"
    model_path = data / "model"
    assert file_sha(archive) == frozen_prior["archive_sha"]
    for name, sha in frozen_prior["weights"].items():
        assert file_sha(model_path / name) == sha, name
    freeze_sha = file_sha(HERE / "freeze.json")
    env = dict(gpu_uuid=uuid, gpu=torch.cuda.get_device_name(), python=platform.python_version(),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), torch=torch.__version__,
               transformers=transformers.__version__, numpy=np.__version__, cv2=cv2.__version__,
               skimage=skimage.__version__, scipy=scipy.__version__, precision="FP32", tf32=False,
               revision=frozen_prior["revision"], freeze_sha=freeze_sha)
    signature = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    cache = Path(os.getenv("SUPERPIXEL_CACHE", HERE / "runtime" / "predictions")) / signature
    cache.mkdir(parents=True, exist_ok=True)
    processor = transformers.AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(model_path, local_files_only=True).eval().float().to("cuda:0")
    with (HERE / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        frames = list(csv.DictReader(f))
    assert len(frames) == len({r["scene"] for r in frames}) == len({r["key"] for r in frames}) == 215
    assert Counter(r["cohort"] for r in frames) == {"new131": 131, "old84": 84}
    if smoke:
        frames = frames[:2]
    doses, scores = [], []
    sources = Counter()
    with ZipFile(archive) as z, torch.inference_mode():
        for index, row in enumerate(frames):
            key = row["key"]
            with Image.open(io.BytesIO(z.read(row["frame"]))) as im:
                rgb = np.array(im.convert("RGB"))
            views, diagnostics, masks = render(rgb, key)
            with Image.open(io.BytesIO(z.read(row["truth"]))) as im:
                gt = np.asarray(im, dtype=np.float64) / 1000
            assert gt.shape == rgb.shape[:2] == (480, 640)
            valid = (gt > 0) & (gt <= 10)
            band = zones(gt, valid)["boundary"]
            assert valid.any() and np.all(~band | valid)
            identity = {k: row[k] for k in ("key", "scene", "cohort")}
            dose = dict(**identity, **diagnostics, band_n=int(band.sum()), gt_valid_n=int(valid.sum()))
            doses.append(mask_audit(rgb, views, masks, band, dose))
            if index == 0 and smoke:
                preview = HERE / "runtime" / "smoke_inputs" / key
                preview.mkdir(parents=True, exist_ok=True)
                for name, view in views.items():
                    Image.fromarray(view).save(preview / f"{name}.png")
                for name in SOFT:
                    Image.fromarray(masks[name].astype(np.uint8) * 255).save(preview / f"{name}_mask.png")
            for policy in POLICIES:
                view = views[policy]
                assert view.dtype == np.uint8 and view.shape == rgb.shape
                x = processor(images=Image.fromarray(view), return_tensors="pt").pixel_values
                assert x.dtype == torch.float32 and x.shape[:2] == (1, 3)
                x_np = x.numpy()
                if policy == "O":
                    base = x_np.copy()
                input_sha = array_sha(x_np)
                rms = np.sqrt(np.mean(np.square(x_np.astype(np.float64) - base)))
                pred, source = estimate(cache / f"{key}_{policy}.npz", x, input_sha, gt.shape, model)
                sources[source] += 1
                scores.append(dict(**identity, policy=policy, **metrics(pred, gt, valid, band),
                                   valid_sha=array_sha(valid), rgb_sha256=array_sha(view), input_sha=input_sha,
                                   pred_sha=array_sha(pred), processor_delta_rms=rms, source=source))
            if (index+1) % 20 == 0:
                print(f"{index+1}/{len(frames)} rooms", flush=True)
    assert len(scores) == len(frames)*len(POLICIES)
    prefix = "smoke_" if smoke else ""
    write_csv(HERE / f"{prefix}per_frame.csv", scores)
    write_csv(HERE / f"{prefix}dose.csv", doses)
    run_info = dict(**env, rooms=len(frames), unique_views=len(scores), new_forwards=sources["inference"],
                    resume_hits=sources["resume"], seconds=perf_counter()-started, cache=str(cache),
                    peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20)
    phase = "smoke" if smoke else "full"
    (HERE / f"run_{phase}.json").write_text(json.dumps(run_info, indent=2)+"\n", encoding="utf8")
    print(json.dumps(run_info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--full", action="store_true")
    run(parser.parse_args().smoke)
