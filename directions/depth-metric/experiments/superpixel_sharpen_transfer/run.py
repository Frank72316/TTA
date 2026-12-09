"""Score nine fixed single-view policies, verifying the dose at the model input."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import scipy
import skimage
import torch
from torch.nn.functional import interpolate
import transformers

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "superpixel_rim_core"
sys.path.append(str(OLD))
from views import LOCATIONS, render


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf8")


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def tensor_rms(x, original64):
    return float(np.sqrt(np.square(x.astype(np.float64) - original64).mean()))


def make_inputs(rgb, key, processor):
    views, dose, _ = render(rgb, key)
    def preprocess(im):
        x = processor(images=Image.fromarray(im), return_tensors="np").pixel_values
        assert x.dtype == np.float32 and np.isfinite(x).all() and x.shape[:2] == (1, 3)
        return np.ascontiguousarray(x)
    original = preprocess(rgb)
    original64 = original.astype(np.float64)
    raw = {loc: preprocess(views[loc + "_sharp"]) for loc in LOCATIONS}
    norms = {loc: tensor_rms(x, original64) for loc, x in raw.items()}
    target = min(norms.values())
    # Each tuple describes the spatial RGB edit and the actual delivered tensor.
    yield "O", original, sha(rgb), 0., 0., 0., 0., 0
    for loc, x in raw.items():
        before = norms[loc]
        rgb_hash = sha(views[loc + "_sharp"])
        yield loc + "_raw", x, rgb_hash, before, before, target, 1., dose["pixels_per_arm"]
        if target == 0:
            matched, gain = original, 0.
        elif target == before:
            matched, gain = x, 1.
        else:
            gain = target / before
            matched = (original64 + gain * (x.astype(np.float64) - original64)).astype(np.float32)
        actual = tensor_rms(matched, original64)
        assert np.isclose(actual, target, atol=1e-7, rtol=1e-6), (key, loc, actual, target)
        yield loc + "_matched", matched, rgb_hash, before, actual, target, gain, dose["pixels_per_arm"]


def score(model, x, shape, valid, truth):
    y = model(pixel_values=torch.from_numpy(x).cuda()).predicted_depth
    pred = interpolate(y[:, None], shape, mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
    assert pred.dtype == np.float32 and np.isfinite(pred).all()
    error = pred[valid].astype(np.float64) - truth
    absolute = np.abs(error)
    a, s, r = float(absolute.sum()), float(np.square(error).sum()), float((absolute / truth).sum())
    n = len(error)
    return dict(n=n, abs_sum_m=a, sq_sum_m2=s, absrel_sum=r, mae_mm=1000*a/n,
                rmse_mm=1000*np.sqrt(s/n), absrel=r/n, pred_sha=sha(pred))


def measure_frame(frame, adapter, processor, model):
    rgb, gt, valid = adapter.load_frame(frame)
    assert rgb.dtype == np.uint8 and rgb.shape[:2] == gt.shape == valid.shape and valid.dtype == bool
    truth = gt[valid].astype(np.float64)
    assert truth.size and np.all((truth > 0) & (truth <= 10))
    data = dict(key=frame["key"], scene=frame["scene"], cluster=frame.get("cluster") or frame["scene"],
                gt_sha=sha(gt), mask_sha=sha(valid))
    scores, rows = {}, []
    for policy, x, rgb_hash, raw_dose, actual, target, gain, pixels in make_inputs(rgb, frame["key"], processor):
        input_sha = sha(x)
        hit = input_sha in scores
        if not hit:
            scores[input_sha] = score(model, x, gt.shape, valid, truth)
        rows.append(dict(**data, policy=policy, rgb_sha=rgb_hash, input_sha=input_sha,
                         input_height=x.shape[2], input_width=x.shape[3], raw_rms=raw_dose,
                         actual_rms=actual, target_rms=target, gain=gain, edited_rgb_pixels=pixels,
                         tensor_reuse=int(hit), **scores[input_sha]))
    assert len(rows) == 9 and len(scores) <= 8
    return rows


def run(args):
    start = perf_counter()
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    lock = json.loads((OLD / "freeze.json").read_bytes())
    model_path = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "model"
    for name, expected in lock["weights"].items():
        assert file_sha(model_path / name) == expected, name
    adapter = importlib.import_module("dataset" if args.dataset == "ibims" else "nyu_bridge_data")
    frames = read_csv(args.manifest)
    assert frames and len({f["key"] for f in frames}) == len(frames)
    if args.smoke:
        frames = frames[:2]
    deps = [HERE/"protocol.md", HERE/"run.py", Path(adapter.__file__), OLD/"views.py",
            HERE.parent/"superpixel_detail_filter/views.py"]
    if (HERE/"freeze.json").exists():
        deps.append(HERE/"freeze.json")
    env = dict(dataset=args.dataset, manifest_sha=file_sha(args.manifest), revision=lock["revision"],
               model=lock["model"], weights=lock["weights"], gpu_uuid=uuid, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               transformers=transformers.__version__, numpy=np.__version__, python=platform.python_version(),
               scipy=scipy.__version__, skimage=skimage.__version__, cv2=cv2.__version__,
               precision="FP32", tf32=False, files={os.path.relpath(p, HERE): file_sha(p) for p in deps})
    signature = hashlib.sha256(encode(env)).hexdigest()
    cache = HERE/"runtime"/args.dataset/signature
    cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    processor = transformers.AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(model_path, local_files_only=True).eval().float().cuda()
    rows, hits, new, local_hits = [], 0, 0, 0
    with torch.inference_mode():
        for i, frame in enumerate(frames, 1):
            key = frame["key"]
            path = cache/(hashlib.sha256(key.encode()).hexdigest() + ".json")
            if path.exists():
                saved = json.loads(path.read_bytes())
                block = saved["rows"]
                assert saved["checksum"] == hashlib.sha256(encode(block)).hexdigest()
                hits += len(block)
            else:
                block = measure_frame(frame, adapter, processor, model)
                reused = sum(r["tensor_reuse"] for r in block)
                new += len(block) - reused
                local_hits += reused
                atomic_write(path, encode(dict(rows=block, checksum=hashlib.sha256(encode(block)).hexdigest())))
            assert len(block) == 9 and all(r["key"] == key and r["scene"] == frame["scene"] for r in block)
            rows.extend(block)
            if i % 25 == 0:
                print(f"{args.dataset}: {i}/{len(frames)}", flush=True)
    prefix = "smoke_" if args.smoke else ""
    with NamedTemporaryFile(mode="w", dir=args.out, encoding="utf8", newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(args.out/(prefix+"per_depth.csv"))
    assert hits+local_hits+new == len(rows)
    info = dict(**env, frames=len(frames), rows=len(rows), resume_hits=hits, duplicate_hits=local_hits,
                new_forwards=new, seconds=perf_counter()-start, peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                cache_signature=signature, unique_frame_inputs=sum(1-r["tensor_reuse"] for r in rows))
    atomic_write(args.out/(prefix+"run.json"), (json.dumps(info, indent=2)+"\n").encode())
    print(f"{args.dataset}: {len(rows)} rows, {new} forwards, {hits} resume, {local_hits} duplicate, {info['seconds']:.1f}s.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--dataset", choices=("ibims", "nyu"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--full", action="store_true")
    run(p.parse_args())
