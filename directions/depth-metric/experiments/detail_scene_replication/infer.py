"""Full-frame metric depth under a frozen pair of matched detail edits."""
import argparse
import csv
import importlib.util
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[3] / "P3/depth_detail_accuracy"
SPEC = importlib.util.spec_from_file_location("prior_detail", PREVIOUS / "run.py")
prior = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prior)
VIEWS = ("O", "coherent_soft", "incoherent_soft")
CACHE = Path(os.getenv("DEPTH_DETAIL_REPLICATION_CACHE", "/home/data/users/shenc/tta_depth_detail_scene_replication_v1"))


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_inputs(rgb, views, dose):
    masks, hashes, histograms = [], {}, []
    for view in VIEWS[1:]:
        difference = views[view].astype(np.int16) - rgb
        scalar = difference[:, :, 0]
        assert np.array_equal(scalar, difference[:, :, 1]) and np.array_equal(scalar, difference[:, :, 2])
        mask = scalar != 0
        assert mask.sum() == dose["pixels_per_arm"] > 0 and np.max(np.abs(scalar)) <= 12
        assert abs(np.sqrt(np.mean(scalar.astype(np.float64) ** 2)) - dose["rms"]) < 1e-10
        masks.append(mask)
        histograms.append(np.bincount(scalar.ravel() + 12, minlength=25))
        hashes[view + "_mask_sha"] = prior.tensor_sha(mask)
    assert not np.any(masks[0] & masks[1]) and np.array_equal(histograms[0], histograms[1])
    assert dose["incoherent_mean"] < dose["coherent_mean"]
    return hashes


def predict_or_resume(path, tensor, input_hash, shape, model, interpolate):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            arr = saved["depth"]
            assert str(saved["input_sha"]) == input_hash and str(saved["pred_sha"]) == prior.tensor_sha(arr)
        source = "resume"
    else:
        pred = model(pixel_values=tensor).predicted_depth
        arr = interpolate(pred[:, None], size=shape, mode="bicubic", align_corners=False)[0, 0].numpy()
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            tmp = Path(file.name)
            np.savez(file, depth=arr, input_sha=input_hash, pred_sha=prior.tensor_sha(arr))
        tmp.replace(path)
        source = "inference"
    assert arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all()
    return arr, source


def run(limit):
    import torch
    import transformers
    from torch.nn.functional import interpolate

    start = perf_counter()
    torch.set_num_threads(8)
    freeze_path = HERE / "freeze.json"
    lock = json.loads(freeze_path.read_text(encoding="utf8"))
    for name, digest in lock["files"].items():
        assert prior.sha(HERE / name) == digest, name
    data = prior.DATA
    model_dir = data / "model"
    archive_path = data / "nyu-depth-png.zip"
    assert prior.sha(archive_path) == lock["archive_sha"]
    assert all(prior.sha(model_dir / k) == v for k, v in lock["weights"].items())
    old = json.loads((PREVIOUS / "runtime.json").read_text(encoding="utf8"))
    assert old["torch"] == torch.__version__ and old["transformers"] == transformers.__version__
    assert old["device"] == "Asus CPU FP32"
    processor = transformers.AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(model_dir, local_files_only=True).eval().float().cpu()
    signature = prior.sha(freeze_path)
    cache = CACHE / signature
    cache.mkdir(parents=True, exist_ok=True)
    frames = prior.read(HERE / "frames.csv")
    assert len(frames) == len({r["scene"] for r in frames}) == len({r["key"] for r in frames})
    prefix = "smoke_" if limit else ""
    if limit:
        frames = frames[:limit]
    rows, audits, doses = [], [], []
    with ZipFile(archive_path) as archive, torch.inference_mode():
        for i, frame in enumerate(frames, start=1):
            key = frame["key"]
            with Image.open(BytesIO(archive.read(frame["frame"]))) as im:
                rgb = np.array(im.convert("RGB"))
            with Image.open(BytesIO(archive.read(frame["truth"]))) as im:
                gt = np.array(im, dtype=np.float64) / 1000.
            assert gt.shape == rgb.shape[:2] == (480, 640)
            valid = (gt > 0) & (gt <= 10)
            valid_hash = prior.tensor_sha(valid)
            views, dose = prior.render(rgb)
            doses.append(dict(key=key, **dose, **check_inputs(rgb, views, dose)))
            predictions = {}
            original_tensor = None
            for view in VIEWS:
                tensor = processor(images=Image.fromarray(views[view]), return_tensors="pt").pixel_values
                assert tensor.device.type == "cpu" and tensor.dtype == torch.float32 and tensor.shape[:2] == (1, 3)
                input_hash = prior.tensor_sha(tensor.numpy())
                if view == "O":
                    original_tensor = tensor
                delivered_rms = float(np.sqrt(np.mean(np.square(
                    tensor.numpy().astype(np.float64) - original_tensor.numpy()))))
                elapsed = perf_counter()
                arr, source = predict_or_resume(cache / f"{key}_{view}.npz", tensor, input_hash, gt.shape, model, interpolate)
                audits.append(dict(key=key, scene=frame["scene"], view=view, input_sha=input_hash,
                                   input_shape="x".join(map(str, tensor.shape)), pred_sha=prior.tensor_sha(arr),
                                   processor_delta_rms=delivered_rms, source=source, seconds=perf_counter()-elapsed))
                predictions[view] = arr.astype(np.float64)
            assert len({a["input_sha"] for a in audits[-3:]}) == 3
            original = predictions["O"]
            policies = {"O": original}
            for view in VIEWS[1:]:
                policies[view] = (original + predictions[view]) * 0.5
                policies[view.replace("_soft", "_single")] = predictions[view]
            for policy, depth in policies.items():
                stats = prior.scores(gt, depth, valid)
                rows.append(dict(key=key, scene=frame["scene"], policy=policy, mask_sha256=valid_hash, **stats))
            if i == 2 or i % 20 == 0:
                print(f"Verified {i}/{len(frames)} rooms", flush=True)
    assert len(audits) == len(frames)*3 and len(rows) == len(frames)*5
    write_rows(HERE / (prefix+"per_frame.csv"), rows)
    write_rows(HERE / (prefix+"audit.csv"), audits)
    write_rows(HERE / (prefix+"dose.csv"), doses)
    info = dict(device="Asus CPU FP32", torch=torch.__version__, transformers=transformers.__version__,
                rooms=len(frames), new_forwards=sum(a["source"] == "inference" for a in audits),
                resume_hits=sum(a["source"] == "resume" for a in audits), cache=str(cache), freeze_sha=signature,
                seconds=perf_counter()-start)
    (HERE / (prefix+"runtime.json")).write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, choices=[2], help="Two-room smoke pass")
    run(parser.parse_args().limit)
