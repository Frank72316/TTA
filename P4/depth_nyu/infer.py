"""Offline O/F/G inference for the frozen NYU metric-depth cohorts."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

from inputs import (DEFAULT_DATA, DEFAULT_MODEL, HERE, MANIFEST, SOURCE_PATH, freeze_manifests,
                    sha256, verify_inputs, verify_model)

VIEWS = ("original", "flip", "gamma")
NATIVE_SHAPE = (480, 640)
COMMON_SHAPE = (480, 588)
X_WINDOW = slice(26, 614)
MIN_DEPTH = 1e-6
GAMMA = 0.6
SMOKE_COUNT = 2


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def write_json(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(json_text(value))
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def model_spec(args, source, device, processor):
    spec = {
        "model": source["model"], "revision": source["revision"],
        "model_files": source["model_files"], "archive_sha256": source["archive_sha256"],
        "split_sha256": source["split_sha256"], "manifest_sha256": sha256(MANIFEST),
        "fingerprints": {p.name: sha256(p) for p in
                         (Path(__file__), HERE / "inputs.py", SOURCE_PATH, HERE / "protocol.md")},
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "pillow": PIL.__version__,
        "dependencies": {name: version(name) for name in ("safetensors", "huggingface-hub", "scipy")},
        "cuda": torch.version.cuda, "hip": torch.version.hip, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "processor": type(processor).__name__, "threads": args.threads,
        "model_dtype": "float32", "model_mode": "eval", "batch": 1, "tf32": False,
        "flip": "preprocessed tensor and native depth horizontal reversal",
        "gamma": GAMMA, "gamma_quantization": "round-to-nearest uint8 before processor",
        "native_shape": list(NATIVE_SHAPE), "common_window_xyxy": [26, 0, 614, 480],
        "minimum_finite_depth_m": MIN_DEPTH, "model_max_depth_m": 20,
    }
    return spec, hashlib.sha256(json_text(spec).encode("utf-8")).hexdigest()


def load_model(directory, device):
    processor = transformers.AutoImageProcessor.from_pretrained(
        directory, local_files_only=True, use_fast=False,
    )
    model = transformers.AutoModelForDepthEstimation.from_pretrained(
        directory, local_files_only=True,
    ).float().eval().to(device)
    if (type(processor).__name__ != "DPTImageProcessor"
            or model.config.depth_estimation_type != "metric" or model.config.max_depth != 20
            or model.training or next(model.parameters()).dtype != torch.float32):
        raise ValueError("Expected the pinned slow DPT processor and eval-mode FP32 metric indoor model")
    return processor, model


def gamma_rgb(rgb, power):
    if not power > 0:
        raise ValueError("Gamma must be positive")
    ramp = np.arange(256, dtype=np.float64) / 255
    lookup = np.rint(255 * np.power(ramp, power)).astype(np.uint8)
    return lookup[rgb]


def read_rgb(source, row):
    with PIL.Image.open(BytesIO(source.read(row["rgb_member"]))) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape != (*NATIVE_SHAPE, 3):
        raise ValueError(f'{row["frame"]}: RGB grid {rgb.shape} differs from {NATIVE_SHAPE}')
    return rgb


def read_truth(source, row):
    with PIL.Image.open(BytesIO(source.read(row["truth_member"]))) as image:
        millimeters = np.asarray(image)
    if (millimeters.shape != NATIVE_SHAPE or millimeters.dtype.kind not in "ui"
            or np.min(millimeters) < 0 or np.max(millimeters) > 65535):
        raise ValueError(f'{row["frame"]}: expected an integer millimeter map on the NYU grid')
    return np.ascontiguousarray(millimeters[:, X_WINDOW], dtype=np.float64) / 1000


def native_to_common(prediction, view):
    if prediction.shape != NATIVE_SHAPE or prediction.dtype != np.float32:
        raise ValueError("Expected native-grid float32 depths")
    aligned = prediction[:, ::-1] if view == "flip" else prediction
    return np.array(aligned[:, X_WINDOW], copy=True, order="C")


def constrain_depth(depth):
    finite = np.isfinite(depth)
    below = finite & (depth < MIN_DEPTH)
    audit = {"nonfinite": int((~finite).sum()), "below_minimum": int(below.sum()),
             "above_10_m": int((finite & (depth > 10)).sum())}
    depth[below] = MIN_DEPTH
    return audit


def check_geometry():
    x = np.broadcast_to(np.arange(NATIVE_SHAPE[1], dtype=np.float32), NATIVE_SHAPE)
    if (not np.array_equal(x, x[:, ::-1][:, ::-1])
            or not np.array_equal(native_to_common(x[:, ::-1], "flip"), native_to_common(x, "original"))
            or not np.array_equal(gamma_rgb(np.arange(256, dtype=np.uint8), 1), np.arange(256))):
        raise ValueError("Flip, common window or Gamma identity check failed")
    tail = np.array([-np.inf, np.nan, 0, -1, 2, 11, np.inf], dtype=np.float32)
    audit = constrain_depth(tail)
    if (audit != {"nonfinite": 3, "below_minimum": 2, "above_10_m": 1}
            or not np.all(tail[2:4] == np.float32(MIN_DEPTH))):
        raise ValueError("Depth clipping or nonfinite accounting check failed")


def pixel_values(processor, rgb):
    values = processor(images=PIL.Image.fromarray(rgb), return_tensors="pt")["pixel_values"]
    if values.dtype != torch.float32 or values.shape[:2] != (1, 3):
        raise ValueError(f"Unexpected processor output {values.dtype}, {tuple(values.shape)}")
    return values.contiguous()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def forward(model, tensor, device):
    with torch.inference_mode():
        native = model(pixel_values=tensor.to(device)).predicted_depth
        if native.dtype != torch.float32 or native.ndim != 3 or native.shape[0] != 1:
            raise ValueError(f"Unexpected model depth shape/type: {native.shape}, {native.dtype}")
        full = torch.nn.functional.interpolate(
            native[:, None], size=NATIVE_SHAPE, mode="bicubic", align_corners=False,
        )[0, 0].cpu().numpy()
    synchronize(device)
    return full, list(native.shape[-2:])


def rgb_statistics(rgb):
    rgb = rgb.astype(np.float64) / 255
    brightness = rgb @ np.array([0.2126, 0.7152, 0.0722])
    chroma = np.ptp(rgb, axis=-1)
    gradient_energy = sum(np.mean(np.diff(brightness, axis=axis) ** 2) for axis in (0, 1))
    return {"mean_luma": float(brightness.mean()), "mean_rgb_range": float(chroma.mean()),
            "gradient_energy": float(gradient_energy),
            "window_fraction": COMMON_SHAPE[1] / NATIVE_SHAPE[1]}


def predict_rgb(rgb, processor, model, device):
    predictions = {}
    stage = []
    for view in VIEWS:
        synchronize(device)
        t0 = perf_counter()
        if view == "original":
            tensor = original_tensor = pixel_values(processor, rgb)
            input_rgb = rgb
        elif view == "flip":
            tensor = original_tensor.flip(-1).contiguous()
            input_rgb = rgb[:, ::-1]
        else:
            input_rgb = gamma_rgb(rgb, GAMMA)
            tensor = pixel_values(processor, input_rgb)
        if tensor.shape != original_tensor.shape:
            raise ValueError(f"{view}: inconsistent processor grid")
        inference_start = perf_counter()
        native, model_shape = forward(model, tensor, device)
        prediction = native_to_common(native, view)
        clipping = constrain_depth(prediction)
        end = perf_counter()
        predictions[view] = prediction
        stage.append({
            "view": view, "forward_calls": 1, "model_to_native_ms": 1000 * (end - inference_start),
            "end_to_end_ms": 1000 * (end - t0), "input_height": int(tensor.shape[-2]),
            "input_width": int(tensor.shape[-1]), "model_height": model_shape[0],
            "model_width": model_shape[1], "input_sha256": array_hash(tensor.numpy()),
            "prediction_sha256": array_hash(prediction), **rgb_statistics(input_rgb), **clipping,
        })
    return predictions, stage


def synthetic_rgb():
    y, x = np.indices(NATIVE_SHAPE)
    return np.stack((x % 256, y % 256, (x // 2 + y // 4) % 256), axis=-1).astype(np.uint8)


def check_maps(reference, candidate):
    comparison = {}
    for view in VIEWS:
        a, b = reference[view], candidate[view]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{view}: nonfinite depth in acceptance frames")
        difference = np.asarray(abs(a - b), dtype=np.float64)
        comparison[view] = {"max_abs_m": float(difference.max()),
                            "mean_abs_m": float(difference.mean()),
                            "p99_abs_m": float(np.quantile(difference, .99)),
                            "exact_pixels": int(np.count_nonzero(difference == 0))}
    return comparison


def memory(device):
    info = {}
    if device.type == "cuda":
        info = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "device_memory_bytes": torch.cuda.get_device_properties(device).total_memory}
    return info


def latency_summary(view_rows):
    per_frame = {}
    for row in view_rows:
        per_frame.setdefault(row["frame"], {})[row["view"]] = row["end_to_end_ms"]
    timings = {
        "one_view": [x["original"] for x in per_frame.values()],
        "two_view_flip": [x["original"] + x["flip"] for x in per_frame.values()],
        "two_view_gamma": [x["original"] + x["gamma"] for x in per_frame.values()],
        "all_three": [sum(x.values()) for x in per_frame.values()],
    }
    return {key: {"median_ms": float(np.median(x)), "p90_ms": float(np.quantile(x, .9))}
            for key, x in timings.items()}


def smoke(args, processor, model, device, signature, spec, rows):
    check_geometry()
    warmup = synthetic_rgb()
    forward(model, pixel_values(processor, warmup), device)
    reference_model = model
    if device.type != "cpu":
        _, reference_model = load_model(args.model, torch.device("cpu"))
    reference_device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.command == "smoke":
        development = [r for r in rows if r["split"] == "dev"][:SMOKE_COUNT]
        with ZipFile(args.archive) as source:
            samples = [(r["frame"], read_rgb(source, r), read_truth(source, r))
                       for r in development]
    else:
        samples = [("synthetic", warmup, None)]

    audit = []
    timing = []
    for frame, rgb, truth in samples:
        predicted, view_rows = predict_rgb(rgb, processor, model, device)
        repeated, repeated_rows = predict_rgb(rgb, processor, model, device)
        repeat = check_maps(predicted, repeated)
        if any(a["input_sha256"] != b["input_sha256"]
               for a, b in zip(view_rows, repeated_rows, strict=True)):
            raise ValueError(f"{frame}: repeated input tensors diverged")
        if any(row["max_abs_m"] > 1e-5 for row in repeat.values()):
            raise ValueError(f"{frame}: repeat diverged above 1e-5 m")
        cpu_gpu = None
        if device.type == "cuda":
            cpu_predictions, _ = predict_rgb(rgb, processor, reference_model, reference_device)
            cpu_gpu = check_maps(predicted, cpu_predictions)
        valid = int(np.count_nonzero(np.isfinite(truth) & (truth > 0) & (truth <= 10))) if truth is not None else None
        audit.append({"frame": frame, "valid_truth_pixels": valid,
                      "same_device_repeat": repeat, "cpu_gpu_difference": cpu_gpu})
        timing.extend(dict(frame=frame, **r) for r in view_rows)
    stats = {
        "stage": args.command, "signature": signature, "environment": spec,
        "frames": audit, "timings": timing, "latencies": latency_summary(timing),
        "primary_device_forwards": 1 + 2 * len(VIEWS) * len(samples),
        "cpu_reference_forwards": len(VIEWS) * len(samples) if device.type == "cuda" else 0,
        **memory(device),
    }
    write_json(args.out / f"{args.command}.json", stats)
    print(json_text(stats), flush=True)


def require_smoke(out, signature, dev_frames):
    record = json.loads((out / "smoke.json").read_text(encoding="utf-8"))
    if (record["stage"] != "smoke" or record["signature"] != signature
            or [r["frame"] for r in record["frames"]] != dev_frames[:SMOKE_COUNT]):
        raise ValueError("Real locked development smoke is missing or uses a different environment")


def write_prediction(path, arrays, audit):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        np.savez(stream, **arrays, provenance=json_text(audit))
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_cached(path, identity):
    with np.load(path, allow_pickle=False) as cache:
        recorded = json.loads(str(cache["provenance"]))
        if any(recorded[k] != v for k, v in identity.items()):
            raise ValueError(f"{path}: cache identity differs from the locked experiment")
        if set(cache.files) != {*VIEWS, "truth", "provenance"}:
            raise ValueError(f"{path}: cache arrays differ from the expected schema")
        for key in (*VIEWS, "truth"):
            data = cache[key]
            dtype = np.float64 if key == "truth" else np.float32
            if (data.dtype != dtype or data.shape != COMMON_SHAPE
                    or array_hash(data) != recorded["array_hashes"][key]):
                raise ValueError(f"{path}: invalid cached array {key}")
    return recorded


def write_csv(path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run_split(args, processor, model, device, signature, spec, rows):
    require_smoke(args.out, signature, [r["frame"] for r in rows if r["split"] == "dev"])
    if args.split == "holdout":
        reviewed = json.loads(args.review_lock.read_text(encoding="utf-8"))
        dev_path = args.out / "dev_run.json"
        development = json.loads(dev_path.read_text(encoding="utf-8"))
        if (development["signature"] != signature or development["frames"] != 128
                or development["prediction_failures"]):
            raise ValueError("Holdout requires complete development inference with this signature")
        fit = json.loads(args.fit.read_text(encoding="utf-8"))
        if (fit.get("task"), fit.get("n_images"), fit.get("n_clusters")) != ("depth", 128, 95):
            raise ValueError("Holdout requires the frozen fit on the 128 development frames and 95 scenes")
        if reviewed != {"development_run_sha256": sha256(dev_path),
                        "manifest_sha256": sha256(MANIFEST), "inference_signature": signature,
                        "fit_sha256": sha256(args.fit)}:
            raise ValueError("Holdout lock does not match the development run, manifest, inference and fit")
    env = args.out / "environment.json"
    if env.exists():
        if json.loads(env.read_text(encoding="utf-8")) != spec:
            raise ValueError(f"{env}: freeze mismatch")
    else:
        write_json(env, spec)

    split_rows = [r for r in rows if r["split"] == args.split]
    started = perf_counter()
    calls, hits, warmup_calls, io_seconds = 0, 0, 0, 0
    prediction_files, view_rows, failures = [], [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with ZipFile(args.archive) as source:
        for position, row in enumerate(split_rows):
            frame = row["frame"]
            path = args.out / row["cache_file"]
            identity = {"signature": signature, "frame": frame, "split": args.split,
                        "rgb_member": row["rgb_member"], "truth_member": row["truth_member"]}
            if path.exists():
                t0 = perf_counter()
                audit = load_cached(path, identity)
                hits += len(VIEWS)
                io_seconds += perf_counter() - t0
            else:
                t0 = perf_counter()
                rgb = read_rgb(source, row)
                truth = read_truth(source, row)
                io_seconds += perf_counter() - t0
                if not warmup_calls:
                    forward(model, pixel_values(processor, synthetic_rgb()), device)
                    warmup_calls = 1
                predictions, timing = predict_rgb(rgb, processor, model, device)
                calls += len(VIEWS)
                arrays = dict(predictions, truth=truth)
                audit = dict(identity, array_hashes={k: array_hash(v) for k, v in arrays.items()},
                             rgb_sha256=array_hash(rgb), views=timing,
                             valid_truth=int(np.count_nonzero(np.isfinite(truth) & (truth > 0) & (truth <= 10))),
                             gt_zero=int(np.count_nonzero(truth == 0)),
                             gt_outside_range_or_nonfinite=int(np.count_nonzero(
                                 ~np.isfinite(truth) | (truth < 0) | (truth > 10))))
                t0 = perf_counter()
                write_prediction(path, arrays, audit)
                io_seconds += perf_counter() - t0
            prediction_files.append({"frame": frame, "scene": row["scene"], "split": row["split"],
                                     "cache_file": row["cache_file"], "npz_sha256": sha256(path),
                                     "bytes": path.stat().st_size, "valid_truth": audit["valid_truth"],
                                     "gt_zero": audit["gt_zero"],
                                     "gt_outside_range_or_nonfinite": audit["gt_outside_range_or_nonfinite"]})
            for previous in audit["views"]:
                view_rows.append(dict(frame=frame, **previous))
                if previous["nonfinite"]:
                    failures.append({"frame": frame, "view": previous["view"],
                                     "nonfinite": previous["nonfinite"]})
            if (position + 1) % 16 == 0 or position + 1 == len(split_rows):
                print(f"{args.split}: {position + 1}/{len(split_rows)} frames", flush=True)
    predictions_path = args.out / f"{args.split}_prediction_files.csv"
    audit_path = args.out / f"{args.split}_view_audit.csv"
    write_csv(predictions_path, prediction_files)
    write_csv(audit_path, view_rows)
    complete = args.out / f"{args.split}_run.json"
    stats = {"split": args.split, "signature": signature, "frames": len(split_rows),
             "logical_views": len(split_rows) * len(VIEWS),
             "new_forwards": calls, "cache_hit_views": hits, "warmup_forwards": warmup_calls,
             "wall_seconds": perf_counter() - started, "cache_and_image_io_seconds": io_seconds,
             "cache_bytes": sum(r["bytes"] for r in prediction_files),
             "prediction_files_sha256": sha256(predictions_path), "view_audit_sha256": sha256(audit_path),
             "prediction_failures": failures, "latencies": latency_summary(view_rows), **memory(device)}
    if args.review_lock is not None:
        stats["review_lock_sha256"] = sha256(args.review_lock)
    if failures:
        write_json(args.out / f"{args.split}_failure.json", stats)
        raise ValueError(f"{len(failures)} views produced nonfinite depths; scoring is blocked")
    if complete.exists():
        prior = json.loads(complete.read_text(encoding="utf-8"))
        stable = ("signature", "frames", "prediction_files_sha256", "view_audit_sha256",
                  "review_lock_sha256")
        if calls or any(prior.get(k) != stats.get(k) for k in stable):
            raise ValueError(f"{complete}: completed run changed; use an independent output directory")
        stats["completion_record_preserved"] = True
    else:
        write_json(complete, stats)
    print(json_text(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("geometry", "synthetic-smoke", "smoke", "infer"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_DATA / "nyu-depth-png.zip")
    parser.add_argument("--split-file", type=Path, default=DEFAULT_DATA / "splits.mat")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=HERE / "runtime" / "cache")
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--review-lock", type=Path)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    holdout = args.command == "infer" and args.split == "holdout"
    if holdout and not (args.review_lock and args.fit):
        parser.error("holdout inference requires both --review-lock and --fit")
    if not holdout and (args.review_lock is not None or args.fit is not None):
        parser.error("--review-lock and --fit are used only for holdout inference")

    global np, PIL, torch, transformers
    if args.packages:
        sys.path.append(str(args.packages.resolve()))
    import numpy as np
    if args.command == "geometry":
        check_geometry()
        print("NYU common window, double flip, Gamma identity and depth floor checks passed")
        return
    import torch
    import PIL
    import PIL.Image
    import transformers
    if transformers.__version__ != "4.46.0":
        raise RuntimeError(f"Expected Transformers 4.46.0, found {transformers.__version__}")

    if args.threads < 1:
        parser.error("--threads must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU is unavailable")
    if args.command == "synthetic-smoke":
        rows, _, source = freeze_manifests()
        verify_model(args.model, source)
    else:
        rows, source = verify_inputs(args.archive, args.split_file, args.model)
    processor, model = load_model(args.model, device)
    spec, signature = model_spec(args, source, device, processor)
    if args.command == "infer":
        run_split(args, processor, model, device, signature, spec, rows)
    else:
        smoke(args, processor, model, device, signature, spec, rows)


if __name__ == "__main__":
    main()
