"""SegFormer B5 O/F/G inference on the native ACDC grid."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import sys
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as nnf


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = HERE / "runtime" / "model"
MODEL_LOCK = HERE / "model.lock.json"
VIEWS = ("O", "F", "G")
SHORT_EDGES = (768, 640, 512)
CITYSCAPES_CLASSES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_identity(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    for name, expected in lock["files"].items():
        actual = file_sha256(model_dir / name)
        if actual != expected:
            raise ValueError(f"{name}: SHA-256 {actual} does not match {expected}")
    return lock


def download_model(model_dir, source="huggingface"):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    origin = lock if source == "huggingface" else lock["mirrors"][source]
    base = f"{origin['host']}/{origin['repository']}/resolve/{origin['revision']}"
    for name, expected in lock["files"].items():
        target = model_dir / name
        if target.is_file() and file_sha256(target) == expected:
            continue
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
        try:
            with urllib.request.urlopen(f"{base}/{name}", timeout=30) as source:
                with temporary.open("wb") as destination:
                    while block := source.read(1 << 20):
                        destination.write(block)
            actual = file_sha256(temporary)
            if actual != expected:
                raise ValueError(f"{name}: SHA-256 {actual} does not match {expected}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return model_identity(model_dir)


def processor_specification(model_dir):
    processor = json.loads((Path(model_dir) / "preprocessor_config.json").read_text(encoding="utf-8"))
    if not processor["do_normalize"] or processor["reduce_labels"] or processor["resample"] != 2:
        raise ValueError("Unexpected normalization, label reduction, or interpolation in processor")
    return {
        "image_mean": processor["image_mean"],
        "image_std": processor["image_std"],
        "rgb_scale": 255.0,
        "gamma": 0.6,
    }


def load_model(model_dir, device):
    from transformers import SegformerForSemanticSegmentation

    model_dir = Path(model_dir)
    model_identity(model_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=False, attn_implementation="eager"
    )
    labels = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
    if labels != CITYSCAPES_CLASSES:
        raise ValueError(f"Unexpected B5 train-ID mapping {labels}")
    return model.to(device=device, dtype=torch.float32).eval(), processor_specification(model_dir)


def preprocess_identity(short_edge, processor_spec):
    return {
        **processor_spec,
        "source_sha256": file_sha256(__file__),
        "short_edge": short_edge,
        "resize": "Pillow bilinear, preserve aspect ratio, positive half-up rounding",
        "views": list(VIEWS),
        "flip": "horizontal reversal of resized grid; reverse logits before native resize",
        "gamma_order": "after resize and RGB scaling, before channel normalization",
        "padding": "none; network whole frame",
        "alignment": "bilinear logits directly to native grid, align_corners=False, then softmax",
        "dtype": "float32",
        "tf32": False,
        "attention": "eager",
    }


def environment_identity(device):
    device = torch.device(device)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "pillow": importlib.metadata.version("pillow"),
        "transformers": importlib.metadata.version("transformers"),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
    }


def resized_rgb(rgb, short_edge):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or short_edge <= 0:
        raise ValueError("Expected uint8 H×W×3 RGB and a positive short edge")
    height, width = rgb.shape[:2]
    if min(height, width) == 0:
        raise ValueError("Empty RGB image")
    short = min(height, width)
    resized = tuple((2 * dim * short_edge + short) // (2 * short) for dim in (height, width))
    return np.asarray(Image.fromarray(rgb).resize(resized[::-1], Image.Resampling.BILINEAR))


def view_rgb(resized, view, gamma):
    if view == "F":
        resized = resized[:, ::-1]
    rgb = np.ascontiguousarray(resized, dtype=np.float32)
    return np.power(rgb, np.float32(gamma)) if view == "G" else rgb


def normalized_view(resized, view, spec):
    scaled = resized.astype(np.float32) / np.float32(spec["rgb_scale"])
    transformed = view_rgb(scaled, view, spec["gamma"])
    mean = np.asarray(spec["image_mean"], dtype=np.float32)
    std = np.asarray(spec["image_std"], dtype=np.float32)
    return np.ascontiguousarray(((transformed - mean) / std).transpose(2, 0, 1))


def align_logits(logits, view, native_size):
    if view == "F":
        logits = torch.flip(logits, dims=(-1,))
    return nnf.interpolate(logits, size=native_size, mode="bilinear", align_corners=False)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _predict_view(model, processor_spec, resized, view, native_size, device):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    tensor = torch.from_numpy(normalized_view(resized, view, processor_spec))[None].to(device)
    sync(device)
    ready = time.perf_counter()
    logits = model(pixel_values=tensor).logits
    sync(device)
    forwarded = time.perf_counter()
    expected = (1, len(CITYSCAPES_CLASSES))
    if logits.ndim != 4 or logits.shape[:2] != expected:
        raise ValueError(f"{view}: expected (1, 19, H, W) logits, got {tuple(logits.shape)}")
    native_logits = align_logits(logits, view, native_size)
    probabilities = native_logits.softmax(dim=1)[0].cpu().numpy()
    sync(device)
    finished = time.perf_counter()
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{view}: nonfinite native probabilities")
    stats = {
        "resized_height": tensor.shape[-2],
        "resized_width": tensor.shape[-1],
        "native_height": native_size[0],
        "native_width": native_size[1],
        "logit_height": logits.shape[-2],
        "logit_width": logits.shape[-1],
        "padding_tblr": [0, 0, 0, 0],
        "network_calls": 1,
        "prepare_seconds": ready - start,
        "forward_seconds": forwarded - ready,
        "alignment_seconds": finished - forwarded,
        "wall_seconds": finished - start,
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    return probabilities, stats


def predict_frame(model, processor_spec, rgb, short_edge, device, views=VIEWS):
    device = torch.device(device)
    if not views or any(view not in VIEWS for view in views) or len(set(views)) != len(views):
        raise ValueError(f"Expected unique views from {VIEWS}, got {views}")
    if model.training:
        raise ValueError("The SegFormer model must be in eval mode")
    start = time.perf_counter()
    resized = resized_rgb(rgb, short_edge)
    resize_seconds = time.perf_counter() - start
    for index, view in enumerate(views):
        probabilities, stats = _predict_view(model, processor_spec, resized, view, rgb.shape[:2], device)
        stats["resize_seconds"] = resize_seconds if index == 0 else 0.0
        stats["wall_seconds"] += stats["resize_seconds"]
        yield view, probabilities, stats


def geometry_smoke():
    rgb = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    spec = {"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
            "rgb_scale": 255.0, "gamma": 0.6}
    resized = resized_rgb(rgb, 4)
    assert resized.shape == (4, 7, 3)
    original = normalized_view(resized, "O", spec)
    flipped = normalized_view(resized, "F", spec)
    np.testing.assert_array_equal(original, flipped[:, :, ::-1])
    np.testing.assert_array_equal(normalized_view(resized, "G", dict(spec, gamma=1.0)), original)
    logits = torch.arange(15, dtype=torch.float32).reshape(1, 1, 3, 5)
    np.testing.assert_array_equal(
        align_logits(torch.flip(logits, dims=(-1,)), "F", (5, 7)).numpy(),
        align_logits(logits, "O", (5, 7)).numpy(),
    )


def read_development_image(manifest, rgb_root, frame_id):
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        train = sorted((row for row in csv.DictReader(stream, delimiter="\t")
                        if row["split"] == "train"), key=lambda row: row["frame_id"])
    selected = next((row for row in train if frame_id is None or row["frame_id"] == frame_id), None)
    if selected is None:
        raise ValueError("No chosen train frame in the manifest")
    member = selected["image_path"]
    if Path(rgb_root).is_dir():
        raw = (Path(rgb_root) / member).read_bytes()
    else:
        with zipfile.ZipFile(rgb_root) as archive:
            raw = archive.read(member)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != selected["image_sha256"]:
        raise ValueError(f"{member}: RGB SHA-256 {actual} does not match train manifest")
    with Image.open(io.BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"))
    dimensions = (int(selected["input_height"]), int(selected["input_width"]))
    if rgb.shape[:2] != dimensions:
        raise ValueError(f"{member}: RGB grid {rgb.shape[:2]} does not match {dimensions}")
    return selected["frame_id"], rgb, actual


def synthetic_image(height, width):
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack(((x + y) % 256, (2 * x - y) % 256, (x // 7 + y // 3) % 256), axis=-1).astype(np.uint8)


def run_smoke(args):
    geometry_smoke()
    for package_dir in args.packages:
        sys.path.append(str(package_dir.resolve()))
    torch.set_num_threads(args.threads)
    if args.manifest:
        name, rgb, input_sha256 = read_development_image(args.manifest, args.rgb, args.frame_id)
    else:
        height, width = (720, 1280) if args.dataset == "bdd100k" else (1080, 1920)
        rgb = synthetic_image(height, width)
        name, input_sha256 = f"synthetic-{height}x{width}", hashlib.sha256(rgb).hexdigest()
    device = torch.device(args.device)
    model, spec = load_model(args.model_dir, device)
    attempts = []
    for edge in args.short_edges:
        try:
            warmup = [stats for _, _, stats in predict_frame(model, spec, rgb, edge, device, views=("O",))]
            gpu = {view: (probs, stats) for view, probs, stats in predict_frame(model, spec, rgb, edge, device)}
        except torch.OutOfMemoryError:
            attempts.append({"short_edge": edge, "status": "out_of_memory"})
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            attempts.append({"short_edge": edge, "status": "passed"})
            break
    else:
        raise RuntimeError(f"No short-edge tier fit: {attempts}")
    repeats = {}
    for view, probs, stats in predict_frame(model, spec, rgb, edge, device):
        reference = gpu[view][0]
        repeats[view] = {
            "max_probability_abs_delta": float(np.max(np.abs(probs - reference))),
            "argmax_different_pixels": int(np.count_nonzero(probs.argmax(0) != reference.argmax(0))),
            "run": stats,
        }
    cpu_gpu = {}
    if device.type == "cuda":
        model.to("cpu")
        for view, probs, stats in predict_frame(model, spec, rgb, edge, "cpu"):
            reference = gpu[view][0]
            cpu_gpu[view] = {
                "max_probability_abs_delta": float(np.max(np.abs(probs - reference))),
                "argmax_different_pixels": int(np.count_nonzero(probs.argmax(0) != reference.argmax(0))),
                "run": stats,
            }
    latency = {}
    for strategy, views in {"O": ("O",), "OF": ("O", "F"), "OG": ("O", "G")}.items():
        runs = [{view: gpu[view][1] for view in views}, {view: repeats[view]["run"] for view in views}]
        timings = [sum(run[view]["wall_seconds"] for view in views) for run in runs]
        peaks = [run[view]["peak_bytes"] for run in runs for view in views if run[view]["peak_bytes"] is not None]
        latency[strategy] = {
            "warm_runs": len(runs),
            "network_calls_per_frame": len(views),
            "median_seconds": float(np.median(timings)),
            "p90_seconds": float(np.quantile(timings, 0.9)),
            "peak_bytes": max(peaks, default=None),
        }
    result = {
        "inference_latency": latency,
        "scope": {"acdc": "ACDC train", "bdd100k": "BDD100K train"}[args.dataset] if args.manifest else "synthetic",
        "dataset": args.dataset,
        "manifest_sha256": file_sha256(args.manifest) if args.manifest else None,
        "input_id": name,
        "input_sha256": input_sha256,
        "environment": environment_identity(device),
        "model": model_identity(args.model_dir),
        "preprocess": preprocess_identity(edge, spec),
        "geometry_smoke": "passed",
        "attempts": attempts,
        "warmup": warmup,
        "recorded_views": {view: stats for view, (_, stats) in gpu.items()},
        "same_device_repeat": repeats,
        "cpu_gpu": cpu_gpu,
    }
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data, encoding="utf-8")
    print(data, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "verify", "smoke"):
        command = subcommands.add_parser(name)
        command.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    subcommands.choices["download"].add_argument("--source", choices=("huggingface", "modelscope"),
                                                  default="huggingface")
    smoke = subcommands.choices["smoke"]
    smoke.add_argument("--packages", type=Path, action="append", default=[])
    smoke.add_argument("--device", default="cuda:0")
    smoke.add_argument("--dataset", choices=("acdc", "bdd100k"), default="acdc")
    smoke.add_argument("--threads", type=int, default=4)
    smoke.add_argument("--short-edges", nargs="+", type=int, choices=SHORT_EDGES, default=SHORT_EDGES)
    smoke.add_argument("--manifest", type=Path)
    smoke.add_argument("--rgb", type=Path)
    smoke.add_argument("--frame-id")
    smoke.add_argument("--out", type=Path)
    subcommands.add_parser("geometry-smoke")
    args = parser.parse_args()
    if args.command == "smoke":
        if bool(args.manifest) != bool(args.rgb) or (args.frame_id and not args.manifest):
            parser.error("smoke uses --manifest and --rgb together; --frame-id requires a manifest")
        run_smoke(args)
    elif args.command == "geometry-smoke":
        geometry_smoke()
        print("Verified the resize, double flip, logit realignment, and gamma=1 identity")
    else:
        identity = (download_model(args.model_dir, args.source) if args.command == "download"
                    else model_identity(args.model_dir))
        print(json.dumps(identity, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
