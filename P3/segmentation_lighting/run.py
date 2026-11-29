"""Evaluate two-view segmentation TTA on paired LLRGBD-real validation images."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze_study import draw_indices
from budget import digest, write_csv, write_json
from depth import read_image


ARCHIVE = ROOT.parent / "depth_exposure/runtime/archives/LLRGBD-real.zip"
SOURCE_SHA256 = "926250539a6b087dcd55a0445bcc71d185f78ab1eb8c87a5dcf1dc704a668e2c"
ARCHIVE_SHA256 = "55557aaa4f761c8c4c606e9e2ca90872cbda729ce05738c8ea8218c24cbb4ed0"
CHECKPOINT_SHA256 = "08c2b7a318b7b3f43843c3875ee8cee5b77cce446e84bc7683a6123bce30dddf"
CONDITIONS = ("low", "normal")
VIEWS = {"low": "l", "normal": "h"}
POLICIES = ("original", "flip", "gamma")
SIZE = (320, 240)
CLASSES = 14


def evaluate(image, labels, models, torch):
    original = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1)[None] / 255
    decompose, segment = models

    def probabilities(rgb):
        illumination, reflectance = decompose(rgb)
        _, logits = segment(torch.cat((illumination, reflectance), dim=1))
        return logits.softmax(dim=1)

    with torch.inference_mode():
        base = probabilities(original)
        flip = probabilities(original.flip(-1)).flip(-1)
        gamma = probabilities(original.pow(0.6))
        baseline = base.argmax(1)[0].numpy()
        outputs = (baseline, (base + flip).argmax(1)[0].numpy(),
                   (base + gamma).argmax(1)[0].numpy())
        probes = (baseline, flip.argmax(1)[0].numpy(), gamma.argmax(1)[0].numpy())

    valid = labels != 0
    correct = baseline == labels
    matrices, records = [], []
    for policy, prediction, probe in zip(POLICIES, outputs, probes):
        # Match the author's mIoU: include void in the confusion matrix, average IoU over classes 1–13.
        matrices.append(np.bincount(
            (CLASSES * labels.astype(np.int64) + prediction).ravel(), minlength=CLASSES**2,
        ).reshape(CLASSES, CLASSES))
        matched = prediction == labels
        disagreement = valid & (probe != baseline)
        records.append({
            "policy": policy, "valid": int(valid.sum()),
            "correct": int((valid & matched).sum()),
            "corrected": int((valid & ~correct & matched).sum()),
            "corrupted": int((valid & correct & ~matched).sum()),
            "changed": int((valid & (prediction != baseline)).sum()),
            "probe_disagreement": int(disagreement.sum()),
            "original_errors_at_disagreement": int((disagreement & ~correct).sum()),
            "original_errors_at_agreement": int((valid & ~disagreement & ~correct).sum()),
        })
    return matrices, records


def miou(matrix):
    intersection = np.diagonal(matrix, axis1=-2, axis2=-1)
    union = matrix.sum(-2) + matrix.sum(-1) - intersection
    with np.errstate(invalid="ignore"):
        return np.nanmean((intersection / union)[..., 1:], axis=-1) * 100


def summarize(out):
    saved = json.loads((out / "confusions.json").read_text(encoding="utf-8"))
    matrices = np.asarray(saved["counts"], dtype=np.int64)
    if matrices.shape != (100, 2, 3, CLASSES, CLASSES):
        raise ValueError(f"Unexpected confusion matrix shape: {matrices.shape}")
    scores = miou(matrices.sum(0))
    samples = draw_indices(len(matrices))
    # Accumulate resamples in small batches rather than gathering all frame matrices at once.
    draws = np.concatenate([
        miou(matrices[chunk].sum(1))
        for chunk in np.array_split(samples, 100)
    ])
    gain = scores[:, 1:] - scores[:, :1]
    gains = draws[:, :, 1:] - draws[:, :, :1]
    rows = []
    for i, policy in enumerate(POLICIES[1:]):
        rows.append({
            "policy": policy,
            "baseline_low_miou": scores[0, 0], "baseline_normal_miou": scores[1, 0],
            "low_miou": scores[0, i + 1], "normal_miou": scores[1, i + 1],
            "low_gain_pp": gain[0, i], "normal_gain_pp": gain[1, i],
            "low_minus_normal_gain_pp": gain[0, i] - gain[1, i],
            "pair_bootstrap_ci95_pp": np.percentile(gains[:, 0, i] - gains[:, 1, i], [2.5, 97.5]).tolist(),
        })
    write_json(out / "summary.json", rows)


def infer(args):
    import torch

    if digest(args.archive) != ARCHIVE_SHA256 or digest(args.source) != SOURCE_SHA256:
        raise ValueError("Unexpected LLRGBD-real archive or LISU model definition")
    if digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Unexpected LISU checkpoint")
    torch.set_num_threads(args.threads)
    spec = spec_from_file_location("lisu_models", args.source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # The released checkpoint also stores a NumPy float64 validation score.
    extra = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
             np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(extra):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    models = (module.LISU_DECOMP().eval(), module.LISU_JOINT().eval())
    for model, field in zip(models, ("state_dict_decomp", "state_dict_enhance")):
        model.load_state_dict(checkpoint[field], strict=True)
    print("Loaded LISU model", flush=True)

    rows, matrices = [], []
    with ZipFile(args.archive) as archive:
        ids = sorted(
            (Path(name).stem for name in archive.namelist()
             if name.startswith("val_lbl/") and name.endswith(".png")), key=int,
        )
        if len(ids) != 100 or len(set(ids)) != 100:
            raise ValueError("Unexpected validation image list")
        for index, sample in enumerate(ids, start=1):
            label = read_image(archive, f"val_lbl/{sample}.png")
            labels = np.asarray(label.resize(SIZE, Image.Resampling.NEAREST))
            if labels.ndim != 2 or labels.max() >= CLASSES or not labels.any():
                raise ValueError(f"Unexpected label for {sample}")
            pair = []
            for condition in CONDITIONS:
                image = read_image(archive, f"val_rgb_{VIEWS[condition]}/{sample}.png").convert("RGB")
                if image.size != label.size:
                    raise ValueError(f"Size mismatch for {sample} {condition}")
                image = image.resize(SIZE, Image.Resampling.BILINEAR)
                counts, records = evaluate(image, labels, models, torch)
                pair.append(counts)
                rows.extend({"id": sample, "condition": condition, **row} for row in records)
            matrices.append(pair)
            if index % 10 == 0:
                print(f"{index}/100 pairs", flush=True)
    write_json(args.out / "confusions.json", {"ids": ids, "counts": np.asarray(matrices).tolist()})
    write_csv(args.out / "per_image.csv", rows)
    write_json(args.out / "environment.json", {
        "archive_sha256": ARCHIVE_SHA256, "model_source_sha256": SOURCE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256, "script_sha256": digest(Path(__file__)),
        "torch": torch.__version__, "numpy": np.__version__, "pillow": Image.__version__, "threads": args.threads,
        "conditions": CONDITIONS, "policies": POLICIES, "image_size": SIZE,
    })
    summarize(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("infer", "analyze"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--source", type=Path, default=ROOT / "runtime/models.py")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runtime/LISU_LLRGBD_real_best.pth.tar")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.action == "analyze":
        summarize(args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        infer(args)


if __name__ == "__main__":
    main()
