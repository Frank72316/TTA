"""Check CUB HPS input parity and score same-part crops using local frozen weights."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from time import perf_counter

from views import CUB, HERE, PARTS, crop, digest, frozen_inputs, read_csv, same_part_geometry


SOURCE_REV = "866735ecaae999fa714bd9edfa05aa2672669ee3"
OLD_VIEWS = ("original", "crown", "wing", "center")
SMOKE_PAIRS = ("C001", "C002")
RUNTIME = HERE / "runtime"


def verified_source(row, data):
    from PIL import Image

    path = data / "images" / row["path"]
    if digest(path) != row["jpeg_sha256"]:
        raise ValueError(f"JPEG SHA-256 mismatch for {row['image_id']}")
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    if rgb.size != (int(row["width"]), int(row["height"])):
        raise ValueError(f"JPEG dimensions mismatch for {row['image_id']}")
    return rgb


def load_model(args, historical, torch):
    paths = []
    for _, _, filename, expected in historical["weights"]:
        path = args.weights / filename
        if digest(path) != expected:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {filename}")
        paths.append(path)
    hps, clip = paths
    scorer = args.source / "hpsv2" / "img_score.py"
    if digest(scorer) != historical["scorer_sha"]:
        raise ValueError("HPS upstream scorer SHA-256 mismatch")

    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(args.source.resolve()))
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    # Initialization settings from the frozen upstream scorer, with a local CLIP file.
    model, _, preprocess = create_model_and_transforms(
        "ViT-H-14", str(clip.resolve()), precision="amp", device="cuda",
        force_patch_dropout=False, light_augmentation=True, aug_cfg={},
        output_dict=True, with_score_predictor=False, with_region_predictor=False,
    )
    state = torch.load(hps, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    transform = re.sub(r" at 0x[0-9a-fA-F]+", "", repr(preprocess))
    if transform != historical["preprocess"]:
        raise ValueError("HPS preprocessing definition differs from the historical run")
    return model.eval(), preprocess, get_tokenizer("ViT-H-14")


def compare_legacy(scores, historical):
    comparison = []
    for row in scores:
        legacy = historical[(row["image_id"], row["view"], row["query"])]
        comparison.append(dict(
            **row, old_score=float(legacy["score"]), score_delta=row["score"] - float(legacy["score"]),
            tensor_match=int(row["tensor_sha256"] == legacy["tensor_sha256"]),
            token_match=int(row["token_sha256"] == legacy["token_sha256"]),
        ))
    margins = []
    groups = {(row["pair_id"], row["view"], row["query"]) for row in comparison}
    by_key = {(row["pair_id"], row["view"], row["query"], row["side"]): row for row in comparison}
    for pair, view, query in sorted(groups):
        a, b = (by_key[pair, view, query, side] for side in "AB")
        current = a["score"] - b["score"]
        old = a["old_score"] - b["old_score"]
        current_sign = (current > 0) - (current < 0)
        old_sign = (old > 0) - (old < 0)
        margins.append(dict(pair_id=pair, view=view, query=query, historical_margin=old, current_margin=current,
                            margin_delta=current - old, same_order=int(current_sign == old_sign)))
    return comparison, margins


def run(args):
    started = perf_counter()
    if (args.out / "run.json").exists():
        raise FileExistsError(f"Completed run already exists at {args.out}; use a different --out directory")
    import numpy as np
    import PIL
    import torch
    import torchvision
    from PIL import Image

    sys.path.insert(0, str(CUB))
    from infer import displayed, hash_tensor, make_views, prompt
    from prepare import as_json, write

    frozen = frozen_inputs()
    selected = {row["pair_id"] for row in frozen} if args.all else set(args.pair or SMOKE_PAIRS)
    inputs = [row for row in frozen if row["pair_id"] in selected]
    if len(inputs) != 2 * len(selected) or {row["pair_id"] for row in inputs} != selected:
        raise ValueError("Every requested pair must have both frozen JPEGs")
    images = {row["image_id"]: verified_source(row, args.data) for row in inputs}
    if not torch.cuda.is_available():
        raise RuntimeError("No ROCm or CUDA device is available to PyTorch")
    backend = "rocm" if torch.version.hip else "cuda"
    if backend == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    historical = json.loads((CUB / "environment.json").read_text(encoding="utf-8"))
    print(f"Verified {len(images)} JPEGs. Initializing HPS on {torch.cuda.get_device_name(0)}.", flush=True)
    model, preprocess, tokenizer = load_model(args, historical, torch)
    old_scores = {(row["image_id"], row["view"], row["query"]): row for row in read_csv(CUB / "scores.csv")}
    args.out.mkdir(parents=True, exist_ok=True)
    tiles = args.out / "display"
    tiles.mkdir(exist_ok=True)

    texts = {}
    display_deltas = []
    display_refs = {}
    for row in inputs:
        if row["pair_id"] in SMOKE_PAIRS:
            path = CUB / "smoke" / f"{row['pair_id']}_{row['side']}.png"
            with Image.open(path) as panel:
                for index, view in enumerate(OLD_VIEWS, 1):
                    tile = panel.crop((224 * index, 25, 224 * (index + 1), 249))
                    display_refs[row["image_id"], view] = np.asarray(tile, dtype=np.int16)
    visual_times = {}
    output_dtype = torch.float16 if args.precision == "fp16" else torch.float32

    def score_view(row, name, image, queries, cache):
        tensor = preprocess(image).contiguous()
        if tuple(tensor.shape) != (3, 224, 224):
            raise ValueError(f"Unexpected HPS input shape for {row['image_id']} {name}")
        tensor_hash = hash_tensor(tensor)
        if tensor_hash not in cache:
            before = perf_counter()
            cache[tensor_hash] = model.encode_image(tensor[None].to("cuda"), normalize=True)
            torch.cuda.synchronize()
            visual_times[row["image_id"], tensor_hash] = perf_counter() - before
        if not args.all or row["pair_id"] in SMOKE_PAIRS:
            tile = displayed(tensor, preprocess)
            tile.save(tiles / f"{row['image_id']}_{name}.png")
            ref = display_refs.get((row["image_id"], name))
            if ref is not None:
                diff = np.abs(np.asarray(tile, dtype=np.int16) - ref)
                display_deltas.append(dict(image_id=row["image_id"], view=name, channels=diff.size,
                                           changed_channels=int(np.count_nonzero(diff)),
                                           total_abs_delta=int(diff.sum()), max_abs_delta=int(diff.max())))
        values = []
        for query in queries:
            wording = prompt(row["color"], query)
            if wording not in texts:
                tokens = tokenizer([wording])
                texts[wording] = (model.encode_text(tokens.to("cuda"), normalize=True), hash_tensor(tokens))
            text, token_hash = texts[wording]
            native = cache[tensor_hash] @ text.T
            if native.dtype != output_dtype:
                raise ValueError(f"Expected {output_dtype} HPS score, got {native.dtype}")
            value = native.item()
            if not math.isfinite(value):
                raise ValueError(f"Non-finite HPS score for {row['image_id']} {name} {query}")
            values.append(dict(image_id=row["image_id"], pair_id=row["pair_id"], side=row["side"], view=name,
                               query=query, prompt=wording, score=value, jpeg_sha256=row["jpeg_sha256"],
                               tensor_sha256=tensor_hash, token_sha256=token_hash))
        return values

    old = []
    new = []
    geometry = []
    full_references = set()
    old_three = set()
    new_three_per_part = {part: set() for part in PARTS}
    caches = {row["image_id"]: {} for row in inputs}
    torch.cuda.reset_peak_memory_stats()
    inference_started = perf_counter()
    amp = torch.autocast("cuda", dtype=torch.float16) if args.precision == "fp16" else nullcontext()
    with torch.inference_mode(), amp:
        for index, row in enumerate(inputs, 1):
            photo = images[row["image_id"]]
            views, _ = make_views(photo, row)
            for name in OLD_VIEWS:
                values = score_view(row, name, views[name], PARTS, caches[row["image_id"]])
                old.extend(values)
                budget = full_references if name == "original" else old_three
                budget.add((row["image_id"], values[0]["tensor_sha256"]))
            if index % 24 == 0:
                print(f"Historical windows scored for {index}/{len(inputs)} photos.", flush=True)
        different, margins = compare_legacy(old, old_scores)
        write(args.out / "legacy_scores.csv", old)
        write(args.out / "legacy_comparison.csv", different)
        write(args.out / "legacy_margins.csv", margins)
        print(f"Scored {len(old)} old inputs, comparing tensor/token hashes and pair margins.", flush=True)

        for index, row in enumerate(inputs, 1):
            photo = images[row["image_id"]]
            for window in same_part_geometry(row):
                part, position = window["part"], window["position"]
                if not window["contains_keypoint"]:
                    raise ValueError(f"Keypoint outside proposed window for {row['image_id']} {part} {position}")
                name = f"{part}_{position}"
                values = score_view(row, name, crop(photo, window), (part,), caches[row["image_id"]])
                new.extend(values)
                window["tensor_sha256"] = values[0]["tensor_sha256"]
                geometry.append(window)
                new_three_per_part[part].add((row["image_id"], values[0]["tensor_sha256"]))
            if index % 24 == 0:
                print(f"Same-part windows scored for {index}/{len(inputs)} photos.", flush=True)
    torch.cuda.synchronize()

    write(args.out / "same_part_scores.csv", new)
    write(args.out / "same_part_geometry.csv", geometry)
    if display_deltas:
        write(args.out / "legacy_display_diff.csv", display_deltas)
    as_json(args.out / "environment.json", dict(
        device=torch.cuda.get_device_name(0), backend=backend, hip=torch.version.hip, cuda=torch.version.cuda,
        vram_bytes=torch.cuda.get_device_properties(0).total_memory, python=platform.python_version(),
        torch=torch.__version__, torchvision=torchvision.__version__, pillow=PIL.__version__, numpy=np.__version__,
        precision=args.precision, image_batch=1, text_batch=1, source_revision=SOURCE_REV,
        weights=historical["weights"], scorer_sha=historical["scorer_sha"], preprocess=historical["preprocess"],
        inputs_sha256=digest(CUB / "inputs.csv"), legacy_scores_sha256=digest(CUB / "scores.csv"),
        runner_sha256=digest(Path(__file__)), geometry_sha256=digest(HERE / "views.py"),
    ))
    new_three = set.union(*new_three_per_part.values())
    artifacts = ("environment.json", "legacy_scores.csv", "same_part_scores.csv", "same_part_geometry.csv")
    stats = dict(
        pairs=sorted(selected), photos=len(inputs), legacy_scores=len(old), same_part_scores=len(new),
        tensor_matches=sum(row["tensor_match"] for row in different), token_matches=sum(row["token_match"] for row in different),
        max_abs_score_delta=max(abs(row["score_delta"]) for row in different), legacy_margins=len(margins),
        same_legacy_orders=sum(row["same_order"] for row in margins),
        max_abs_margin_delta=max(abs(row["margin_delta"]) for row in margins),
        max_abs_original_margin_delta=max(abs(row["margin_delta"]) for row in margins if row["view"] == "original"),
        same_original_orders=sum(row["same_order"] for row in margins if row["view"] == "original"),
        original_reference_unique_visual=len(full_references),
        original_reference_visual_seconds=sum(visual_times[key] for key in sorted(full_references)),
        old_window_both_queries_unique_visual=len(old_three),
        old_window_both_queries_visual_seconds=sum(visual_times[key] for key in sorted(old_three)),
        same_part_both_queries_unique_visual=len(new_three),
        same_part_both_queries_visual_seconds=sum(visual_times[key] for key in sorted(new_three)),
        same_part_unique_visual_by_query={part: len(values) for part, values in new_three_per_part.items()},
        same_part_visual_seconds_by_query={
            part: sum(visual_times[key] for key in sorted(values)) for part, values in new_three_per_part.items()
        },
        actual_combined_unique_visual_with_reference=len(visual_times), text_forwards=len(texts),
        same_part_windows_with_padding=sum(row["padding_fraction"] > 0 for row in geometry),
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
        inference_seconds=perf_counter() - inference_started, unique_visual_seconds=sum(visual_times.values()),
        wall_seconds=perf_counter() - started,
        artifact_sha256={name: digest(args.out / name) for name in artifacts},
    )
    as_json(args.out / "run.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RUNTIME / "data")
    parser.add_argument("--weights", type=Path, default=RUNTIME / "weights")
    parser.add_argument("--source", type=Path, default=RUNTIME / "vendor" / f"HPSv2-{SOURCE_REV}")
    parser.add_argument("--packages", type=Path, default=RUNTIME / "packages")
    parser.add_argument("--out", type=Path, default=RUNTIME / "gpu_smoke")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--pair", action="append", help="Repeat for specific frozen pairs. Defaults to C001/C002.")
    scope.add_argument("--all", action="store_true", help="Score the complete frozen cohort.")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args()
    if args.packages.is_dir():
        sys.path.append(str(args.packages.resolve()))
    run(args)
