"""Audit same-part crop geometry from the frozen, label-free CUB inputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CUB = HERE.parents[1] / "P2" / "part_conditioned_tta"
PARTS = ("crown", "wing")
OFFSETS = {"left": -0.15, "center": 0.0, "right": 0.15}
GRAY = (128, 128, 128)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def frozen_inputs():
    source = CUB / "inputs.csv"
    audit = json.loads((CUB / "data_audit.json").read_text(encoding="utf-8"))
    if digest(source) != audit["inputs_sha256"]:
        raise ValueError("Frozen CUB scoring inputs do not match the audited SHA-256")
    return read_csv(source)


def square(x, y, side):
    x0, y0 = (math.floor(coord - side / 2 + 0.5) for coord in (x, y))
    return x0, y0, x0 + side, y0 + side


def intersection(box, width, height):
    x0, y0, x1, y1 = box
    return max(0, x0), max(0, y0), min(x1, width), min(y1, height)


def same_part_geometry(row):
    width, height = (int(row[field]) for field in ("width", "height"))
    side = max(1, (3 * min(width, height) + 5) // 10)
    windows = []
    for part in PARTS:
        x, y = (float(row[f"{part}_{axis}"]) for axis in ("x", "y"))
        for position, offset in OFFSETS.items():
            box = square(x + offset * side, y, side)
            x0, y0, x1, y1 = box
            left, top, right, bottom = intersection(box, width, height)
            real_pixels = max(0, right - left) * max(0, bottom - top)
            windows.append(
                dict(pair_id=row["pair_id"], image_id=row["image_id"], candidate=row["side"],
                     part=part, position=position, x0=x0, y0=y0, x1=x1, y1=y1, side_px=side,
                     contains_keypoint=int(0 <= x < width and 0 <= y < height and x0 <= x < x1 and y0 <= y < y1),
                     padding_fraction=1 - real_pixels / side**2)
            )
    return windows


def crop(photo, window):
    from PIL import Image

    box = tuple(window[name] for name in ("x0", "y0", "x1", "y1"))
    inside = intersection(box, *photo.size)
    patch = Image.new("RGB", (window["side_px"], window["side_px"]), GRAY)
    patch.paste(photo.crop(inside), (inside[0] - box[0], inside[1] - box[1]))
    return patch


def audit_geometry(rows):
    legacy = {(row["image_id"], row["view"]): row for row in read_csv(CUB / "geometry.csv")}
    coords = ("x0", "y0", "x1", "y1")
    audited = {}
    for part in PARTS:
        windows_by_pair = {}
        for row in rows:
            windows = [window for window in same_part_geometry(row) if window["part"] == part]
            old = legacy[(row["image_id"], part)]
            central = next(window for window in windows if window["position"] == "center")
            if any(central[key] != int(old[key]) for key in coords):
                raise ValueError(f"Legacy central crop mismatch for {row['image_id']} {part}")
            windows_by_pair.setdefault(row["pair_id"], []).append(windows)

        groups = [windows for pair in windows_by_pair.values() for windows in pair]
        audited[part] = dict(
            pairs=len(windows_by_pair), photos=len(groups), windows=sum(map(len, groups)),
            keypoint_windows=sum(window["contains_keypoint"] for group in groups for window in group),
            pairs_with_all_six_keypoints=sum(
                all(window["contains_keypoint"] for group in pair for window in group)
                for pair in windows_by_pair.values()
            ),
            photos_with_duplicate_boxes=sum(len({tuple(w[key] for key in coords) for w in group}) != len(group) for group in groups),
            padded_windows=sum(window["padding_fraction"] > 0 for group in groups for window in group),
            max_padding_fraction=max(window["padding_fraction"] for group in groups for window in group),
            central_boxes_matching_legacy=len(groups),
        )
    return dict(inputs_sha256=digest(CUB / "inputs.csv"), legacy_geometry_sha256=digest(CUB / "geometry.csv"),
                horizontal_offsets_of_side=OFFSETS, by_part=audited)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit_geometry(frozen_inputs()), indent=2) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")
