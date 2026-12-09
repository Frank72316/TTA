"""Read the original 215 NYU photographs for the development-only dose comparison."""
import csv
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "superpixel_rim_core"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest():
    source = PREVIOUS / "frames.csv"
    freeze = json.loads((PREVIOUS / "freeze.json").read_bytes())
    assert sha(source) == freeze["files"]["frames.csv"]
    with source.open(encoding="utf-8", newline="") as f:
        rooms = list(csv.DictReader(f))
    assert len(rooms) == len({r["key"] for r in rooms}) == len({r["scene"] for r in rooms}) == 215
    out = HERE / "nyu_bridge" / "frames.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, [*rooms[0], "cluster"], lineterminator="\n")
        writer.writeheader()
        for row in rooms:
            writer.writerow({**row, "cluster": row["scene"]})


@lru_cache(maxsize=1)
def open_archive():
    path = Path(os.environ.get("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "nyu-depth-png.zip"
    expected = json.loads((PREVIOUS / "freeze.json").read_bytes())["archive_sha"]
    if sha(path) != expected:
        raise ValueError("NYU archive differs from the development experiment")
    return ZipFile(path)


def load_frame(row):
    archive = open_archive()
    with Image.open(io.BytesIO(archive.read(row["frame"]))) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(io.BytesIO(archive.read(row["truth"]))) as image:
        gt = np.array(image, dtype=np.float64) / 1000
    valid = np.isfinite(gt) & (gt > 0) & (gt <= 10)
    assert rgb.shape == (480, 640, 3) and valid.any() and gt.shape == rgb.shape[:2]
    return rgb, gt, valid


if __name__ == "__main__":
    write_manifest()
