"""Freeze or reload all official iBims-1 VGA pairs without reading predictions."""
import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
DEFAULT_ZIP = "/home/data/users/shenc/tta_occlusion_data/ibims/ibims1_core_mat.zip"
ARCHIVE_SHA512 = "cae479ad99ca57f358ab46af496a36634e52cbde6aa0c140bae1a46b7cdbcb1f16578b560e500bb48947eae9e83eed4eb1abd1366ea2e99a5cc1359d4cfc0ae1"
LIST_SHA512 = "45d62faf9055cb68ce52182104486cf2fde9bf5b94da7ffac2ac7697b99d9b6c192dbe15f7d7b581841c05f6be535079c5975dbd197d1d2b8e299347f94fd2f4"


def archive_path():
    return Path(os.environ.get("IBIMS_MAT_ZIP", DEFAULT_ZIP))


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def unpack(blob, key):
    data = loadmat(io.BytesIO(blob), simplify_cells=True)["data"]
    assert str(data["image_name"]).strip() == key
    rgb = np.ascontiguousarray(data["rgb"])
    depth = np.ascontiguousarray(data["depth"], dtype="<f8")
    assert rgb.dtype == np.uint8 and rgb.shape == (480, 640, 3)
    assert depth.shape == rgb.shape[:2]
    mask = np.isfinite(depth) & (depth > 0) & (depth <= 10)
    for name in ("mask_invalid", "mask_transp"):
        label = data[name]
        assert label.shape == depth.shape and np.all((label == 0) | (label == 1))
        mask &= label == 1  # the publisher's evaluator multiplies these validity masks
    assert mask.any()
    return rgb, depth, mask


def load_frame(row):
    with ZipFile(archive_path()) as archive:
        blob = archive.read(row["mat_member"])
    assert hashlib.sha256(blob).hexdigest() == row["mat_sha256"]
    rgb, depth, mask = unpack(blob, row["key"])
    assert digest(rgb) == row["rgb_sha256"] and digest(depth) == row["depth_sha256"]
    assert digest(mask) == row["valid_sha256"] and int(mask.sum()) == int(row["valid_pixels"])
    return rgb, depth, mask


def freeze():
    path = archive_path()
    names_path = path.with_name("imagelist.txt")
    content = names_path.read_bytes()
    assert hashlib.sha512(content).hexdigest() == LIST_SHA512
    archive_hash = hashlib.sha512()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            archive_hash.update(block)
    assert archive_hash.hexdigest() == ARCHIVE_SHA512
    keys = [line.strip() for line in content.decode("utf-8").splitlines() if line.strip()]
    assert len(keys) == len(set(keys)) == 100
    rows = []
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".mat")]
        assert sorted(members) == sorted("ibims1_core_mat/" + key + ".mat" for key in keys)
        for key in sorted(keys):
            member = f"ibims1_core_mat/{key}.mat"
            blob = archive.read(member)
            rgb, depth, mask = unpack(blob, key)
            category = key.rsplit("_", 1)[0]
            rows.append(dict(key=key, scene=category, cluster=category, category=category,
                             mat_member=member, height=480, width=640, valid_pixels=int(mask.sum()),
                             mat_sha256=hashlib.sha256(blob).hexdigest(), rgb_sha256=digest(rgb),
                             depth_sha256=digest(depth), valid_sha256=digest(mask)))
    assert len({row["rgb_sha256"] for row in rows}) == len(rows)
    manifest = HERE / "frames.csv"
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(dataset="iBims-1 official core MAT VGA", version="MediaTUM 1455541",
                 archive_sha512=ARCHIVE_SHA512, imagelist_sha512=LIST_SHA512,
                 frames_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                 core_images=len(rows), valid_pixel_sum=sum(r["valid_pixels"] for r in rows),
                 scene_type_counts=dict(Counter(r["cluster"] for r in rows)),
                 cluster_definition="filename prefix; physical room identifiers unavailable",
                 depth_unit="metre", evaluation_range_m="finite 0 < depth <= 10",
                 included_where="mask_transp == 1 and mask_invalid == 1",
                 duplicate_rgb_images=0)
    (HERE / "data_audit.json").write_bytes((json.dumps(audit, indent=2) + "\n").encode())
    print(json.dumps(audit))


if __name__ == "__main__":
    freeze()
