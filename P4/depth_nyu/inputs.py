"""Freeze the P4 NYU cohorts and verify the existing RGB/depth and model snapshots."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_PATH = HERE / "source_lock.json"
MANIFEST = HERE / "split_manifest.csv"
DEFAULT_DATA = HERE / "runtime" / "data"
DEFAULT_MODEL = REPO / "P3" / "depth_exposure" / "runtime" / "model"
FIELDS = ("frame", "scene", "split", "cache_file", "rgb_member", "truth_member", "matlab_index")
COHORTS = {"dev": (128, 95), "holdout": (218, 84)}
RGB_PREFIX = "nyu-depth-png/images/val/"
TRUTH_PREFIX = "nyu-depth-png/depth/val/"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {expected}")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def frame_index(frame):
    if not re.fullmatch(r"nyu_[0-9]{4}", frame):
        raise ValueError(f"Invalid NYU frame ID: {frame}")
    return int(frame[4:]) + 1


def cohort_rows():
    source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    for name, digest in source["source_files"].items():
        require_hash(REPO / name, digest)
    official_rows = csv_rows(REPO / source["official_scene_manifest"])
    official = {r["frame"]: r["scene"] for r in official_rows}
    if len(official) != len(official_rows) or len(official) != 654:
        raise ValueError("Expected 654 unique official test frames")
    if len(set(official.values())) != 215 or "" in official.values():
        raise ValueError("Expected 215 named official test sequences")

    rows = []
    for split, key in (("dev", "development_manifest"), ("holdout", "holdout_manifest")):
        for source_row in csv_rows(REPO / source[key]):
            frame = source_row["frame_id"]
            index = frame_index(frame)
            rgb = RGB_PREFIX + frame + ".jpg"
            truth = TRUTH_PREFIX + frame + ".png"
            scene = official.get(rgb)
            if (not scene or source_row["frame"] != rgb or source_row["truth"] != truth
                    or source_row.get("scene", scene) != scene
                    or int(source_row.get("matlab_index", index)) != index):
                raise ValueError(f"{split}/{frame}: RGB, truth, scene or official index mismatch")
            rows.append(dict(frame=frame, scene=scene, split=split,
                             cache_file=f"{split}/{frame}.npz", rgb_member=rgb,
                             truth_member=truth, matlab_index=index))
    if len(rows) != len({r["frame"] for r in rows}):
        raise ValueError("Duplicate frame IDs within or across cohorts")
    scenes = {split: {r["scene"] for r in rows if r["split"] == split} for split in COHORTS}
    overlap = scenes["dev"] & scenes["holdout"]
    if overlap:
        raise ValueError(f"Development and holdout share NYU sequences: {sorted(overlap)}")
    for split, (frames, groups) in COHORTS.items():
        if sum(r["split"] == split for r in rows) != frames or len(scenes[split]) != groups:
            raise ValueError(f"{split}: expected {frames} frames from {groups} official sequences")
    return sorted(rows, key=lambda r: (r["split"], r["frame"])), official, source


def manifest_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def checksum_bytes(source, manifest):
    targets = dict(source["source_files"])
    targets["P4/depth_nyu/split_manifest.csv"] = hashlib.sha256(manifest).hexdigest()
    targets["P4/depth_nyu/source_lock.json"] = sha256(SOURCE_PATH)
    targets["data/nyu-depth-png.zip"] = source["archive_sha256"]
    targets["data/splits.mat"] = source["split_sha256"]
    targets.update({f"model/{name}": h for name, h in source["model_files"].items()})
    return ("".join(f"{digest}  {name}\n" for name, digest in sorted(targets.items()))
            .encode("utf-8"))


def freeze_manifests(write=False):
    rows, official, source = cohort_rows()
    manifest = manifest_bytes(rows)
    generated = {MANIFEST: manifest, HERE / "inputs.sha256": checksum_bytes(source, manifest)}
    for path, data in generated.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Frozen input manifest diverged: {path}")
    for path, data in generated.items():
        if write and not path.exists():
            path.write_bytes(data)
        if not path.exists():
            raise FileNotFoundError(f"Run inputs.py manifest to create {path.name}")
    return rows, official, source


def verify_model(model, source):
    for name, digest in source["model_files"].items():
        require_hash(model / name, digest)


def verify_inputs(archive, split_file, model):
    from scipy.io import loadmat

    rows, official, source = freeze_manifests()
    require_hash(archive, source["archive_sha256"])
    require_hash(split_file, source["split_sha256"])
    verify_model(model, source)
    test = loadmat(split_file, variable_names=["testNdxs"])["testNdxs"].ravel()
    test_ids = set(map(int, test))
    official_ids = {frame_index(PurePosixPath(name).stem) for name in official}
    if len(test_ids) != len(test) or test_ids != official_ids:
        raise ValueError("Archived official scene manifest differs from NYU MATLAB testNdxs")
    expected_truth = {TRUTH_PREFIX + PurePosixPath(name).stem + ".png" for name in official}
    with ZipFile(archive) as source_archive:
        names = source_archive.namelist()
        rgb = [name for name in names if name.startswith(RGB_PREFIX) and name.endswith(".jpg")]
        truth = [name for name in names if name.startswith(TRUTH_PREFIX) and name.endswith(".png")]
    if len(rgb) != 654 or set(rgb) != set(official):
        raise ValueError("NYU ZIP validation RGB membership differs from the official test split")
    if len(truth) != 654 or set(truth) != expected_truth:
        raise ValueError("NYU ZIP validation depth membership differs from the official test split")
    return rows, source


def summary(rows):
    result = {}
    for split in COHORTS:
        groups = Counter(r["scene"] for r in rows if r["split"] == split)
        result[split] = {"frames": groups.total(), "scenes": len(groups),
                         "largest_scene_frames": max(groups.values())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "verify"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_DATA / "nyu-depth-png.zip")
    parser.add_argument("--split-file", type=Path, default=DEFAULT_DATA / "splits.mat")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--packages", type=Path)
    args = parser.parse_args()
    if args.packages:
        sys.path.append(str(args.packages.resolve()))
    if args.command == "manifest":
        rows, _, source = freeze_manifests(write=True)
        verification = "tracked source manifests and official scene metadata"
    else:
        rows, source = verify_inputs(args.archive, args.split_file, args.model)
        verification = "tracked metadata, official split, archive membership and local model files"
    print(json.dumps({"verified": verification, "source_lock_sha256": sha256(SOURCE_PATH),
                      "model_revision": source["revision"], "cohorts": summary(rows)}, indent=2))


if __name__ == "__main__":
    main()
