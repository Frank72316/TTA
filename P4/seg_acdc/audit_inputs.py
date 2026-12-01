"""Audit official ACDC adverse train/val inputs without scoring val."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import stat
import tempfile
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from PIL import Image


WEATHERS = ("fog", "night", "rain", "snow")
SPLITS = ("train", "val")
NATIVE_SIZE = (1920, 1080)
EXPECTED = {
    (split, weather): 400 if split == "train" else 106 if weather == "night" else 100
    for split in SPLITS
    for weather in WEATHERS
}
FRAME = re.compile(r"(?P<sequence>[A-Za-z0-9_-]+)_frame_[0-9]{6}")
FIELDS = (
    "split", "frame_id", "image_path", "label_path", "semantic_mask_path", "weather",
    "sequence_id", "reference_id", "route_id", "cluster_id", "input_width", "input_height",
    "image_sha256", "label_sha256", "semantic_mask_sha256", "reference_path", "reference_sha256",
)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Inputs:
    def __init__(self, path, stack):
        self.path = path
        self.archive = None
        if path.is_dir():
            names = (
                member.relative_to(path).as_posix()
                for member in path.rglob("*.png")
                if member.is_file()
            )
        else:
            self.archive = stack.enter_context(zipfile.ZipFile(path))
            names = self.archive.namelist()
        self.names = set()
        for name in names:
            if not name.endswith(".png"):
                continue
            portable = PurePosixPath(name)
            if (portable.is_absolute() or ".." in portable.parts or "\\" in name
                    or portable.as_posix() != name or any(ord(char) < 32 for char in name)):
                raise ValueError(f"unsafe or noncanonical PNG path: {name!r}")
            if name in self.names:
                raise ValueError(f"duplicate PNG path in {path}: {name}")
            self.names.add(name)

    def read(self, name):
        if self.archive is not None:
            entry = self.archive.getinfo(name)
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"ZIP member is a symbolic link: {name}")
            return self.archive.read(entry)
        candidate = self.path / name
        if not candidate.resolve().is_relative_to(self.path.resolve()):
            raise ValueError(f"input escapes dataset directory: {name}")
        return candidate.read_bytes()


def index(inputs, modality, suffix, *, reference=False):
    result = {}
    relevant_splits = {f"{split}_ref" if reference else split for split in SPLITS}
    for name in sorted(inputs.names):
        if not name.endswith(suffix):
            continue
        parts = PurePosixPath(name).parts
        if len(parts) < 4:
            continue
        weather, split, sequence, filename = parts[-4:]
        if weather not in WEATHERS or split not in relevant_splits:
            continue
        if len(parts) > 4 and parts[-5] != modality:
            raise ValueError(f"expected {modality} directory in {name}")
        frame_id = filename.removesuffix(suffix)
        if reference:
            frame_id = frame_id.split("_ref_", 1)[0]
        match = FRAME.fullmatch(frame_id)
        if match is None or match.group("sequence") != sequence:
            raise ValueError(f"frame ID does not match sequence directory: {name}")
        key = (split.removesuffix("_ref"), weather, sequence, frame_id)
        if key in result:
            raise ValueError(f"duplicate dataset key: {result[key]} and {name}")
        result[key] = name
    return result


def require_same_keys(expected, actual, kind):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f"{kind} does not match RGB: {len(missing)} missing {missing[:3]}; "
                         f"{len(extra)} extra {extra[:3]}")


def read_mapping(path, key_column, value_column, known_keys):
    mapping = {}
    if path is None:
        return mapping
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != [key_column, value_column]:
            raise ValueError(f"{path} must have TSV columns {key_column}, {value_column}")
        for row in reader:
            key, value = row[key_column], row[value_column]
            if (None in row or key not in known_keys or key in mapping or not value
                    or value != value.strip() or any(ord(char) < 32 for char in value)):
                raise ValueError(f"invalid {key_column}/{value_column} mapping at {path}:{reader.line_num}")
            mapping[key] = value
    if not mapping:
        raise ValueError(f"empty metadata file: {path}")
    return mapping


def inspect_png(inputs, name, kind):
    data = inputs.read(name)
    is_rgb = kind in {"image", "reference"}
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != NATIVE_SIZE:
            raise ValueError(f"unexpected format or size for {name}: {image.format} {image.size}")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"expected one PNG image in {name}")
        if is_rgb and image.mode != "RGB":
            raise ValueError(f"expected RGB image in {name}, got {image.mode}")
        if not is_rgb and image.mode not in {"L", "P"}:
            raise ValueError(f"expected single-channel 8-bit IDs in {name}, got {image.mode}")
        # Verify every file without summarizing validation label contents.
        image.verify()
    pixel_sha = ""
    if is_rgb:
        # Re-encoding a PNG can change its file hash without changing the sample.
        with Image.open(io.BytesIO(data)) as image:
            pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    return hashlib.sha256(data).hexdigest(), pixel_sha


def assign_clusters(rows, image_hashes, reference_hashes):
    parents = {row["sequence_id"]: row["sequence_id"] for row in rows}

    def root(sequence):
        while parents[sequence] != sequence:
            sequence = parents[sequence]
        return sequence

    observed = {}
    for row in rows:
        sequence = row["sequence_id"]
        frame_id = row["frame_id"]
        identities = (
            ("sequence", sequence), ("route", row["route_id"]),
            ("reference", row["reference_id"]), ("pixels", image_hashes[frame_id]),
            ("pixels", reference_hashes.get(frame_id)),
        )
        for kind, identity in identities:
            if not identity:
                continue
            other = observed.setdefault((kind, identity), row)
            if other["split"] != row["split"]:
                raise ValueError(f"train/val overlap by {kind}: {other['frame_id']} and {frame_id}")
            left, right = sorted((root(sequence), root(other["sequence_id"])))
            parents[right] = left
    for row in rows:
        row["cluster_id"] = root(row["sequence_id"])


def summarize(rows, has_references, routes, mapped_references):
    splits = {}
    for split in SPLITS:
        group = [row for row in rows if row["split"] == split]
        sizes = Counter(row["cluster_id"] for row in group)
        splits[split] = {
            "frames": len(group),
            "weather_frames": dict(Counter(row["weather"] for row in group)),
            "sequences": len({row["sequence_id"] for row in group}),
            "clusters": len(sizes),
            "largest_cluster_frames": max(sizes.values()),
            "largest_cluster_fraction": max(sizes.values()) / len(group),
            "frames_with_route_id": sum(bool(row["route_id"]) for row in group),
            "frames_with_reference_id": sum(bool(row["reference_id"]) for row in group),
        }
    cluster_basis = ["recording_sequence", "exact_rgb_pixels"]
    if has_references:
        cluster_basis.append("exact_reference_pixels")
    if mapped_references:
        cluster_basis.append("supplied_reference_id")
    if routes:
        cluster_basis.append("supplied_route_id")
    sequence_count = len({row["sequence_id"] for row in rows})
    return {
        "split_counts": splits,
        "train_val_overlap_in_checked_ids_or_pixels": False,
        "cluster_basis": cluster_basis,
        "route_coverage": "complete" if len(routes) == sequence_count else "partial" if routes else "unavailable",
        "reference_images_audited": has_references,
        "reference_ids_from_metadata": len(mapped_references),
        "native_width": NATIVE_SIZE[0],
        "native_height": NATIVE_SIZE[1],
    }


def audit(args):
    if args.out.exists():
        raise ValueError(f"output already exists: {args.out}")
    with ExitStack() as stack:
        rgb = Inputs(args.rgb, stack)
        gt = Inputs(args.labels, stack)
        refs = Inputs(args.references, stack) if args.references else rgb
        images = index(rgb, "rgb_anon", "_rgb_anon.png")
        labels = index(gt, "gt", "_gt_labelTrainIds.png")
        masks = index(gt, "gt", "_gt_invIds.png")
        references = index(refs, "rgb_anon", "_rgb_ref_anon.png", reference=True)
        counts = Counter(key[:2] for key in images)
        if counts != EXPECTED:
            raise ValueError(f"unexpected official adverse train/val counts: {dict(sorted(counts.items()))}")
        require_same_keys(images, labels, "Cityscapes train IDs")
        require_same_keys(images, masks, "ACDC invalid-region masks")
        if args.references or references:
            require_same_keys(images, references, "normal-condition reference images")

        frame_counts = Counter(key[3] for key in images)
        duplicates = sorted(frame for frame, count in frame_counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"duplicate adverse frame IDs: {duplicates[:5]}")
        routes = read_mapping(args.routes, "sequence_id", "route_id", {key[2] for key in images})
        mapped_references = read_mapping(args.reference_map, "frame_id", "reference_id", frame_counts.keys())
        rows, checksums = [], {}
        image_hashes, reference_hashes = {}, {}
        for key, image_path in images.items():
            split, weather, sequence, frame_id = key
            row = {
                "split": split, "weather": weather, "sequence_id": sequence, "frame_id": frame_id,
                "input_width": NATIVE_SIZE[0], "input_height": NATIVE_SIZE[1],
                "route_id": routes.get(sequence, ""), "reference_id": mapped_references.get(frame_id, ""),
            }
            for kind, source, path in (
                ("image", rgb, image_path), ("label", gt, labels[key]),
                ("semantic_mask", gt, masks[key]), ("reference", refs, references.get(key)),
            ):
                if path is None:
                    continue
                sha, pixel_sha = inspect_png(source, path, kind)
                row[f"{kind}_path"] = path
                row[f"{kind}_sha256"] = sha
                checksums[f"{kind}/{path}"] = sha
                if kind == "image":
                    image_hashes[frame_id] = pixel_sha
                if kind == "reference":
                    reference_hashes[frame_id] = pixel_sha
                    if not row["reference_id"]:
                        row["reference_id"] = f"pixels-sha256:{pixel_sha}"
            rows.append(row)
        assign_clusters(rows, image_hashes, reference_hashes)
        for role, path in (
            ("rgb", args.rgb), ("labels", args.labels), ("references", args.references),
            ("routes", args.routes), ("reference_map", args.reference_map),
        ):
            if path and path.is_file():
                checksums[f"source/{role}/{path.name}"] = file_sha256(path)
        return rows, checksums, summarize(rows, bool(references), routes, mapped_references)


def write_results(out, rows, checksums, result):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".acdc-audit-", dir=out.parent) as staging:
        stage = Path(staging) / "outputs"
        stage.mkdir()
        with (stage / "split_manifest.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (row["split"], row["frame_id"])))
        with (stage / "inputs.sha256").open("w", encoding="utf-8", newline="\n") as stream:
            for name, sha in sorted(checksums.items()):
                stream.write(f"{sha}  {name}\n")
        result["split_manifest_sha256"] = file_sha256(stage / "split_manifest.tsv")
        result["inputs_sha256"] = file_sha256(stage / "inputs.sha256")
        (stage / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8", newline="\n")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True, help="extracted ACDC/RGB root or official RGB ZIP")
    parser.add_argument("--labels", type=Path, required=True, help="extracted ACDC/GT root or official GT ZIP")
    parser.add_argument("--references", type=Path, help="separate official RGB reference ZIP or directory")
    parser.add_argument("--reference-map", type=Path, help="optional documented frame_id/reference_id TSV")
    parser.add_argument("--routes", type=Path, help="optional documented sequence_id/route_id TSV")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the manifest and audit")
    args = parser.parse_args()
    try:
        rows, checksums, result = audit(args)
        write_results(args.out, rows, checksums, result)
    except (OSError, ValueError, SyntaxError, zipfile.BadZipFile) as error:
        parser.exit(2, f"ACDC input audit failed: {error}\n")
    print(f"Audited {len(rows)} official adverse frames; wrote {args.out}")


if __name__ == "__main__":
    main()
