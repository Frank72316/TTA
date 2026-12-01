"""Audit BDD100K semantic inputs and freeze a metadata-only adverse holdout."""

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
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


SEED = 20261130
OFFICIAL_COUNTS = {"train": 7000, "val": 1000}
NATIVE_SIZE = (1280, 720)
FRAME_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{8}")
WEATHER = {"rainy", "snowy", "clear", "overcast", "undefined", "partly cloudy", "foggy"}
TIME = {"daytime", "night", "dawn/dusk", "undefined"}
ADVERSE = {"rainy": "rain", "snowy": "snow", "foggy": "fog"}
ATTR_KEYS = ("weather", "timeofday", "scene")
ARCHIVES = {
    "rgb": ("10K Images/bdd100k_images_10k.zip", "08f26aecceda982568063d3d5873378e"),
    "labels": ("Segmentation/bdd100k_sem_seg_labels_trainval.zip", "9a2968dde3345eeb689cffb1e26f9c78"),
    "attributes": ("Detection 2020 Labels/bdd100k_det_20_labels_trainval.zip", "b86a3e1b7edbcad421b7dad2b3987c94"),
    "legacy_attributes": ("Labels/bdd100k_labels_release.zip", "e21be3e7d6a07ee439faf61e769667e4"),
}
FIELDS = (
    "split", "official_split", "frame_id", "image_path", "label_path", "weather",
    "cluster_id", "input_width", "input_height", "image_sha256", "label_sha256",
    "filename_prefix", "image_pixels_sha256", "source_weather", "timeofday", "scene",
    "attributes_split", "selection",
)


def file_hashes(path):
    sha256, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def index_frames(archive, prefix, suffix):
    indexed = {}
    for info in archive.infolist():
        path = info.filename
        if not path.startswith(prefix) or not path.endswith(suffix):
            continue
        split, _, filename = path[len(prefix):].partition("/")
        frame_id = filename.removesuffix(suffix).lower()
        if split == "test" and prefix == "bdd100k/images/10k/":
            continue
        if split not in OFFICIAL_COUNTS or not FRAME_ID.fullmatch(frame_id):
            raise ValueError(f"Unexpected official BDD sequence member: {path}")
        if frame_id in indexed or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"Duplicate or symbolic BDD sequence member: {path}")
        indexed[frame_id] = (split, path)
    counts = Counter(split for split, _ in indexed.values())
    if counts != OFFICIAL_COUNTS:
        raise ValueError(f"Unexpected member counts for {prefix}: {dict(counts)}")
    return indexed


def iter_frames(archive, path):
    """Read one detection JSON frame at a time."""
    decoder = json.JSONDecoder()
    with archive.open(path) as binary, io.TextIOWrapper(binary, encoding="utf-8") as stream:
        chunk = stream.read(1 << 16)
        opening = re.match(r"\s*\[", chunk)
        if not opening:
            raise ValueError(f"Expected a JSON array in {path}")
        cursor = opening.end()
        while True:
            if len(chunk) - cursor < 1 << 15:
                chunk = chunk[cursor:] + stream.read(1 << 16)
                cursor = 0
            while cursor < len(chunk) and (chunk[cursor].isspace() or chunk[cursor] == ","):
                cursor += 1
            if cursor == len(chunk):
                raise ValueError(f"Truncated JSON array in {path}")
            if chunk[cursor] == "]":
                return
            while True:
                try:
                    record, cursor = decoder.raw_decode(chunk, cursor)
                except json.JSONDecodeError:
                    tail = stream.read(1 << 16)
                    if not tail or len(chunk) > 32 << 20:
                        raise
                    chunk += tail
                else:
                    break
            yield record


def load_attributes(path, template, known_ids):
    matches = {}
    with zipfile.ZipFile(path) as archive:
        for split in OFFICIAL_COUNTS:
            for record in iter_frames(archive, template.format(split)):
                frame_id = record["name"].removesuffix(".jpg").lower()
                if frame_id not in known_ids:
                    continue
                if frame_id in matches:
                    raise ValueError(f"Duplicate attribute ID in {path}: {frame_id}")
                values = record.get("attributes") or {}
                attributes = tuple(values.get(key) or "" for key in ATTR_KEYS)
                if attributes[0] not in WEATHER or attributes[1] not in TIME:
                    raise ValueError(f"Unexpected official attribute dialect for {frame_id}: {attributes}")
                matches[frame_id] = (split, *attributes)
    return matches


def inspect_rle_metadata(archive):
    result = {}
    for split, expected in OFFICIAL_COUNTS.items():
        path = f"bdd100k/labels/sem_seg/rles/sem_seg_{split}.json"
        counts = Counter()
        with archive.open(path) as stream:
            for line in stream:
                for field in ("videoName", "frameIndex"):
                    prefix = f'      "{field}": '.encode()
                    if line.startswith(prefix):
                        counts[field] += 1
                        counts[field + "_nonnull"] += int(not line[len(prefix):].startswith(b"null"))
        if counts["videoName"] != expected or counts["frameIndex"] != expected:
            raise ValueError(f"Unexpected semantic RLE metadata for {split}: {dict(counts)}")
        if counts["videoName_nonnull"] or counts["frameIndex_nonnull"]:
            raise ValueError("Semantic archive now exposes sequence metadata. Audit grouping before running.")
        result[split] = dict(counts)
    return result


def inspect_image(raw, path, label=False):
    with Image.open(io.BytesIO(raw)) as image:
        expected = ("PNG", {"L", "P"}) if label else ("JPEG", {"RGB"})
        if (image.format != expected[0] or image.mode not in expected[1] or image.size != NATIVE_SIZE
                or getattr(image, "n_frames", 1) != 1):
            raise ValueError(f"Unexpected BDD format or grid in {path}: {image.format} {image.mode} {image.size}")
        if label:
            colors = image.getcolors(256)
            if colors is None or any(value not in range(19) and value != 255 for _, value in colors):
                raise ValueError(f"Unexpected Cityscapes train IDs in {path}")
            pixel_sha = ""
        else:
            pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    return hashlib.sha256(raw).hexdigest(), pixel_sha


def classify(attributes):
    if attributes is None:
        return "", "missing_frame_attributes"
    _, weather, timeofday, _ = attributes
    if timeofday == "night":
        return "night", "adverse_candidate"
    if timeofday == "undefined" or weather == "undefined":
        return "", "undefined_weather_or_time"
    if weather in ADVERSE:
        return ADVERSE[weather], "adverse_candidate"
    return "", "non_adverse"


def audit_rows(rgb, labels, images, masks, attributes):
    rows = []
    for frame_id, (official_split, image_path) in sorted(images.items()):
        label_path = masks[frame_id][1]
        image_sha, pixel_sha = inspect_image(rgb.read(image_path), image_path)
        label_sha, _ = inspect_image(labels.read(label_path), label_path, label=True)
        attrs = attributes.get(frame_id)
        attr_split, raw_weather, timeofday, scene = attrs or ("", "", "", "")
        weather, selection = classify(attrs)
        rows.append({
            "split": "", "official_split": official_split, "frame_id": frame_id,
            "image_path": image_path, "label_path": label_path, "weather": weather,
            "input_width": NATIVE_SIZE[0], "input_height": NATIVE_SIZE[1],
            "image_sha256": image_sha, "label_sha256": label_sha, "image_pixels_sha256": pixel_sha,
            "filename_prefix": frame_id[:8], "source_weather": raw_weather, "timeofday": timeofday,
            "scene": scene, "attributes_split": attr_split, "selection": selection,
        })
    return rows


def assign_clusters(rows):
    parents = {row["filename_prefix"]: row["filename_prefix"] for row in rows}

    def root(prefix):
        while parents[prefix] != prefix:
            prefix = parents[prefix]
        return prefix

    pixels = {}
    for row in rows:
        prefix = row["filename_prefix"]
        other = pixels.setdefault(row["image_pixels_sha256"], prefix)
        left, right = sorted((root(prefix), root(other)))
        parents[right] = left
    for row in rows:
        row["cluster_id"] = root(row["filename_prefix"])
    return len(rows) - len(pixels)


def freeze_split(rows):
    groups = defaultdict(Counter)
    for row in rows:
        if row["official_split"] == "train" and row["weather"]:
            groups[row["cluster_id"]][row["weather"]] += 1
    by_dominant = defaultdict(list)
    for cluster, counts in groups.items():
        dominant = min(counts, key=lambda weather: (-counts[weather], weather))
        by_dominant[dominant].append(cluster)

    holdout = set()
    for weather, clusters in by_dominant.items():
        ranked = sorted(
            clusters,
            key=lambda cluster: hashlib.sha256(f"{SEED}:{weather}:{cluster}".encode()).digest(),
        )
        take = max(1, (len(ranked) + 1) // 3)
        holdout.update(ranked[:take])
    selected = []
    for row in rows:
        if row["official_split"] == "val":
            row["selection"] = "official_val_outside_custom_split"
        elif row["selection"] == "adverse_candidate":
            row["split"] = "val" if row["cluster_id"] in holdout else "train"
            row["selection"] = "selected_" + row["split"]
            selected.append(row)
    if {row["split"] for row in selected} != set(OFFICIAL_COUNTS):
        raise ValueError("The adverse subset does not support both development and holdout")
    return selected


def split_summary(rows):
    result = {}
    for split in OFFICIAL_COUNTS:
        group = [row for row in rows if row["split"] == split]
        counts = Counter(row["cluster_id"] for row in group)
        result[split] = {
            "frames": len(group), "clusters": len(counts),
            "weather_frames": dict(Counter(row["weather"] for row in group)),
            "largest_cluster_frames": max(counts.values()),
            "largest_cluster_fraction": max(counts.values()) / len(group),
        }
    return result


def make_inventory(rows):
    result = {}
    for split in OFFICIAL_COUNTS:
        group = [row for row in rows if row["official_split"] == split]
        matched = sum(bool(row["attributes_split"]) for row in group)
        result[split] = {
            "frames": len(group), "attributes_matched": matched,
            "attributes_missing": len(group) - matched,
            "prefixes": len({row["filename_prefix"] for row in group}),
            "clusters": len({row["cluster_id"] for row in group}),
            "selection_counts": dict(Counter(row["selection"] for row in group)),
        }
    return result


def crossing_groups(rows, key):
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row[key]].add(row["official_split"])
    return sorted(group for group, splits in group_splits.items() if len(splits) > 1)


def write_tables(out, rows, selected, source_info, result):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bdd-audit-", dir=out.parent) as staging:
        stage = Path(staging) / "outputs"
        stage.mkdir()
        for filename, records in (("inventory.tsv", rows), ("split_manifest.tsv", selected)):
            with (stage / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(sorted(records, key=lambda row: (row["split"], row["frame_id"])))
        with (stage / "inputs.sha256").open("w", encoding="utf-8", newline="\n") as stream:
            for role, source in sorted(source_info.items()):
                stream.write(f"{source['sha256']}  source/{role}/{source['archive_name']}\n")
            for row in rows:
                stream.write(f"{row['image_sha256']}  image/{row['image_path']}\n")
                stream.write(f"{row['label_sha256']}  label/{row['label_path']}\n")
        for field, name in (("split_manifest", "split_manifest.tsv"), ("inventory", "inventory.tsv"),
                            ("inputs", "inputs.sha256")):
            result[field + "_sha256"] = file_hashes(stage / name)[0]
        (stage / "audit.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ARCHIVES:
        parser.add_argument("--" + role.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-tar", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    source_info = {}
    for role, (member, expected_md5) in ARCHIVES.items():
        file = getattr(args, role)
        sha256, md5 = file_hashes(file)
        if md5 != expected_md5:
            raise ValueError(f"{role} archive MD5 does not match official BDD100K release: {md5}")
        source_info[role] = {
            "archive_name": file.name, "bytes": file.stat().st_size, "md5": md5,
            "sha256": sha256, "original_tar_member": "BDD100K/" + member,
        }

    with zipfile.ZipFile(args.rgb) as rgb, zipfile.ZipFile(args.labels) as masks:
        images = index_frames(rgb, "bdd100k/images/10k/", ".jpg")
        labels = index_frames(masks, "bdd100k/labels/sem_seg/masks/", ".png")
        if {key: split for key, (split, _) in images.items()} != {
            key: split for key, (split, _) in labels.items()
        }:
            raise ValueError("BDD semantic image and mask IDs or splits differ")
        attributes = load_attributes(args.attributes, "bdd100k/labels/det_20/det_{}.json", images)
        legacy = load_attributes(args.legacy_attributes, "bdd100k/labels/bdd100k_labels_images_{}.json", images)
        if attributes != legacy:
            raise ValueError("The official 2020 and 2018 metadata matches or attributes disagree")
        rle = inspect_rle_metadata(masks)
        rows = audit_rows(rgb, masks, images, labels, attributes)

    duplicate_pixels = assign_clusters(rows)
    selected = freeze_split(rows)
    result = {
        "dataset": "BDD100K",
        "scope": "custom adverse prefix-cluster holdout within official semantic train",
        "split_seed": SEED,
        "cluster_basis": ["eight_hex_filename_prefix_proxy", "exact_decoded_rgb_equality"],
        "split_allocation": "rank each cluster by SHA-256 of seed:dominant weather:cluster; take a rounded third per dominant weather, at least one",
        "sequence_metadata": rle,
        "metadata_joint_counts": {
            split: [
                {"timeofday": timeofday, "source_weather": weather, "frames": count}
                for (timeofday, weather), count in sorted(Counter(
                    (row["timeofday"], row["source_weather"])
                    for row in rows if row["official_split"] == split
                ).items())
            ]
            for split in OFFICIAL_COUNTS
        },
        "metadata_sources_agree": True,
        "official_split_inventory": make_inventory(rows),
        "split_counts": split_summary(selected),
        "official_split_crossing_prefixes": crossing_groups(rows, "filename_prefix"),
        "official_split_crossing_clusters": crossing_groups(rows, "cluster_id"),
        "official_split_crossing_identical_pixels": crossing_groups(rows, "image_pixels_sha256"),
        "exact_duplicate_rows": duplicate_pixels,
        "archive_provenance": source_info,
    }
    if args.original_tar:
        result["original_tar"] = {"archive_name": args.original_tar.name, "bytes": args.original_tar.stat().st_size}
    write_tables(args.out, rows, selected, source_info, result)
    print(json.dumps(result["split_counts"], indent=2))


if __name__ == "__main__":
    main()
