"""Shared image-mask handling, audit artifacts and paired result tables."""

import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from .risk import BOOTSTRAPS, COVERAGE, SEED, paired_cluster_interval, risk_groups, summarize_groups


def digest(path):
    with Path(path).open("rb") as file:
        from hashlib import file_digest

        return file_digest(file, "sha256").hexdigest()


def protocol_identity(track):
    directory = Path(__file__).parent
    implementation = "seg_acdc" if track == "seg_bdd" else track
    paths = [directory / name for name in ("assessment.py", "baseline.py", "risk.py")]
    paths += [directory / implementation / "evaluate.py",
              directory.parent / "doc" / "\u4e0b\u4e00\u8f6e\u53cc\u8f68\u5b9e\u9a8c\u7ec6\u5219.md"]
    paths.extend(sorted((directory / track).glob("protocol.md")))
    return {path.relative_to(directory.parent).as_posix(): digest(path) for path in paths}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows):
    if rows:
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def save_arrays(path, arrays, *, compressed=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as file:
        save = np.savez_compressed if compressed else np.savez
        save(file, **arrays)
    temp.replace(path)


def read_records(path, split_col, cluster_col, frame_col="frame"):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t" if path.suffix == ".tsv" else ","))
    records = []
    frames = set()
    cluster_split = {}
    for row in rows:
        frame, split, cluster = row[frame_col], row[split_col], row[cluster_col]
        if not frame or not split or not cluster or frame in frames:
            raise ValueError(f"Missing ID or duplicate frame in the input manifest: {frame}")
        if cluster_split.setdefault(cluster, split) != split:
            raise ValueError(f"Input cluster crosses splits: {cluster}")
        frames.add(frame)
        records.append({**row, "frame": frame, "split": split, "cluster": cluster})
    if not records:
        raise ValueError("Empty experiment manifest")
    return sorted(records, key=lambda row: row["frame"])


def parts(valid, seeds, unknown=None):
    masks = {"all": valid}
    unknown = np.zeros_like(valid) if unknown is None else valid & unknown
    for steps in (2, 4):
        boundary = binary_dilation(seeds, iterations=steps, mask=valid)
        suffix = "" if steps == 2 else "_4"
        masks["boundary" + suffix] = boundary & valid
        masks["interior" + suffix] = valid & ~boundary & ~unknown
    if unknown.any():
        masks["missing_neighbors"] = unknown
    return masks


def neighbors(valid, changed):
    """Seed both endpoints of each valid vertical or horizontal interface."""
    seeds = np.zeros_like(valid)
    for axis in (0, 1):
        low = [slice(None)] * 2
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        edge = valid[low] & valid[high] & changed(low, high)
        seeds[low] |= edge
        seeds[high] |= edge
    return seeds


def cache_identity(key, identity):
    encoded = json.dumps([key, identity], sort_keys=True, ensure_ascii=True).encode()
    return sha256(encoded).hexdigest()


def evaluate(records, load, out, comparisons, primary, identity, task_aggregate):
    """Score full pixels once and save all groups needed to reproduce each risk row."""
    if not records:
        raise ValueError("No evaluation images")
    if (out / "summary.json").exists():
        raise FileExistsError("Formal scores already exist; use replay for verification")
    out.mkdir(parents=True, exist_ok=True)
    rows, frames, failures = [], [], []
    for i, record in enumerate(records, start=1):
        frame = record["frame"]
        try:
            if len(Path(frame).parts) != 1 or frame in (".", ".."):
                raise ValueError(f"Unsafe frame ID: {frame}")
            layers, endpoints, scores, diagnostics = load(record)
            scores = {**scores}
            arrays = {}
            frame_rows = []
            for target, loss in endpoints.items():
                methods = {**scores, "oracle": loss}
                for layer, region in layers.items():
                    if not region.any():
                        continue
                    errors = loss[region]
                    for method, score in methods.items():
                        sizes, sums = risk_groups(score[region], errors)
                        aurc, curve = summarize_groups(sizes, sums)
                        prefix = f"{target}__{layer}__{method}"
                        arrays[prefix + "__sizes"] = sizes
                        arrays[prefix + "__sums"] = sums if target == "absrel" else sums.astype(np.uint32)
                        frame_rows.append({
                            "frame": frame, "cluster": record["cluster"], "domain": record.get("weather", ""),
                            "target": target, "layer": layer, "method": method, "pixels": int(sizes.sum()),
                            "aurc": aurc, "risk70": float(curve[69]), "risk80": float(curve[79]),
                            "risk90": float(curve[89]), "curve": curve,
                        })
            save_arrays(out / "groups" / (frame + ".npz"), arrays)
            rows.extend(frame_rows)
            frames.append({"frame": frame, "cluster": record["cluster"], **diagnostics,
                           "layer_pixels": {name: int(mask.sum()) for name, mask in layers.items()},
                           "endpoints": list(endpoints)})
        except Exception as exc:
            failures.append({"frame": frame, "cluster": record["cluster"], "message": str(exc)})
        if i == len(records) or i % 10 == 0:
            print(f"Scored {i}/{len(records)} images, {len(failures)} failures", flush=True)

    write_json(out / "failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} frames failed; see {out / 'failures.json'}")
    write_json(out / "frames.json", frames)
    write_csv(out / "per_image.csv", [{k: v for k, v in row.items() if k != "curve"} for row in rows])
    summary, clusters, curves = summarize(records, rows, comparisons, frames)
    summary.update({
        "identity": identity, "primary": primary, "seed": SEED, "bootstrap_draws": BOOTSTRAPS,
        "forward": task_aggregate(frames), "comparisons": comparisons,
        "records": [{"frame": row["frame"], "cluster": row["cluster"], "weather": row.get("weather", "")}
                    for row in records],
    })
    write_csv(out / "per_cluster.csv", clusters)
    write_csv(out / "curves.csv", curves)
    write_json(out / "summary.json", summary)
    return summary


def summarize(records, rows, comparisons, frame_details):
    frame_clusters = {row["frame"]: row["cluster"] for row in records}
    counts = Counter(frame_clusters.values())
    domains = sorted({row["domain"] for row in rows if row["domain"]})
    strata = defaultdict(list)
    for row in rows:
        key = row["target"], row["layer"]
        strata["all", *key].append(row)
        if row["domain"]:
            strata[row["domain"], *key].append(row)

    expected_strata = {(target, layer) for frame in frame_details for target in frame["endpoints"]
                       for layer in frame["layer_pixels"]}
    for domain in ["all", *domains]:
        for target, layer in expected_strata:
            strata.setdefault((domain, target, layer), [])
    summary = {"images": len(records), "clusters": len(counts), "domains": domains, "strata": []}
    cluster_rows, curve_rows = [], []
    for (domain, target, layer), group in sorted(strata.items()):
        expected = [r for r in records if domain == "all" or r.get("weather") == domain]
        universe = [r["cluster"] for r in expected]
        by_method = defaultdict(dict)
        for row in group:
            frame = row["frame"]
            if frame in by_method[row["method"]]:
                raise ValueError(f"Duplicate score for {frame}")
            by_method[row["method"]][frame] = row
        frames = sorted(by_method.get("oracle", {}))
        if any(set(values) != set(frames) for values in by_method.values()):
            raise ValueError("Score methods require identical valid images for each stratum")
        clusters = {frame_clusters[frame] for frame in frames}
        pixel_counts = by_method.get("oracle", {})
        result = {
            "domain": domain, "target": target, "layer": layer, "images": len(frames),
            "clusters": len(clusters), "empty_images": len(expected) - len(frames),
            "max_cluster_share": max(Counter(frame_clusters[f] for f in frames).values()) / len(frames) if frames else None,
            "pixels": sum(row["pixels"] for row in pixel_counts.values()), "methods": {}, "contrasts": {},
        }

        for method, values in sorted(by_method.items()):
            fields = ("aurc", "risk70", "risk80", "risk90")
            result["methods"][method] = {key: float(np.mean([values[f][key] for f in frames])) for key in fields}
            if all("curve" in values[frame] for frame in frames):
                curve = np.mean([values[f]["curve"] for f in frames], axis=0)
                curve_rows.extend({"domain": domain, "target": target, "layer": layer, "method": method,
                                   "coverage_percent": int(c), "risk": float(r)} for c, r in zip(COVERAGE, curve))
            matches = defaultdict(list)
            for frame in frames:
                matches[frame_clusters[frame]].append(values[frame])
            for cluster, observations in sorted(matches.items()):
                cluster_rows.append({
                    "domain": domain, "target": target, "layer": layer, "method": method,
                    "cluster": cluster, "images": len(observations), "pixels": sum(r["pixels"] for r in observations),
                    **{key: float(np.mean([r[key] for r in observations])) for key in fields},
                })
        for baseline, alternative in comparisons if frames else ():
            gain = [by_method[baseline][f]["aurc"] - by_method[alternative][f]["aurc"] for f in frames]
            result["contrasts"][f"{baseline} - {alternative}"] = paired_cluster_interval(
                gain, [frame_clusters[f] for f in frames], universe
            )
        summary["strata"].append(result)
    return summary, cluster_rows, curve_rows


def compare(expected, rebuilt):
    if isinstance(expected, dict):
        if expected.keys() != rebuilt.keys():
            raise ValueError("Replayed fields differ")
        for key in expected:
            compare(expected[key], rebuilt[key])
    elif isinstance(expected, list):
        if len(expected) != len(rebuilt):
            raise ValueError("Replayed list lengths differ")
        for left, right in zip(expected, rebuilt):
            compare(left, right)
    elif isinstance(expected, float):
        np.testing.assert_allclose(expected, rebuilt, rtol=0, atol=1e-8)
    elif expected != rebuilt:
        raise ValueError(f"Replayed value differs: {expected} != {rebuilt}")


def replay(out, task_aggregate):
    """Recalculate integer coverage, AURC, curves and paired intervals on CPU."""
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    with (out / "per_image.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["frame"]].append(row)
    for frame, frame_rows in by_frame.items():
        with np.load(out / "groups" / (frame + ".npz"), allow_pickle=False) as groups:
            for row in frame_rows:
                prefix = "__".join(row[key] for key in ("target", "layer", "method"))
                sizes, sums = groups[prefix + "__sizes"], groups[prefix + "__sums"]
                aurc, curve = summarize_groups(sizes, sums)
                if int(sizes.sum()) != int(row["pixels"]):
                    raise ValueError(f"Replayed pixel count differs for {frame} {prefix}")
                row["pixels"] = int(row["pixels"])
                for key, expected in {"aurc": aurc, "risk70": curve[69], "risk80": curve[79],
                                      "risk90": curve[89]}.items():
                    np.testing.assert_allclose(float(row[key]), expected, rtol=0, atol=1e-8)
                    row[key] = float(expected)
                row["curve"] = curve
    details = json.loads((out / "frames.json").read_text(encoding="utf-8"))
    if {frame["frame"] for frame in details} != {row["frame"] for row in summary["records"]}:
        raise ValueError("Replayed frame coverage differs")
    rebuilt, clusters, curves = summarize(summary["records"], rows, summary["comparisons"], details)
    compare(summary["strata"], rebuilt["strata"])
    compare(summary["forward"], task_aggregate(details))
    for name, recomputed in [("per_cluster.csv", clusters), ("curves.csv", curves)]:
        with (out / name).open(encoding="utf-8", newline="") as file:
            archived = list(csv.DictReader(file))
        if len(archived) != len(recomputed):
            raise ValueError(f"Replayed row count differs in {name}")
        for left, right in zip(archived, recomputed):
            typed = {k: float(left[k]) if isinstance(v, float) else left[k] for k, v in right.items()}
            compare(typed, {k: v if isinstance(v, float) else str(v) for k, v in right.items()})
    print(f"CPU replay verified {len(rows)} image risk rows, {len(clusters)} cluster rows and "
          f"{len(summary['strata'])} strata")
