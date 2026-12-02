"""Retrospective single-view diagnostic on the original 84 rooms, using archived maps only."""
import csv
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DISCOVERY = HERE.parents[3] / "P3/depth_detail_accuracy"
VIEWS = ("O", "coherent_soft", "incoherent_soft")


def read(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    frames = sorted(read(DISCOVERY / "frames.csv"), key=lambda r: r["key"])
    assert len(frames) == len({r["scene"] for r in frames}) == len({r["key"] for r in frames}) == 84
    assert not {r["scene"] for r in frames} & {r["scene"] for r in read(HERE / "frames.csv")}
    audit = {(r["key"], r["view"]): r for r in read(DISCOVERY / "audit.csv")}
    old = {(r["key"], r["policy"]): r for r in read(DISCOVERY / "per_frame.csv")}
    assert len(audit) == len(old) == 252
    lock = json.loads((DISCOVERY / "freeze.json").read_bytes())
    old_runtime = json.loads((DISCOVERY / "runtime.json").read_bytes())
    edits = Path(os.getenv("DISCOVERY_EDIT_CACHE", old_runtime["cache"]))
    original = Path(os.getenv("JUNCTION_CACHE", "/home/data/users/shenc/tta_junction_ownership_v1"))
    archive = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "nyu-depth-png.zip"
    assert file_digest(archive) == lock["archive_sha"]
    assert file_digest(DISCOVERY/"frames.csv") == lock["files"]["frames.csv"]
    rows = []
    residuals = []
    with ZipFile(archive) as data:
        for frame in frames:
            key = frame["key"]
            with Image.open(BytesIO(data.read(frame["truth"]))) as im:
                raw = np.array(im)
            valid = (raw > 0) & (raw <= 10000)
            truth = raw[valid].astype(np.float64)/1000
            maps = {}
            for view in VIEWS:
                record = audit[key, view]
                if view == "O":
                    with np.load(original / (key+"_pred.npz"), allow_pickle=False) as cached:
                        pred = cached["O"]
                else:
                    stem = edits / f"{key}_{view}"
                    pred = np.load(stem.with_suffix(".npy"), allow_pickle=False)
                    assert json.loads(stem.with_suffix(".json").read_bytes()) == [record["input_sha"], record["pred_sha"]]
                assert pred.shape == raw.shape and pred.dtype == np.float32
                assert hashlib.sha256(pred.tobytes(order="C")).hexdigest() == record["pred_sha"]
                maps[view] = pred[valid].astype(np.float64)
                assert np.isfinite(maps[view]).all() and maps[view].min() > 0
            policies = {"O": maps["O"]}
            for view in VIEWS[1:]:
                policies[view] = (maps["O"] + maps[view])*.5
                policies[view.replace("_soft","_single")] = maps[view]
            result = dict(key=key, scene=frame["scene"], n=len(truth))
            for policy, depth in policies.items():
                result[policy] = float(np.mean(abs(truth-depth))*1000)
                if policy in VIEWS:
                    published = old[key, policy]
                    assert int(published["n"]) == len(truth) and published["scene"] == frame["scene"]
                    expected = 1000*float(published["sum_abs_m"])/len(truth)
                    residuals.append(abs(expected-result[policy]))
            rows.append(result)
    assert len(residuals) == 252 and max(residuals) < 1e-8
    rng = np.random.default_rng(20261202)
    draws = rng.integers(84, size=(10000, 84))
    summaries = []
    policy = "incoherent_single"
    for ref in ("O", "incoherent_soft", "coherent_single"):
        gain = np.array([r[ref]-r[policy] for r in rows])
        lo, hi = np.percentile(gain[draws].mean(axis=1), [2.5, 97.5])
        summaries.append(dict(reference=ref, policy=policy, reference_MAE_mm=np.mean([r[ref] for r in rows]),
                              policy_MAE_mm=np.mean([r[policy] for r in rows]), gain_mm=gain.mean(),
                              low_mm=lo, high_mm=hi, rooms=len(rows), improved=int((gain > 0).sum()),
                              worsened=int((gain < 0).sum()), tied=int((gain == 0).sum())))
    write("discovery_single_rooms.csv", rows)
    write("discovery_single_summary.csv", summaries)
    info = dict(analysis="retrospective secondary", scene_overlap=0, rooms=84, verified_maps=len(audit),
                verified_published_MAE=len(residuals), maximum_abs_difference_mm=max(residuals),
                valid_pixels=sum(r["n"] for r in rows), added_forwards=0, bootstrap_draws=len(draws),
                seed=20261202, archive_sha256=lock["archive_sha"],
                source_sha256={name:file_digest(DISCOVERY/name) for name in ("audit.csv","frames.csv","per_frame.csv","freeze.json")})
    (HERE/"discovery_replay.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
