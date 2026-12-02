"""Freeze the room-disjoint replication by identifiers alone."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PRIOR = ROOT / "P3/depth_detail_accuracy"
SPLIT = ROOT / "P3/depth_pairing_scene_holdout"
SEED = 20261202


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame_order(scene, key):
    return hashlib.sha256(f"{SEED}|{scene}|{key}".encode()).hexdigest(), key


def main():
    official, prior = table(SPLIT / "official_test_scenes.csv"), table(PRIOR / "frames.csv")
    historical = {r["frame_id"] for r in table(SPLIT / "history.csv")}
    prior_rooms = {r["scene"] for r in prior}
    rooms = defaultdict(list)
    for row in official:
        rooms[row["scene"]].append(Path(row["frame"]).stem)
    assert len(rooms) == 215 and len({r["frame"] for r in official}) == len(official) == 654
    assert len(prior_rooms) == len(prior) == 84
    assert all(row["key"] in rooms[row["scene"]] for row in prior)
    selected = []
    for scene in sorted(rooms.keys() - prior_rooms):
        key = min(rooms[scene], key=lambda k: frame_order(scene, k))
        selected.append(dict(key=key, scene=scene, frame=f"nyu-depth-png/images/val/{key}.jpg",
                             truth=f"nyu-depth-png/depth/val/{key}.png", candidates=len(rooms[scene]),
                             used_in_early64_or_later128=int(key in historical)))
    assert len(selected) == 131 and sum(r["candidates"] for r in selected) == 436
    with (HERE / "frames.csv").open("w", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(selected[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    files = ["protocol.md", "frames.csv", "freeze.py", "infer.py", "asus.sh", "analyze.py",
             "../../../../P3/depth_detail_accuracy/frames.csv", "../../../../P3/depth_detail_accuracy/freeze.json",
             "../../../../P3/depth_detail_accuracy/run.py", "../../../../P3/depth_detail_accuracy/analyze.py",
             "../../../../P3/depth_detail_accuracy/runtime.json",
             "../../../../P3/depth_pairing_scene_holdout/official_test_scenes.csv",
             "../../../../P3/depth_pairing_scene_holdout/history.csv",
             "../../../../quality_tta/distortion_cues/intervention.py"]
    baseline = json.loads((PRIOR / "freeze.json").read_text(encoding="utf8"))
    assert digest(HERE / files[-1]) == baseline["files"]["../../quality_tta/distortion_cues/intervention.py"]
    lock = {k: baseline[k] for k in ("model", "revision", "weights", "archive_sha")}
    lock.update(seed=SEED, prior_commit="e9a3f0783d1693d8f3965b4111b4f6b421496062", official_frames=654,
                official_rooms=215, excluded_rooms=len(prior_rooms), eligible_frames=436, selected_rooms=len(selected),
                selected_in_early64_or_later128=sum(r["used_in_early64_or_later128"] for r in selected),
                prior_room_overlap=sorted(prior_rooms & {r["scene"] for r in selected}),
                prior_key_overlap=sorted({r["key"] for r in prior} & {r["key"] for r in selected}),
                files={f: digest(HERE / f) for f in files})
    (HERE / "freeze.json").write_bytes((json.dumps(lock, indent=2) + "\n").encode())
    print({k: lock[k] for k in ("selected_rooms", "prior_room_overlap", "prior_key_overlap",
                                 "selected_in_early64_or_later128")})


if __name__ == "__main__":
    main()
