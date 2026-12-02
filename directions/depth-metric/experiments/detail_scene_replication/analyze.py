"""Recompute paired, room-level absolute depth accuracy from the five policies' pixel sums."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from P3.depth_detail_accuracy.analyze import METRICS, metrics, read, summarize, write

POLICIES = ("O", "incoherent_soft", "coherent_soft", "incoherent_single", "coherent_single")
COMPARISONS = (
    ("O", "incoherent_soft"),                 # primary MAE gain
    ("coherent_soft", "incoherent_soft"),     # equal-budget spatial control
    ("O", "coherent_soft"),
    ("O", "incoherent_single"),
    ("O", "coherent_single"),
    ("incoherent_single", "incoherent_soft"), # incremental benefit of using the original
    ("coherent_single", "coherent_soft"),
    ("coherent_single", "incoherent_single"),
)
SEED = 20261202
REPLICATES = 10000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frames():
    frames = read(HERE / "frames.csv")
    old = read(REPO / "P3/depth_detail_accuracy/frames.csv")
    official = read(REPO / "P3/depth_pairing_scene_holdout/official_test_scenes.csv")
    official_rooms = {row["scene"] for row in official}
    room_by_file = {row["frame"]: row["scene"] for row in official}
    assert len(official) == len(room_by_file) == 654 and len(official_rooms) == 215
    for manifest in (frames, old):
        for row in manifest:
            assert room_by_file[row["frame"]] == row["scene"]
            assert Path(row["frame"]).stem == Path(row["truth"]).stem == row["key"]
    expected = {row["key"]: row["scene"] for row in frames}
    rooms, old_rooms = set(expected.values()), {row["scene"] for row in old}
    old_keys = {row["key"] for row in old}
    assert len(old) == len(old_keys) == len(old_rooms) == 84
    assert len(frames) == len(expected) == len(rooms) == 131
    assert rooms == official_rooms - old_rooms
    assert not old_keys.intersection(expected)
    return expected


def collect_metrics(expected):
    cells, masks = {}, {}
    for row in read(HERE / "per_frame.csv"):
        key, policy = row["key"], row["policy"]
        assert expected[key] == row["scene"] and policy in POLICIES
        assert (key, policy) not in cells
        values = metrics(row)
        n = int(row["n"])
        assert 0 < n <= 640 * 480 and all(np.isfinite(v) for v in values.values())
        assert 0 <= values["delta1_percent"] <= 100
        cells[key, policy] = dict(key=key, scene=expected[key], policy=policy, n=n, **values)
        digest = row["mask_sha256"]
        assert len(digest) == 64 and set(digest) <= set("abcdef0123456789")
        masks[key, policy] = digest
    assert set(cells) == {(key, p) for key in expected for p in POLICIES}
    for key in expected:
        assert len({cells[key, p]["n"] for p in POLICIES}) == 1
        assert len({masks[key, p] for p in POLICIES}) == 1
        for arm in ("incoherent", "coherent"):
            single, fused, original = (cells[key, policy] for policy in (arm + "_single", arm + "_soft", "O"))
            # Pixelwise averaging cannot exceed the average losses for convex MAE and MSE.
            assert fused["mae_mm"] <= (single["mae_mm"] + original["mae_mm"]) / 2 + 1e-7
            assert fused["rmse_mm"] ** 2 <= (single["rmse_mm"] ** 2 + original["rmse_mm"] ** 2) / 2 + 1e-6
    return cells


def analyze():
    expected = verify_frames()
    cells = collect_metrics(expected)
    keys = sorted(expected)
    write(HERE / "room_metrics.csv", [cells[key, p] for key in keys for p in POLICIES])
    draws = np.random.default_rng(SEED).integers(len(keys), size=(REPLICATES, len(keys)))
    rows = []
    for metric in METRICS:
        values = {p: np.array([cells[key, p][metric] for key in keys], dtype=np.float64) for p in POLICIES}
        for policy in POLICIES:
            rows.append(dict(metric=metric, quantity="absolute", reference="", policy=policy, rooms=len(keys),
                             **summarize(values[policy], draws), improved="", worsened="", tied=""))
        for reference, policy in COMPARISONS:
            gain = values[reference] - values[policy]
            if metric == "delta1_percent":
                gain = -gain
            good, bad, tie = (int(mask.sum()) for mask in (gain > 0, gain < 0, gain == 0))
            assert good + bad + tie == len(keys)
            rows.append(dict(metric=metric, quantity="gain", reference=reference, policy=policy, rooms=len(keys),
                             **summarize(gain, draws), improved=good, worsened=bad, tied=tie))
    assert len(rows) == len(METRICS) * (len(POLICIES) + len(COMPARISONS))
    write(HERE / "summary.csv", rows)
    verification = dict(rooms=len(keys), scenes_in_previous=84, shared_rooms=0, shared_frames=0,
                        official_test_rooms=215, rows=len(cells), shared_valid_counts=True,
                        pixel_mask_hashes_compared=True, unique_valid_pixels=sum(cells[k, "O"]["n"] for k in keys),
                        convexity_policy_pairs_checked=2 * len(keys), metric_units=dict(mae_mm="mm", rmse_mm="mm",
                        absrel="ratio", delta1_percent="percent"), bootstrap_unit="room",
                        bootstrap_samples=REPLICATES, seed=SEED,
                        sha256={name: sha(HERE / name) for name in ("frames.csv", "per_frame.csv", "room_metrics.csv", "summary.csv")})
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf8")
    print(next(r for r in rows if (r["metric"], r["reference"], r["policy"]) == ("mae_mm", "O", "incoherent_soft")))


if __name__ == "__main__":
    analyze()
