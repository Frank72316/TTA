"""Replay the actual RGB edits and verify the mask geometry from neighboring labels."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

import views

HERE = Path(__file__).resolve().parent
LOCS = ("true_rim", "true_core", "shift_rim", "shift_core")


def read(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("prior_intervention", HERE.parent / "superpixel_detail_filter/views.py")
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    frames = read(HERE / "frames.csv")
    tracks = [{(r["key"], r["policy"]): r for r in read(HERE / f"per_{track}.csv")} for track in ("depth", "seg")]
    assert len(frames) == 215 and all(len(t) == 215 * 9 for t in tracks)
    changed_pixels = []
    source = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "nyu-depth-png.zip"
    with ZipFile(source) as z:
        for frame in frames:
            key = frame["key"]
            with Image.open(io.BytesIO(z.read(frame["frame"]))) as im:
                rgb = np.array(im.convert("RGB"))
            edited, _, _ = views.render(rgb, key)
            labels = prior.slic_labels(rgb)
            histograms = []
            for part in ("true", "shift"):
                lab = labels if part == "true" else np.roll(labels, (rgb.shape[0]//2, rgb.shape[1]//2), axis=(0, 1))
                edge = np.zeros(lab.shape, bool)
                dy, dx = lab[1:] != lab[:-1], lab[:, 1:] != lab[:, :-1]
                edge[1:] |= dy
                edge[:-1] |= dy
                edge[:, 1:] |= dx
                edge[:, :-1] |= dx
                dist = distance_transform_edt(~edge) if edge.any() else np.full(edge.shape, np.inf)
                for site in ("rim", "core"):
                    loc = f"{part}_{site}"
                    u = edited[loc + "_soft"].astype(np.int16) - rgb
                    assert np.array_equal(u, rgb.astype(np.int16) - edited[loc + "_sharp"])
                    assert np.array_equal(u[:, :, 0], u[:, :, 1]) and np.array_equal(u[:, :, 0], u[:, :, 2])
                    scalar = u[:, :, 0]
                    pos = scalar != 0
                    assert np.abs(scalar).max() <= 12
                    assert not np.any(pos & ((dist > 2) if site == "rim" else (dist < 7)))
                    histograms.append(np.bincount(scalar.ravel()+12, minlength=25))
            assert all(np.array_equal(histograms[0], h) for h in histograms[1:])
            changed_pixels.append(int(rgb.shape[0]*rgb.shape[1] - histograms[0][12]))
            for policy, image in edited.items():
                sha = hashlib.sha256(image.tobytes()).hexdigest()
                for track in tracks:
                    assert track[key, policy]["rgb_sha"] == sha
    audit = dict(rooms=len(frames), matched_rgb_hashes_per_task=215*9, signed_histogram_matched_rooms=215,
                 sharp_soft_reversals_checked=215*4, true_rim_core_shared_pixels=0, shifted_rim_core_shared_pixels=0,
                 mean_modified_pixels_per_arm=np.mean(changed_pixels), min_modified_pixels=min(changed_pixels),
                 max_modified_pixels=max(changed_pixels), model_forwards=0)
    (HERE / "input_replay.json").write_bytes((json.dumps(audit, indent=2)+"\n").encode())
    print(audit)


if __name__ == "__main__":
    main()
