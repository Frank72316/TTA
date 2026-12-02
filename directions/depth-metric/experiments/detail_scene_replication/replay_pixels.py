"""Independently replay all five policies from the NYU GT and cached FP32 depth maps."""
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
VIEWS = ("O", "coherent_soft", "incoherent_soft")


def digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def load_index(name, fields):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in fields)
            assert key not in result
            result[key] = row
        return result


def main():
    frames = load_index("frames.csv", ["key"])
    audit = load_index("audit.csv", ["key", "view"])
    scores = load_index("per_frame.csv", ["key", "policy"])
    runtime = json.loads((HERE / "runtime.json").read_text(encoding="utf8"))
    cache = Path(runtime["cache"])
    frozen = (HERE / "freeze.json").read_bytes()
    assert hashlib.sha256(frozen).hexdigest() == cache.name == runtime["freeze_sha"]
    archive = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "nyu-depth-png.zip"
    archive_digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            archive_digest.update(block)
    assert archive_digest.hexdigest() == json.loads(frozen)["archive_sha"]
    assert len(frames) == len({frame["scene"] for frame in frames.values()}) == 131
    assert len(audit) == len(frames) * 3 and len(scores) == len(frames) * 5
    maxima = dict(mae_mm=0., mse_m2=0., absrel=0., delta1_count=0, ensemble_mse_identity_m2=0.,
                  ensemble_mae_identity_mm=0.)
    total_valid = 0
    with ZipFile(archive) as dataset:
        for (key,), frame in frames.items():
            with Image.open(BytesIO(dataset.read(frame["truth"]))) as image:
                raw_mm = np.asarray(image)
            assert raw_mm.shape == (480, 640) and raw_mm.dtype.kind in "iu"
            mask = (raw_mm > 0) & (raw_mm <= 10000)
            mask_hash = digest(mask)
            truth = raw_mm[mask].astype("float64") / 1000
            total_valid += len(truth)
            pixels = {}
            for view in VIEWS:
                row = audit[key, view]
                assert row["scene"] == frame["scene"]
                with np.load(cache / f"{key}_{view}.npz", allow_pickle=False) as record:
                    prediction = record["depth"]
                    assert prediction.dtype == np.float32 and prediction.shape == raw_mm.shape
                    assert digest(prediction) == str(record["pred_sha"]) == row["pred_sha"]
                    assert str(record["input_sha"]) == row["input_sha"]
                    pixels[view] = prediction[mask].astype("float64")
            for arm in VIEWS[1:]:
                single = arm.replace("_soft", "_single")
                pixels[single] = pixels[arm]
                pixels[arm] = .5 * pixels["O"] + .5 * pixels[single]
            mae = {}
            mse = {}
            for policy, prediction in pixels.items():
                row = scores[key, policy]
                n = int(row["n"])
                assert n == len(truth) and row["mask_sha256"] == mask_hash and row["scene"] == frame["scene"]
                assert np.all(np.isfinite(prediction)) and np.all(prediction > 0)
                difference = truth - prediction
                mae[policy] = np.mean(abs(difference))
                mse[policy] = np.mean(difference**2)
                discrepancy = dict(mae_mm=abs(mae[policy] - float(row["sum_abs_m"])/n)*1000.,
                                   mse_m2=abs(mse[policy] - float(row["sum_sq_m2"])/n),
                                   absrel=abs(np.mean(abs(difference)/truth) - float(row["sum_absrel"])/n),
                                   delta1_count=abs(int(np.count_nonzero((prediction < 1.25*truth) &
                                     (truth < 1.25*prediction))) - int(row["delta1_count"])))
                for field, value in discrepancy.items():
                    maxima[field] = max(maxima[field], value)
            for arm in VIEWS[1:]:
                single = arm.replace("_soft", "_single")
                a = pixels["O"] - truth
                b = pixels[single] - truth
                mae_saved = (mae["O"] + mae[single])/2 - mae[arm]
                mse_saved = (mse["O"] + mse[single])/2 - mse[arm]
                mae_expected = np.where(a*b < 0, np.minimum(abs(a), abs(b)), 0).mean()
                mse_expected = np.mean((a-b)**2)/4
                maxima["ensemble_mae_identity_mm"] = max(maxima["ensemble_mae_identity_mm"], 1000*abs(mae_saved-mae_expected))
                maxima["ensemble_mse_identity_m2"] = max(maxima["ensemble_mse_identity_m2"], abs(mse_saved-mse_expected))
    assert all(v < 1e-8 for v in maxima.values()), maxima
    result = dict(rooms=len(frames), predicted_views_checked=len(audit), room_policies_checked=len(scores),
                  unique_valid_pixels=total_valid, ensemble_identities_checked_per_metric=len(frames)*2,
                  largest_absolute_discrepancies=maxima, archive_sha256=archive_digest.hexdigest(),
                  per_frame_sha256=hashlib.sha256((HERE/"per_frame.csv").read_bytes()).hexdigest(),
                  added_model_forwards=0)
    (HERE / "pixel_replay.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
