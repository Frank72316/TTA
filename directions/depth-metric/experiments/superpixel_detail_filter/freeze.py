"""Assemble the two existing one-frame-per-room manifests before prediction."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = "../../../.."
OLD = ROOT + "/P3/depth_detail_accuracy"
SEG = ROOT + "/spatial_tta/cue_selectivity/seg"


def freeze():
    sources = {OLD + "/frames.csv": "old84", "../detail_scene_replication/frames.csv": "new131"}
    rows = []
    for path, cohort in sources.items():
        with (HERE / path).open(encoding="utf8", newline="") as fh:
            for row in csv.DictReader(fh):
                rows.append(dict(key=row["key"], scene=row["scene"], frame=row["frame"],
                                 truth=row["truth"], cohort=cohort))
    assert len(rows) == len({r["scene"] for r in rows}) == len({r["key"] for r in rows}) == 215
    rows.sort(key=lambda r: r["key"])
    with (HERE / "frames.csv").open("w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    files = [*sources, OLD + "/freeze.json", SEG + "/freeze.json", SEG + "/run.py",
             ROOT + "/spatial_tta/cue_selectivity/cue_views.py", ROOT + "/P3/depth_bias_regions/measure.py",
             "frames.csv", "protocol.md", "freeze.py", "views.py", "run.py", "seg_run.py", "analyze.py", "asus.sh"]
    prior = json.loads((HERE / OLD / "freeze.json").read_bytes())
    seg = json.loads((HERE / SEG / "freeze.json").read_bytes())
    lock = dict(base="265c6c4", rooms=215, theory_pdf_sha256="c706bd4d15db9812f9d5d96a018023617139dd7a4d47ea686ea7156e8b617215",
                archive_sha=prior["archive_sha"], model=prior["model"], revision=prior["revision"],
                weights=prior["weights"], seg_model=seg["model"], seg_revision=seg["revision"],
                seg_weights=seg["weights"], labels_sha=seg["labels_sha"],
                files={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files})
    (HERE / "freeze.json").write_bytes((json.dumps(lock, indent=2) + "\n").encode())


if __name__ == "__main__":
    freeze()
