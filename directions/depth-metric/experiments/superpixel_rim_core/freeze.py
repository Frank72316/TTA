"""Bind the unchanged manifest and inherited experimental dependencies."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "superpixel_detail_filter"


def main():
    prior = json.loads((PRIOR / "freeze.json").read_bytes())
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha(PRIOR / "frames.csv") == prior["files"]["frames.csv"]
    (HERE / "frames.csv").write_bytes((PRIOR / "frames.csv").read_bytes())
    with (HERE / "frames.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["key"] for r in rows}) == len({r["scene"] for r in rows}) == 215
    files = ["protocol.md", "freeze.py", "frames.csv", "views.py", "run.py", "analyze.py", "asus.sh"]
    files.extend("../superpixel_detail_filter/" + name for name in
                 ("freeze.json", "views.py", "run.py", "seg_run.py", "per_frame.csv", "per_frame_seg.csv"))
    files.extend(name for name in prior["files"] if name.startswith("../../../../"))
    lock = {k: v for k, v in prior.items() if k not in ("base", "files")}
    lock.update(base="11ba467", files={name: sha(HERE / name) for name in files})
    (HERE / "freeze.json").write_bytes((json.dumps(lock, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
