"""Record the data manifests, model and exact analysis/inference source before evaluation."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "superpixel_rim_core"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous = json.loads((OLD / "freeze.json").read_bytes())
    paths = ["protocol.md", "frames.csv", "data_audit.json", "nyu_bridge/frames.csv", "nyu_bridge_data.py",
             "dataset.py", "run.py", "analyze.py", "asus.sh", "compare_development.py", "lock.py",
             "../superpixel_detail_filter/views.py", "../superpixel_rim_core/views.py",
             "../superpixel_rim_core/frames.csv", "../superpixel_rim_core/per_depth.csv"]
    names = ["model", "revision", "weights", "archive_sha"]
    obj = {k: previous[k] for k in names}
    obj["nyu_archive_sha256"] = obj.pop("archive_sha")
    obj.update(base="685e01a", dataset="iBims-1 core MAT (VGA)",
               files={p: sha(HERE / p) for p in paths})
    target = HERE / "freeze.json"
    if sys.argv[1:] == ["--verify"]:
        if obj != json.loads(target.read_bytes()):
            raise ValueError("The data, protocol or implementation differs from the frozen run")
        print("Verified freeze", sha(target))
    else:
        target.write_bytes((json.dumps(obj, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
