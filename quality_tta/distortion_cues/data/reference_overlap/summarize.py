"""Create the content-level inclusion flags from the reference-only audit."""
import csv
import json
from pathlib import Path

from audit import write


def positive_matches(folder, filename):
    with (folder / filename).open(encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if r["matched"] == "True"]


def summarize(folder):
    cross = positive_matches(folder, "KADID_TID.csv")
    live = positive_matches(folder, "TID_LIVE_refs.csv")
    rows, counts = [], {}
    for ref in range(1, 26):
        stem = f"i{ref:02d}.bmp"
        lm = [r["reference_b"] for r in live if r["reference_a"] == stem]
        km = [r["reference_a"] for r in cross if r["reference_b"] == stem]
        rows.append(dict(tid_ref_id=ref, tid_file=stem,
                         live_match=int(bool(lm)), live_files="|".join(lm),
                         kadid_match=int(bool(km)), kadid_files="|".join(km)))
    write(folder / "tid_status.csv", rows)
    for pair in ("KADID_TID", "KADID_LIVE_refs", "TID_LIVE_refs", "positive_controls"):
        with (folder / f"{pair}.csv").open(encoding="utf-8") as stream:
            data = list(csv.DictReader(stream))
        counts[pair] = {"compared": len(data), "matched": sum(r["matched"] == "True" for r in data)}
    (folder / "counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    summarize(parser.parse_args().out)
