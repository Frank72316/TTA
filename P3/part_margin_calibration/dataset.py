"""Verify the frozen CUB archive and construct species-isolated folds."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "P2" / "part_conditioned_tta"
sys.path.insert(0, str(ROOT / "P1" / "baseline"))
from pilot_io import digest, read_csv

VIEWS = ("crown", "wing", "center")
QUERIES = ("crown", "wing")
SIDES = ("A", "B")
N_FOLDS = 5


def verify_inputs():
    manifest = {}
    for line in (HERE / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        expected, path = line.split(maxsplit=1)
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
        manifest[path] = expected
    return manifest


def read_unique(name, fields):
    rows = {}
    for row in read_csv(SOURCE / name):
        key = tuple(row[field] for field in fields)
        if key in rows:
            raise ValueError(f"Repeated key {key} in {name}")
        rows[key] = row
    return rows


def load_archive():
    pair_rows = read_unique("pairs.csv", ("pair_id", "side"))
    scores = read_unique("scores.csv", ("image_id", "view", "query"))
    geometry = read_unique("geometry.csv", ("image_id", "view"))
    pair_ids = sorted({pair for pair, _ in pair_rows})
    images = {row["image_id"] for row in pair_rows.values()}
    if (len(pair_ids), len(pair_rows), len(images)) != (96, 192, 192):
        raise ValueError("Unexpected number of CUB pairs or images")
    if set(scores) != {(i, v, q) for i in images for v in (*VIEWS, "original") for q in QUERIES}:
        raise ValueError("Scores must cover four views and both queries for each image")
    if set(geometry) != {(i, v) for i in images for v in VIEWS}:
        raise ValueError("Geometry must cover each of the three crops for each image")

    observations, evaluation, metadata, visible = [], [], [], []
    for pair in pair_ids:
        candidates = [pair_rows[pair, side] for side in SIDES]
        species = {str(int(row["species"])) for row in candidates}
        if len(species) != 1 or candidates[0]["color"] != candidates[1]["color"]:
            raise ValueError(f"Pair has mismatched species or requested colors: {pair}")
        ids = [row["image_id"] for row in candidates]
        for query in QUERIES:
            label = tuple(row[f"{query}_present"] for row in candidates)
            if label not in (("1", "0"), ("0", "1")):
                raise ValueError(f"Expected one attribute winner for {pair}/{query}")
            metadata.append({"pair_id": pair, "species": next(iter(species)), "image_A": ids[0],
                             "image_B": ids[1], "query": query})
            margins = {}
            for view in (*VIEWS, "original"):
                a, b = (scores[image, view, query] for image in ids)
                expected_prompt = f"The bird has {candidates[0]['color']} plumage on its {query}."
                if ((a["pair_id"], a["side"], a["prompt"]) != (pair, "A", expected_prompt)
                        or (b["pair_id"], b["side"], b["prompt"]) != (pair, "B", expected_prompt)):
                    raise ValueError(f"Unexpected score identity at {pair}/{view}/{query}")
                margins[view] = float(a["score"]) - float(b["score"])
            observations.append([margins[view] for view in VIEWS])
            evaluation.append((margins["original"], 1 if label[0] == "1" else -1))
            visible.append(sum(
                all(geometry[image, view][f"contains_{query}"] == "1" for image in ids)
                for view in VIEWS
            ))

    observed = np.array(observations)
    reference, winners = np.array(evaluation).T
    if not (np.isfinite(observed).all() and np.isfinite(reference).all()):
        raise ValueError("Non-finite source margins")
    if len({row["species"] for row in metadata}) != 76:
        raise ValueError("Expected 76 CUB species")
    return metadata, observed, reference, winners, np.array(visible)


def hash_order(value):
    return sha256(value.encode("utf-8")).digest()


def make_splits(metadata):
    species = np.array([row["species"] for row in metadata])
    counts = Counter(species[::2])
    order = sorted(counts, key=hash_order)
    fold_of = {name: index % N_FOLDS for index, name in enumerate(order)}
    folds = np.array([fold_of[name] for name in species])

    splits, roles = [], []
    for fold in range(N_FOLDS):
        holdout = {name for name in order if fold_of[name] == fold}
        dev = sorted(set(order) - holdout, key=lambda name: hash_order(f"inner-v1:{fold}:{name}"))
        tune = set(dev[::4])
        fit = set(dev) - tune
        partitions = {"holdout": holdout, "fit": fit, "tune": tune}
        splits.append({role: np.isin(species, sorted(names)) for role, names in partitions.items()})
        for role, names in partitions.items():
            roles.extend({"outer_fold": fold, "species": name, "role": role, "pairs": counts[name]}
                         for name in sorted(names, key=int))
    return folds, splits, roles
