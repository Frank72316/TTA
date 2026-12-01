"""Shared exact tie-aware risk curves and image-weighted cluster inference."""

from functools import lru_cache

import numpy as np


SEED = 20261130
BOOTSTRAPS = 10_000
COVERAGE = np.arange(1, 101)


def risk_groups(scores, losses):
    """Return sufficient statistics in ascending score order."""
    scores = np.asarray(scores, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if scores.ndim != 1 or losses.shape != scores.shape or scores.size == 0:
        raise ValueError("Risk requires matched nonempty pixel vectors")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(losses)):
        raise ValueError("Risk scores and losses must be finite on the shared mask")
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    sizes = np.diff(np.r_[starts, scores.size])
    return sizes.astype(np.uint32), np.add.reduceat(losses[order], starts)


@lru_cache(maxsize=3)
def harmonic(n):
    """H[k] is the sum of reciprocals from 1 through k."""
    h = np.empty(n + 1, dtype=np.float64)
    h[0] = 0
    np.cumsum(np.reciprocal(np.arange(1, n + 1, dtype=np.float64)), out=h[1:])
    return h


def summarize_groups(sizes, sums):
    """Exact expectation when pixel order inside each tied group is uniform."""
    sizes = np.asarray(sizes, dtype=np.int64)
    sums = np.asarray(sums, dtype=np.float64)
    if sizes.ndim != 1 or sums.shape != sizes.shape or sizes.size == 0:
        raise ValueError("Malformed risk groups")
    if np.any(sizes <= 0) or np.any(sums < 0) or not np.all(np.isfinite(sums)):
        raise ValueError("Risk groups need positive sizes and finite nonnegative losses")
    end = np.cumsum(sizes)
    start = end - sizes
    n = int(end[-1])
    end_loss = np.cumsum(sums)
    start_loss = np.r_[0, end_loss[:-1]]
    mean_loss = sums / sizes
    # For retained count k in this group, expected loss is
    # start_loss + (k - start) * mean_loss.
    h = harmonic(n)
    aurc = (end_loss[-1] + np.sum((start_loss - start * mean_loss) * (h[end] - h[start]))) / n
    k = (COVERAGE * n + 99) // 100
    group = np.searchsorted(end, k, side="left")
    curve = (start_loss[group] + (k - start[group]) * mean_loss[group]) / k
    return float(aurc), curve


def grouped_folds(clusters, count=5):
    """Map each scene or route to one reproducible development fold."""
    clusters = sorted(set(clusters))
    if len(clusters) < count:
        raise ValueError(f"Need at least {count} independent development clusters")
    shuffled = np.random.default_rng(SEED).permutation(clusters)
    return {cluster: fold for fold, members in enumerate(np.array_split(shuffled, count))
            for cluster in members}


def paired_cluster_interval(values, clusters, universe=None):
    """Sample whole clusters and expand every sampled image at equal weight."""
    values = np.asarray(values, dtype=np.float64)
    clusters = list(clusters)
    universe = sorted(set(clusters if universe is None else universe))
    if values.shape != (len(clusters),) or not np.all(np.isfinite(values)):
        raise ValueError("Need one finite paired difference per image")
    if not clusters:
        return None
    if len(set(clusters)) == 1:
        return {"gain": float(values.mean()), "ci95": None, "images": len(clusters),
                "clusters": 1, "bootstrap_nonempty": 0}
    positions = {cluster: i for i, cluster in enumerate(universe)}
    indices = [positions[cluster] for cluster in clusters]
    sums = np.bincount(indices, weights=values, minlength=len(universe))
    counts = np.bincount(indices, minlength=len(universe))
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0, BOOTSTRAPS, 256):
        take = rng.integers(len(universe), size=(min(256, BOOTSTRAPS - start), len(universe)))
        denominator = counts[take].sum(axis=1)
        valid = denominator > 0
        draws.append(sums[take[valid]].sum(axis=1) / denominator[valid])
    draws = np.concatenate(draws)
    return {
        "gain": float(values.mean()),
        "ci95": np.percentile(draws, [2.5, 97.5]).tolist() if draws.size else None,
        "images": len(clusters),
        "clusters": len(set(clusters)),
        "bootstrap_nonempty": int(draws.size),
    }
