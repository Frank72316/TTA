"""Deterministic, dose-matched regional luminance-detail interventions on RGB8."""
from hashlib import sha256

import cv2
import numpy as np
from skimage.segmentation import slic


SOFT = ("slic_low", "shifted_low", "grid_low", "pixel_low", "slic_high")


def coherence_and_update(rgb):
    """Use the same structure tensor and signed, gamut-safe detail as the NYU discovery."""
    y = (rgb[:, :, 0] * np.float32(.2126) + rgb[:, :, 1] * np.float32(.7152)
         + rgb[:, :, 2] * np.float32(.0722))

    def smooth(field, sigma):
        return cv2.GaussianBlur(field, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)

    base = smooth(y, 1.2)
    dx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    xx, xy, yy = (smooth(v, 2.5) for v in (dx * dx, dx * dy, dy * dy))
    coherence = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-6)
    headroom = np.minimum(12, np.minimum(rgb, 255 - rgb).min(axis=2)).astype(np.int16)
    delta = np.clip(np.rint(.8 * (y - base)), -headroom, headroom).astype(np.int16)
    return coherence, delta


def slic_labels(rgb):
    return slic(rgb, n_segments=300, compactness=10, sigma=1, start_label=0,
                enforce_connectivity=True, channel_axis=-1, convert2lab=True)


def low_regions(labels, coherence):
    flat = labels.ravel()
    area = np.bincount(flat)
    ids = np.flatnonzero(area)
    means = np.bincount(flat, weights=coherence.ravel())[ids] / area[ids]
    ranked = ids[np.lexsort((ids, means))]
    stop = np.searchsorted(np.cumsum(area[ranked]), (labels.size + 1) // 2)
    selected = np.zeros(len(area), dtype=bool)
    selected[ranked[:stop + 1]] = True
    return selected[labels]


def select_regions(labels, coherence):
    h, w = labels.shape
    # Roll region membership, then score each new region on the unchanged photo.
    shifted = np.roll(labels, (h // 2, w // 2), axis=(0, 1))
    grid = (np.arange(h)[:, None] * 15 // h) * 20 + np.arange(w)[None, :] * 20 // w
    pixel_rank = np.argsort(coherence.ravel(), kind="stable")
    pixels = np.zeros(labels.size, dtype=bool)
    pixels[pixel_rank[:(labels.size + 1) // 2]] = True
    low = low_regions(labels, coherence)
    return {"slic_low": low, "shifted_low": low_regions(shifted, coherence),
            "grid_low": low_regions(grid, coherence), "pixel_low": pixels.reshape(h, w),
            "slic_high": ~low}


def matched_masks(delta, regions, key):
    """For every signed update bin, retain the same attainable count for each arm."""
    bins = delta.ravel()
    eligible = np.flatnonzero(bins)
    seed = int.from_bytes(sha256(str(key).encode("utf8")).digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(seed))
    priority = rng.permutation(eligible)
    # Stable sort preserves one randomized priority order within each bin across arms.
    ranked = priority[np.argsort(bins[priority], kind="stable")]
    breaks = np.flatnonzero(np.diff(bins[ranked])) + 1
    masks = {name: np.zeros(delta.size, dtype=bool) for name in regions}
    candidates = {name: mask.ravel() for name, mask in regions.items()}
    for group in np.split(ranked, breaks):
        by_arm = {name: group[mask[group]] for name, mask in candidates.items()}
        count = min(group.size // 4, *(len(indices) for indices in by_arm.values()))
        for name, indices in by_arm.items():
            masks[name][indices[:count]] = True
    return {name: mask.reshape(delta.shape) for name, mask in masks.items()}


def render(rgb, key):
    """Return (views, scalar diagnostics, modified masks); O retains the source RGB.

    Views are RGB8 HWC; masks are HxW booleans keyed by the five SOFT names.
    Positive/negative luminance changes are shared across RGB channels. Both
    sharp conditions apply exactly the opposite change to their respective masks.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB8 image in HWC order")
    coherence, delta = coherence_and_update(rgb)
    labels = slic_labels(rgb)
    regions = select_regions(labels, coherence)
    masks = matched_masks(delta, regions, key)
    original = rgb.astype(np.int16)
    views = {"O": rgb}
    selected = delta[masks["slic_low"]]
    rms = np.sqrt(np.square(selected.astype(np.float64)).sum() / delta.size)
    diagnostics = {"height": rgb.shape[0], "width": rgb.shape[1], "segments": int(np.unique(labels).size),
                   "pixels_per_arm": int(selected.size), "rms": float(rms)}
    reference_hist = np.bincount(selected + 12, minlength=25)
    for name, mask in masks.items():
        assert np.array_equal(reference_hist, np.bincount(delta[mask] + 12, minlength=25))
        change = (delta * mask)[:, :, None]
        views[name] = (original - change).astype(np.uint8)
        if name in ("slic_low", "shifted_low"):
            views[name.replace("_low", "_sharp")] = (original + change).astype(np.uint8)
        diagnostics[name + "_candidate_px"] = int(np.count_nonzero(regions[name]))
        diagnostics[name + "_mean_coherence"] = float(np.mean(coherence[mask], dtype=np.float64)) if selected.size else None
    return views, diagnostics, masks


def check():
    rng = np.random.default_rng(20261210)
    textured = rng.integers(15, 242, (133, 175, 3), dtype=np.uint8)
    textured[:65] = np.tile(np.arange(175, dtype=np.uint8)[None, :, None], (65, 1, 3))
    for rgb in (textured, np.full_like(textured, 128), np.where(textured > 124, 255, 0).astype(np.uint8)):
        before = rgb.copy()
        views, stats, masks = render(rgb, "synthetic")
        repeat, _, _ = render(rgb, "synthetic")
        assert all(np.array_equal(views[name], repeat[name]) for name in views)
        assert np.array_equal(before, rgb) and np.array_equal(views["O"], rgb)
        assert set(views) == {"O", *SOFT, "slic_sharp", "shifted_sharp"}
        if rgb is textured:
            assert stats["pixels_per_arm"] > 0
        else:
            assert stats["pixels_per_arm"] == 0
        reference_hist = None
        for name in SOFT:
            delivered = views[name].astype(np.int16) - rgb
            scalar = delivered[:, :, 0]
            assert np.max(np.abs(delivered)) <= 12
            assert np.array_equal(scalar, delivered[:, :, 1]) and np.array_equal(scalar, delivered[:, :, 2])
            assert np.array_equal(scalar != 0, masks[name])
            hist = np.bincount(scalar.ravel() + 12, minlength=25)
            assert reference_hist is None or np.array_equal(reference_hist, hist)
            reference_hist = hist
            if name in ("slic_low", "shifted_low"):
                assert np.array_equal(views[name.replace("_low", "_sharp")].astype(np.int16) - rgb, -delivered)
        assert not np.any(masks["slic_low"] & masks["slic_high"])
    print("Synthetic checks passed: reproducibility, signed RGB histograms, gamut, disjoint arms and sharp/soft reversal.")


if __name__ == "__main__":
    check()
