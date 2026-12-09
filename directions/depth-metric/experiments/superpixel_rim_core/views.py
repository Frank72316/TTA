"""Location- and dose-matched edits around RGB-defined superpixel contours."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


PRIOR_PATH = Path(__file__).resolve().parent.parent / "superpixel_detail_filter/views.py"
spec = importlib.util.spec_from_file_location("superpixel_detail_prior", PRIOR_PATH)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
LOCATIONS = ("true_rim", "true_core", "shift_rim", "shift_core")


def boundary(labels):
    """Mark both endpoints of internal four-neighbor label changes."""
    out = np.zeros(labels.shape, dtype=bool)
    horizontal = labels[:, :-1] != labels[:, 1:]
    vertical = labels[:-1, :] != labels[1:, :]
    out[:, :-1] |= horizontal
    out[:, 1:] |= horizontal
    out[:-1, :] |= vertical
    out[1:, :] |= vertical
    return out


def zones(labels):
    contour = boundary(labels)
    if not contour.any():
        return contour.copy(), ~contour
    distance = distance_transform_edt(~contour)
    return distance <= 2, distance >= 7


def geometry(labels):
    height, width = labels.shape
    shifted = np.roll(labels, (height // 2, width // 2), axis=(0, 1))
    return dict(zip(LOCATIONS, (*zones(labels), *zones(shifted))))


def render(rgb, key):
    """Return RGB8 views, scalar dose diagnostics and actual modified masks."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected H×W×3 uint8 RGB")
    labels = prior.slic_labels(rgb)
    candidates = geometry(labels)
    _, delta = prior.coherence_and_update(rgb)
    masks = prior.matched_masks(delta, candidates, key)
    source = rgb.astype(np.int16)
    views = {"O": rgb}
    reference = np.bincount(delta[masks["true_rim"]] + 12, minlength=25)
    rms = np.sqrt(np.dot(reference, np.arange(-12, 13, dtype=float)**2) / delta.size)
    dose = dict(segments=int(np.unique(labels).size), pixels_per_arm=int(reference.sum()),
                rms=float(rms), height=rgb.shape[0], width=rgb.shape[1])
    for location in LOCATIONS:
        mask = masks[location]
        assert mask.dtype == bool and not np.any(mask & ~candidates[location])
        assert np.array_equal(np.bincount(delta[mask] + 12, minlength=25), reference)
        update = (delta * mask)[:, :, None]
        soft = source - update
        sharp = source + update
        assert np.min(soft) >= 0 and np.max(soft) <= 255
        assert np.min(sharp) >= 0 and np.max(sharp) <= 255
        views[location + "_soft"] = soft.astype(np.uint8)
        views[location + "_sharp"] = sharp.astype(np.uint8)
        delivered = views[location + "_sharp"].astype(np.int16) - source
        assert np.array_equal(delivered[:, :, 0] != 0, mask)
        assert np.array_equal(views[location + "_soft"].astype(np.int16) - source, -delivered)
        dose[location + "_candidate_px"] = int(candidates[location].sum())
    assert not np.any(masks["true_core"] & masks["true_rim"])
    assert not np.any(masks["shift_core"] & masks["shift_rim"])
    return views, dose, masks


def check():
    labels = np.zeros((24, 40), dtype=np.int32)
    rim, core = zones(labels)
    assert not rim.any() and core.all()
    labels[:, 20:] = 1
    cols = np.arange(40)
    dist = np.minimum(np.abs(cols - 19), np.abs(cols - 20))
    rim, core = zones(labels)
    assert np.array_equal(boundary(labels), np.broadcast_to(dist == 0, labels.shape))
    assert np.array_equal(rim, np.broadcast_to(dist <= 2, labels.shape))
    assert np.array_equal(core, np.broadcast_to(dist >= 7, labels.shape))
    assert np.array_equal(boundary(labels.T), boundary(labels).T)
    # A mild, reproducible texture across a large frame leaves interiors in the SLIC tessellation.
    rng = np.random.default_rng(20261210)
    noise = rng.integers(-8, 9, size=(480, 640, 1))
    base = np.linspace(70, 170, 640)[None, :, None]
    rgb = np.broadcast_to(base + noise, (480, 640, 3)).astype(np.uint8)
    views, dose, masks = render(rgb, "geometry-check")
    assert dose["pixels_per_arm"] > 0 and len(views) == 9
    replay, _, _ = render(rgb, "geometry-check")
    assert all(np.array_equal(v, replay[k]) for k, v in views.items())
    assert all(m.sum() == dose["pixels_per_arm"] for m in masks.values())
    flat = np.full_like(rgb, 128)
    flat_views, flat_dose, _ = render(flat, "flat")
    assert flat_dose["pixels_per_arm"] == 0 and all(np.array_equal(flat, v) for v in flat_views.values())
    print("Verified internal contour coordinates, cutoffs, matched edits, reversal and replay.")


if __name__ == "__main__":
    check()
