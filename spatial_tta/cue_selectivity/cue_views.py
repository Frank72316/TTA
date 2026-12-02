"""Energy-matched, full-frame manipulations of spatially band-limited luma and chroma."""
import numpy as np
from scipy.ndimage import gaussian_filter

VIEWS = ("O", "Y_plus", "Y_minus", "C_plus", "C_minus")
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def bands(rgb):
    """Difference of Gaussian low passes in gamma-coded RGB on the unchanged canvas."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 HWC RGB")
    image = image.astype(np.float32)
    size = min(image.shape[:2])
    sigmas = (max(.5, size*.0025), max(1., size*.010))
    fine, coarse = (gaussian_filter(image, (s,s,0), mode="reflect", truncate=4.) for s in sigmas)
    detail = fine-coarse
    neutral = np.sum(detail*LUMA, axis=2, keepdims=True)
    return np.broadcast_to(neutral, detail.shape), detail-neutral


def fit_gamut(field, headroom):
    """One factor per pixel shared by RGB and by both signs, preserving direction."""
    factors = np.minimum(1., np.min(headroom / np.maximum(np.abs(field), 1e-8), axis=-1))
    return field * factors[:,:,None]


def render(rgb):
    y, c = bands(rgb)
    headroom = np.minimum(rgb, 255-rgb).astype(np.float32)
    y, c = [fit_gamut(f,headroom) for f in (y,c)]
    powers = dict(Y=rms(y), C=rms(c))
    target = min(4., powers["Y"], powers["C"])
    base = rgb.astype(np.int16)
    views = {"O":rgb}
    audit = {"sigma_fine":max(.5,min(rgb.shape[:2])*.0025), "sigma_coarse":max(1.,min(rgb.shape[:2])*.010),
             "target_rms":target, "raw_Y":powers["Y"], "raw_C":powers["C"]}
    for label, field in (("Y",y), ("C",c)):
        scaled = field * (target/powers[label] if powers[label] else 0.)
        assert abs(rms(scaled)-target) < 1e-5
        delta = np.rint(scaled).astype(np.int16)
        plus, minus = base+delta, base-delta
        assert plus.min() >= 0 and minus.min() >= 0 and plus.max() <= 255 and minus.max() <= 255
        views[label+"_plus"] = plus.astype(np.uint8)
        views[label+"_minus"] = minus.astype(np.uint8)
        audit[label+"_rms"] = rms(delta)
        audit[label+"_changed_fraction"] = float(np.mean(np.any(delta!=0,axis=2)))
        if label=="Y":
            assert np.array_equal(delta[:,:,0],delta[:,:,1]) and np.array_equal(delta[:,:,0],delta[:,:,2])
        else:
            leak = np.sum(delta*LUMA,axis=2)
            assert np.max(np.abs(leak)) < .501
            audit["C_luma_leak_rms"] = rms(leak)
    return views,audit
