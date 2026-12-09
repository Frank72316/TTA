"""Visualize the first frozen frame's actual edit supports. CPU only, no model."""
import csv
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from views import coherence_and_update, render, slic_labels


HERE = Path(__file__).resolve().parent
DATA = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))


def first(path):
    with path.open(encoding="utf8", newline="") as f:
        return next(csv.DictReader(f))


def delineate(rgb, labels):
    boundary = np.zeros(labels.shape, bool)
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[:-1] |= labels[:-1] != labels[1:]
    result = rgb.copy()
    result[boundary] = (19, 250, 225)
    return result


def signed_change(view, rgb):
    delta = (view.astype(np.int16) - rgb)[:, :, 0]
    # Map each nonzero magnitude to a visible opacity on the same scale for both arms.
    alpha = np.where(delta != 0, .40 + .60 * np.abs(delta) / 12., 0.)[:, :, None]
    colors = np.where((delta > 0)[:, :, None], [198, 61, 16], [26, 81, 177])
    return np.uint8(np.rint(243 * (1 - alpha) + colors * alpha))


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def main():
    row = first(HERE / "frames.csv")
    key = row["key"]
    with ZipFile(DATA / "nyu-depth-png.zip") as archive:
        with Image.open(BytesIO(archive.read(row["frame"]))) as im:
            rgb = np.array(im.convert("RGB"))
    views, stats, masks = render(rgb, key)
    audit_file = HERE / "dose.csv"
    audit = first(audit_file if audit_file.exists() else HERE / "smoke_dose.csv")
    assert audit["key"] == key
    for arm in ("slic_low", "shifted_low"):
        assert sha256(masks[arm].tobytes()).hexdigest() == audit[arm + "_mask_sha"]
    coherence, _ = coherence_and_update(rgb)
    labels = slic_labels(rgb)
    h, w = labels.shape
    shifted = np.roll(labels, (h // 2, w // 2), axis=(0, 1))
    panels = [
        ("Original RGB", rgb),
        ("Image-aligned superpixels", delineate(rgb, labels)),
        ("Shifted superpixel boundaries", delineate(rgb, shifted)),
        ("Orientation coherence (dark = low)", np.uint8(np.rint(np.clip(coherence, 0, 1) * 255))),
        ("Edits inside selected aligned regions", signed_change(views["slic_low"], rgb)),
        ("Edits inside selected shifted regions", signed_change(views["shifted_low"], rgb)),
    ]
    tile = (480, 360)
    canvas = Image.new("RGB", (1536, 966), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 16), "Where are luminance details attenuated?", font=font(32), fill="#12262d")
    draw.text((32, 61), f"First frozen NYU frame: {key}  /  {row['scene']}     "
              f"{stats['segments']} superpixels     {stats['pixels_per_arm']:,} modified pixels per arm",
              font=font(20), fill="#344953")
    for i, (title, array) in enumerate(panels):
        r, c = divmod(i, 3)
        x, y = 32 + c * 496, 100 + r * 413
        draw.text((x, y), title, font=font(22), fill="#12262d")
        panel = Image.fromarray(array).convert("RGB").resize(tile, Image.Resampling.LANCZOS)
        canvas.paste(panel, (x, y + 32))
    draw.text((32, 921), "Edit maps: orange = brighter, blue = darker, gray = unchanged. "
              "Color saturation increases with magnitude (1 to 12 RGB levels).", font=font(19), fill="#344953")
    out = HERE / "figures/cue_assignment.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    with Image.open(out) as image:
        assert image.size == canvas.size
        image.verify()
    print(f"Verified plotted masks against scoring hashes for {key}; wrote {out}.")


if __name__ == "__main__":
    main()
