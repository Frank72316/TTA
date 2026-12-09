"""Draw the contours and actual modified pixels for the first frozen room."""
import csv
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from views import LOCATIONS, boundary, prior, render


HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def make_panel(rgb, overlay, color, dim):
    out = np.rint(rgb * dim).astype(np.uint8)
    out[overlay] = color
    return Image.fromarray(out).resize((520, 390), Image.Resampling.LANCZOS)


def main():
    row = read(HERE / "frames.csv")[0]
    key = row["key"]
    path = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data")) / "nyu-depth-png.zip"
    with ZipFile(path) as z:
        with Image.open(io.BytesIO(z.read(row["frame"]))) as src:
            rgb = np.asarray(src.convert("RGB"))
    views, stats, masks = render(rgb, key)
    score_file = next(p for p in (HERE / "per_depth.csv", HERE / "smoke_per_depth.csv") if p.exists())
    hashes = {r["policy"]: r["rgb_sha"] for r in read(score_file) if r["key"] == key}
    for loc in LOCATIONS:
        view = views[loc + "_soft"]
        assert hashlib.sha256(view.tobytes()).hexdigest() == hashes[loc + "_soft"]
        assert np.array_equal(np.any(view != rgb, axis=2), masks[loc])

    labels = prior.slic_labels(rgb)
    shifted = np.roll(labels, (rgb.shape[0] // 2, rgb.shape[1] // 2), axis=(0, 1))
    img = Image.new("RGB", (1640, 1010), "white")
    draw = ImageDraw.Draw(img)
    font = lambda n: ImageFont.truetype("DejaVuSans.ttf", n)
    ink = "#172a32"
    draw.text((26, 14), "Where did the matched detail edits land?", fill=ink, font=font(34))
    draw.text((27, 64), f"First frozen room: {row['scene']} / {key}     {stats['segments']} superpixels"
              f"     {stats['pixels_per_arm']:,} modified pixels per condition", fill=ink, font=font(20))
    for i, (name, title, part) in enumerate((("true", "Image-aligned", labels), ("shift", "Shifted", shifted))):
        panels = [
            (f"{title} contours", boundary(part), (238, 248, 98), .80),
            ("Edited rim pixels (distance <= 2 px)", masks[name + "_rim"], (34, 217, 213), .41),
            ("Edited core pixels (distance >= 7 px)", masks[name + "_core"], (252, 168, 74), .41),
        ]
        for j, (heading, mask, color, dim) in enumerate(panels):
            x, y = 26 + 534 * j, 112 + 429 * i
            draw.text((x, y), heading, fill=ink, font=font(21))
            img.paste(make_panel(rgb, mask, color, dim), (x, y + 29))
    draw.text((27, 977), "The colored edit masks are shared by attenuation and sharpening; background dimmed for display.",
              fill=ink, font=font(18))
    output = HERE / "figures/rim_core_edits.png"
    output.parent.mkdir(exist_ok=True)
    img.save(output)
    with Image.open(output) as check:
        assert check.size == img.size
        check.verify()
    print(f"Verified all four plotted edit masks against stored RGB hashes for {key}.")


if __name__ == "__main__":
    main()
