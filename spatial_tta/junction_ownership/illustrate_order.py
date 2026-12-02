"""Show both actual frozen inputs from the first layout with the same overlap location."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from junction import ROOT, SEED, junctions, layout


def draw_pair():
    colors, imgs, _ = layout(SEED)
    point = junctions(imgs[0])[0][0]
    width = 330
    page = Image.new("RGB", (width*2, width+51), "white")
    pen = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for i,rgb in enumerate(imgs):
        page.paste(Image.fromarray(rgb).resize((width,width), Image.Resampling.LANCZOS),(i*width,0))
        x,y = point*(width/rgb.shape[0])+np.array([i*width,0])
        pen.ellipse((x-13,y-13,x+13,y+13),outline="#21148b",width=5)
        pen.ellipse((x-13,y-13,x+13,y+13),outline="white",width=2)
        pen.text((i*width+8,width+10), f"{colors[i].capitalize()} in front",font=font,fill="black")
    page.save(ROOT/"occlusion_example.png")


if __name__ == "__main__":
    draw_pair()
