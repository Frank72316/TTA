"""Inspect the actual normalized network tensors, checking every tensor against the forward log."""
from collections import defaultdict
import transformers
from run import DATA, HERE, Image, BytesIO, ZipFile, array_sha, np, read, render, write

def main():
    processor=transformers.AutoImageProcessor.from_pretrained(DATA/"model",local_files_only=True)
    audit={(r["key"],r["view"]):r for r in read(HERE/"view_audit.csv")}
    rows=[]
    with ZipFile(DATA/"nyu-depth-png.zip") as archive:
        for r in read(HERE/"frames.csv"):
            rgb=np.asarray(Image.open(BytesIO(archive.read(r["frame"]))).convert("RGB"))
            views,_=render(rgb)
            original=None
            differences={}
            for v,img in views.items():
                x=processor(images=Image.fromarray(img),return_tensors="np").pixel_values
                assert array_sha(x)==audit[r["key"],v]["input_sha"]
                if v=="O":
                    original=x.astype(np.float64)
                else:
                    diff=x-original
                    differences[v]=diff
                    rows.append(dict(key=r["key"],scene=r["scene"],view=v,
                                     normalized_input_rms=np.sqrt(np.mean(diff**2)),
                                     pixel255_rms=255*np.sqrt(np.mean((diff*np.asarray(processor.image_std)[None,:,None,None])**2)),
                                     height=x.shape[-2],width=x.shape[-1]))
    write("model_input_energy.csv",rows)
    for v in list(views)[1:]:
        print(v,[float(np.median([x[m] for x in rows if x["view"]==v])) for m in ("normalized_input_rms","pixel255_rms")])


if __name__=="__main__":
    main()
