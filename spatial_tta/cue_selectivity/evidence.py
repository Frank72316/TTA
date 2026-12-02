"""Assess two input cues against two registered annotations, with the model held out."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata
from cue_views import bands

ROOT = Path(__file__).resolve().parent
SEED = 20261202


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def field_strength(field):
    center = field[:-1,:-1]
    right = field[:-1,1:] - center
    below = field[1:,:-1] - center
    return np.sqrt(np.mean(right**2 + below**2,axis=2))


def both_valid(labels, depth):
    v = (labels>0) & (labels<=40) & (depth>0) & (depth<=10000)
    return v[:-1,:-1] & v[:-1,1:] & v[1:,:-1]


def truth_edges(labels, depth, valid):
    center = labels[:-1,:-1]
    classes = (center!=labels[1:,:-1]) | (center!=labels[:-1,1:])
    # Integer millimetres allow the 10 percent threshold to be tested exactly.
    dep = depth.astype("int32")
    z = dep[:-1,:-1]
    change = np.zeros(z.shape,bool)
    for n in (dep[:-1,1:],dep[1:,:-1]):
        change |= 10*np.maximum(n,z) >= 11*np.minimum(n,z)
    return classes & valid, change & valid


def within(edge, radius):
    if not np.any(edge):
        return np.zeros_like(edge)
    return distance_transform_edt(~edge)<=radius


def measure(rgb, labels, depth):
    if not labels.shape==depth.shape==rgb.shape[:2]:
        raise ValueError("RGB and annotations have different coordinates")
    valid = both_valid(labels,depth)
    sem, jump = truth_edges(labels,depth,valid)
    sem_only = sem & ~within(jump,2)
    depth_only = jump & ~within(sem,2)
    rows = dict(valid=int(valid.sum()),sem_edges=int(sem.sum()),depth_edges=int(jump.sum()),
                sem_only=int(sem_only.sum()),depth_only=int(depth_only.sum()))
    fields = [field_strength(f) for f in bands(rgb)]
    for channel, energy in zip(("Y","C"),fields):
        ranks = np.full(energy.shape,np.nan)
        ranks[valid] = (rankdata(energy[valid],"average")-.5)/rows["valid"]*100.
        for group,mask in (("sem",sem_only),("depth",depth_only)):
            rows[group+"_"+channel] = float(ranks[mask].mean()) if np.any(mask) else None
    if rows["sem_only"] and rows["depth_only"]:
        rows["sem_CminusY"] = rows["sem_C"] - rows["sem_Y"]
        rows["depth_CminusY"] = rows["depth_C"] - rows["depth_Y"]
        rows["association_interaction"] = rows["sem_CminusY"]-rows["depth_CminusY"]
    return rows, (sem, jump, *fields)


def diagram(path,rgb,layers,scene):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sem, jump, edge_y, edge_c = layers
    fig, axes = plt.subplots(1,4,figsize=(13.6,3.4),layout="constrained")
    axes[0].imshow(rgb)
    for ax,field in zip(axes[1:3],(edge_y,edge_c)):
        ax.imshow(field,cmap="magma",vmin=0,vmax=np.quantile(field,.985))
    overlay = np.zeros((*sem.shape,3),dtype=np.float32)+.06
    overlay[within(sem,1)] = [.24,.82,.95]
    overlay[within(jump,1)] = [1.,.63,.17]
    overlay[within(sem,1)&within(jump,1)] = [1,1,1]
    axes[3].imshow(overlay)
    for ax,title in zip(axes,(scene,"Luma band gradient","Chroma band gradient","Class (cyan) / depth (orange)")):
        ax.set_title(title,fontsize=10)
        ax.axis("off")
    fig.savefig(path,dpi=145,bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--frames",type=Path,default=ROOT.parent/"junction_ownership/frames.csv")
    args = p.parse_args()
    with args.frames.open(encoding="utf8") as f:
        frames = list(csv.DictReader(f))
    assert len({r["scene"] for r in frames}) == len(frames) == 84
    labels = loadmat(args.labels, variable_names=["labels40"])["labels40"]
    assert labels.dtype==np.uint16 and labels.shape==(480,640,1449)
    rows = []
    with ZipFile(args.archive) as archive:
        for frame in frames:
            def array(name):
                with Image.open(BytesIO(archive.read(frame[name]))) as im:
                    return np.array(im)
            rgb, depth = array("frame"), array("truth")
            index = int(frame["key"].split("_")[-1])
            result,layers = measure(rgb,labels[:,:,index],depth)
            rows.append(dict(key=frame["key"],scene=frame["scene"],matlab_index=index+1,**result))
            if len(rows)==1:
                diagram(ROOT/"cue_example.png",rgb,layers,frame["scene"])
    with (ROOT/"evidence_scenes.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    eligible = [r for r in rows if "association_interaction" in r]
    draws = np.random.default_rng(SEED).integers(len(eligible),size=(10000,len(eligible)))
    output = dict(scenes=len(eligible),total=len(rows),labels_sha256=digest(args.labels),archive_sha256=digest(args.archive),
                  frames_sha256=digest(args.frames),source="ankurhanda/nyuv2-meta-data/labels40.mat",
                  sem_only=sum(r["sem_only"] for r in rows),depth_only=sum(r["depth_only"] for r in rows))
    for col in ("sem_Y","sem_C","depth_Y","depth_C","sem_CminusY","depth_CminusY","association_interaction"):
        a = np.array([r[col] for r in eligible])
        ci = np.quantile(np.mean(a[draws],axis=1),[.025,.975])
        output[col]=dict(mean=float(a.mean()),lo=float(ci[0]),hi=float(ci[1]),positive=int((a>0).sum()))
    (ROOT/"evidence_summary.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    main()
