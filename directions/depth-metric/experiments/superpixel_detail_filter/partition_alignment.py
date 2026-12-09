"""Post-protocol audit of partition/GT edge coincidence; CPU, no predictions.

Edges compare a pixel to its right and bottom valid neighbors and mark the
top/left pixel on a label change (or a depth ratio strictly above 1.1).
Proximity uses two four-neighbor dilations, clipped to valid pixels at each
step. On the integer grid without voids this is a closed Euclidean radius-2
disk; invalid pixels cannot be used as an intermediate step. Include only
rooms with a GT boundary in a task. Precision/recall/F1 are percentages.
"""
import argparse
import csv
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import binary_dilation

from views import slic_labels

HERE = Path(__file__).resolve().parent
RGBZIP = Path(os.getenv("NYU_DATA","/home/shenc/tta_depth_adaptive/data"))/"nyu-depth-png.zip"
LABELS = Path(os.getenv("SEG_ASSETS","/home/shenc/tta_cue_seg_inputs"))/"jsd_labels40.mat"


def boundary(values, valid, depth=False):
    result = np.zeros_like(valid)
    for a, b in [(np.s_[:-1,:], np.s_[1:,:]), (np.s_[:,:-1], np.s_[:,1:])]:
        x,y = values[a],values[b]
        if depth:
            # Integer millimeters; exactly 1.10 is not above threshold.
            differs = 10 * np.maximum(x,y) > 11 * np.minimum(x,y)
        else:
            differs = x != y
        result[a] |= valid[a] & valid[b] & differs
    return result


def near(edge, valid):
    return binary_dilation(edge, iterations=2, mask=valid)


def measure(frame, archive, labels40):
    with Image.open(BytesIO(archive.read(frame["frame"]))) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(BytesIO(archive.read(frame["truth"]))) as im:
        mm = np.asarray(im, dtype=np.int64)
    gt = labels40[:,:,int(frame["key"].split("_")[1])]
    assert mm.shape == gt.shape == rgb.shape[:2] == (480,640)
    h,w = mm.shape
    slic = slic_labels(rgb)
    partitions = {"slic":slic,"shifted":np.roll(slic,(h//2,w//2),(0,1)),
                  "grid":(np.arange(h)[:,None]*15//h)*20 + np.arange(w)[None,:]*20//w}
    rows = []
    for task, field, valid in [("semantic",gt,gt>0),("depth_jump",mm,(mm>0)&(mm<=10000))]:
        ref = boundary(field, valid, task=="depth_jump")
        region = near(ref, valid)
        nref = int(ref.sum())
        for name, labels in partitions.items():
            edge = boundary(labels,valid)
            n = int(edge.sum())
            hits = int((edge & region).sum())
            coverage = int((ref & near(edge,valid)).sum())
            p = 100*hits/n if n else 0.
            r = 100*coverage/nref if nref else 0.
            rows.append(dict(key=frame["key"],scene=frame["scene"],cohort=frame["cohort"],task=task,
                             partition=name,valid_pixels=int(valid.sum()),gt_edges=nref,partition_edges=n,
                             partition_edges_near_gt=hits,gt_edges_near_partition=coverage,
                             precision=p if nref else "",recall=r if nref else "",
                             bf1=(2*p*r/(p+r) if p+r else 0.) if nref else ""))
    return rows


def write(name, rows):
    with (HERE/name).open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    assert len(rows) == 215*3*2
    out = []
    for task in ("semantic","depth_jump"):
        cells = {(r["scene"],r["partition"]):r for r in rows if r["task"] == task}
        assert len(cells) == 215*3
        scenes = sorted({k for k,p in cells if p=="slic" and int(cells[k,p]["gt_edges"])>0})
        draws = np.random.default_rng(20261210).integers(len(scenes),size=(10000,len(scenes)))
        for metric in ("precision","recall","bf1"):
            v = {p:np.array([float(cells[k,p][metric]) for k in scenes]) for p in ("slic","shifted","grid")}
            for term,values in [*v.items(),("slic_minus_shifted",v["slic"]-v["shifted"]),
                                ("slic_minus_grid",v["slic"]-v["grid"])]:
                lo,hi = np.percentile(values[draws].mean(axis=1),[2.5,97.5])
                out.append(dict(task=task,metric=metric,comparison=term,rooms=len(scenes),
                                excluded_rooms=215-len(scenes),estimate=values.mean(),ci_low=lo,ci_high=hi,
                                unit="pp" if "minus" in term else "%"))
    write("alignment_summary.csv",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analyze",action="store_true")
    args=p.parse_args()
    if args.analyze:
        with (HERE/"alignment_per_room.csv").open() as f:
            summarize(list(csv.DictReader(f)))
        return
    import hashlib
    lock=json.loads((HERE/"freeze.json").read_text())
    for name in ("frames.csv","views.py"):
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==lock["files"][name]
    with (HERE/"frames.csv").open() as f:
        frames=list(csv.DictReader(f))
    assert len(frames)==len({r["scene"] for r in frames})==215
    labels40=loadmat(LABELS)["labels40"]
    assert labels40.shape==(480,640,1449)
    with ZipFile(RGBZIP) as archive:
        rows=[]
        for i,frame in enumerate(frames,1):
            rows.extend(measure(frame,archive,labels40))
            if i%50==0:
                print("rooms",i,flush=True)
    write("alignment_per_room.csv",rows)
    summarize(rows)


if __name__ == "__main__":
    main()
