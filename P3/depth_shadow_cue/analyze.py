"""Score paired local depth jumps and preserve scene-level uncertainty."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from experiment import ARCHIVE, CACHE, GRID_X, LUMA, NAMES, ROOT, digest, read, read_image, render, save, sha, verify_freeze, write

METRICS = ("uniform_single","uniform_tta","shadow_single","shadow_tta","shadow_harm",
           "uniform_gain","shadow_gain","extra_gain","contrast_added_single","contrast_added_gamma",
           "polarity_change_shadow_mm","polarity_change_uniform_mm")


def samples(a,x,y):
    # Two 5x5 windows on the same scanline, right minus left.
    xx=x[:,None,None,None]+np.array([-8,7])[None,:,None,None]+np.arange(-2,3)[None,None,None,:]
    yy=y[:,None,None,None]+np.arange(-2,3)[None,None,:,None]
    return a[yy,xx]


def jump(a, mask, count):
    mean=np.where(mask,a,0.).sum(axis=(2,3),dtype=np.float64)/count
    return mean[:,1]-mean[:,0]


def figure(row, rgb, images, pts):
    fig,axes=plt.subplots(1,4,figsize=(12,3.4),layout="constrained")
    choices=((rgb,"Original RGB"),(images["uniform_0_single"],"Uniform dimming"),
             (images["shadow_0_single"],"Simulated shadow"),(images["shadow_0_gamma"],"Gamma view"))
    for ax,(image,title) in zip(axes,choices):
        ax.imshow(image);ax.set_title(title);ax.axis("off")
        for site,color in zip(pts,("#27efc5","#ff6e48")):
            x=int(site["x"]);y=int(site["y"])
            ax.plot([x-8,x+7],[y,y],c=color,lw=.8)
            for cx in (x-8,x+7):
                ax.add_patch(Rectangle((cx-2.5,y-2.5),5,5,edgecolor=color,fill=False,linewidth=1))
            ax.annotate(site["group"],(x+9,y),color="black",fontsize=7,backgroundcolor=color)
    fig.suptitle(row["frame_id"]+" / "+row["scene"]+"   |   Same sites in all four images")
    fig.savefig(ROOT/"example.jpg",dpi=170);plt.close(fig)


def scene_scores(row,gt,rgb,sites,draw):
    fid=row["frame_id"]
    mark=json.loads((CACHE/(fid+".json")).read_text())
    path=CACHE/(fid+".npz")
    assert mark["signature"]==sha(ROOT/"freeze.json") and sha(path)==mark["output_sha256"]
    x=np.array([int(q["x"]) for q in sites]);y=np.array([int(q["y"]) for q in sites])
    truth=samples(gt,x,y)
    valid=(truth>0)&(truth<=10000)
    count=valid.sum(axis=(2,3))
    assert count.min()>=23
    target=jump(truth,valid,count)
    np.testing.assert_allclose(target,[float(q["gt_mm"]) for q in sites],rtol=0,atol=1e-8)
    group=np.array([q["group"] for q in sites])
    images,_=render(rgb)
    predictions={};contrasts={};losses={}
    with np.load(path,allow_pickle=False) as maps:
        assert set(maps.files)==set(NAMES)
        for p in (0,1):
            for arm in ("shadow","uniform"):
                patches={}
                for view in ("single","gamma"):
                    n=f"{arm}_{p}_{view}"
                    arr=maps[n]
                    assert digest(arr)==next(v["pred_sha256"] for v in mark["views"] if v["view"]==n)
                    patches[view]=samples(arr,x,y).astype("float64")*1000
                    predictions[n]=jump(patches[view],valid,count)
                    intensity=np.log(np.maximum((images[n]/255)@LUMA,1/255))
                    gradient=jump(samples(intensity,x,y),valid,count)
                    bright_on_right=np.where(x==GRID_X[1],1.,-1.) * (1 if p==0 else -1)
                    contrasts[n]=gradient*bright_on_right
                tta=jump((patches["single"]+patches["gamma"])*.5,valid,count)
                predictions[f"{arm}_{p}_tta"]=tta
                np.testing.assert_allclose(tta,(predictions[f"{arm}_{p}_single"]+predictions[f"{arm}_{p}_gamma"])*.5,rtol=0,atol=1e-8)
    for arm in ("uniform","shadow"):
        for view in ("single","tta"):
            losses[arm+"_"+view]=np.mean([np.abs(predictions[f"{arm}_{p}_{view}"]-target) for p in (0,1)],axis=0)
        losses[arm+"_gain"]=losses[arm+"_single"]-losses[arm+"_tta"]
        losses["polarity_change_"+arm+"_mm"]=abs(predictions[f"{arm}_0_single"]-predictions[f"{arm}_1_single"])
    for view in ("single","gamma"):
        losses["contrast_added_"+view]=np.mean([contrasts[f"shadow_{p}_{view}"]-contrasts[f"uniform_{p}_{view}"] for p in (0,1)],axis=0)
    losses["extra_gain"]=losses["shadow_gain"]-losses["uniform_gain"]
    losses["shadow_harm"]=losses["shadow_single"]-losses["uniform_single"]
    records=[]
    for g in ("flat","jump"):
        keep=group==g
        if keep.any():
            records.append(dict(scene=row["scene"],frame_id=fid,group=g,sites=int(sum(keep)),
                                **{k:float(np.mean(losses[k][keep])) for k in METRICS}))
    details=[dict(scene=row["scene"],**s,**{k:float(v[i]) for k,v in predictions.items()}) for i,s in enumerate(sites)]
    example=[]
    if draw and len(records)==2:
        example=[next(r for r in details if r["group"]==g) for g in ("flat","jump")]
        figure(row,rgb,images,example)
    return records,details,example


def summaries(rows):
    out=[]
    cells={g:{r["scene"]:r for r in rows if r["group"]==g} for g in ("flat","jump")}
    shared=sorted(set(cells["flat"]) & set(cells["jump"]))
    for g in ("flat","jump","flat_minus_jump"):
        scenes=shared if g=="flat_minus_jump" else sorted(cells[g])
        if not scenes:continue
        draws=np.random.default_rng(20261201).integers(len(scenes),size=(10000,len(scenes)))
        for k in METRICS:
            values=np.array([cells["flat"][s][k]-cells["jump"][s][k] if g=="flat_minus_jump" else cells[g][s][k] for s in scenes])
            lo,hi=np.quantile(values[draws].mean(axis=1),[.025,.975])
            out.append(dict(group=g,metric=k,mean=values.mean(),lo=lo,hi=hi,scenes=len(values),positive=int((values>0).sum()),
                            negative=int((values<0).sum()),ties=int((values==0).sum())))
    return out


def main():
    verify_freeze()
    frames=read(ROOT/"frames.csv");sites=read(ROOT/"points.csv")
    groups=defaultdict(list)
    for s in sites:
        if s["group"] in ("flat","jump"):groups[s["frame_id"]].append(s)
    rows=[];examples=[];details=[]
    with ZipFile(ARCHIVE) as archive:
        for r in frames:
            if not groups[r["frame_id"]]:continue
            gt=np.asarray(read_image(archive,r["truth"]))
            rgb=np.asarray(read_image(archive,r["frame"]).convert("RGB"))
            records,point_results,case=scene_scores(r,gt,rgb,groups[r["frame_id"]],not examples)
            rows.extend(records);details.extend(point_results);examples.extend(case)
    assert len(details)==sum(len(s) for s in groups.values())
    with gzip.open(ROOT/"point_results.csv.gz","wt",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=details[0].keys())
        writer.writeheader();writer.writerows(details)
    stats=summaries(rows)
    write(ROOT/"per_scene.csv",rows);write(ROOT/"summary.csv",stats)
    if examples:write(ROOT/"example.csv",examples)
    save(ROOT/"coverage.json",dict(frames=len(frames),frozen_sites=len(sites),groups=dict(Counter(s["group"] for s in sites)),
         tested_sites=len(details),paired_scenes=sum(r["group"]=="jump" for r in rows if r["scene"] in {t["scene"] for t in rows if t["group"]=="flat"})))
    for r in stats:
        if r["metric"] in ("extra_gain","shadow_gain","uniform_gain","shadow_harm"):
            print(r)


if __name__=="__main__":
    main()
