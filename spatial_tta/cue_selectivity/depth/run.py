"""Frozen inference and paired metrics for the metric-depth task. Invoke with asus.sh."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cue_views import VIEWS, render

REPO = HERE.parents[2]
OLD = REPO / "spatial_tta/junction_ownership"
DATA = Path(os.environ.get("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))
CACHE = Path(os.environ.get("CUE_DEPTH_CACHE", "/home/data/users/shenc/tta_cue_selectivity_depth_v1"))
OLD_CACHE = Path(os.environ.get("JUNCTION_CACHE", "/home/data/users/shenc/tta_junction_ownership_v1"))
REFERENCE = REPO / "P3/depth_adaptive_budget/environment.json"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


def freeze():
    env = json.loads(REFERENCE.read_text())
    for name, digest in env["weights"].items():
        assert sha(DATA/"model"/name) == digest
    assert sha(DATA/"nyu-depth-png.zip") == env["archive_sha"]
    rows = [{k:r[k] for k in ("key","scene","frame","truth")} for r in read(OLD/"frames.csv")]
    assert len(rows) == len({r["scene"] for r in rows}) == len({r["key"] for r in rows}) == 84
    with ZipFile(DATA/"nyu-depth-png.zip") as z:
        assert all(r["frame"] in z.namelist() and r["truth"] in z.namelist() for r in rows)
    write("frames.csv", rows)
    save(HERE/"freeze.json", dict(model=env["model"], revision=env["revision"], weights=env["weights"],
         archive_sha=env["archive_sha"], old_frames_sha=sha(OLD/"frames.csv"), n=84,
         files={name:sha(HERE/name) for name in ("frames.csv","protocol.md","../cue_views.py","run.py")}))
    print("Frozen 84 scenes", flush=True)


def boundaries(m, valid):
    edge = np.zeros(m.shape, dtype=bool)
    for a,b in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
        ok = valid[a] & valid[b] & (m[a]>0) & (m[b]>0)
        edge[a] |= ok & (np.maximum(m[a],m[b]) >= 1.10*np.minimum(m[a],m[b]))
    return edge


def near(edge,tol):
    return distance_transform_edt(~edge) <= tol if edge.any() else edge


def evaluate(p, baseline, gt, valid, true_edge, true_near, tol):
    edge = boundaries(p,valid)
    npred, ntrue = int(edge.sum()), int(true_edge.sum())
    mp = int(np.count_nonzero(edge & true_near))
    mr = int(np.count_nonzero(true_edge & near(edge,tol)))
    precision = mp/npred if npred else 0.
    recall = mr/ntrue if ntrue else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else float(npred == ntrue == 0)
    return dict(bf1=100*f1, mae_mm=1000*float(np.mean(abs(p[valid]-gt[valid]))),
                response_mm=1000*float(np.mean(abs(p[valid]-baseline[valid]))), valid=int(valid.sum()),
                gt_edges=ntrue,pred_edges=npred,matched_pred=mp,matched_gt=mr,tol_px=tol)


def score():
    import torch
    import torch.nn.functional as F
    import transformers
    t0 = time.monotonic()
    frozen = json.loads((HERE/"freeze.json").read_text())
    assert all(sha(HERE/k) == v for k,v in frozen["files"].items())
    assert all(sha(DATA/"model"/k)==v for k,v in frozen["weights"].items())
    assert sha(DATA/"nyu-depth-png.zip")==frozen["archive_sha"]
    torch.set_num_threads(8)
    old = json.loads((OLD/"depth_run.json").read_text())
    assert old["device"]=="cpu" and old["precision"]=="FP32" and old["weights"]==frozen["weights"]
    assert torch.__version__==old["torch"] and transformers.__version__==old["transformers"]
    loaded = {(r["key"],r["view"]):r for r in read(OLD/"depth_audit.csv")}
    processor = transformers.AutoImageProcessor.from_pretrained(DATA/"model",local_files_only=True)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(DATA/"model",local_files_only=True).eval()
    sig = sha(HERE/"freeze.json")
    directory = CACHE/sig
    directory.mkdir(parents=True,exist_ok=True)
    metrics, audits, rendered = [], [], []
    hits_new = hits_old = new = 0
    with ZipFile(DATA/"nyu-depth-png.zip") as z, torch.inference_mode():
        for index,row in enumerate(read(HERE/"frames.csv")):
            key = row["key"]
            rgb = np.asarray(Image.open(BytesIO(z.read(row["frame"]))).convert("RGB"))
            gt = np.asarray(Image.open(BytesIO(z.read(row["truth"]))),dtype=np.float64)/1000.
            views,audit = render(rgb)
            rendered.append(dict(key=key,**audit))
            valid = (gt>0)&(gt<=10)
            gt_edge = boundaries(gt,valid)
            tol = max(1,int(min(gt.shape)*.005+.5))
            gt_near = near(gt_edge,tol)
            for view in VIEWS:
                tensor = processor(images=Image.fromarray(views[view]),return_tensors="pt").pixel_values
                ih = array_sha(tensor.numpy())
                ck = loaded[key,"O"]
                old_path = OLD_CACHE/(key+"_pred.npz")
                path = directory/(key+"_"+view+".npy")
                meta = path.with_suffix(".json")
                if view=="O" and old_path.is_file():
                    with np.load(old_path) as archive:
                        arr = archive["O"]
                    assert ih==ck["input_sha"] and array_sha(arr)==ck["output_sha"]
                    hits_old+=1
                    source = "junction_ownership"
                elif path.exists() and meta.exists():
                    arr = np.load(path)
                    assert json.loads(meta.read_text())==dict(input_sha=ih,output_sha=array_sha(arr))
                    hits_new+=1
                    source = "current_cache"
                else:
                    pred = model(pixel_values=tensor).predicted_depth
                    arr = F.interpolate(pred[:,None].float(),size=gt.shape,mode="bicubic",align_corners=False)[0,0].numpy()
                    assert arr.dtype==np.float32 and np.isfinite(arr).all()
                    with path.with_suffix(".tmp").open("wb") as f:
                        np.save(f,arr)
                    path.with_suffix(".tmp").replace(path)
                    save(meta,dict(input_sha=ih,output_sha=array_sha(arr)))
                    new+=1
                    source = "inference"
                audits.append(dict(key=key,view=view,input_sha=ih,output_sha=array_sha(arr),source=source))
                p = arr.astype(np.float64)
                if view=="O":
                    baseline = p
                for policy,depth in ([("single",p)] if view=="O" else [("single",p),("tta",.5*(p+baseline))]):
                    metrics.append(dict(key=key,scene=row["scene"],view=view,policy=policy,
                        **evaluate(depth,baseline,gt,valid,gt_edge,gt_near,tol)))
            if (index+1)%10==0: print("scored",index+1,flush=True)
    write("per_frame.csv",metrics)
    write("view_audit.csv",audits)
    write("render_audit.csv",rendered)
    save(HERE/"run.json",dict(model=old["model"], revision=old["revision"],torch=torch.__version__,
         transformers=transformers.__version__,device="ASUS CPU / Intel Xeon Platinum 8460Y+",precision="FP32",
         seconds=time.monotonic()-t0, new_forwards=new, original_cache_hits=hits_old, resumed_hits=hits_new,
         cache_directory=str(directory)))
    print("scored all; new and hits",new,hits_old,hits_new)


def analyze():
    from collections import defaultdict
    cells = defaultdict(dict)
    for r in read(HERE/"per_frame.csv"):
        assert r["key"] not in cells[r["policy"],r["view"]]
        cells[r["policy"],r["view"]][r["key"]]=r
    keys = sorted(cells["single","O"])
    assert len(cells)==9 and len(keys)==84 and all(sorted(col)==keys for col in cells.values())
    draws=np.random.default_rng(20261202).integers(0,len(keys),(10000,len(keys)))
    results=[]
    interaction=None
    for metric in ("bf1","mae_mm","response_mm"):
        series={policy+"_"+v:np.array([float(data[key][metric]) for key in keys]) for (policy,v),data in cells.items()}
        for v in VIEWS[1:]:
            series["tta_"+v+"_minus_O"]=series["tta_"+v]-series["single_O"]
        series["E_Y"]=series["tta_Y_plus"]-series["tta_Y_minus"]
        series["E_C"]=series["tta_C_plus"]-series["tta_C_minus"]
        series["E_Y_minus_E_C"]=series["E_Y"]-series["E_C"]
        if metric=="bf1": interaction=series["E_Y_minus_E_C"]
        for name,values in series.items():
            lo,hi=np.quantile(values[draws].mean(1),(.025,.975))
            results.append(dict(metric=metric,contrast=name,mean=values.mean(),lo=lo,hi=hi,n=len(values),
                                positive=int((values>0).sum()),negative=int((values<0).sum()),zero=int((values==0).sum())))
    write("summary.csv",results)
    write("interaction.csv",[dict(key=k,scene=cells["single","O"][k]["scene"],E_Y_minus_E_C_BF1=x) for k,x in zip(keys,interaction)])
    print([r for r in results if r["metric"]=="bf1" and r["contrast"] in ("E_Y_minus_E_C","E_Y","E_C","single_O")])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("freeze","score","analyze"))
    opt=ap.parse_args()
    {"freeze":freeze,"score":score,"analyze":analyze}[opt.stage]()
