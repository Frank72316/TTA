"""Frozen, full-frame metric-depth accuracy for two matched detail interventions."""
import argparse
import csv
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
BASE=REPO/"spatial_tta/cue_selectivity/depth"
LEGACY=REPO/"spatial_tta/junction_ownership"
sys.path.insert(0,str(REPO/"quality_tta/distortion_cues"))
from intervention import render

DATA=Path(os.getenv("NYU_DATA","/home/shenc/tta_depth_adaptive/data"))
BASE_CACHE=Path(os.getenv("JUNCTION_CACHE","/home/data/users/shenc/tta_junction_ownership_v1"))
CACHE=Path(os.getenv("DEPTH_DETAIL_CACHE","/home/data/users/shenc/tta_depth_detail_accuracy_v1"))
VIEWS=("O","coherent_soft","incoherent_soft")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""): h.update(block)
    return h.hexdigest()


def tensor_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read(path):
    with path.open(encoding="utf8",newline="") as f: return list(csv.DictReader(f))


def write(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def freeze():
    old=json.loads((BASE/"freeze.json").read_text())
    frames=read(BASE/"frames.csv")
    assert len(frames)==len({r["scene"] for r in frames})==len({r["key"] for r in frames})==84
    assert sha(DATA/"nyu-depth-png.zip")==old["archive_sha"]
    assert all(sha(DATA/"model"/k)==v for k,v in old["weights"].items())
    write("frames.csv",frames)
    inputs=["protocol.md","frames.csv","run.py","../../quality_tta/distortion_cues/intervention.py",
            "../../spatial_tta/junction_ownership/depth_audit.csv","../../spatial_tta/junction_ownership/depth_run.json",
            "../../spatial_tta/cue_selectivity/depth/per_frame.csv"]
    meta=dict(model=old["model"],revision=old["revision"],weights=old["weights"],
              archive_sha=old["archive_sha"],files={k:sha(HERE/k) for k in inputs})
    (HERE/"freeze.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


def scores(gt,p,valid):
    y=gt[valid]
    z=p[valid]
    assert z.shape==y.shape and len(y) and np.all(np.isfinite(z)) and z.min()>0
    diff=np.abs(z-y)
    return dict(n=len(y),sum_abs_m=float(diff.sum()),sum_sq_m2=float((diff**2).sum()),
                sum_absrel=float((diff/y).sum()),delta1_count=int((np.maximum(y/z,z/y)<1.25).sum()))


def infer():
    import torch
    import transformers
    import torch.nn.functional as F
    start=perf_counter()
    torch.set_num_threads(8)
    lock=json.loads((HERE/"freeze.json").read_text())
    assert all(sha(HERE/k)==v for k,v in lock["files"].items())
    assert sha(DATA/"nyu-depth-png.zip")==lock["archive_sha"]
    assert all(sha(DATA/"model"/k)==v for k,v in lock["weights"].items())
    old=json.loads((LEGACY/"depth_run.json").read_text())
    assert old["device"]=="cpu" and old["precision"]=="FP32" and old["weights"]==lock["weights"]
    assert old["torch"]==torch.__version__ and old["transformers"]==transformers.__version__
    original={r["key"]:r for r in read(LEGACY/"depth_audit.csv") if r["view"]=="O"}
    old_result={r["key"]:r for r in read(BASE/"per_frame.csv") if r["view"]=="O" and r["policy"]=="single"}
    processor=transformers.AutoImageProcessor.from_pretrained(DATA/"model",local_files_only=True)
    model=transformers.AutoModelForDepthEstimation.from_pretrained(DATA/"model",local_files_only=True).eval().float()
    sig=sha(HERE/"freeze.json")
    target=CACHE/sig
    target.mkdir(parents=True,exist_ok=True)
    rows=[];audits=[];renders=[];new=hits=base_hits=0
    with ZipFile(DATA/"nyu-depth-png.zip") as archive, torch.inference_mode():
        for i,frame in enumerate(read(HERE/"frames.csv")):
            key=frame["key"]
            with Image.open(BytesIO(archive.read(frame["frame"]))) as im: rgb=np.array(im.convert("RGB"))
            with Image.open(BytesIO(archive.read(frame["truth"]))) as im: gt=np.array(im,dtype=np.float64)/1000.
            assert gt.shape==rgb.shape[:2]
            valid=(gt>0)&(gt<=10)
            views,detail=render(rgb)
            assert detail["pixels_per_arm"]>0 and detail["coherent_mean"]>detail["incoherent_mean"]
            renders.append(dict(key=key,**detail))
            if i<2:
                hi=views["coherent_soft"].astype(np.int16)-rgb
                lo=views["incoherent_soft"].astype(np.int16)-rgb
                assert np.array_equal(np.bincount((hi+12).ravel(),minlength=25),np.bincount((lo+12).ravel(),minlength=25))
                assert not np.any((hi!=0)&(lo!=0))
            for view in VIEWS:
                x=processor(images=Image.fromarray(views[view]),return_tensors="pt").pixel_values
                xsha=tensor_sha(x.numpy())
                if view=="O":
                    base_path=BASE_CACHE/(key+"_pred.npz")
                    if base_path.is_file():
                        with np.load(base_path) as f: arr=f["O"]
                        source="original_cache";base_hits+=1
                    else:
                        pred=model(pixel_values=x).predicted_depth
                        arr=F.interpolate(pred[:,None],size=gt.shape,mode="bicubic",align_corners=False)[0,0].numpy()
                        source="original_inference";new+=1
                    assert xsha==original[key]["input_sha"] and tensor_sha(arr)==original[key]["output_sha"]
                    base=arr.astype(np.float64)
                    fused=base
                else:
                    file=target/(key+"_"+view+".npy")
                    meta=file.with_suffix(".json")
                    if file.is_file() and meta.is_file():
                        arr=np.load(file)
                        assert json.loads(meta.read_text())==[xsha,tensor_sha(arr)]
                        hits+=1;source="resume"
                    else:
                        pred=model(pixel_values=x).predicted_depth
                        arr=F.interpolate(pred[:,None],size=gt.shape,mode="bicubic",align_corners=False)[0,0].numpy()
                        tmp=file.with_suffix(".tmp")
                        with tmp.open("wb") as out: np.save(out,arr)
                        tmp.replace(file)
                        meta.write_text(json.dumps([xsha,tensor_sha(arr)]))
                        new+=1;source="inference"
                    fused=(base+arr.astype(np.float64))*.5
                assert arr.dtype==np.float32 and arr.shape==gt.shape
                s=scores(gt,fused,valid)
                if view=="O":
                    assert s["n"]==int(old_result[key]["valid"])
                    assert abs(1000*s["sum_abs_m"]/s["n"]-float(old_result[key]["mae_mm"]))<1e-8
                rows.append(dict(key=key,scene=frame["scene"],policy=view,**s))
                audits.append(dict(key=key,view=view,input_sha=xsha,pred_sha=tensor_sha(arr),source=source))
            if i==1:
                print("Two-room input, coordinates, matching and metric baseline checks passed.",flush=True)
            if (i+1)%20==0: print("rooms",i+1,flush=True)
    write("per_frame.csv",rows)
    write("audit.csv",audits)
    write("dose.csv",renders)
    info=dict(device="Asus CPU FP32",torch=torch.__version__,transformers=transformers.__version__,rooms=len(renders),
              new_forwards=new,original_cache=base_hits,resume_hits=hits,seconds=perf_counter()-start,cache=str(target))
    (HERE/"runtime.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(info)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["freeze","infer"])
    if p.parse_args().stage=="freeze": freeze()
    else: infer()
