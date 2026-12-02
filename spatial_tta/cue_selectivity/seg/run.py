"""Frozen same-room semantic-boundary experiment. Labels enter evaluation only."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from cue_views import VIEWS, render

ASSETS = Path(os.getenv("SEG_ASSETS", "/home/shenc/tta_cue_seg_inputs"))
RGBZIP = Path(os.getenv("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))/"nyu-depth-png.zip"
LABELS = ASSETS/"jsd_labels40.mat"
MODEL = ASSETS/"segformer"
CACHE = Path(os.getenv("SEG_CACHE", "/home/shenc/tta_cue_seg_cache_v1"))
MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
REV = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"
WEIGHTS = {"config.json":"209caa9091e4632f7c8883c11170cd08ad29af68b23c09590aa4a5befb1a2a7f",
           "model.safetensors":"6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9",
           "preprocessor_config.json":"8039d1d210abaa7117ad78e58cdfd6141a2ec72c03dae891b3cd76737e422c6c"}
# NYU40 id -> ADE150 native zero-based IDs. Conservative 25-class auxiliary readout.
MAP = {1:[0], 2:[3], 3:[10], 4:[7], 5:[19,30,75], 6:[23], 7:[15,64],
       8:[14], 9:[8], 10:[62], 13:[63], 14:[33], 15:[24], 16:[18],
       18:[57], 19:[27], 22:[5], 23:[67], 24:[50], 25:[89], 27:[81],
       29:[41], 31:[12], 33:[65], 34:[47]}
assert len(MAP) == 25
def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))
def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def digest_data(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()
def rgb_from(z,member):
    return np.array(Image.open(io.BytesIO(z.read(member))).convert("RGB"))
def freeze():
    original=read(REPO/"spatial_tta/junction_ownership/frames.csv")
    index={r["frame_id"]:r for r in read(REPO/"P3/depth_pairing_scene_holdout/frames.csv")}
    assert len({r["scene"] for r in original})==len(original)==84
    assert digest(LABELS)=="41ca93a5ea89b950062d76b2292abc7cdf2035b21ee0754fc00e8fe10e6daeb3"
    assert all(digest(MODEL/n)==v for n,v in WEIGHTS.items())
    archive_sha=digest(RGBZIP)
    assert archive_sha == "860b5afa33b86fb74a7b65035338e8d443f10ef04419cd2f435947adbbb0aa7f"
    masks=loadmat(LABELS)["labels40"]
    assert masks.shape==(480,640,1449)
    rows=[]
    with zipfile.ZipFile(RGBZIP) as z:
        for r in original:
            idx=index[r["key"]]
            j=int(idx["matlab_index"])
            assert j == int(r["key"].split("_")[1])+1 and idx["scene"]==r["scene"]
            im=rgb_from(z,r["frame"])
            gt=masks[:,:,j-1]
            assert gt.shape==im.shape[:2] and 0 <= gt.min() <= gt.max() <=40
            rows.append(dict(frame_id=r["key"],scene=r["scene"],rgb_member=r["frame"],matlab_index=j,
                             rgb_sha=digest_data(im),gt_sha=digest_data(gt)))
    write(HERE/"frames.csv",rows)
    save(HERE/"freeze.json",dict(sha={n:digest(HERE/n) for n in ["frames.csv","run.py","protocol.md","../cue_views.py"]},
         model=MODEL_NAME,revision=REV,weights=WEIGHTS,labels_sha=digest(LABELS),rgb_zip_sha=archive_sha,rooms=84))
def edge(m,valid):
    out=np.zeros_like(valid)
    for a,b in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
        out[a] |= (m[a]!=m[b]) & valid[a] & valid[b]
    return out
def evaluate(pred,gt,ref_edge,ref_near,valid,subset,tol):
    pred_edge=edge(pred,valid)
    n=int(pred_edge.sum()); g=int(ref_edge.sum())
    cp=int(np.sum(pred_edge & ref_near))
    cr=int(np.sum(ref_edge & (distance_transform_edt(~pred_edge)<=tol))) if n else 0
    prec=cp/n if n else 0
    rec=cr/g if g else 0
    bf=2*prec*rec/(prec+rec) if prec+rec else float(n+g==0)
    mapping=np.zeros(150,dtype=np.uint8)
    for k,ids in MAP.items(): mapping[ids]=k
    hits=int(np.sum(mapping[pred][subset]==gt[subset]))
    return dict(bf1=100*bf,pred_edge=n,gt_edge=g,matched_pred=cp,matched_gt=cr,
                mapped_acc=100*hits/subset.sum(),mapped_correct=hits,mapped_valid=int(subset.sum()),
                valid_pixels=int(valid.sum()))
def score(shard,workers):
    import torch
    import torch.nn.functional as F
    import transformers
    start=time.perf_counter()
    lock=json.loads((HERE/"freeze.json").read_text())
    assert all(digest(HERE/n)==v for n,v in lock["sha"].items())
    assert all(digest(MODEL/n)==v for n,v in WEIGHTS.items())
    identity=digest(HERE/"freeze.json")
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS","4")))
    proc=transformers.AutoImageProcessor.from_pretrained(MODEL,local_files_only=True)
    model=transformers.AutoModelForSemanticSegmentation.from_pretrained(MODEL,local_files_only=True).eval().float()
    masks=loadmat(LABELS)["labels40"]
    forwards=hits=0
    frames=read(HERE/"frames.csv")[shard::workers]
    with zipfile.ZipFile(RGBZIP) as z,torch.inference_mode():
        for n,r in enumerate(frames):
            checkpoint=CACHE/(r["frame_id"]+".json")
            if checkpoint.exists():
                assert json.loads(checkpoint.read_text())["identity"]==identity
                hits+=len(VIEWS)
                continue
            rgb=rgb_from(z,r["rgb_member"]); gt=masks[:,:,int(r["matlab_index"])-1]
            assert digest_data(rgb)==r["rgb_sha"] and digest_data(gt)==r["gt_sha"]
            valid=gt>0; subset=np.isin(gt,list(MAP))
            views,audit=render(rgb)
            ref=edge(gt,valid)
            tol=max(1,int(np.floor(.005*min(gt.shape)+.5)))
            ref_near=distance_transform_edt(~ref)<=tol if ref.any() else ref
            rows=[]
            for v in VIEWS:
                x=proc(images=Image.fromarray(views[v]),return_tensors="pt").pixel_values
                if v=="O": original_tensor=x
                audit["model_rms_"+v]=float(torch.mean((x-original_tensor)**2).sqrt())
                logits=model(pixel_values=x).logits
                probs=F.interpolate(logits,size=gt.shape,mode="bilinear",align_corners=False)[0].softmax(dim=0)
                if v=="O": base=probs
                response=0. if v=="O" else float(.5*torch.sum(torch.abs(probs-base),dim=0).mean())
                once=probs.argmax(dim=0).numpy()
                pair=once if v=="O" else (probs+base).argmax(dim=0).numpy()
                for kind,pred in [("single",once),("tta",pair)]:
                    rows.append(dict(frame_id=r["frame_id"],scene=r["scene"],view=v,mode=kind,
                        input_tensor_sha=digest_data(x.numpy()),response_tv=response,output_sha=digest_data(pred),
                        **evaluate(pred,gt,ref,ref_near,valid,subset,tol)))
                forwards+=1
            tmp=checkpoint.with_suffix(".tmp")
            save(tmp,dict(identity=identity,rows=rows,audit=dict(frame_id=r["frame_id"],**audit)))
            tmp.replace(checkpoint)
            if (n+1)%5==0: print(shard,n+1,"/",len(frames),flush=True)
    save(HERE/f"timing_{shard}.json",dict(shard=shard,shards=workers,torch=torch.__version__,
         transformers=transformers.__version__,threads=torch.get_num_threads(),device="Asus CPU FP32",
         forwards=forwards,hits=hits,seconds=time.perf_counter()-start))
def analyze():
    frames=read(HERE/"frames.csv")
    allrows=[]; audits=[]; pairing=[]
    for r in frames:
        ck=json.loads((CACHE/(r["frame_id"]+".json")).read_text())
        assert ck["identity"]==digest(HERE/"freeze.json")
        fields={(x["view"],x["mode"]):x for x in ck["rows"]}
        assert len(fields)==2*len(VIEWS)
        allrows.extend(ck["rows"]);audits.append(ck["audit"])
        f={v:fields[v,"tta"]["bf1"] for v in VIEWS}
        y=f["Y_plus"]-f["Y_minus"]; c=f["C_plus"]-f["C_minus"]
        pairing.append(dict(frame_id=r["frame_id"],scene=r["scene"],Y_effect=y,C_effect=c,contrast=y-c,**f))
    write(HERE/"per_frame.csv",allrows); write(HERE/"view_audit.csv",audits);write(HERE/"contrasts.csv",pairing)
    draws=np.random.default_rng(20261202).integers(0,len(frames),(10000,len(frames)))
    summary=[]
    def stat(name,x):
        x=np.asarray(x);ci=np.quantile(x[draws].mean(1),[.025,.975])
        summary.append(dict(metric=name,estimate=x.mean(),lo=ci[0],hi=ci[1],rooms=len(x)))
    for col in ["Y_effect","C_effect","contrast"]:
        stat(col,[r[col] for r in pairing])
    for mode in ["single","tta"]:
        for v in VIEWS:
            data=[r for r in allrows if r["view"]==v and r["mode"]==mode]
            for m in ["bf1","mapped_acc","response_tv"]:
                stat(f"{mode}_{v}_{m}",[r[m] for r in data])
            if mode=="tta":
                stat(f"{v}_minus_orig_bf1",[r[v]-r["O"] for r in pairing])
    write(HERE/"summary.csv",summary)
    print(summary[:3])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","score","analyze"])
    p.add_argument("--shard",type=int,default=0);p.add_argument("--shards",type=int,default=1)
    a=p.parse_args()
    if a.action=="freeze": freeze()
    if a.action=="score": score(a.shard,a.shards)
    if a.action=="analyze": analyze()
