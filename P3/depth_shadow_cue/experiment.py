"""Freeze NYU sites, render matched illumination conditions, and cache metric depths."""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
P3 = ROOT.parent
OLD = P3 / "depth_adaptive_budget"
sys.path.insert(0, str(P3/"depth_translation_pairing"))
from metrics import read, write, sha, save
sys.path.insert(0, str(P3))
from depth import MODEL, REVISION, read_image

DATA = Path(os.environ.get("NYU_DATA", "/home/shenc/tta_depth_adaptive/data"))
ARCHIVE = DATA / "nyu-depth-png.zip"
CACHE = Path(os.environ.get("SHADOW_CACHE", "/home/data/users/shenc/tta_shadow_cue_v1"))
GRID_X = [160,320,480]
GRID_Y = range(48,433,8)
NAMES = [f"{arm}_{p}_{view}" for p in (0,1) for arm in ("uniform","shadow") for view in ("single","gamma")]
LUMA = np.array([.2126,.7152,.0722])


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def windows(arr,x,y):
    return arr[y-2:y+3,x-10:x-5], arr[y-2:y+3,x+5:x+10]


def layer(gt,x,y):
    means = []
    for w in windows(gt,x,y):
        vals = w[(w>0)&(w<=10000)]
        if len(vals)<23 or np.diff(np.quantile(vals,[.1,.9]))[0]>100:
            return "invalid", None
        means.append(vals.mean())
    jump = means[1]-means[0]
    group = "flat" if abs(jump)<=20 else "jump" if abs(jump)>=200 else "middle"
    return group,jump


def freeze():
    env = json.loads((OLD/"environment.json").read_text())
    assert sha(ARCHIVE)==env["archive_sha"] and sha(OLD/"frames.csv")==env["frames_sha"]
    scenes = {r["frame"]:r["scene"] for r in read(OLD/"frame_results.csv")}
    frames = {}
    for r in sorted(read(OLD/"frames.csv"),key=lambda r:r["frame_id"]):
        scene = scenes[r["frame"]]
        frames.setdefault(scene,dict(**r,scene=scene))
    rows = sorted(frames.values(),key=lambda r:r["scene"])
    assert len(rows)==95
    sites = []
    with ZipFile(ARCHIVE) as z:
        for r in rows:
            gt = np.asarray(read_image(z,r["truth"]))
            assert gt.shape==(480,640) and np.issubdtype(gt.dtype,np.integer)
            for x in GRID_X:
                for y in GRID_Y:
                    group,j = layer(gt,x,y)
                    sites.append(dict(frame_id=r["frame_id"],x=x,y=y,group=group,gt_mm=j))
    for name,table in (("frames",rows),("points",sites)):
        write(ROOT/(name+".csv"),table)
    save(ROOT/"freeze.json",dict(utc=datetime.now(timezone.utc).isoformat(),base="12889f23d0696bfd73a958265639cf6fdae2aa62",
         archive=env["archive_sha"],inputs={f:sha(ROOT/f) for f in ("protocol.md","frames.csv","points.csv","experiment.py")}))


def encode(v):
    return np.floor(np.clip(v,0,1)*255+.5).astype("uint8")


def render(rgb):
    s = rgb.astype("float64")/255
    linear = np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    luminance = linear@LUMA
    wave = np.ones(640)
    for i,x in enumerate(GRID_X):
        wave += (-1 if i%2==0 else 1)*np.clip((np.arange(640)-(x-.5))/8+.5,0,1)
    assert wave.min()==0 and wave.max()==1
    images, checks = {}, []
    for p in (0,1):
        t = .4+.6*(wave if p==0 else 1-wave)
        matched = np.mean(luminance*t)/luminance.mean()
        linear_error = abs(np.mean(luminance*t)-luminance.mean()*matched)
        assert linear_error<1e-12
        quan = {}
        for arm, factor in (("shadow",t[None,:,None]),("uniform",matched)):
            v = linear*factor
            image = encode(np.where(v<=.0031308,12.92*v,1.055*np.maximum(v,0)**(1/2.4)-.055))
            name = f"{arm}_{p}"
            images[name+"_single"] = image
            images[name+"_gamma"] = encode((image/255)**.6)
            decoded = image.astype("float64")/255
            quan[arm] = np.mean(np.where(decoded<=.04045,decoded/12.92,((decoded+.055)/1.055)**2.4)@LUMA)
        checks.append(dict(polarity=p,uniform_transmittance=matched,linear_mean_error=linear_error,
                           quantized_linear_mean_error=abs(quan["shadow"]-quan["uniform"])))
    return images,checks


def verify_freeze():
    f = json.loads((ROOT/"freeze.json").read_text())
    assert all(sha(ROOT/k)==v for k,v in f["inputs"].items())
    return f


def predict():
    import torch
    import transformers
    freeze_meta=verify_freeze()
    env=json.loads((OLD/"environment.json").read_text())
    model_dir=DATA/"model"
    assert sha(ARCHIVE)==freeze_meta["archive"]
    for name,h in env["weights"].items():
        assert sha(model_dir/name)==h
    assert (MODEL,REVISION,torch.__version__,transformers.__version__)==(env["model"],env["revision"],env["torch"],env["transformers"])
    uuid=os.environ["CUDA_VISIBLE_DEVICES"]
    assert uuid.startswith("GPU-") and torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    pp=transformers.AutoImageProcessor.from_pretrained(model_dir,local_files_only=True)
    net=transformers.AutoModelForDepthEstimation.from_pretrained(model_dir,local_files_only=True).eval().cuda()
    assert net.config.depth_estimation_type=="metric" and next(net.parameters()).dtype==torch.float32
    CACHE.mkdir(parents=True,exist_ok=True)
    sig=sha(ROOT/"freeze.json")
    hits=fresh=0
    audit=[];inputs=[]
    start=time.perf_counter()
    with ZipFile(ARCHIVE) as z, torch.inference_mode():
        for rec in read(ROOT/"frames.csv"):
            fid=rec["frame_id"]
            out=CACHE/(fid+".npz")
            mark=CACHE/(fid+".json")
            if mark.exists():
                done=json.loads(mark.read_text())
                assert done["signature"]==sig and done["output_sha256"]==sha(out)
                hits+=8
            else:
                rgb=np.asarray(read_image(z,rec["frame"]).convert("RGB"))
                images,checks=render(rgb)
                maps={};log=[]
                for name in NAMES:
                    tensor=pp(images=Image.fromarray(images[name]),return_tensors="pt").pixel_values
                    depth=net(pixel_values=tensor.cuda()).predicted_depth
                    assert depth.dtype==torch.float32
                    full=torch.nn.functional.interpolate(depth[:,None],size=(480,640),mode="bicubic",align_corners=False)[0,0].cpu().numpy()
                    assert np.isfinite(full).all()
                    maps[name]=full
                    log.append(dict(frame_id=fid,view=name,input_sha256=digest(tensor.numpy()),pred_sha256=digest(full)))
                tmp=out.with_suffix(".tmp")
                with tmp.open("wb") as f:np.savez(f,**maps)
                tmp.replace(out)
                done=dict(signature=sig,output_sha256=sha(out),checks=checks,views=log)
                save(mark,done)
                fresh+=8
            inputs.extend(dict(frame_id=fid,**v) for v in done["checks"])
            audit.extend(done["views"])
    write(ROOT/"view_audit.csv",audit);write(ROOT/"input_audit.csv",inputs)
    save(ROOT/"run.json",dict(host=socket.gethostname(),gpu=torch.cuda.get_device_name(),uuid=uuid,
         revision=REVISION,weights=env["weights"],torch=torch.__version__,transformers=transformers.__version__,
         precision="FP32, TF32 off",new_forwards=fresh,cache_hits=hits,elapsed_s=time.perf_counter()-start,cache=str(CACHE)))
    print(f"completed {fresh} new forwards, {hits} cache hits",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("freeze","predict"))
    args=parser.parse_args()
    if args.action=="freeze":
        if (ROOT/"freeze.json").exists(): verify_freeze()
        else: freeze()
    else: predict()
