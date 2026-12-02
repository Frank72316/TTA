"""Freeze RGB-only renderings and evaluate two independent, full-frame spatial tasks."""
import argparse
from collections import Counter
from io import BytesIO
import os
import sys
import time
from zipfile import ZipFile

from PIL import Image
from junction import *

STORE=Path(os.environ.get("JUNCTION_CACHE","/home/data/users/shenc/tta_junction_ownership_v1"))
NYU=Path(os.environ.get("NYU_DATA","/home/shenc/tta_depth_adaptive/data"))
OLD=P3/"depth_pairing_scene_holdout"
PILOT=Path(os.environ.get("HPS_PILOT","/home/shenc/tta_geometry_specificity_asus/inputs/tta_pilot"))


def image_from(z,name):
    with Image.open(BytesIO(z.read(name))) as im:return np.array(im)


def archive_views(key,views):
    for v,im in views.items():
        Image.fromarray(im).save(STORE/(key+"_"+v+".png"))


def freeze():
    STORE.mkdir(parents=True,exist_ok=True)
    arms=[];jrows=[];dep=[];pictures=[]
    for i in range(48):
        seed=SEED+i
        colors,images,labels=layout(seed);pair=f"s{i+1:03d}"
        for front,rgb in enumerate(images):
            key=f"{pair}_{front}";js=junctions(rgb);views,meta=synth_views(rgb,js)
            archive_views(key,views)
            ok=den=0
            for xy,n in js:
                pools=labels[front][sites(xy,n)]
                ls=[int(s[0]) if np.all(s==s[0]) else -2 for s in pools]
                if set(ls)=={0,1}:
                    den+=1;ok+=ls[1]==front
            arms.append(dict(key=key,pair=pair,seed=seed,front=front,color0=colors[0],color1=colors[1],
                             eligible_junctions=den,side_correct=ok,**meta))
            pictures.append(dict(key=key,**{v:ah(views[v]) for v in VIEWS}))
            if i==0 and front==0:illustrate(rgb,views,js,ROOT/"example_2d.jpg")
    frames={}
    for r in sorted(read(OLD/"frames.csv"),key=lambda x:x["frame_id"]):
        frames.setdefault(r["scene"],r)
    assert len(frames)==84
    first=True
    with ZipFile(NYU/"nyu-depth-png.zip") as z:
        for scene,r in sorted(frames.items()):
            key=r["frame_id"]
            rgb=image_from(z,r["frame"]);gt=image_from(z,r["truth"])
            js=junctions(rgb);views,meta=synth_views(rgb,js);archive_views(key,views)
            pictures.append(dict(key=key,**{v:ah(views[v]) for v in VIEWS}))
            sidevals=sample(gt,js)
            eligible=[]
            for i,((xy,n),sides) in enumerate(zip(js,sidevals)):
                vals=[p[(p>0)&(p<=10000)] for p in sides]
                enough=all(len(v)>=16 for v in vals)
                stable=enough and all(np.ptp(np.quantile(v,[.1,.9]))<=120 for v in vals)
                jump=float(np.median(vals[0])-np.median(vals[1])) if enough else None
                reason="insufficient" if not enough else "spread" if not stable else "small" if abs(jump)<150 else "kept"
                if reason=="kept":eligible.append((xy,n))
                jrows.append(dict(key=key,scene=scene,i=i,x=xy[0],y=xy[1],nx=n[0],ny=n[1],reason=reason,gt_stem_minus_cap_mm=jump))
            dep.append(dict(key=key,scene=scene,frame=r["frame"],truth=r["truth"],eligible=len(eligible),**meta))
            if first and eligible:
                illustrate(rgb,views,eligible,ROOT/"example_depth.jpg");first=False
    for name,rows in (("layouts",arms),("frames",dep),("sites",jrows),("inputs",pictures)):
        write(ROOT/(name+".csv"),rows)
    signature={name:sha(ROOT/name) for name in ("inputs.csv","sites.csv","frames.csv","layouts.csv","protocol.md","junction.py","run.py")}
    archive=sha(NYU/"nyu-depth-png.zip")
    assert archive==json.loads((P3/"depth_adaptive_budget/environment.json").read_text())["archive_sha"]
    save(ROOT/"freeze.json",dict(base="660eb537a5cde1d6fc20ad6c193824aa41421add",hashes=signature,
         archive=archive,opencv=cv2.__version__,layouts=48,frames=84,rules="fixed before model scores"))
    print("Frozen",len(dep),len(arms),Counter(r["reason"] for r in jrows),flush=True)


def trainfree(task):
    import torch
    import torch.nn.functional as F
    from contextlib import nullcontext
    start=time.perf_counter()
    locked=json.loads((ROOT/"freeze.json").read_text())
    assert all(sha(ROOT/name)==v for name,v in locked["hashes"].items())
    dev="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","8")))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # The CPU baseline and both spatial views use the same FP32 inference.
    if task=="2d":
        sys.path.insert(0,os.environ.get("HPS_CODE",str(P3.parent/"P2/geometry_specificity")))
        from score import init
        model,prep,tok,meta=init(PILOT,dev)
        frames=read(ROOT/"layouts.csv");texts={}
    else:
        import transformers
        weights=json.loads((P3/"depth_adaptive_budget/environment.json").read_text())
        folder=NYU/"model"
        assert all(sha(folder/k)==v for k,v in weights["weights"].items())
        prep=transformers.AutoImageProcessor.from_pretrained(folder,local_files_only=True)
        model=transformers.AutoModelForDepthEstimation.from_pretrained(folder,local_files_only=True).eval().to(dev)
        frames=read(ROOT/"frames.csv")
        meta=dict(model=weights["model"],revision=weights["revision"],weights=weights["weights"],transformers=transformers.__version__)
    views={r["key"]:r for r in read(ROOT/"inputs.csv")}
    # The model never receives masks, scene metadata, prompts identifying the true front, or depth.
    signature=sha(ROOT/"freeze.json")+dev+task
    records=[];fresh=hits=0
    for r in frames:
        key=r["key"];cache=STORE/(task+"_"+key+".json")
        if cache.exists():
            ck=json.loads(cache.read_text());assert ck["signature"]==signature
            if task=="depth":assert ck["depth_sha"]==sha(STORE/(key+"_pred.npz"))
            records.extend(ck["rows"]);hits+=3;continue
        raw=[];depthmaps={}
        with torch.inference_mode(), (torch.autocast("cuda") if dev=="cuda" and task=="2d" else nullcontext()):
            if task=="2d":
                prompts=[f"The {a} bar passes in front of the {b} bar." for a,b in ((r["color0"],r["color1"]),(r["color1"],r["color0"]))]
                for p in prompts:
                    if p not in texts:texts[p]=F.normalize(model.encode_text(tok([p]).to(dev)).float(),dim=-1)
            for v in VIEWS:
                im=Image.open(STORE/(key+"_"+v+".png")).convert("RGB")
                assert ah(np.asarray(im))==views[key][v]
                if task=="2d":
                    tensor=prep(im).unsqueeze(0).to(dev)
                    imvec=F.normalize(model.encode_image(tensor).float(),dim=-1)
                    raw.append(dict(key=key,pair=r["pair"],front=r["front"],view=v,input_sha=ah(tensor.cpu().numpy()),
                                    prompt0=prompts[0],prompt1=prompts[1],s0=(imvec@texts[prompts[0]].T).item(),s1=(imvec@texts[prompts[1]].T).item()))
                else:
                    tensor=prep(images=im,return_tensors="pt").pixel_values.to(dev)
                    pred=model(pixel_values=tensor).predicted_depth
                    full=F.interpolate(pred[:,None].float(),size=(im.height,im.width),mode="bicubic",align_corners=False)[0,0].cpu().numpy()
                    assert np.isfinite(full).all()
                    depthmaps[v]=full
                    raw.append(dict(key=key,view=v,input_sha=ah(tensor.cpu().numpy()),output_sha=ah(full)))
                fresh+=1
        ck=dict(signature=signature,rows=raw)
        if depthmaps:
            path=STORE/(key+"_pred.npz");np.savez(path,**depthmaps);ck["depth_sha"]=sha(path)
        tmp=cache.with_suffix(".tmp");save(tmp,ck);tmp.replace(cache)
        records.extend(raw)
        if (fresh//3)%12==0:print(task,"images",fresh//3,flush=True)
    write(ROOT/("scores_2d.csv" if task=="2d" else "depth_audit.csv"),records)
    save(ROOT/(task+"_run.json"),dict(device=dev,device_name=torch.cuda.get_device_name() if dev=="cuda" else "ASUS CPU",
         uuid=os.environ.get("CUDA_VISIBLE_DEVICES",""),precision="FP32" if dev=="cpu" or task=="depth" else "fp16 autocast with float32 cosine",
         torch=torch.__version__,fresh=fresh,hits=hits,seconds=time.perf_counter()-start,**{k:v for k,v in meta.items() if k not in ("device","precision","torch")}))
    print("Completed",task,fresh,hits,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("freeze","2d","depth"));args=p.parse_args()
    if args.task=="freeze":freeze()
    else:trainfree(args.task)
