import csv, hashlib, importlib.util, io, sys, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
repo=Path.cwd()
rt=repo/"P3/segmentation_lighting/runtime"
src=rt/"models.py"
ck=rt/"LISU_LLRGBD_real_best.pth.tar"
arc=repo/"P3/depth_exposure/runtime/archives/LLRGBD-real.zip"
for p,h in ((src,"926250539a6b087dcd55a0445bcc71d185f78ab1eb8c87a5dcf1dc704a668e2c"),(ck,"08c2b7a318b7b3f43843c3875ee8cee5b77cce446e84bc7683a6123bce30dddf"),(arc,"55557aaa4f761c8c4c606e9e2ca90872cbda729ce05738c8ea8218c24cbb4ed0")):
    with p.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==h
spec=importlib.util.spec_from_file_location("lisu",src)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with torch.serialization.safe_globals([(np._core.multiarray.scalar,"numpy.core.multiarray.scalar"),np.dtype,np.dtypes.Float64DType]):
    state=torch.load(ck,map_location="cpu",weights_only=True)
a,b=m.LISU_DECOMP().eval(),m.LISU_JOINT().eval()
a.load_state_dict(state["state_dict_decomp"]); b.load_state_dict(state["state_dict_enhance"])
a.to("cuda"); b.to("cuda"); del state
def forward(x):
    il,re=a(x); _,logits=b(torch.cat((il,re),dim=1)); return logits.softmax(1)
def scores_and_pred(p,q,g):
    v,k=p.topk(2,dim=1)
    # argmax matches original evaluation even if topk tie order changes
    base=p.argmax(1,keepdim=True); u=1-v[:,:1]
    ft=(p-q).abs().sum(1,keepdim=True)/2
    gt=(p-g).abs().sum(1,keepdim=True)/2
    named={"msp":u,"entropy":-(p*torch.log(p.clamp_min(1e-30))).sum(1,keepdim=True)/np.log(14),
           "margin":1-(v[:,:1]-v[:,1:]),"ftv":ft,"gtv":gt,"msp_ftv":(u+ft)/2,"msp_gtv":(u+gt)/2,
           "two_orig_conf":1-((p+q)/2).gather(1,base)}
    return {k:v[0,0].cpu().numpy() for k,v in named.items()},base[0,0].cpu().numpy(),q.argmax(1)[0].cpu().numpy()
def edge_masks(y):
    valid=y!=0
    edge=np.zeros_like(valid)
    eh=valid[:,1:]&valid[:,:-1]&(y[:,1:]!=y[:,:-1]); ev=valid[1:,:]&valid[:-1,:]&(y[1:,:]!=y[:-1,:])
    edge[:,1:] |=eh; edge[:,:-1] |=eh; edge[1:,:] |=ev; edge[:-1,:] |=ev
    for _ in range(2):
        d=edge.copy()
        d[:,1:] |=edge[:,:-1]; d[:,:-1] |=edge[:,1:]; d[1:,:] |=edge[:-1,:]; d[:-1,:] |=edge[1:,:]
        edge=d&valid
    return {"all":valid,"boundary":edge,"interior":valid&~edge}
def metrics(s,e):
    if not len(s): return np.full(4,np.nan)
    idx=np.argsort(s,kind="stable"); s=s[idx]; e=e[idx].astype(np.float64)
    # Equal scores share the group's average error at each rank (expected random tie-breaking).
    start=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]; lens=np.diff(np.r_[start,len(e)])
    e=np.repeat(np.add.reduceat(e,start)/lens,lens)
    risk=np.cumsum(e)/np.arange(1,len(e)+1)
    return np.r_[risk.mean(), [risk[max(0,int(np.ceil(frac*len(e)))-1)] for frac in (.5,.7,.9)]]
def read(data,name):return Image.open(io.BytesIO(data.read(name)))
rows={}; counts={}; total=0; start=time.perf_counter()
torch.set_num_threads(4)
with torch.inference_mode(),ZipFile(arc) as z:
 ids=sorted((Path(n).stem for n in z.namelist() if n.startswith("val_lbl/") and n.endswith(".png")),key=int)
 assert len(ids)==100
 for i,item in enumerate(ids,1):
    y=np.asarray(read(z,"val_lbl/"+item+".png").resize((320,240),Image.Resampling.NEAREST))
    masks=edge_masks(y)
    for cond,view in (("low","l"),("normal","h")):
        im=read(z,"val_rgb_"+view+"/"+item+".png").convert("RGB").resize((320,240),Image.Resampling.BILINEAR)
        x=torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1).unsqueeze(0).cuda()/255
        p=forward(x); f=forward(x.flip(-1)).flip(-1); g=forward(x.pow(.6))
        ss,base,flip=scores_and_pred(p,f,g); err=base!=y
        valid=masks["all"]; dis=base!=flip
        observed=np.array([valid.sum(), (valid&dis).sum(),(valid&dis&err).sum(),(valid&~dis&err).sum()])
        counts[cond]=counts.get(cond,0)+observed
        for area,mask in masks.items():
            for method,s in ss.items():
                rows.setdefault((cond,area,method),[]).append(metrics(s[mask],err[mask]))
    if i%20==0:print("done",i,"seconds",time.perf_counter()-start,flush=True)
arch={}
with (repo/"P3/segmentation_lighting/results/per_image.csv").open(encoding="utf-8-sig") as file:
 for r in csv.DictReader(file):
    if r["policy"]!="flip": continue
    arr=np.array([int(r[f]) for f in ("valid","probe_disagreement","original_errors_at_disagreement","original_errors_at_agreement")])
    arch[r["condition"]]=arch.get(r["condition"],0)+arr
for c in ("low","normal"):
 print("COUNTS",c,counts[c],"MINUS ARCHIVE",counts[c]-arch[c])
 for area in ("all","boundary","interior"):
    print("SUMMARY",c,area)
    base=np.array(rows[(c,area,"msp")])
    bag=np.random.default_rng(20261130).integers(0,len(base),size=(10000,len(base)))
    for name in ("msp","entropy","margin","ftv","msp_ftv","gtv","msp_gtv","two_orig_conf"):
        val=np.array(rows[(c,area,name)])
        diff=val-base
        print(name,"auc_r50_r70_r90",np.nanmean(val,0).round(6),"d_auc and ci",round(np.nanmean(diff[:,0]),6),np.nanpercentile(np.nanmean(diff[bag,0],axis=1),[2.5,97.5]).round(6))
print("elapsed",time.perf_counter()-start)

import json
out=rt/"risk_replay"
out.mkdir(parents=True, exist_ok=True)
with (out/"per_image.csv").open("w", encoding="utf-8",newline="") as f:
 writer=csv.writer(f); writer.writerow(["id","condition","area","method","aurc","risk50","risk70","risk90"])
 for (cond,area,method),values in rows.items():
    for item,v in zip(ids,values): writer.writerow([item,cond,area,method,*v])
results={}
for cond in ("low","normal"):
 for area in ("all","boundary","interior"):
    bag=np.random.default_rng(20261130).integers(0,len(ids),size=(10000,len(ids)))
    methods=("msp","entropy","margin","ftv","msp_ftv","gtv","msp_gtv","two_orig_conf")
    metrics_dict={m:np.nanmean(rows[cond,area,m],axis=0).tolist() for m in methods}
    comparisons={}
    for m1,m2 in (("msp_ftv","msp"),("msp_ftv","entropy"),("msp_ftv","two_orig_conf"),("two_orig_conf","entropy"),("two_orig_conf","msp"),("msp_gtv","msp"),("msp_ftv","msp_gtv")):
        diff=np.array(rows[cond,area,m1])-np.array(rows[cond,area,m2])
        k=m1+" minus "+m2
        comparisons[k]={"point":np.nanmean(diff,axis=0).tolist(),"ci_aurc":np.nanpercentile(np.nanmean(diff[bag,0],axis=1),[2.5,97.5]).tolist()}
        if area=="all": print("contrast",cond,k,comparisons[k]["point"][0],comparisons[k]["ci_aurc"])
    results[cond+" "+area]={"summary":metrics_dict,"differences":comparisons}
(out/"summary.json").write_text(json.dumps({"method":"image-macro AURC; expected tie group risk; errors orig argmax on non-void; percentile bootstrap 10000, image pairs, seed 20261130; GT boundary valid 4-neighbor interface both sides dilated 2 manhattan steps","columns":["aurc","risk50","risk70","risk90"],"aggregate_counts":{k:v.tolist() for k,v in counts.items()},"archive":{k:v.tolist() for k,v in arch.items()},"by_stratum":results},indent=2),encoding="utf-8")
print("OUT_DIR",out,flush=True)
