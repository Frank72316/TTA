"""Score independent five-image cells; each cache is atomic and bound to code, image and model."""
import argparse
import csv
import hashlib
import json
import os
import socket
import time
from collections import defaultdict
from pathlib import Path
from PIL import Image
import numpy as np
from intervention import render,VIEWS

ROOT=Path(__file__).resolve().parent
ASSETS=Path(os.environ.get("IQA_DATA","/home/data/users/shenc/tta_quality_cues_v1"))
CACHE=Path(os.environ.get("IQA_RUN_CACHE",str(ASSETS/"runs")))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_table(path, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def canon(ref):
    return f"I{int(''.join(ch for ch in ref if ch.isdigit())):02d}"


def load_cells(model,dataset):
    records=csvrows(ASSETS/(dataset+"_manifest.csv"))
    if model=="secondary":
        ids={"kadid":{1,11},"tid":{1,8}}[dataset]
        records=[r for r in records if int(r["dist"]) in ids]
    cells=defaultdict(list)
    for r in records:
        r=dict(r,dataset=dataset,ref=canon(r["ref"]),dist=int(r["dist"]),level=int(r["level"]))
        cells[(dataset,r["ref"],r["dist"])].append(r)
    for key,group in cells.items():
        assert sorted(r["level"] for r in group)==[1,2,3,4,5],key
    return cells


def directory(model,dataset):
    paths=[ROOT/n for n in ("protocol.md","split.csv","intervention.py","run.py")]
    paths.append(ROOT/"models/scorers.py")  # entry point validates all weight digests
    if not (ROOT/"models/scorers.py").exists():
        raise FileNotFoundError("models/scorers.py")
    paths.append(ASSETS/(dataset+"_manifest.csv"))
    identity=hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()
    return CACHE/identity/dataset/model


def execute(model,dataset,shard,workers):
    from models.scorers import build
    cells=load_cells(model,dataset)
    dest=directory(model,dataset)
    dest.mkdir(parents=True,exist_ok=True)
    total_new=hits=0
    t=time.monotonic()
    scorer=build(model)
    for (ds,ref,dist),rows in sorted(cells.items())[shard::workers]:
        save=dest/(f"{ref}_{dist:02d}.json")
        if save.exists():
            saved=json.loads(save.read_text())
            assert len(saved)==5 and all(len(x["scores"])==5 for x in saved)
            hits+=25
            continue
        group=[]
        for r in sorted(rows,key=lambda x:x["level"]):
            path=Path(r["path"])
            with Image.open(path) as im:
                rgb=np.array(im.convert("RGB"))
            views,audit=render(rgb)
            values=scorer([views[k] for k in VIEWS])
            scores=[float(x) for x in values]
            assert len(scores)==5 and np.isfinite(scores).all(),(path,scores)
            group.append(dict(dataset=ds,ref=ref,dist=dist,level=r["level"],image=path.name,
                       rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                       model=model,scores=scores,audit=audit))
            total_new+=5
        tmp=save.with_suffix(".tmp-"+str(os.getpid()))
        tmp.write_text(json.dumps(group),encoding="utf8")
        tmp.replace(save)
    log=dest/(f"timing_{time.time_ns()}_{shard:02d}.json")
    log.write_text(json.dumps(dict(host=socket.gethostname(),pid=os.getpid(),model=model,dataset=dataset,
             shard=shard,workers=workers,new=total_new,hits=hits,seconds=time.monotonic()-t)),encoding="utf8")
    print(dataset,model,shard,total_new,hits,flush=True)


def export(models):
    from gzip import open as gzopen
    records=[];audits={};logs=[]
    for ds in ("kadid","tid"):
        for model in models:
            cells=load_cells(model,ds)
            dest=directory(model,ds)
            for (dataset,ref,dist),source in sorted(cells.items()):
                group=json.loads((dest/(f"{ref}_{dist:02d}.json")).read_text())
                assert len(group)==5
                for x,r in zip(group,sorted(source,key=lambda x:x["level"])):
                    assert (x["dataset"],x["ref"],x["dist"],x["level"],x["image"])==(dataset,ref,dist,r["level"],Path(r["path"]).name)
                    audit=x.pop("audit")
                    key=(dataset,ref,dist,r["level"])
                    assert audit==audits.setdefault(key,audit)
                    values=x.pop("scores")
                    records.append(dict(**x,quality=r["quality"],**dict(zip(VIEWS,values))))
            logs.extend(json.loads(p.read_text()) for p in sorted(dest.glob("timing*.json")))
    assert len(records)==len({(r["dataset"],r["ref"],r["dist"],r["level"],r["model"]) for r in records})
    for name,rows in (("scores",records),("inputs",[dict(dataset=k[0],ref=k[1],dist=k[2],level=k[3],**v) for k,v in sorted(audits.items())])):
        with gzopen(ROOT/(name+".csv.gz"),"wt",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    write_table(ROOT/"timing.csv",logs)
    print(len(audits),"images;",len(records)*5,"scores;",sum(l["new"] for l in logs),"new score evaluations in completed shards")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("score","export"))
    p.add_argument("--model",choices=["brisque","secondary"],default="brisque")
    p.add_argument("--dataset",choices=["kadid","tid"],default="kadid")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    if args.action=="score":
        assert 0<=args.shard<args.workers
        execute(args.model,args.dataset,args.shard,args.workers)
    else:
        export(["brisque","secondary"])
