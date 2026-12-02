"""Validate the official human quality labels and freeze the intended full factorial dataset."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from PIL import Image


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<22), b""): h.update(buf)
    return h.hexdigest()


def collect(dataset, root):
    if dataset=="kadid":
        label=next(root.rglob("dmos.csv"))
        images=label.parent/"images"
        with label.open(encoding="utf-8-sig", newline="") as f:
            records=[(r["dist_img"], r["dmos"], r["ref_img"]) for r in csv.DictReader(f)]
        references=images
        nref,ndist,lo,hi=81,25,1,5
    else:
        label=next(root.rglob("mos_with_names.txt"))
        records=[]
        for line in label.read_text(encoding="ascii").splitlines():
            if line.strip():
                quality,filename=line.split()
                records.append((filename,quality,filename.split("_")[0]+".bmp"))
        dirs={d.name.lower():d for d in label.parent.iterdir() if d.is_dir()}
        images,references=dirs["distorted_images"],dirs["reference_images"]
        nref,ndist,lo,hi=25,24,0,9
    distfiles={p.name.lower():p.resolve() for p in images.iterdir() if p.is_file() and not p.name.startswith(".")}
    reffiles={p.name.lower():p.resolve() for p in references.iterdir() if p.is_file() and not p.name.startswith(".")}
    coverage=set()
    rows=[]
    for filename, score, refname in records:
        match=re.fullmatch(r"i(\d{2})_(\d{2})_(\d{1,2})\.(?:png|bmp)",filename.lower())
        if not match: raise ValueError(filename)
        ref,dist,level=map(int,match.groups())
        path=distfiles[filename.lower()]
        refpath=reffiles[refname.lower()]
        if not lo<=float(score)<=hi or refpath.stem.upper()!=f"I{ref:02d}":
            raise ValueError((filename,score,refpath))
        key=ref,dist,level
        if key in coverage: raise ValueError(f"duplicate: {key}")
        coverage.add(key)
        rows.append(dict(dataset=dataset,ref=f"I{ref:02d}",dist=dist,level=level,path=str(path),
                         quality=score,ref_path=str(refpath)))
    assert coverage==set(product(range(1,nref+1),range(1,ndist+1),range(1,6)))
    return sorted(rows,key=lambda r:(r["ref"],r["dist"],r["level"])),label


def dump(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["kadid","tid"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    a=p.parse_args()
    rows,label=collect(a.dataset,a.root)
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=a.out/f"{a.dataset}_manifest.csv"
    dump(manifest,rows)
    print(f"Manifest ready: {manifest} ({len(rows)} rows)",flush=True)
    dimensions=Counter()
    paths=sorted({r[c] for r in rows for c in ("path","ref_path")})
    ledger=[]
    for path in paths:
        path=Path(path)
        with Image.open(path) as im:
            im.load()
            dimensions[str(im.size)]+=1
        ledger.append(dict(name=path.name,sha256=sha(path),bytes=path.stat().st_size))
    dump(a.out/f"{a.dataset}_file_hashes.csv",ledger)
    report=dict(rows=len(rows),files=len(paths),ref_count=len({r["ref"] for r in rows}),
                dist_count=len({r["dist"] for r in rows}),quality_min=min(float(r["quality"]) for r in rows),
                quality_max=max(float(r["quality"]) for r in rows),all_files_decoded=True,dimensions=dimensions,
                manifest_sha=sha(manifest),labels_name=label.name,labels_sha=sha(label),
                input_root=str(a.root),archive_name=a.archive.name,archive_bytes=a.archive.stat().st_size,
                archive_sha=sha(a.archive),file_ledger_sha=sha(a.out/f"{a.dataset}_file_hashes.csv"))
    (a.out/f"{a.dataset}_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__=="__main__": main()
