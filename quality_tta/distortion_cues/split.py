"""Freeze content IDs before inference; independent of MOS or metric output."""
from hashlib import sha256
from pathlib import Path
import csv

HERE=Path(__file__).resolve().parent
def split_kadid():
    refs=[f"I{i:02d}" for i in range(1,82)]
    order=sorted(refs,key=lambda ref:sha256(("quality-cue-v1/"+ref).encode()).hexdigest())
    return {ref:("development" if i<40 else "confirmation") for i,ref in enumerate(order)}

if __name__=="__main__":
    with (HERE/"split.csv").open("w",newline="",encoding="utf8") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["dataset","ref","split"])
        out.writerows([("kadid",r,s) for r,s in sorted(split_kadid().items())])
        out.writerows([("tid",f"I{i:02d}","external") for i in range(1,26)])
