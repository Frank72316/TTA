"""Independent exact-arithmetic ranking replay and medium-scope inventory (standard library)."""
import csv
import gzip
import itertools
import json
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from split import split_kadid

HERE=Path(__file__).parent
def read(name):
    path=HERE/name
    with (gzip.open if name.endswith(".gz") else open)(path,"rt",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def main():
    records=read("scores.csv.gz")
    models=("brisque","secondary")
    views=("O","coherent_soft","incoherent_soft","coherent_sharp","incoherent_sharp")
    assert len(records)==2120
    identities=set();blocks=defaultdict(list)
    for r in records:
        k=r["dataset"],r["ref"],int(r["dist"]),int(r["level"])
        assert (k,r["model"]) not in identities and r["model"] in models
        identities.add((k,r["model"]))
        assert len(r["rgb_sha256"])==64
        blocks[k[:3]+(r["model"],)].append(r)
    assert len({k for k,m in identities})==1060 and len(blocks)==424
    per=read("per_reference.csv.gz")
    table={(r["dataset"],r["ref"],r["model"],r["group"],r["strategy"]):r for r in per}
    ir=read("primary.csv")
    direct={};tested=0
    for (ds,ref,num,m),rows in blocks.items():
        assert sorted(int(r["level"]) for r in rows)==[1,2,3,4,5]
        counts={v:[0,0,0] for v in views}
        g="blur" if num=={"kadid":1,"tid":8}[ds] else "noise"
        for a,b in itertools.combinations(rows,2):
            human=Decimal(a["quality"])-Decimal(b["quality"])
            if human==0:continue
            for v in views:
                base=Fraction.from_float(float(a["O"]))-Fraction.from_float(float(b["O"]))
                extra=Fraction.from_float(float(a[v]))-Fraction.from_float(float(b[v]))
                val=(base+extra)*(1 if human>0 else -1)
                counts[v][0 if val>0 else 1 if val==0 else 2]+=1
                tested+=1
        for v,(win,tie,wrong) in counts.items():
            r=table[ds,ref,m,g,v]
            assert [win,tie,wrong]==[int(r[k]) for k in ("win","tie","wrong")]
        direct[ds,ref,m,g]=100*(counts["coherent_soft"][0]-counts["incoherent_soft"][0])/sum(counts["O"])
    unmatched={f"I{int(r['tid_ref_id']):02d}" for r in read("data/reference_overlap/tid_status.csv") if int(r["live_match"])==0}
    for r in ir:
        if r["pairs"]!="all" or r["measure"]!="interaction":continue
        ds,m,s=r["dataset"],r["model"],r["split"]
        refs={k[1] for k in direct if k[0]==ds and k[2]==m}
        if ds=="kadid":refs={f for f in refs if split_kadid()[f]==s}
        if s=="external_live_unmatched":refs &= unmatched
        effect=sum(direct[ds,f,m,"noise"]-direct[ds,f,m,"blur"] for f in refs)/len(refs)
        assert abs(effect-float(r["pp"]))<1e-9
    audit=read("inputs.csv.gz")
    assert len(audit)==1060 and all(float(r["coherent_mean"])>=float(r["incoherent_mean"]) for r in audit)
    out=dict(images=len(audit),models=2,views_per_image=5,unique_scores=5*len(records),
             primary_pair_strategy_decisions_checked=tested,
             zero_input_changes=sum(int(r["pixels_per_arm"])==0 for r in audit),
             fully_matched=True)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)

if __name__=="__main__":
    main()
