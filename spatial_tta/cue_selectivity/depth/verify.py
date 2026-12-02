"""Check exported counts, matched metrics, contrasts, and paired intervals without model files."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(filename):
    with (ROOT / filename).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def verify():
    frozen=json.loads((ROOT/"freeze.json").read_text())
    for name,digest in frozen["files"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    data=load("per_frame.csv")
    audits=load("view_audit.csv")
    scenes=sorted({r["scene"] for r in data})
    count=len(scenes)
    assert count==84 and len(data)==9*count
    assert len({(r["scene"],r["view"],r["policy"]) for r in data})==len(data)
    assert len({(r["key"],r["view"]) for r in audits})==len(audits)==5*count
    cells={}
    for r in data:
        m,n,p,q=(int(r[f]) for f in ("matched_gt","gt_edges","matched_pred","pred_edges"))
        assert 0<=m<=n and 0<=p<=q and int(r["tol_px"])==2
        pr=p/q if q else 0
        rc=m/n if n else 0
        bf=200*pr*rc/(pr+rc) if pr+rc else 100*int(n==q==0)
        assert abs(bf-float(r["bf1"]))<1e-12
        cells[r["scene"],r["view"],r["policy"]]=r
    # The seeded bootstrap indexes the published frame-ID ordering.
    order=sorted(scenes,key=lambda s:cells[s,"O","single"]["key"])
    scores=[]
    for s in order:
        vals=list(map(float,[cells[s,v,"tta"]["bf1"] for v in ("Y_plus","Y_minus","C_plus","C_minus")]))
        scores.append((vals[0]-vals[1])-(vals[2]-vals[3]))
    rng=np.random.default_rng(20261202)
    means=np.array([np.mean(rng.choice(scores,size=count,replace=True)) for _ in range(10000)])
    conf=np.quantile(means,[.025,.975])
    main=next(r for r in load("summary.csv") if (r["metric"],r["contrast"])==("bf1","E_Y_minus_E_C"))
    np.testing.assert_allclose([np.mean(scores),*conf],[float(main[k]) for k in ("mean","lo","hi")],rtol=1e-12)
    print(f"{count} rooms, {len(data)} metric records, {len(audits)} input hashes; BF1 and paired interval OK")


if __name__=="__main__":
    verify()
