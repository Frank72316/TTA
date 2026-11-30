"""Recover MAE, treatment differences and interval endpoints from the portable point table."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path(__file__).resolve().parent


def csv_rows(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    freeze=json.loads((ROOT/"freeze.json").read_text())
    for name,h in freeze["inputs"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    audit=csv_rows("view_audit.csv")
    assert len({(r["frame_id"],r["view"]) for r in audit})==len(audit)==760
    gains=defaultdict(list)
    with gzip.open(ROOT/"point_results.csv.gz","rt",encoding="utf8") as f:
        for r in csv.DictReader(f):
            target=float(r["gt_mm"])
            vals=[]
            for arm in ("uniform","shadow"):
                errs=[];agg=[]
                for pol in range(2):
                    a,b=(float(r[f"{arm}_{pol}_{k}"]) for k in ("single","gamma"))
                    errs.append(abs(a-target))
                    agg.append(abs((a+b)/2-target))
                vals.extend((np.mean(errs),np.mean(agg)))
            o,ot,s,st=vals
            gains[r["group"],r["scene"]].append(vals+[o-ot,s-st,(s-st)-(o-ot),s-o])
    keys=["uniform_single","uniform_tta","shadow_single","shadow_tta","uniform_gain","shadow_gain","extra_gain","shadow_harm"]
    scenes={(g,s):np.mean(v,axis=0) for (g,s),v in gains.items()}
    lookup={(r["group"],r["metric"]):r for r in csv_rows("summary.csv")}
    max_error=0.
    for g in ("flat","jump","flat_minus_jump"):
        ids=sorted(s for label,s in scenes if label==g) if g!="flat_minus_jump" else sorted(s for label,s in scenes if label=="jump" and ("flat",s) in scenes)
        values=np.stack([scenes[g,s] if g!="flat_minus_jump" else scenes["flat",s]-scenes["jump",s] for s in ids])
        rng=np.random.default_rng(20261201)
        counts=np.stack([np.bincount(rng.choice(len(ids),len(ids)),minlength=len(ids)) for _ in range(10000)])
        ci=np.percentile((counts@values)/len(ids),[2.5,97.5],axis=0)
        for i,k in enumerate(keys):
            expected=[float(lookup[g,k][j]) for j in ("mean","lo","hi")]
            max_error=max(max_error,float(np.max(np.abs(np.array(expected)-[values[:,i].mean(),*ci[:,i]]))))
    assert max_error<1e-8
    print("24 paired estimates and both CI endpoints validated; maximum difference in mm:",max_error)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei","Droid Sans Fallback"):
        if name in fonts:
            plt.rcParams["font.family"]=[name,"DejaVu Sans"];break
    plt.rcParams["axes.unicode_minus"]=False
    fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    for ax,(g,title) in zip(axes,(("flat","近等深 · 95 个场景"),("jump","真实跳变 · 86 个场景"))):
        ax.axvline(0,c="#65717a",lw=1)
        for i,k in enumerate(("uniform_gain","shadow_gain","extra_gain")):
            mean,lo,hi=[float(lookup[g,k][j]) for j in ("mean","lo","hi")]
            ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt="o",ms=6,capsize=4,color="#b15426" if i==2 else "#197477")
            ax.annotate(f"{mean:+.2f}",(mean,i),xytext=(0,6),textcoords="offset points",ha="center")
        ax.set(yticks=[0,1,2],yticklabels=["均匀调暗收益","模拟阴影收益","阴影减均匀"],ylim=(2.45,-.5),title=title,
               xlabel="落差绝对误差降低量（mm）")
        ax.grid(axis="x",alpha=.13)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.savefig(ROOT/"intervals.png",dpi=170);plt.close(fig)


if __name__=="__main__":
    main()
