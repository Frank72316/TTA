from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/"primary.csv").open(encoding="utf8") as f:
    rows=[r for r in csv.DictReader(f) if r["pairs"]=="all" and r["measure"]=="interaction"]
fig,ax=plt.subplots(figsize=(7.8,3.4),layout="constrained")
for marker,model,name,color,k in [("o","brisque","BRISQUE","#07665b",.12),("s","secondary","PaQ-2-PiQ","#b74c26",-.12)]:
    for i,(fold,label) in enumerate([("external_live_unmatched","TID / 6 unmatched"),("external","TID / 25"),("confirmation","KADID confirmation / 41"),("development","KADID development / 40")]):
        r=next(x for x in rows if x["model"]==model and x["split"]==fold)
        x,lo,hi=[float(r[v]) for v in ("pp","lo","hi")]
        ax.errorbar(x,i+k,xerr=[[x-lo],[hi-x]],fmt=marker,color=color,capsize=3,label=name if i==0 else None)
ax.set_yticks(range(4),["TID / 6 unmatched","TID / 25","KADID confirmation / 41","KADID development / 40"])
ax.set_xlabel("Difference in ranking effects: noise minus blur (percentage points)")
ax.axvline(0,color=".5",ls="--",lw=.8)
ax.legend(ncol=2,frameon=False,loc="upper right")
ax.set_ylim(-.52,3.6)
ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y",length=0)
fig.savefig(root/"primary_effect.png",dpi=150,bbox_inches="tight")
