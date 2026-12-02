"""Plot the preregistered task contrast alongside deployment gains from the same rooms."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent

def main():
    with (ROOT/"both_tasks_summary.csv").open(encoding="utf8") as f:
        table={r["metric"]:r for r in csv.DictReader(f)}
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.5),layout="constrained",sharex=True)
    panels=[(["EY","EC","interaction"],["Luma: strengthen vs weaken","Chroma: strengthen vs weaken","Luma effect minus chroma effect"]),
            (["Yplus_gain","Yminus_gain","Cplus_gain","Cminus_gain"],["Strengthen luma","Weaken luma","Strengthen chroma","Weaken chroma"])]
    for ax,(metrics,labels),title in zip(axes,panels,("Two-view vs two-view","Two-view vs original only")):
        for track,delta,color,name in (("seg",.13,"#126d76","2D class boundary"),("depth",-.13,"#b04a1a","2.5D depth jump")):
            for i,metric in enumerate(metrics):
                r=table[track+"_"+metric]
                value,lo,hi=(float(r[k]) for k in ("mean","lo","hi"))
                y=len(metrics)-i+delta
                ax.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt="o",color=color,capsize=3,ms=5,
                            label=name if i==0 else None)
        ax.axvline(0,color=".42",linestyle="--",lw=.8)
        ax.set_yticks(range(len(metrics),0,-1),labels)
        ax.set_ylim(.5,len(labels)+.5)
        ax.set_title(title)
        ax.set_xlabel("Boundary F1 difference (percentage points)")
        for side in ("top","right","left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y",length=0)
    axes[0].legend(loc="upper center",bbox_to_anchor=(.55,-.24),ncol=2,frameon=False)
    fig.savefig(ROOT/"task_effects.png",dpi=160,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    main()
