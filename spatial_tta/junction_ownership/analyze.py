"""Two paired endpoints, each bootstrapped at its independent-design-unit level."""
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
from junction import *
from run import NYU,STORE,image_from


def twod():
    rows=read(ROOT/"scores_2d.csv")
    assert len({(r["key"],r["view"]) for r in rows})==len(rows)==48*2*3
    cells=defaultdict(dict)
    for r in rows:
        cells[r["pair"]][int(r["front"]),r["view"]]=np.array([float(r["s0"]),float(r["s1"])])
    result=[]
    for layout,views in sorted(cells.items()):
        for v in VIEWS:
            # Two prompts independently choose between the two layer orders.
            scores=np.stack([(views[f,"O"]+views[f,v])/2 for f in (0,1)])
            a=scores[0,0]-scores[1,0];b=scores[1,1]-scores[0,1]
            m=a+b
            result.append(dict(unit=layout,v=v,n=1,margin=m,correct=float(m>0),tie=float(m==0),
                         prompt0_margin=a,prompt1_margin=b,both=float(a>0 and b>0),single_task_acc=(int(a>0)+int(b>0))/2))
    write(ROOT/"paired_2d.csv",result)
    return result


def depth():
    sites_by_frame=defaultdict(list)
    for r in read(ROOT/"sites.csv"):
        if r["reason"]=="kept":sites_by_frame[r["key"]].append(r)
    predictions=read(ROOT/"depth_audit.csv")
    assert len({(r["key"],r["view"]) for r in predictions})==len(predictions)==84*3
    hashes={(r["key"],r["view"]):r["output_sha"] for r in predictions}
    details=[];all_rows=[]
    with ZipFile(NYU/"nyu-depth-png.zip") as zipfile:
        for r in read(ROOT/"frames.csv"):
            key=r["key"];ss=sites_by_frame[key]
            if not ss:continue
            js=[(np.array([q["x"],q["y"]],float),np.array([q["nx"],q["ny"]],float)) for q in ss]
            truth=sample(image_from(zipfile,r["truth"]),js).astype(float)
            ok=(truth>0)&(truth<=10000)
            def jump(arr):
                med=np.nanmedian(np.where(ok,arr,np.nan),axis=2)
                return med[:,0]-med[:,1]
            g=jump(truth)
            np.testing.assert_array_equal(g,[float(s["gt_stem_minus_cap_mm"]) for s in ss])
            with np.load(STORE/(key+"_pred.npz")) as f:
                o=f["O"].astype("float64")
                for v in VIEWS:
                    data=f[v];assert ah(data)==hashes[key,v]
                    maps=(o+data)/2
                    j=jump(sample(maps,js)*1000.)
                    m=np.sign(g)*j
                    all_rows.append(dict(unit=r["scene"],v=v,n=len(m),margin=m.mean(),correct=np.mean(m>0),
                                     tie=np.mean(m==0),mae_mm=np.abs(j-g).mean(),cue_only=np.mean(g>0)))
                    for s,p,t in zip(ss,j,g):
                        details.append(dict(unit=r["scene"],frame_id=key,i=s["i"],v=v,gt_mm=t,pred_mm=p,
                                            correct=int(t*p>0),tie=int(p==0)))
    write(ROOT/"paired_depth.csv",all_rows);write(ROOT/"site_predictions.csv",details)
    return all_rows


def estimate(track,rows):
    cells={v:sorted([r for r in rows if r["v"]==v],key=lambda s:s["unit"]) for v in VIEWS}
    units=[r["unit"] for r in cells["O"]]
    assert all([r["unit"] for r in cells[v]]==units for v in VIEWS)
    draws=np.random.default_rng(SEED).integers(len(units),size=(10000,len(units)))
    stats=[]
    for metric in set(cells["O"][0])-{"unit","v","n"}:
        matrix={v:np.array([r[metric] for r in cells[v]],float) for v in VIEWS}
        for name,x in [*matrix.items(),("stem-cap",matrix["stem"]-matrix["cap"]),("stem-O",matrix["stem"]-matrix["O"])]:
            if metric in ("correct","tie","single_task_acc","both","cue_only"):x=x*100
            ci=np.quantile(x[draws].mean(axis=1),[.025,.975])
            stats.append(dict(track=track,metric=metric,method=name,estimate=x.mean(),lo=ci[0],hi=ci[1],units=len(units),
                              sites=sum(int(r["n"]) for r in cells["O"]),positive=int((x>0).sum()),negative=int((x<0).sum()),zero=int((x==0).sum())))
    return stats


if __name__=="__main__":
    frozen=json.loads((ROOT/"freeze.json").read_text())
    assert all(sha(ROOT/k)==v for k,v in frozen["hashes"].items())
    stats=estimate("2d",twod())+estimate("depth",depth())
    write(ROOT/"summary.csv",sorted(stats,key=lambda r:(r["track"],r["metric"],r["method"])))
    for r in stats:
        if r["metric"] in ("correct","mae_mm","margin") and r["method"] in ("stem-cap","stem-O"):print(r)
