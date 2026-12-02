"""Offline, human-score rankings with entire reference photos as resampling units."""
from collections import defaultdict,Counter
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from split import split_kadid

ROOT=Path(__file__).resolve().parent
VIEWS=("O","coherent_soft","incoherent_soft","coherent_sharp","incoherent_sharp")
SEED=20261203
FOCUS={"kadid":{1:"blur",11:"noise"},"tid":{8:"blur",1:"noise"}}
STRATA=("all","cross_type","within_type","blur","noise","blur_adjacent","noise_adjacent","blur_clear","noise_clear")


def read(path):
    func=gzip.open if path.suffix==".gz" else open
    with func(path,"rt",encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(name,rows):
    fn=gzip.open if name.endswith(".gz") else open
    with fn(ROOT/name,"wt",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)


def intervals(arr):
    ar=np.array(arr,dtype=float)
    ar=ar[np.isfinite(ar)]
    if not len(ar):return float("nan"),float("nan"),float("nan"),0
    draws=np.random.default_rng(SEED).integers(len(ar),size=(10000,len(ar)))
    lo,hi=np.quantile(ar[draws].mean(axis=1),[.025,.975])
    return float(ar.mean()),float(lo),float(hi),len(ar)


def rho(x,y):
    a=rankdata(x);b=rankdata(y)
    a-=a.mean();b-=b.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a@b)/denom) if denom else float("nan")


def moves(a,b):
    labels={1:"right",0:"tie",-1:"wrong"}
    return {labels[i]+"_to_"+labels[j]:int(np.sum((a==i)&(b==j))) for i in labels for j in labels}


def by_reference():
    source=read(ROOT/"scores.csv.gz")
    blocks=defaultdict(list)
    for r in source:blocks[r["dataset"],r["ref"],r["model"]].append(r)
    assert len(blocks)==212
    external_excluded=set()
    overrides=ROOT/"data"/"external_exclusions.csv"
    if overrides.exists():
        external_excluded={r["ref"] for r in read(overrides)}
    details=[];sources=[]; transitions=[]; responses=[]; correlations=[]
    for (ds,ref,model),items in sorted(blocks.items()):
        fold=split_kadid()[ref] if ds=="kadid" else ("external_overlap" if ref in external_excluded else "external")
        idx=dict(dataset=ds,split=fold,model=model,ref=ref)
        rows=sorted(items,key=lambda r:(int(r["dist"]),int(r["level"])))
        n=len(rows)
        expected=10
        assert n==expected and len({(r["dist"],r["level"]) for r in rows})==n
        images=np.array([r["image"] for r in rows])
        q=np.array([float(r["quality"]) for r in rows])
        dist=np.array([int(r["dist"]) for r in rows])
        level=np.array([int(r["level"]) for r in rows])
        native={v:np.array([float(r[v]) for r in rows]) for v in VIEWS}
        ranks={v:(native[v]+native["O"])*.5 for v in VIEWS}
        assert all(np.isfinite(s).all() for s in ranks.values())
        l,h=np.triu_indices(n,k=1)
        truth=np.sign(q[l]-q[h])
        criteria={"all":np.ones(len(l),bool),"cross_type":dist[l]!=dist[h],"within_type":dist[l]==dist[h]}
        for typ in sorted(set(dist)):
            mask=(dist[l]==typ)&(dist[h]==typ)
            criteria[f"type_{typ:02d}"]=mask
            label=FOCUS[ds].get(typ)
            if label:
                criteria[label]=mask
                criteria[label+"_adjacent"]=mask&(abs(level[l]-level[h])==1)
                criteria[label+"_clear"]=mask&(abs(q[l]-q[h])>=(.4 if ds=="kadid" else .9))
        signs={v:np.sign(values[l]-values[h])*truth for v,values in ranks.items()}
        for group,mask in criteria.items():
            active=mask & (truth!=0)
            m=int(active.sum())
            if not m: continue
            base=signs["O"][active]
            for v,s in signs.items():
                u=s[active]
                nr=int((u>0).sum());nt=int((u==0).sum())
                details.append(dict(**idx,group=group,strategy=v,eligible=m,human_tie=int((mask&(truth==0)).sum()),
                    win=nr,tie=nt,wrong=m-nr-nt,acc=nr/m*100,**moves(base,u)))
            if group in ("blur","noise","all","blur_clear","noise_clear","blur_adjacent","noise_adjacent"):
                a,b=signs["incoherent_soft"][active],signs["coherent_soft"][active]
                transitions.append(dict(**idx,group=group,eligible=m,
                    direct_delta=float(np.mean((b>0).astype(float)-(a>0))*100),**moves(a,b)))
                if group in ("blur","noise"):
                    for j in np.flatnonzero(active&(signs["incoherent_soft"]!=signs["coherent_soft"])):
                        sources.append(dict(**idx,group=group,first=images[l[j]],second=images[h[j]],human_margin=q[l[j]]-q[h[j]],
                            original_margin=ranks["O"][l[j]]-ranks["O"][h[j]],
                            incoherent_margin=ranks["incoherent_soft"][l[j]]-ranks["incoherent_soft"][h[j]],
                            coherent_margin=ranks["coherent_soft"][l[j]]-ranks["coherent_soft"][h[j]]))
        for group,test in [("all",np.ones(n,bool))]+[(label,dist==i) for i,label in FOCUS[ds].items()]:
            for v in VIEWS:
                d=native[v][test]-native["O"][test]
                responses.append(dict(**idx,group=group,view=v,n=int(test.sum()),signed=float(d.mean()),
                       absolute=float(abs(d).mean()),zero=int(np.sum(d==0))))
                correlations.append(dict(**idx,group=group,strategy=v,srho=rho(ranks[v][test],q[test])))
    write("per_reference.csv.gz",details)
    write("direct_transitions.csv",transitions)
    write("response.csv.gz",responses)
    write("srcc_by_reference.csv.gz",correlations)
    if sources:write("changed_pairs.csv.gz",sources)
    return details,transitions,correlations


def summarize(details,transitions,correlations):
    strata=defaultdict(list)
    for row in details:
        strata[row["dataset"],row["split"],row["model"],row["group"],row["strategy"]].append(row)
    results=[]
    for (ds,fold,model,group,strategy),rows in sorted(strata.items()):
        base={r["ref"]:r["acc"] for r in strata[ds,fold,model,group,"O"]}
        vals=[r["acc"] for r in rows];gain=[r["acc"]-base[r["ref"]] for r in rows]
        value,lo,hi,n=intervals(gain)
        results.append(dict(dataset=ds,split=fold,model=model,group=group,strategy=strategy,refs=n,
            eligible=sum(r["eligible"] for r in rows),human_ties=sum(r["human_tie"] for r in rows),
            correct=sum(r["win"] for r in rows),model_ties=sum(r["tie"] for r in rows),accuracy=float(np.mean(vals)),
            gain_vs_O=value,gain_low=lo,gain_high=hi,
            **{k:sum(r[k] for r in rows) for k in moves(np.array([]),np.array([]))}))
    write("strategy_summary.csv",results)
    groups=defaultdict(dict)
    tid_status=read(ROOT/"data"/"reference_overlap"/"tid_status.csv")
    unmatched={f"I{int(r['tid_ref_id']):02d}" for r in tid_status if int(r["live_match"])==0}
    assert len(unmatched)==6
    for r in transitions:groups[r["dataset"],r["split"],r["model"]][r["ref"],r["group"]]=r
    for r in transitions:
        if r["dataset"]=="tid" and r["ref"] in unmatched:
            groups["tid","external_live_unmatched",r["model"]][r["ref"],r["group"]]=r
    primary=[]
    for (ds,fold,model),cells in sorted(groups.items()):
        refs=sorted({k[0] for k in cells})
        for suffix in ("","_adjacent","_clear"):
            outputs={}
            for group in ("noise","blur"):
                outputs[group]={ref:cells[ref,group+suffix]["direct_delta"] for ref in refs if (ref,group+suffix) in cells}
            common=sorted(set(outputs["noise"]) & set(outputs["blur"]))
            for name in ("noise","blur","interaction"):
                values=[(outputs["noise"][r]-outputs["blur"][r]) if name=="interaction" else outputs[name][r] for r in common]
                v,lo,hi,n=intervals(values)
                checked=("noise","blur") if name=="interaction" else (name,)
                any_change=sum(any(cells[r,g+suffix][k] for g in checked for k in
                    ("right_to_wrong","wrong_to_right","right_to_tie","tie_to_right","wrong_to_tie","tie_to_wrong"))
                    for r in common)
                primary.append(dict(dataset=ds,split=fold,model=model,pairs=suffix or "all",measure=name,
                    pp=v,lo=lo,hi=hi,refs=n,positive=sum(x>0 for x in values),negative=sum(x<0 for x in values),
                    equal=sum(x==0 for x in values),refs_with_choice_change=any_change,
                    zero_event_upper95_pct=(100*(1-.05**(1/n)) if n and not any_change else "")))
    write("primary.csv",primary)
    sums=defaultdict(list)
    for r in correlations:
        sums[r["dataset"],r["split"],r["model"],r["group"],r["strategy"]].append(r)
    small=[]
    for (ds,fold,m,g,s),rows in sorted(sums.items()):
        b={r["ref"]:r["srho"] for r in sums[ds,fold,m,g,"O"]}
        v,lo,hi,n=intervals([r["srho"]-b[r["ref"]] for r in rows])
        small.append(dict(dataset=ds,split=fold,model=m,group=g,strategy=s,refs=n,srho=np.nanmean([r["srho"] for r in rows]),
           change=v,lo=lo,hi=hi))
    write("srcc_summary.csv",small)


if __name__=="__main__":
    summarize(*by_reference())
