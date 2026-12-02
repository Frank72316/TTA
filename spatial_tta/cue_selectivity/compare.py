"""Reconstruct the paired cross-task interaction from the exported room-level predictions."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_cells(track, identities):
    folder = ROOT/track
    rows = read(folder/"per_frame.csv")
    cells = {}
    for r in rows:
        key = r["key"] if track=="depth" else r["frame_id"]
        assert r["scene"] == identities[key]
        view = r["view"]
        policy = r["policy"] if track=="depth" else r["mode"]
        n_pred,n_ref,hit_pred,hit_ref = [int(r[n]) for n in
            (("pred_edges","gt_edges","matched_pred","matched_gt") if track=="depth" else
             ("pred_edge","gt_edge","matched_pred","matched_gt"))]
        assert hit_pred<=n_pred and hit_ref<=n_ref
        den = hit_pred*n_ref + hit_ref*n_pred
        bf1 = 200*hit_pred*hit_ref/den if den else 100*int(n_pred==n_ref==0)
        assert abs(bf1-float(r["bf1"]))<1e-9
        assert (key,view,policy) not in cells
        cells[key,view,policy]=bf1
    assert len(cells)==len(identities)*(9 if track=="depth" else 10)
    return cells


def main():
    seg = read(ROOT/"seg/frames.csv")
    d = read(ROOT/"depth/frames.csv")
    identities = {r["key"]:r["scene"] for r in d}
    assert len(set(identities.values()))==len(identities)==len(seg)==84
    assert {(r["key"],r["scene"],r["frame"]) for r in d}=={(r["frame_id"],r["scene"],r["rgb_member"]) for r in seg}
    lock = json.loads((ROOT/"seg/freeze.json").read_text())
    depth_lock = json.loads((ROOT/"depth/freeze.json").read_text())
    evidence = json.loads((ROOT/"evidence_summary.json").read_text())
    assert evidence["archive_sha256"] == depth_lock["archive_sha"] == lock["rgb_zip_sha"]
    assert evidence["labels_sha256"] == lock["labels_sha"]
    joined = read(ROOT/"evidence_scenes.csv")
    assert {r["key"]:r["scene"] for r in joined} == identities
    eligible = [r for r in joined if r["association_interaction"]]
    assert len(eligible) == evidence["scenes"]
    a = np.array([[float(r[k]) for k in ("sem_C","sem_Y","depth_C","depth_Y")] for r in eligible])
    independent_interaction = a[:,0]-a[:,1]-a[:,2]+a[:,3]
    np.testing.assert_allclose(independent_interaction.mean(),evidence["association_interaction"]["mean"])
    for k,hashes in (("seg",lock["sha"]),("depth",depth_lock["files"])):
        for name,expected in hashes.items():
            assert sha(ROOT/k/name) == expected, name
    rooms = sorted(identities)
    results = [dict(key=k,scene=identities[k]) for k in rooms]
    for track in ("seg","depth"):
        c = get_cells(track,identities)
        for r in results:
            key=r["key"]
            base=c[key,"O","single"]
            r[track+"_O"] = base
            for family in ("Y","C"):
                plus=c[key,family+"_plus","tta"]
                minus=c[key,family+"_minus","tta"]
                r[track+"_E"+family] = plus-minus
                r[track+"_"+family+"plus_gain"] = plus-base
                r[track+"_"+family+"minus_gain"] = minus-base
            r[track+"_interaction"]=r[track+"_EY"]-r[track+"_EC"]
    for r in results:
        r["depth_minus_seg_interaction"]=r["depth_interaction"]-r["seg_interaction"]
        for family in ("Y","C"):
            r["depth_minus_seg_E"+family]=r["depth_E"+family]-r["seg_E"+family]
    write(ROOT/"both_tasks_scenes.csv",results)
    draws = np.random.default_rng(20261202).integers(len(rooms),size=(10000,len(rooms)))
    stats = []
    for metric in list(results[0])[2:]:
        a = np.array([r[metric] for r in results])
        lo,hi=np.quantile(np.mean(a[draws],axis=1),[.025,.975])
        stats.append(dict(metric=metric,mean=float(a.mean()),lo=lo,hi=hi,
                          rooms=len(a),positive=int((a>0).sum()),negative=int((a<0).sum()),zero=int((a==0).sum())))
    write(ROOT/"both_tasks_summary.csv",stats)
    for r in stats:
        print(r["metric"],"%.3f [%.3f, %.3f]"%(r["mean"],r["lo"],r["hi"]))


if __name__=="__main__":
    main()
