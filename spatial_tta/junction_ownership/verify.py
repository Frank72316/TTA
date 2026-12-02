"""Recompute decisions from exported scores and check them against the paired tables."""
from collections import Counter, defaultdict
import json
import numpy as np
from junction import ROOT, SEED, VIEWS, junctions, layout, read, save, sha, sites


def classify(value):
    return "correct" if value > 0 else "wrong" if value < 0 else "tie"


def recompute():
    manifest = json.loads((ROOT / "freeze.json").read_text())
    assert all(sha(ROOT / name) == digest for name, digest in manifest["hashes"].items())
    raw = {(r["key"], r["view"]): r for r in read(ROOT / "scores_2d.csv")}
    results = {(r["unit"], r["v"]): r for r in read(ROOT / "paired_2d.csv")}
    assert len(raw) == 288 and len(results) == 144
    two_d = defaultdict(Counter)
    for i in range(1, 49):
        pair = f"s{i:03}"
        choices = {}
        for view in VIEWS:
            q = []
            for front in (0, 1):
                key = f"{pair}_{front}"
                a = raw[key, "O"]
                b = raw[key, view]
                assert a["pair"] == b["pair"] == pair and int(a["front"]) == int(b["front"]) == front
                q.append([(float(a[col])+float(b[col]))/2 for col in ("s0", "s1")])
            margins = q[0][0]-q[1][0], q[1][1]-q[0][1]
            record = results[pair, view]
            assert sum(margins) == float(record["margin"])
            assert int(sum(margins)>0) == float(record["correct"])
            choices[view] = classify(sum(margins))
        for ref in ("O","cap"):
            two_d[ref][choices[ref]+"_to_"+choices["stem"]] += 1

    sites_by_key = defaultdict(dict)
    truth = {}
    independent = defaultdict(list)
    for row in read(ROOT / "site_predictions.csv"):
        key = row["unit"], row["i"]
        view = row["v"]
        assert view not in sites_by_key[key]
        gt = float(row["gt_mm"])
        pred = float(row["pred_mm"])
        assert gt == truth.setdefault(key, gt) and abs(gt)>=150
        outcome = classify(gt*pred)
        assert int(outcome=="correct") == int(row["correct"])
        sites_by_key[key][view] = outcome
        independent[key[0],view].append((int(outcome=="correct"), abs(pred-gt)))
    assert len(sites_by_key) == 235 and len(independent) == 71*3
    for row in read(ROOT / "paired_depth.csv"):
        accuracy, error = np.mean(independent[row["unit"],row["v"]],axis=0)
        np.testing.assert_allclose([accuracy,error],[float(row["correct"]),float(row["mae_mm"])],rtol=1e-12)
    transitions = defaultdict(Counter)
    changed_rooms = defaultdict(set)
    for key, choices in sites_by_key.items():
        assert set(choices) == set(VIEWS)
        for ref in ("O","cap"):
            transitions[ref][choices[ref]+"_to_"+choices["stem"]] += 1
            if choices[ref] != choices["stem"]:
                changed_rooms[ref].add(key[0])
    cue = sum(x>0 for x in truth.values())

    # Post-run geometrical diagnostic. No labels enter detection or rendering.
    explanatory = Counter(consistent=0, reversed=0, other=0)
    for i in range(48):
        _, imgs, ids = layout(SEED+i)
        for front, rgb in enumerate(imgs):
            for point, normal in junctions(rgb):
                samples = ids[front][sites(point, normal)].reshape(2,2,9)
                if np.all(samples == samples[:,:,:1]):
                    stem, cap = [set(row) for row in samples[:,:,0]]
                    far = {-1,1-front}
                    if stem == far and cap == {front}:
                        explanatory["consistent"] += 1
                        continue
                    if cap == far and stem == {front}:
                        explanatory["reversed"] += 1
                        continue
                explanatory["other"] += 1
    assert sum(explanatory.values()) == sum(int(r["junctions"]) for r in read(ROOT/"layouts.csv"))
    result = dict(two_d_transitions=two_d,depth_site_transitions=transitions,
                  depth_rooms_with_any_change={s:len(changed_rooms[s]) for s in ("O","cap")},
                  geometry_correct_sites=cue,geometry_total_sites=len(truth),two_d_topology_exploratory=explanatory,
                  zero_changed_48_upper95=1-.05**(1/48),zero_changed_71_upper95=1-.05**(1/71))
    save(ROOT/"verification.json",result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    recompute()
