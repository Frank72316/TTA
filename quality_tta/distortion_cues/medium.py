"""Medium run entry point. Reuse identical frozen cell-level scores, restrict both models to two types."""
import argparse
import run

original_cells=run.load_cells

def primary_cells(model,dataset):
    allowed={"kadid":{1,11},"tid":{8,1}}[dataset]
    cells={key:rows for key,rows in original_cells(model,dataset).items() if key[2] in allowed}
    assert len(cells)==(81 if dataset=="kadid" else 25)*2
    return cells

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("score","export"))
    p.add_argument("--dataset",choices=["kadid","tid"],default="tid")
    p.add_argument("--model",choices=["brisque","secondary"],default="brisque")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    run.load_cells=primary_cells
    if a.action=="score":
        assert 0<=a.shard<a.workers
        run.execute(a.model,a.dataset,a.shard,a.workers)
    else:
        run.export(["brisque","secondary"])
