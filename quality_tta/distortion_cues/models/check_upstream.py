"""Run both public PaQ-2-PiQ forward methods on exactly the same calibration tensors."""
import ast
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torchvision as tv
from torchvision.ops import RoIPool
from scorers import ASSETS, P2P, asset, build

REV="a1ea1472e500e78014d69d08efbfd256deaa7cd1"
SOURCE=f"https://raw.githubusercontent.com/chaofengc/IQA-PyTorch/{REV}/pyiqa/archs/paq2piq_arch.py"
DIGEST="8fec4a4a11a84d17b7e13bb6bd108242f4973858ba1c736d59da869a1a1dc757"


def main():
    file = ASSETS/"paq2piq_arch.py"
    if not file.exists():
        urllib.request.urlretrieve(SOURCE,file)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==DIGEST
    program=ast.parse(file.read_text())
    # Bypass external registry and download bookkeeping only; keep the authors' class
    # definitions, including __init__ and forward methods, exactly as published.
    classes=[n for n in program.body if isinstance(n,ast.ClassDef)]
    assert [n.name for n in classes]==["AdaptiveConcatPool2d","PAQ2PIQ"]
    for n in classes:
        n.decorator_list=[]
    program.body=classes
    context=dict(torch=torch,nn=nn,tv=tv,RoIPool=RoIPool)
    exec(compile(program,str(file),"exec"),context)
    make_base=tv.models.resnet18
    # Every parameter below is overwritten by a strict full-state load.
    with patch.object(tv.models,"resnet18",side_effect=lambda weights:make_base(weights=None)):
        reference=context["PAQ2PIQ"](pretrained=False).eval()
    reference.load_state_dict(torch.load(asset(P2P),weights_only=True,map_location="cpu"),strict=True)
    local=build("secondary")
    g=np.random.default_rng(20261202)
    results=[]
    with torch.inference_mode():
        for h,w in [(384,512),(421,325),(159,161)]:
            images=list(g.integers(0,256,(3,h,w,3),dtype=np.uint8))
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255.
            public=reference(x).flatten().tolist()
            measures=local(images)
            delta=float(np.max(np.abs(np.asarray(measures)-public)))
            assert delta<=1e-5,delta
            results.append(dict(shape=[h,w],upstream=public,local=measures,max_absolute_difference=delta))
    info=dict(source=SOURCE,source_sha256=DIGEST,threshold=1e-5,cases=results)
    Path(__file__).with_name("upstream_check.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print([r["max_absolute_difference"] for r in results])


if __name__=="__main__":
    main()
