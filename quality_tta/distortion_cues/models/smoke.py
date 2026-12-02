"""Input and repeatability check, with a deterministic calibration pattern, no dataset labels."""
import argparse
import json
import time
import numpy as np
from scorers import HASHES, build

def main():
    import cv2
    import torch
    import torchvision
    p=argparse.ArgumentParser();p.add_argument("--out",default="calibration.json")
    args=p.parse_args()
    rng=np.random.default_rng(20261202)
    yy,xx=np.mgrid[0:384,0:512]
    channels=[110+39*np.sin(xx/15+yy/22+i)+27*np.cos(yy/(10+i)) for i in (1,2,3)]
    rgb=np.clip(np.stack(channels,axis=-1)+rng.normal(0,6,(384,512,3)),0,255).astype("uint8")
    views=[rgb,cv2.GaussianBlur(rgb,(0,0),1.6),cv2.medianBlur(rgb,3),
           np.clip(rgb.astype(float)+rng.normal(0,8,rgb.shape),0,255).astype("uint8"),rgb.copy()]
    info=dict(shape=list(rgb.shape),hardware="Asus CPU",hashes=HASHES,
              torch=torch.__version__,torchvision=torchvision.__version__,opencv=cv2.__version__)
    for name in ("brisque","secondary"):
        model=build(name)
        first=model(views)
        assert abs(first[0]-first[-1])<2e-5
        start=time.perf_counter()
        for _ in range(6):
            repeat=model(views)
        sec=(time.perf_counter()-start)/30
        np.testing.assert_array_equal(first,repeat)
        info[name]=dict(scores=first,repeat_max_delta=0.,seconds_per_view=sec)
    with open(args.out,"w",encoding="utf8") as f:
        json.dump(info,f,indent=2);f.write("\n")
    print(json.dumps(info,indent=2))
if __name__=="__main__":
    main()
