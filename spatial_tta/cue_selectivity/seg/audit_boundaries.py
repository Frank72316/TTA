"""Quantify how many semantic transitions can be scored without crossing a void pixel."""
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image,ImageDraw
from run import HERE, RGBZIP, LABELS, read, rgb_from, edge, write, loadmat

def main():
    masks=loadmat(LABELS)["labels40"]
    rows=[]
    for n,r in enumerate(read(HERE/"frames.csv")):
        gt=masks[:,:,int(r["matlab_index"])-1]
        valid=gt>0
        true=edge(gt,valid)
        void=edge(valid,np.ones_like(valid))
        rows.append(dict(frame_id=r["frame_id"],scene=r["scene"],valid_coverage=valid.mean(),
                         valid_class_edges=int(true.sum()),void_interfaces=int(void.sum())))
        if n==0:
            with zipfile.ZipFile(RGBZIP) as z: rgb=rgb_from(z,r["rgb_member"])
            annotated=rgb.copy()
            annotated[~valid]=[72,72,72]
            from scipy.ndimage import binary_dilation
            annotated[binary_dilation(true,iterations=1)]=[255,0,255]
            out=Image.new("RGB",(640,265),"white")
            for col,(a,t) in enumerate(((rgb,"RGB"),(annotated,"Gray: void | Magenta: valid semantic interface"))):
                out.paste(Image.fromarray(a).resize((320,240)),(320*col,25))
                ImageDraw.Draw(out).text((320*col+5,5),t,fill="black")
            out.save(HERE/"first_frame_audit.jpg",quality=90)
    write(HERE/"coverage.csv",rows)
    for k in ["valid_coverage","valid_class_edges","void_interfaces"]:
        x=np.array([r[k] for r in rows])
        print(k,np.min(x),np.median(x),np.max(x))
if __name__=="__main__":main()
