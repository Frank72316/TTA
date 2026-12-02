"""Local-feature and registered pixel audit of pristine reference photographs, independent of opinion scores."""
import argparse
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import cv2
import numpy as np

SIFT = cv2.SIFT_create(nfeatures=600)
MATCHER = cv2.BFMatcher(cv2.NORM_L2)
cv2.setNumThreads(1)


class Photo:
    def __init__(self, dataset, path, pixels=None):
        self.dataset = dataset
        self.name = path.name
        self.image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if pixels is None else pixels
        if self.image is None:
            raise ValueError(f"Unreadable {path}")
        h,w=self.image.shape
        if max(h,w)>512:
            s=512/max(h,w)
            self.image=cv2.resize(self.image,(round(w*s), round(h*s)),interpolation=cv2.INTER_AREA)
        self.raw_sha=hashlib.sha256(path.read_bytes()).hexdigest() if pixels is None else ""
        self.decoded_sha=hashlib.sha256(self.image.tobytes()).hexdigest()
        keys,self.desc=SIFT.detectAndCompute(self.image,None)
        self.xy=np.asarray([k.pt for k in keys],dtype=np.float32).reshape(-1,2)


def compare(a,b):
    row=dict(dataset_a=a.dataset,reference_a=a.name,dataset_b=b.dataset,reference_b=b.name,
             exact=a.decoded_sha==b.decoded_sha,candidate_pairs=0,inliers=0,correlation=0,span_fraction=0,matched=False)
    if a.desc is not None and b.desc is not None and len(b.desc)>=2:
        pairs=sorted((x for x,y in MATCHER.knnMatch(a.desc,b.desc,k=2) if x.distance < .72*y.distance),key=lambda x:x.distance)
        unique={}
        for p in pairs:
            unique.setdefault(p.trainIdx,p)
        pairs=list(unique.values())
        row["candidate_pairs"]=len(pairs)
        if len(pairs)>=8:
            src=a.xy[[p.queryIdx for p in pairs]]
            dst=b.xy[[p.trainIdx for p in pairs]]
            cv2.setRNGSeed(20261203)
            affine,mask=cv2.estimateAffine2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=2500)
            if affine is not None:
                keep=mask[:,0].astype(bool)
                area=cv2.contourArea(cv2.convexHull(dst[keep]))
                h,w=b.image.shape
                flags=cv2.INTER_LINEAR
                warped=cv2.warpAffine(a.image,affine,(w,h),flags=flags)
                valid=cv2.warpAffine(np.full(a.image.shape,255,np.uint8),affine,(w,h),flags=flags)==255
                valid=cv2.erode(valid.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
                corr=0.
                if valid.sum()>30 and min(np.std(warped[valid]),np.std(b.image[valid]))>1:
                    corr=float(np.corrcoef(warped[valid],b.image[valid])[0,1])
                row.update(inliers=int(keep.sum()),correlation=corr,span_fraction=area/(w*h))
    row["matched"]=bool(row["exact"] or (row["inliers"]>=15 and row["span_fraction"]>=.08 and row["correlation"]>=.80))
    return row


def write(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kadid",required=True,type=Path)
    p.add_argument("--tid",required=True,type=Path)
    p.add_argument("--live",type=Path,help="LIVE1 benchmark copy for a training-content sensitivity audit")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    specs=[("KADID",args.kadid,81),("TID",args.tid,25)]
    if args.live:specs.append(("LIVE_refs",args.live,29))
    photos={}
    records=[]
    for label,folder,count in specs:
        images=sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png",".bmp"))
        if label=="KADID":
            images=[p for p in images if len(p.stem)==3]
        assert len(images)==count,(folder,len(images),count)
        photos[label]=[Photo(label,p) for p in images]
        records.extend(dict(dataset=label,name=a.name,source_sha256=a.raw_sha,gray_512_sha256=a.decoded_sha) for a in photos[label])
    write(args.out/"reference_hashes.csv",records)
    # Deterministic internal controls: artificial crop, resize and JPEG recompression of source images.
    controls=[]
    for label,_,_ in specs:
        for a in photos[label][::6]:
            h,w=a.image.shape
            cropped=a.image[round(h*.12):round(h*.85),round(w*.1):round(w*.9)]
            resized=cv2.resize(cropped,(300,260),interpolation=cv2.INTER_AREA)
            _,jpeg=cv2.imencode(".jpg",resized,[cv2.IMWRITE_JPEG_QUALITY,75])
            transformed=Photo(a.dataset+"_control",Path(a.name),cv2.imdecode(jpeg,cv2.IMREAD_GRAYSCALE))
            controls.append(compare(a,transformed))
    write(args.out/"positive_controls.csv",controls)
    for x,y in combinations(photos,2):
        rows=[compare(a,b) for a in photos[x] for b in photos[y]]
        write(args.out/f"{x}_{y}.csv",rows)
        print(x,y,"pairs",len(rows),"flagged",[(r["reference_a"],r["reference_b"]) for r in rows if r["matched"]],flush=True)
    print("crop-resize-JPEG controls",sum(r["matched"] for r in controls),"/",len(controls),flush=True)
if __name__=="__main__":
    main()
