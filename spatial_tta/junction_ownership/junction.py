"""Whole-frame photometric rendering conditioned on contour termination geometry."""
from pathlib import Path
import csv
import hashlib
import json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
P3=ROOT.parents[1]/"P3"
cv2.setNumThreads(1)
SEED=20261202
VIEWS=("O","stem","cap")
COLORS={"red":(183,50,52),"blue":(45,100,184),"green":(47,149,76),"yellow":(213,174,56)}


def read(p):
    with p.open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))


def write(p,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)


def save(p,value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<22),b""):h.update(block)
    return h.hexdigest()


def ah(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def layout(seed):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:512,:512]
    colors=rng.choice(sorted(COLORS),2,replace=False).tolist()
    a=rng.uniform(0,np.pi)
    objects=[];masks=[]
    for ang,c in zip((a,a+rng.uniform(1.05,2.09)),colors):
        dx=x-rng.integers(231,282);dy=y-rng.integers(231,282)
        s=dx*np.cos(ang)+dy*np.sin(ang);v=-dx*np.sin(ang)+dy*np.cos(ang)
        masks.append((abs(s)<rng.uniform(153,187))&(abs(v)<rng.uniform(34,54)))
        grain=(rng.normal(0,4,x.shape)+5*np.sin(s/6+v/8)+4*np.cos(v/3))[:,:,None]
        objects.append(np.clip(np.rint(COLORS[c]+grain),0,255).astype("uint8"))
    images=[];labels=[]
    for front in (0,1):
        rgb=np.full((512,512,3),139,dtype="uint8");ids=np.full(x.shape,-1,dtype=int)
        for i in (1-front,front):
            rgb[masks[i]]=objects[i][masks[i]];ids[masks[i]]=i
        images.append(rgb);labels.append(ids)
    overlap=masks[0]&masks[1]
    assert overlap.any() and np.array_equal(images[0][~overlap],images[1][~overlap])
    return colors,images,labels


def junctions(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:return []
    seg=lines.reshape(-1,2,2).astype(float)
    v=seg[:,1]-seg[:,0];length=np.linalg.norm(v,axis=1)
    keep=length>=12
    seg,v,length=seg[keep],v[keep],length[keep]
    unit=v/length[:,None]
    candidates=[]
    for i in range(len(seg)):
        if length[i]<24:continue
        tangent=unit[i];normal=np.array([-tangent[1],tangent[0]])
        possible=abs(unit@tangent)<=np.cos(np.deg2rad(55))
        for end in (0,1):
            delta=seg[:,end]-seg[i,0];along=delta@tangent;dist=abs(delta@normal)
            ok=possible&(along>=7)&(along<=length[i]-7)&(dist<=5)
            for j in np.flatnonzero(ok):
                xy=seg[i,0]+along[j]*tangent
                if np.any(xy<27) or np.any(xy>np.array(gray.shape[::-1])-28):continue
                n=normal*np.sign((seg[j,1-end]-xy)@normal)
                if np.linalg.norm(n)<.99:continue
                priority=min(length[i],length[j])/(1+dist[j]/5)
                candidates.append((priority,xy,n))
    selected=[]
    for _,xy,n in sorted(candidates,key=lambda v:-v[0]):
        if all(np.linalg.norm(xy-p)>=24 for p,_ in selected):
            selected.append((xy,n))
            if len(selected)==64:break
    return selected


def synth_views(rgb,js):
    h,w=rgb.shape[:2]
    weights=np.zeros((2,h,w),dtype=np.float32)
    for xy,n in js:
        x,y=np.rint(xy).astype(int)
        x0=max(0,x-37);y0=max(0,y-37);x1=min(w,x+38);y1=min(h,y+38)
        yy,xx=np.mgrid[y0:y1,x0:x1];dx=xx-xy[0];dy=yy-xy[1]
        proj=dx*n[0]+dy*n[1];tang=-dx*n[1]+dy*n[0]
        for j,sign in enumerate((1,-1)):
            u=proj*sign
            weight=np.exp(-.5*((u-11)/5)**2-.5*(tang/11)**2)*(u>2)
            old=weights[j,y0:y1,x0:x1];np.maximum(old,weight,out=old)
    source=rgb.astype("float32")
    blur=cv2.GaussianBlur(source,(0,0),3,borderType=cv2.BORDER_REFLECT_101)
    residuals=weights[:,:,:,None]*(blur-source)[None]
    rms=np.sqrt(np.mean(residuals**2,axis=(1,2,3),dtype=np.float64))
    target=min(rms)
    result={"O":rgb}
    meta={"junctions":len(js),"matched_rms":target}
    for residual,power,name in zip(residuals,rms,VIEWS[1:]):
        delta=residual*(target/power if power else 0.)
        assert abs(np.sqrt(np.mean(delta**2,dtype=np.float64))-target)<1e-5
        arr=np.clip(np.floor(source+delta+.5),0,255).astype("uint8")
        result[name]=arr
        meta[name+"_rms"]=float(np.sqrt(np.mean((arr.astype(float)-source)**2)))
    return result,meta


def sites(xy,n):
    tangent=np.array([-n[1],n[0]])
    base=xy+np.array([1,-1])[:,None,None]*12*n+np.array([-5,5])[None,:,None]*tangent
    dy,dx=np.mgrid[-1:2,-1:2]
    pos=np.floor(base[:,:,None,:]+np.stack([dx.ravel(),dy.ravel()],axis=1)+.5).astype(int).reshape(2,18,2)
    return pos[:,:,1],pos[:,:,0]


def sample(arr,js):
    if not js:return np.empty((0,2,18))
    return np.stack([arr[sites(xy,n)] for xy,n in js])


def illustrate(rgb,views,js,path):
    from PIL import Image,ImageDraw
    panels=[Image.fromarray(views[v]).resize((320,240) if rgb.shape[0]!=rgb.shape[1] else (280,280)) for v in VIEWS]
    base=Image.new("RGB",(panels[0].width*3,panels[0].height+28),"white")
    draw=ImageDraw.Draw(base)
    for i,im in enumerate(panels):
        base.paste(im,(i*im.width,28));draw.text((i*im.width+4,6),("O / RGB junctions","stem-side defocus","reversed-side defocus")[i],fill="black")
    for xy,n in js:
        p=xy*np.array(panels[0].size)/rgb.shape[1::-1];q=(xy+11*n)*np.array(panels[0].size)/rgb.shape[1::-1]
        draw.line((p[0],p[1]+28,q[0],q[1]+28),fill="white",width=2)
        draw.ellipse((p[0]-2,p[1]+26,p[0]+2,p[1]+30),fill="black")
    base.save(path)
