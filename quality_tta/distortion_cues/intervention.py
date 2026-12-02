"""Fixed, histogram-matched assignment of detail updates to two coherence strata."""
import cv2
import numpy as np

VIEWS = ("O", "coherent_soft", "incoherent_soft", "coherent_sharp", "incoherent_sharp")
cv2.setNumThreads(1)


def render(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2]!=3:
        raise ValueError("Expected RGB8, HWC")
    y = rgb[:,:,0]*np.float32(.2126)+rgb[:,:,1]*np.float32(.7152)+rgb[:,:,2]*np.float32(.0722)
    def smooth(a, sigma):
        return cv2.GaussianBlur(a,(0,0),sigma,borderType=cv2.BORDER_REFLECT_101)
    low = smooth(y,1.2)
    gx = cv2.Sobel(low,cv2.CV_32F,1,0,ksize=3,scale=.125)
    gy = cv2.Sobel(low,cv2.CV_32F,0,1,ksize=3,scale=.125)
    xx,xy,yy = (smooth(x,2.5) for x in (gx*gx,gx*gy,gy*gy))
    tensor_power = xx+yy
    coherence = np.hypot(xx-yy,2*xy)/np.maximum(tensor_power,1e-6)
    # A scalar update at each location keeps channel differences exactly fixed.
    limit = np.minimum(12,np.min(np.minimum(rgb,255-rgb),axis=2))
    delta = np.clip(np.rint(.8*(y-low)), -limit.astype(np.int16), limit).astype(np.int16).ravel()
    n = len(delta)
    loc = np.flatnonzero(delta)
    coher = coherence.ravel()
    order = loc[np.lexsort((loc,coher[loc],delta[loc]))]
    edges = np.flatnonzero(np.diff(delta[order]))+1
    high,lowmask = np.zeros(n,bool),np.zeros(n,bool)
    for group in np.split(order,edges):
        count = group.size//4
        if count==0:
            continue
        lo,hi = group[:count],group[-count:][::-1]
        keep = coher[hi]-coher[lo] > 1e-6
        high[hi[keep]] = True
        lowmask[lo[keep]] = True
    hhist=np.bincount(delta[high]+12,minlength=25)
    lhist=np.bincount(delta[lowmask]+12,minlength=25)
    assert np.array_equal(hhist,lhist) and not np.any(high & lowmask)
    views={"O":rgb}
    original=rgb.astype(np.int16)
    for label,mask in (("coherent",high),("incoherent",lowmask)):
        update=(delta*mask).reshape(*rgb.shape[:2],1)
        minus,plus=original-update,original+update
        assert np.min(minus)>=0 and np.max(minus)<=255 and np.min(plus)>=0 and np.max(plus)<=255
        views[label+"_soft"]=minus.astype(np.uint8)
        views[label+"_sharp"]=plus.astype(np.uint8)
    def masked_mean(x,m):
        return float(np.mean(x.ravel()[m],dtype=np.float64)) if m.any() else 0.
    return views,dict(height=rgb.shape[0],width=rgb.shape[1],pixels_per_arm=int(high.sum()),
        rms=float(np.sqrt(np.dot(hhist,np.arange(-12,13,dtype=float)**2)/n)),
        coherent_mean=masked_mean(coher,high),incoherent_mean=masked_mean(coher,lowmask),
        coherent_power=masked_mean(tensor_power,high),incoherent_power=masked_mean(tensor_power,lowmask))


def check():
    # Flat, noisy, directed and RGB gamut extremes; histogram at actual delivered pixels.
    rng=np.random.default_rng(20261202)
    texture=rng.integers(0,256,(128,127,3),dtype=np.uint8)
    for rgb in (texture,np.full_like(texture,120),np.where(texture>128,255,0).astype(np.uint8)):
        views,audit=render(rgb)
        d={k:v.astype(np.int16)-rgb.astype(np.int16) for k,v in views.items()}
        for label in ("coherent","incoherent"):
            v=d[label+"_soft"]
            assert np.array_equal(v,-d[label+"_sharp"])
            assert np.array_equal(v[:,:,0],v[:,:,1]) and np.array_equal(v[:,:,0],v[:,:,2])
        a,b=d["coherent_soft"][:,:,0],d["incoherent_soft"][:,:,0]
        assert not np.any((a!=0)&(b!=0))
        assert np.array_equal(np.bincount((a+12).ravel(),minlength=25),np.bincount((b+12).ravel(),minlength=25))
        assert abs(np.sqrt(np.mean(a.astype(float)**2))-audit["rms"])<1e-9
    print("RGB integer updates, gamut, exact reversed views and signed histograms verified")


if __name__=="__main__":
    check()
