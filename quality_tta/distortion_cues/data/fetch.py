"""Download an immutable HTTP object in checked resumable byte ranges."""
import argparse
import concurrent.futures
import hashlib
import math
import os
from pathlib import Path
import time
import requests


def fetch(url, dest, size, jobs, block, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(exist_ok=True)
    def one(i):
        start, end = i*block, min(size, (i+1)*block)-1
        path = parts / f"{i:05d}"
        if path.exists() and path.stat().st_size==end-start+1:
            return
        for attempt in range(5):
            try:
                with requests.get(url, headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}, stream=True, timeout=(30,90)) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get("Content-Range","").lower()!=f"bytes {start}-{end}/{size}":
                        raise ValueError((r.status_code,r.headers.get("Content-Range")))
                    tmp=path.with_suffix(".part")
                    with tmp.open("wb") as out:
                        for buf in r.iter_content(262144):
                            out.write(buf)
                if tmp.stat().st_size != end-start+1:
                    raise IOError("short range")
                tmp.replace(path)
                return
            except (ValueError,OSError,requests.RequestException):
                if attempt==4: raise
                time.sleep(2+attempt)
    count=math.ceil(size/block)
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for n,_ in enumerate(concurrent.futures.as_completed([pool.submit(one,i) for i in range(count)]),1):
            _.result()
            if n==1 or n%10==0 or n==count: print(f"{dest.name}: {n}/{count}",flush=True)
    md=hashlib.sha256()
    tmp=dest.with_suffix(dest.suffix+".tmp")
    with tmp.open("wb") as out:
        for i in range(count):
            buf=(parts / f"{i:05d}").read_bytes()
            md.update(buf)
            out.write(buf)
    if expected and md.hexdigest()!=expected: raise ValueError("SHA-256 mismatch")
    tmp.replace(dest)
    print(md.hexdigest(),dest,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("url");p.add_argument("dest",type=Path);p.add_argument("size",type=int)
    p.add_argument("--jobs",type=int,default=12);p.add_argument("--block",type=int,default=8*1024*1024)
    p.add_argument("--sha256");a=p.parse_args()
    fetch(a.url,a.dest,a.size,a.jobs,a.block,a.sha256)
