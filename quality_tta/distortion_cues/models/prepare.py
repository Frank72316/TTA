"""Fetch published weights; verify their hashes before atomically publishing locally."""
from pathlib import Path
import urllib.request
from scorers import ASSETS, HASHES, P2P, asset

CV_ROOT = "https://raw.githubusercontent.com/opencv/opencv_contrib/4.10.0/modules/quality/samples/"
P2P_URL = "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/" + P2P


def main():
    import hashlib
    ASSETS.mkdir(parents=True,exist_ok=True)
    for name,expected in HASHES.items():
        dest=ASSETS/name
        if dest.exists():
            asset(name)
            continue
        url=P2P_URL if name==P2P else CV_ROOT+name
        tmp=dest.with_suffix(dest.suffix+".part")
        urllib.request.urlretrieve(url,tmp)
        digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"Invalid checksum {digest} for {name}")
        tmp.replace(dest)

if __name__=="__main__":
    main()
