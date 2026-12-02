"""Frozen no-reference image-quality scorers. Larger return values mean better quality."""
from pathlib import Path
import hashlib
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("IQA_ASSETS", "/home/shenc/tta_quality_iqa/assets"))
P2P = "P2P_RoIPoolModel-fit.10.bs.120-ca69882e.pth"
HASHES = {
    "brisque_model_live.yml": "4c44c7eec9e5139830c0bb0e4a044c9cd351ba5bbc9e3798beca3243e2782ff4",
    "brisque_range_live.yml": "a18427f4f7ad087524bd0d63389649a3899b51ca6d44a4d5f8d8171f1f914a9c",
    P2P: "ca69882e78760890ee4cb2c0097e941d5441579d6d7740519507a509c9e92bc6",
}


def asset(name):
    path = ASSETS / name
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest()!=HASHES[name]:
        raise ValueError(f"Frozen weight hash mismatch: {path}")
    return path


def validate(images):
    for image in images:
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
            raise ValueError("Expected a list of HWC uint8 RGB images")


def build(name):
    if name=="brisque":
        import cv2
        if cv2.__version__ != "4.10.0":
            raise RuntimeError(f"Expected OpenCV 4.10.0.84 contrib wheels; imported {cv2.__version__}")
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        model = cv2.quality.QualityBRISQUE_create(str(asset("brisque_model_live.yml")),str(asset("brisque_range_live.yml")))

        def score(images):
            validate(images)
            values = []
            for rgb in images:
                bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                values.append(100.-float(model.compute(bgr)[0]))
            return checked(values)
        return score
    if name!="secondary":
        raise ValueError(f"Unknown IQA model: {name}")

    import torch
    import torch.nn as nn
    import torchvision
    from torchvision.ops import roi_pool
    torch.set_num_threads(int(os.environ.get("IQA_TORCH_THREADS","1")))
    class ConcatPool(nn.Module):
        def forward(self,x):
            return torch.cat([x.amax(dim=(2,3),keepdim=True), x.mean(dim=(2,3),keepdim=True)],dim=1)

    class Paq(nn.Module):
        def __init__(self):
            super().__init__()
            resnet = torchvision.models.resnet18(weights=None)
            self.body = nn.Sequential(*list(resnet.children())[:-2])
            self.head = nn.Sequential(ConcatPool(), nn.Flatten(), nn.BatchNorm1d(1024),
                                      nn.Dropout(.25), nn.Linear(1024,512), nn.ReLU(),
                                      nn.BatchNorm1d(512), nn.Dropout(.5), nn.Linear(512,1))
        def forward(self,x):
            n,_,h,w = x.shape
            rois = x.new_tensor([[i,0,0,w,h] for i in range(n)])
            return self.head(roi_pool(self.body(x), rois, (2,2), 1/32)).flatten()

    model = Paq().eval()
    state = torch.load(asset(P2P),map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)

    @torch.inference_mode()
    def score(images):
        validate(images)
        if not images:
            return []
        rgb = torch.from_numpy(np.stack(images)).permute(0,3,1,2).float().div_(255.)
        return checked(model(rgb).tolist())
    return score


def checked(values):
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite IQA score")
    return values
