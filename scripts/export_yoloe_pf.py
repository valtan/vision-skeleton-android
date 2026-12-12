import torch, litert_torch
from ultralytics import YOLOE
from ultralytics.nn.modules.head import Detect
y = YOLOE("yoloe-11s-seg-pf.pt")
model = y.model.eval().float()
try: model = model.fuse()
except Exception as e: print("fuse skipped", e)
for m in model.modules():
    if isinstance(m, Detect):
        m.export = True; m.format = "tflite"; m.dynamic = False
        if hasattr(m, "max_det"): pass
nc = len(y.names)
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        out = s.m(x)
        p, proto = out[0], out[1]
        if isinstance(p, (tuple, list)): p = p[0]
        box = p[:, :4]
        sc = p[:, 4:4+nc]
        best, idx = sc.max(1, keepdim=True)
        coef = p[:, 4+nc:]
        return torch.cat([box, best, idx.float(), coef], 1), proto
w = Wrap(model).eval()
x = torch.rand(1,3,480,480)
with torch.no_grad():
    o = w(x); print([t.shape for t in o])
edge = litert_torch.convert(w, (x,))
edge.export("yoloe-pf-compact.tflite")
print("DONE")
