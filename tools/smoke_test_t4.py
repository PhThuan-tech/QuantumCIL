"""Smoke test T4 trên CPU: cross_metrics (đặc trưng giả) và seq_drift (QKDViT cực nhỏ, ảnh giả). python tools/smoke_test_t4.py"""
import os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import t4_drift as t4
from backbone.vit_qkd import QKDViT

torch.manual_seed(0)
# ---- E1: 3 task x 4 lớp; adapter j = nhiễu cộng cố định riêng -> khác adapter riêng thì trôi > 0
T, per, D, n = 3, 4, 16, 30
C = T * per
mus = torch.randn(C, D) * 4
shift = [torch.randn(D) * s for s in (0.0, 6.0, 12.0)]
def feats(c, j, m): return mus[c] + shift[j] + torch.randn(m, D)
tk = lambda c: c // per
Ftr = torch.cat([feats(c, tk(c), n) for c in range(C)]); ytr = torch.arange(C).repeat_interleave(n)
yte = torch.arange(C).repeat_interleave(n)
Fte = [torch.cat([feats(c, j, n) for c in range(C)]) for j in range(T)]
r = t4.cross_metrics(Ftr, ytr, Fte, yte, init_cls=per, inc=per)
rel = np.array(r["rel"]); acc = np.array(r["ncm_all"])
assert np.allclose(np.diag(rel), 0), rel
assert rel[0, 2] > rel[0, 1] > 0 or rel[0, 2] > 0, rel
assert np.diag(acc).min() > 90 and acc[0, 2] < np.diag(acc)[0], acc
print("E1 OK", {k: round(v, 3) for k, v in r["summary"].items() if v is not None})

# ---- E2: mạng nhỏ (depth 1, dim 32), ảnh 224 giả, 3 task x 2 lớp
class DS(torch.utils.data.Dataset):
    def __init__(self, classes, m=6):
        g = torch.Generator().manual_seed(1)
        self.y = torch.tensor(classes).repeat_interleave(m)
        self.x = torch.randn(len(self.y), 3, 224, 224, generator=g) * 0.2 + self.y.float().view(-1, 1, 1, 1) * 0.3
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return i, self.x[i], self.y[i]
net = QKDViT(num_classes=6, max_tasks=3, adapter_dim=4, depth=1, dim=32, heads=2, n_qubits=2, q_layers=1, anchors_per_task=2)
A0 = net.new_adapter().state_dict()
get_ds = lambda lo, hi, src, mode: DS(list(range(lo, hi)))
recs = t4.seq_drift(net, A0, get_ds, 3, [(0, 2), (2, 4), (4, 6)], dict(lr=0.01, wd=5e-4, epochs=1, bs=4, workers=0, min_lr=0), torch.device("cpu"), log=lambda *_: None)
assert len(recs) == 3 and "rel" not in recs[0] and recs[1]["rel"] > 0 and 0 <= recs[2]["acc_old_stale"] <= 100
print("E2 OK", [round(x.get("rel", 0), 4) for x in recs])
print("SMOKE T4 OK")
