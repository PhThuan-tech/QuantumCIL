"""Smoke test T2 trên CPU với đặc trưng giả (lớp Gauss nặng đuôi); chạy: python tools/smoke_test_t2.py"""
import os, sys, tempfile
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import t2_gauss

torch.manual_seed(0)
C, D, n, nt = 8, 48, 60, 20
mus = torch.randn(C, D) * 2
A = torch.randn(C, D, 6)
def gen(c, m):
    z = torch.randn(m, 6) / (torch.distributions.Gamma(2.5, 2.5).sample((m, 1))).sqrt()   # t nặng đuôi
    return mus[c] + z @ A[c].t() + 0.3 * torch.randn(m, D)
Ftr = torch.cat([gen(c, n) for c in range(C)]); ytr = torch.arange(C).repeat_interleave(n)
Fte = torch.cat([gen(c, nt) for c in range(C)]); yte = torch.arange(C).repeat_interleave(nt)
E = dict(Ftr=Ftr.half(), ytr=ytr, yte=yte, pre_W=torch.zeros(C, D), pre_b=torch.zeros(C), n_per=40, ca_lr=0.005, ca_ep=3,
         nb_cls=C, seed=0, dataset="fake", init_cls=C, inc=C, Fte={"gate-select": Fte.half(), "oracle": Fte.half()}, route_acc={})
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "e.pt"); torch.save(E, f)
    a = t2_gauss.parse(["--feats", f, "--out", os.path.join(d, "o"), "--seeds", "1", "--fewshot", "5", "--imbalance", "10", "--device", "cpu"])
    recs = t2_gauss.run(a)
    names = {r["variant"] for r in recs}; sc = {r["scenario"] for r in recs}
    assert {"ca_full", "lda", "mix2_lr8", "mix3_lr8", "t3_lr8", "t5_full"} <= names, names
    assert {"full", "fs5", "imb10"} <= sc, sc
    assert all(0 <= r["gate"] <= 100 for r in recs)
    full = {r["variant"]: r for r in recs if r["scenario"] == "full"}
    assert full["ca_full"]["gate"] > 50, full["ca_full"]       # chuẩn: học được trên dữ liệu giả
    assert full["mix2_lr8"]["mem_mib"] > full["ca_lr_r8"]["mem_mib"]
    print(open(os.path.join(d, "o", "t2_summary.md"), encoding="utf-8").read()[:1500])
print("SMOKE T2 OK")
