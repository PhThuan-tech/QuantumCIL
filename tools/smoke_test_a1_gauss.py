"""Kiểm thử CPU, dữ liệu giả, dưới 1 phút: python tools/smoke_test_a1_gauss.py"""
import copy
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools", "ca")]
sys.stdout.reconfigure(encoding="utf-8")
from backbone.vit_qkd import QAdapter  # noqa: E402
from models.episodic import HEADS, EpisodeBatches, EpisodicTerm, head_scores, n_support, split_support  # noqa: E402

torch.set_num_threads(4)
D, C, K, Q = 48, 4, 6, 3                       # K < D: covariance từng lớp và cả Sw đều suy biến nếu không co


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.base, self.ad = torch.nn.Linear(20, D).requires_grad_(False), QAdapter(D, 8, 0.1, 1.0)
        torch.nn.init.normal_(self.ad.up.weight, std=0.05)

    def forward(self, x):
        h = torch.tanh(self.base(x))
        return h + self.ad(h)


def data(n=K + Q):
    g = torch.Generator().manual_seed(1)
    y = torch.arange(C).repeat_interleave(n)
    return torch.randn(C, 20, generator=g)[y] + torch.randn(len(y), 20, generator=g), y


def grads(head, chunk, seed=3, steps=1):
    net, (x, y) = Net().train(), data()
    ep = EpisodicTerm(head, K, Q, 0.5, seed, chunk=chunk)
    out = [ep.accumulate(net, x, y) for _ in range(steps)]
    return torch.cat([p.grad.flatten() for p in net.ad.parameters()]), ep.log_s.grad.clone(), out


# 1. điểm khớp phân phối Gauss của torch, và LDA = Gauss khi co hoàn toàn về Sw
x, y = data(12)
F_, Qf = Net().eval()(x).detach().double(), torch.randn(5, D).double()
M = torch.stack([F_[y == c].mean(0) for c in range(C)])
R = F_ - M[y]
Sw = R.t() @ R / (len(y) - C)
Sw = 0.7 * Sw + (0.3 * Sw.diagonal().mean() + 1e-8) * torch.eye(D, dtype=torch.float64)
want = torch.stack([torch.distributions.MultivariateNormal(M[c], 0.3 * torch.cov(F_[y == c].t()) + 0.7 * Sw).log_prob(Qf) for c in range(C)], 1)
got = head_scores("gauss", F_, y, Qf, C)
assert (got - want - (got - want)[0, 0]).abs().max() < 1e-8
a, b = head_scores("gauss", F_, y, Qf, C, shrink=1.0), head_scores("lda", F_, y, Qf, C)
assert ((a - b) - (a - b)[0, 0]).abs().max() < 1e-8
print("1. điểm của ba head đúng công thức")

# 2. gradient tới adapter, không NaN khi K < D; chia lô nhỏ = tính một lần; lặp lại được
for h in HEADS:
    whole, sw, _ = grads(h, 1000)
    ref = None
    net, (x, y) = Net().train(), data()                                  # so với autograd thẳng, không chia lô
    ep = EpisodicTerm(h, K, Q, 0.5, 3)
    torch.manual_seed(3 * 1_000_003)
    (0.5 * ep.loss(net(x), y)[0]).backward()
    ref = torch.cat([p.grad.flatten() for p in net.ad.parameters()])
    assert torch.isfinite(whole).all() and whole.abs().max() > 0 and all(p.grad.abs().sum() > 0 for p in net.ad.parameters()), h
    assert torch.allclose(whole, ref, atol=1e-6, rtol=1e-4), h
    p1, p2 = grads(h, 7, steps=3), grads(h, 7, steps=3)
    assert torch.equal(p1[0], p2[0]) and p1[2] == p2[2], h
    no_drop = Net().train()
    no_drop.ad.dropout = 0.0
    x, y = data()
    g = []
    for ch in (5, 1000):
        n = copy.deepcopy(no_drop)
        EpisodicTerm(h, K, Q, 1.0, 0, chunk=ch).accumulate(n, x, y)
        g.append(torch.cat([p.grad.flatten() for p in n.ad.parameters()]))
    assert torch.allclose(*g, atol=1e-6, rtol=1e-4), h
print("2. gradient tới adapter, không NaN khi K < D, chia lô không đổi gradient, lặp lại được")

# 3. cả support lẫn query đều có gradient; RNG toàn cục giữ nguyên
f = Net().eval()(data()[0]).detach().requires_grad_(True)
ep = EpisodicTerm("gauss", K, Q, 1.0, 0)
ep.loss(f, data()[1])[0].backward()
sup, _, _ = split_support(data()[1], K, Q)
assert (f.grad[sup].abs().sum(1) > 0).all() and (f.grad[~sup].abs().sum(1) > 0).all()
torch.manual_seed(5)
s0 = torch.get_rng_state()
grads_before = ep.accumulate(Net().train(), *data())
torch.manual_seed(5)
net5 = Net()
torch.manual_seed(5)
ep.accumulate(net5.train(), *data())
assert torch.equal(torch.get_rng_state(), s0)
print("3. gradient qua support và query, RNG toàn cục không đổi")

# 4. lấy tác vụ: mọi lớp, không trùng ảnh, lớp ít ảnh vẫn có support >= 2 và query >= 1
labels = np.repeat(np.arange(5), [3, 5, 8, 9, 60])
for b in EpisodeBatches(labels, K, Q, 4, 0):
    yb = torch.from_numpy(labels[b])
    s, _, c = split_support(yb, K, Q)
    assert len(set(b)) == len(b) and c == 5 and all(s[yb == k].sum() >= 2 and (~s)[yb == k].sum() >= 1 for k in range(5))
    assert int(s[yb == 4].sum()) == K and int((~s)[yb == 4].sum()) == Q
assert list(EpisodeBatches(labels, K, Q, 4, 0)) == list(EpisodeBatches(labels, K, Q, 4, 0)) and n_support(48, 32, 16) == 32
print("4. lấy mẫu tác vụ đúng")

# 5. quy tắc kết luận
import a1_gauss as G  # noqa: E402
base = {"ce": [90, 90.1, 90.2], "episodic_mean": [90, 90, 90], "episodic_lda": [90.3, 90.3, 90.3], "episodic_gauss": [91, 91, 91]}
A = {d: copy.deepcopy(base) for d in G.PRIMARY}
v = G.verdict(A)
assert v["PASS"] and abs(v["ce_pooled_std"] - 0.1) < 1e-9 and abs(v["threshold"] - 0.3) < 1e-9 and v["datasets"]["cifar224"]["best_other"] == "episodic_lda"
A["imagenetr"]["episodic_gauss"] = [90.55, 90.55, 90.55]                 # hơn LDA 0.25 < 0.3
assert not G.verdict(A)["PASS"]
A = {d: copy.deepcopy(base) for d in G.PRIMARY}
A["cifar224"]["ce"] = [88, 90, 91.5]                                    # CE nhiễu: ngưỡng tăng, và một cặp âm
v = G.verdict(A)
assert not v["PASS"] and v["threshold"] > 2 and not v["datasets"]["cifar224"]["paired_ok"]
print("5. quy tắc kết luận đúng\nOK")
