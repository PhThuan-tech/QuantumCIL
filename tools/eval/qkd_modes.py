"""Logic thuần (không I/O) cho nhóm A: chế độ routing, thống kê gate, chỉ số. Spec mục 2.4, 4.

Mọi chế độ routing đều quy về ma trận trọng số W [N, T] (hàng tổng = 1) trên đặc trưng f(x; A_k):
    feats = sum_k W[:, k] * f(x; A_k)        rồi logits = head(feats)
- select (gate-select, oracle, task0, cosine): W one-hot.
- gate-fuse: W = softmax(fid / tau);  uniform: W = 1/T.
Với gate-select, W trùng đúng QKDViT.predict(mode="select"): ta gọi lại chính QKDViT.route.
"""
import types

import numpy as np
import torch
import torch.nn.functional as F

from backbone.vit_qkd import QKDViT
from utils.toolkit import accuracy

ROUTED = ("gate-select", "gate-fuse", "oracle", "task0", "last", "cosine")     # có task được chọn -> có routing acc
ROUTING_MODES = ("gate-select", "gate-fuse", "uniform", "oracle", "task0", "last", "cosine")

# id -> mô tả (spec 4.2). kind="route": routing + head; "single_adapter": A9; "simplecil": A10
EXPS = {
    "A1": dict(kind="route", routing="gate-select", ca=True),
    "A2": dict(kind="route", routing="gate-select", ca=False),
    "A3": dict(kind="route", routing="uniform", ca=True),
    "A4": dict(kind="route", routing="uniform", ca=False),
    "A5": dict(kind="route", routing="oracle", ca=True),
    "A6": dict(kind="route", routing="oracle", ca=False),
    "A7": dict(kind="route", routing="task0", ca=True),
    "A7b": dict(kind="route", routing="last", ca=True),          # luôn chọn task cuối T-1 (kiểm tra luật dự phòng của gate)
    "A8": dict(kind="route", routing="cosine", ca=True),
    "A9": dict(kind="single_adapter", routing="task0", ca=True),
    "A10": dict(kind="simplecil", routing=None, ca=None),
    "A11": dict(kind="route", routing="gate-fuse", ca=True),
}

FORGETTING_DEF = ("trainer.py:129 — np_acctable[nhóm_lớp, giai_đoạn]; forgetting = mean_{j<T-1}"
                  "(max_s acc[j,s] - acc[j,T-1]); nhóm lớp theo utils.toolkit.accuracy")


def task_ids(y, init_cls, inc):
    """Task thật của nhãn y (giống Learner._task_ids)."""
    y = torch.as_tensor(y)
    return torch.where(y < init_cls, torch.zeros_like(y), 1 + (y - init_cls) // inc)


@torch.no_grad()
def gate_fid(ident, hq, T, bs=4096):
    """fid [N,T] và task chọn sel [N] của gate — gọi lại QKDViT.route nên đúng ngữ nghĩa lúc huấn luyện/suy luận
    (kể cả quy tắc 'độ tin cậy < 0.5 -> task mới nhất T-1')."""
    holder = types.SimpleNamespace(quantum_identifier=ident)
    fids, sels = [], []
    for i in range(0, hq.shape[0], bs):
        f, s = QKDViT.route(holder, hq[i:i + bs], T)
        fids.append(f)
        sels.append(s)
    return torch.cat(fids), torch.cat(sels)


def onehot(sel, T):
    return F.one_hot(sel, T).float()


def routing_weights(mode, T, y_task, fid=None, sel_gate=None, hq=None, protos=None, tau=1.0):
    """Trả (W [N,T], sel [N] hoặc None nếu chế độ không chọn cứng)."""
    N = y_task.shape[0]
    dev = y_task.device
    if mode == "gate-select":
        return onehot(sel_gate, T), sel_gate
    if mode == "gate-fuse":
        return torch.softmax(fid / tau, dim=-1), sel_gate
    if mode == "uniform":
        return torch.full((N, T), 1.0 / T, device=dev), None
    if mode == "oracle":
        sel = y_task.clamp(max=T - 1)
        return onehot(sel, T), sel
    if mode == "task0":
        sel = torch.zeros(N, dtype=torch.long, device=dev)
        return onehot(sel, T), sel
    if mode == "last":
        sel = torch.full((N,), T - 1, dtype=torch.long, device=dev)
        return onehot(sel, T), sel
    if mode == "cosine":
        sim = F.normalize(hq, dim=-1) @ F.normalize(protos[:T], dim=-1).t()
        sel = sim.argmax(-1)
        return onehot(sel, T), sel
    raise ValueError(mode)


def mix_features(W, feats_by_task, idx):
    """feats = sum_k W[:,k] * f(x;A_k)[idx]; feats_by_task: list T tensor [N_all,768]."""
    out = None
    for k in range(W.shape[1]):
        term = W[:, k:k + 1] * feats_by_task[k][idx]
        out = term if out is None else out + term
    return out


def confusion(y_task, sel, T):
    """Ma trận nhầm lẫn routing [T,T]: hàng = task thật, cột = task dự đoán (đếm số mẫu)."""
    m = torch.zeros(T, T, dtype=torch.long)
    idx = (y_task.cpu() * T + sel.cpu()).long()
    m += torch.bincount(idx, minlength=T * T).view(T, T)
    return m.numpy()


def alpha_stats(fid, y_task, T, tau):
    """Thống kê phân phối α = softmax(fid/tau): entropy, max α, và α trung bình theo từng task thật."""
    a = torch.softmax(fid / tau, dim=-1)
    ent = -(a * a.clamp_min(1e-12).log()).sum(-1)
    mx = a.max(-1).values
    out = {"T": T, "mean_entropy": float(ent.mean()), "mean_max_alpha": float(mx.mean()),
           "uniform_entropy": float(np.log(T)), "per_true_task": {}}
    for k in range(T):
        m = y_task == k
        if m.any():
            out["per_true_task"][str(k)] = {"n": int(m.sum()), "entropy": float(ent[m].mean()),
                                            "max_alpha": float(mx[m].mean()),
                                            "mean_alpha": [round(float(v), 4) for v in a[m].mean(0)]}
    return out


def gate_diag(fid, y_task, T, threshold=0.5):
    """Chẩn đoán gate (chỉ log, không sửa gì): tỉ lệ mẫu có max fidelity < threshold (rơi vào luật dự phòng chọn T-1,
    đúng điều kiện trong QKDViT.route: max(fid).clamp_min(0.1) < threshold) và phân phối max fidelity.
    Trả dict tổng + theo task thật."""
    mx = fid.max(-1).values.float().cpu()
    fb = mx.clamp_min(0.1) < threshold
    yt = y_task.cpu()

    def one(m):
        v = mx[m]
        q = torch.quantile(v, torch.tensor([0.1, 0.5, 0.9]))
        return {"n": int(m.sum()), "fallback_rate": round(float(fb[m].float().mean()), 4),
                "max_fid_mean": round(float(v.mean()), 4), "max_fid_p10": round(float(q[0]), 4),
                "max_fid_p50": round(float(q[1]), 4), "max_fid_p90": round(float(q[2]), 4)}

    out = {"threshold": threshold, "fallback_target_task": T - 1, "overall": one(torch.ones_like(fb)),
           "per_true_task": {}}
    for k in range(T):
        m = yt == k
        if m.any():
            out["per_true_task"][str(k)] = one(m)
    return out


class Metrics:
    """Gom accuracy theo giai đoạn -> Ā, A_B, forgetting (đúng trainer.py), BWT, routing."""

    def __init__(self, init_cls, inc):
        self.init_cls, self.inc = init_cls, inc
        self.top1, self.groups, self.routing, self.group_keys = [], [], [], []

    def add(self, y_pred, y_true, nb_old, routing_acc=None):
        g = accuracy(np.asarray(y_pred), np.asarray(y_true), nb_old, self.init_cls, self.inc)
        keys = [k for k in g if "-" in k]
        self.group_keys = keys
        self.groups.append([float(g[k]) for k in keys])
        self.top1.append(float(g["total"]))
        self.routing.append(None if routing_acc is None else float(routing_acc))

    def summary(self):
        T = len(self.top1)
        tab = np.zeros([T, T])
        for s, row in enumerate(self.groups):
            tab[s, :len(row)] = row
        tab = tab.T                                          # [nhóm, giai đoạn]
        forgetting = float(np.mean((tab.max(axis=1) - tab[:, T - 1])[:T - 1])) if T > 1 else 0.0
        bwt = float(np.mean([tab[j, T - 1] - tab[j, j] for j in range(T - 1)])) if T > 1 else 0.0
        routing = [r for r in self.routing if r is not None]
        return {"A": round(float(np.mean(self.top1)), 2), "AB": round(self.top1[-1], 2),
                "forgetting": round(forgetting, 2),
                "BWT": round(bwt, 2), "top1_curve": [round(v, 2) for v in self.top1],
                "routing_acc_curve": [None if r is None else round(r, 2) for r in self.routing],
                "routing_acc_mean": round(float(np.mean(routing)), 2) if routing else None,
                "group_keys": self.group_keys, "acc_matrix_group_by_stage": tab.round(2).tolist(),
                "forgetting_definition": FORGETTING_DEF,
                "bwt_note": "adapter cũ đóng băng nên BWT ≈ 0 theo thiết kế (head sau CA có thể làm lệch)"}
