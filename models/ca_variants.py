"""CA với thống kê lớp được NÉN: hạng thấp, chéo + hạng thấp, hiệp phương sai chung, shrinkage. Hàm thuần, không I/O.

Mỗi lớp c có phân phối N(mean_c, Σ'_c) với
    Σ'_c = (1-λ)·Σ_c^repr + λ·T ,   T = Σ_w (hiệp phương sai chung, "shared") hoặc s·I (đẳng hướng, "iso")
và Σ_c^repr là một trong (kind):
    full          Σ_c đầy đủ                                  D²      /lớp
    diag          chéo                                        D
    lowrank       U_r Λ_r U_rᵀ + σ²I  (PPCA; σ² = phương sai dư trung bình)   D·r + r + 1
    diag_lowrank  U_r Λ_r U_rᵀ + diag(d) (d = phần chéo còn lại)              D·r + r + D
    shared        không lưu gì theo lớp (tương đương λ = 1, T = Σ_w)          0
Mẫu được sinh bằng tổng hai biến Gauss độc lập (√(1-λ)·g_c + √λ·g_T) nên đúng phân phối trên mà không cần dựng ma trận Σ'_c.
`numel()` đếm số float THỰC SỰ phải lưu (mean + biểu diễn theo lớp + T); thống kê đầy đủ trong Learner chỉ là bộ nhớ làm việc.
"""
import torch
from torch import optim
from torch.nn import functional as F
from tqdm import tqdm

from models.closed_form import pooled_cov
from models.quant_store import qdq

KINDS = ("full", "diag", "lowrank", "diag_lowrank", "shared")
FLOOR = 1e-6


def _mat(S):
    return torch.diag(S) if S.dim() == 1 else S


def _chol(S):
    try:
        return torch.linalg.cholesky(S)
    except Exception:
        return torch.diag(S.diag().clamp_min(FLOOR).sqrt())          # giống align_head khi Cholesky hỏng


class CovModel:
    def __init__(self, cls_mean, cls_cov, cls_count, classes, kind="full", rank=0, shrink=0.0, shrink_to="shared", quant=None):
        assert kind in KINDS and shrink_to in ("shared", "iso") and 0.0 <= shrink <= 1.0
        if kind == "shared":
            shrink, shrink_to = 1.0, "shared"
        if kind in ("lowrank", "diag_lowrank"):
            assert rank >= 1
        self.kind, self.rank, self.shrink, self.shrink_to, self.quant = kind, rank, shrink, shrink_to, quant
        self.classes = list(classes)
        self.mean = {c: cls_mean[c] for c in self.classes}
        D = cls_mean[self.classes[0]].shape[0]
        self.D, dev = D, cls_mean[self.classes[0]].device
        self.T = None
        if shrink > 0:
            S = pooled_cov(cls_cov, cls_count, self.classes).to(dev).float()
            if shrink_to == "shared":
                self.T = _chol(S)
            else:
                self.T = S.diagonal().mean().sqrt()                  # scalar: √s
        self.rep = {}
        for c in self.classes:
            if kind == "shared":
                continue
            S = _mat(cls_cov[c]).float()
            if kind == "full":
                self.rep[c] = {"L": _chol(S)}
            elif kind == "diag":
                self.rep[c] = {"s": S.diagonal().clamp_min(FLOOR).sqrt()}
            else:
                r = min(rank, D - 1)
                lam, U = torch.linalg.eigh(S.double())
                lam, U = lam[-r:].clamp_min(0), U[:, -r:]
                A = (U * lam.sqrt()).float()                          # [D, r]
                if kind == "lowrank":
                    sig2 = ((S.diagonal().sum().double() - lam.sum()) / (D - r)).clamp_min(FLOOR)
                    self.rep[c] = {"A": A, "s": sig2.sqrt().float()}
                else:
                    d = (S.diagonal().double() - (U ** 2 * lam).sum(1)).clamp_min(FLOOR)
                    self.rep[c] = {"A": A, "s": d.sqrt().float()}

        if quant not in (None, "fp32"):                              # lưu ở độ chính xác thấp: dùng lại bản đã làm tròn
            self.mean = {c: qdq(m, quant) for c, m in self.mean.items()}
            self.rep = {c: {k: qdq(v, quant) for k, v in rp.items()} for c, rp in self.rep.items()}
            self.T = qdq(self.T, quant)

    def n_qtensors(self):
        """Số tensor có hệ số tỉ lệ riêng (int8): mean mỗi lớp + biểu diễn theo lớp + T (nếu là ma trận)."""
        C = len(self.classes)
        return C + (0 if self.kind == "shared" else C) + (1 if (self.T is not None and self.T.numel() > 1) else 0)

    def numel(self):
        """Số float phải lưu cho các lớp trong `classes`."""
        C, D, r = len(self.classes), self.D, min(self.rank, self.D - 1)
        per = {"full": D * D, "diag": D, "lowrank": D * r + r + 1, "diag_lowrank": D * r + r + D, "shared": 0}[self.kind]
        t = 0 if self.T is None else (D * D if self.shrink_to == "shared" else 1)
        return C * (D + per) + t

    def sample(self, c, n):
        D, dev = self.D, self.mean[c].device
        out = self.mean[c].unsqueeze(0).expand(n, D)
        lam = self.shrink
        if self.kind != "shared":
            z = torch.randn(n, D, device=dev)
            rp = self.rep[c]
            if self.kind == "full":
                g = z @ rp["L"].t()
            elif self.kind == "diag":
                g = z * rp["s"]
            else:                                                     # lowrank / diag_lowrank
                g = torch.randn(n, rp["A"].shape[1], device=dev) @ rp["A"].t() + z * rp["s"]
            out = out + (1 - lam) ** 0.5 * g
        if lam > 0:
            z = torch.randn(n, D, device=dev)
            out = out + lam ** 0.5 * (z @ self.T.t() if self.shrink_to == "shared" else z * self.T)
        return out


def align_head_sampler(head, sample, hi, device, ca_lr, ca_epochs, n_per):
    """Cùng thuật toán align_head (SGD momentum 0.9, cosine, clip 5, CE trên logit [:hi]) nhưng mẫu giả lấy từ
    sample(c, n_per) -> [n_per, D]; dùng được với mọi CovModel."""
    params = list(head.parameters())
    for p in params:
        p.requires_grad = True
    opt = optim.SGD(params, lr=ca_lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ca_epochs)
    for _ in tqdm(range(ca_epochs), desc="Classifier alignment (variant)", leave=False):
        X = torch.cat([sample(c, n_per) for c in range(hi)])
        Y = torch.arange(hi, device=device).repeat_interleave(n_per)
        perm = torch.randperm(X.shape[0], device=device)
        X, Y = X[perm], Y[perm]
        for i in range(hi):
            xb, yb = X[i * n_per:(i + 1) * n_per], Y[i * n_per:(i + 1) * n_per]
            loss = F.cross_entropy(head(xb)[:, :hi], yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()
