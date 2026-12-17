"""Bộ phân loại dạng đóng từ thống kê lớp (mean, cov) — thay cho 30 epoch SGD của CA. Hàm thuần, không I/O.

lda_head: LDA với hiệp phương sai chung Σ_w (trung bình gia quyền theo số mẫu của cov từng lớp):
    w_c = Σ_w^{-1} μ_c ,   b_c = -1/2 μ_c^T Σ_w^{-1} μ_c   (tiên nghiệm đều giữa các lớp)
Bộ nhớ thống kê cần giữ: C·D (mean) + D² (một cov chung) thay vì C·(D + D²) của CA.
"""
import torch


def pooled_cov(cls_cov, cls_count, classes):
    """Σ_w = sum_c n_c Σ_c / sum_c n_c. cov dạng vector (variance) được coi là ma trận chéo."""
    num, den = None, 0.0
    for c in classes:
        S = cls_cov[c]
        S = torch.diag(S) if S.dim() == 1 else S
        n = float(cls_count.get(c, 1))
        num = S * n if num is None else num + S * n
        den += n
    return num / den


@torch.no_grad()
def lda_head(head, cls_mean, cls_cov, cls_count, hi, shrink=0.0, quant=None):
    """Ghi nghiệm LDA vào head.weight/bias của `hi` lớp đầu (các hàng còn lại giữ nguyên).
    shrink in [0,1]: Σ <- (1-shrink)·Σ + shrink·(tr Σ / D)·I."""
    D = head.in_features
    dev = head.weight.device
    classes = list(range(hi))
    S = pooled_cov(cls_cov, cls_count, classes).double().to(dev)
    M = torch.stack([cls_mean[c] for c in classes]).double().to(dev)          # [hi, D]
    q = quant not in (None, "fp32")
    if q:                                                                     # thống kê LƯU ở độ chính xác thấp: mean mỗi lớp + thừa số Cholesky của Σ_w (như T của CA); shrink tính lúc dùng
        from models.quant_store import qdq
        M = torch.stack([qdq(m, quant) for m in M])
        Lq = qdq(torch.linalg.cholesky(S), quant)                             # Σ̂ = L̂L̂ᵀ luôn nửa xác định dương (làm tròn trực tiếp Σ_w từng mất xác định dương ở int8)
        S = Lq @ Lq.t()
    if shrink > 0:
        S = (1 - shrink) * S + shrink * (S.diagonal().mean()) * torch.eye(D, device=dev, dtype=S.dtype)
    I = torch.eye(D, device=dev, dtype=S.dtype)
    L = None
    for eps in ((0.0, 1e-6, 1e-4, 1e-3, 1e-2) if q else (0.0,)):              # L̂ có thể có đường chéo bị làm tròn về 0: thêm đường chéo nhỏ nếu cần
        try:
            L = torch.linalg.cholesky(S + eps * S.diagonal().mean() * I)
            break
        except Exception:
            if not q:
                raise
    if L is None:                                                             # phương án cuối: chiếu về nón nửa xác định dương (kẹp trị riêng), không bao giờ làm sập cả lượt quét
        lam, V = torch.linalg.eigh((S + S.t()) / 2)
        lam = lam.clamp_min(1e-6 * lam.max().clamp_min(1e-12))
        L = torch.linalg.cholesky((V * lam) @ V.t())
    W = torch.cholesky_solve(M.t(), L).t()                                    # [hi, D] = (Σ^{-1} μ_c)^T
    b = -0.5 * (W * M).sum(1)
    head.weight[:hi] = W.to(head.weight.dtype)
    head.bias[:hi] = b.to(head.bias.dtype)
    return head


# ----------------------------------------------------------------------------- T3: ridge / RLS dạng đóng
# Hồi quy ridge lên nhãn one-hot, giải TRỰC TIẾP từ thống kê lớp (không cần mẫu giả, không SGD):
#     min_{W,b} sum_x ||W x + b - y||^2 + λ ||W||^2       (bias không bị phạt)
# Với x thuộc lớp c: E[x] = μ_c, E[x xᵀ] = ((n_c-1)/n_c) Σ_c + μ_c μ_cᵀ  (Σ_c là cov không chệch của torch.cov).
#     G = Σ_c w_c M_c ,  s = Σ_c w_c μ_c ,  N = Σ_c w_c ,  XᵀY[:, c] = w_c μ_c ,  (1ᵀY)_c = w_c
# w_c = 1 (cân bằng lớp — giống CA vốn lấy số mẫu giả bằng nhau cho mỗi lớp) hoặc n_c (theo số mẫu thật).
# Chỉ cần giữ G (D²), s, N và mean theo lớp (C·D): bộ nhớ = C·D + D², bằng LDA, và CỘNG DỒN được qua các task (RLS).
# λ = lam_rel · tr(G)/D để không phụ thuộc thang đo đặc trưng.
def class_moment(mean, cov, n):
    S = torch.diag(cov) if cov.dim() == 1 else cov
    return S * ((n - 1.0) / max(n, 1.0)) + torch.outer(mean, mean)


class RLS:
    """Bộ tích luỹ cho ridge dạng đóng; add() có thể gọi lần lượt từng task (không cần dữ liệu cũ)."""

    def __init__(self, D, device, balanced=True):
        self.D, self.balanced = D, balanced
        self.G = torch.zeros(D, D, dtype=torch.float64, device=device)
        self.s = torch.zeros(D, dtype=torch.float64, device=device)
        self.N = 0.0
        self.means, self.w = [], []

    def add(self, means, covs, counts):
        """means/covs/counts: danh sách theo lớp mới (cov dạng ma trận hoặc vector chéo)."""
        for mu, S, n in zip(means, covs, counts):
            w = 1.0 if self.balanced else float(n)
            mu64 = mu.double()
            self.G += w * class_moment(mu64, S.double(), float(n))
            self.s += w * mu64
            self.N += w
            self.means.append(mu64)
            self.w.append(w)

    def solve(self, lam_rel):
        """Trả (W [C,D], b [C]) float64."""
        D = self.D
        M = torch.stack(self.means)                                           # [C, D]
        w = torch.tensor(self.w, dtype=torch.float64, device=M.device)        # [C]
        lam = lam_rel * self.G.diagonal().sum() / D
        A = torch.zeros(D + 1, D + 1, dtype=torch.float64, device=M.device)   # [[G+λI, s],[sᵀ, N]]
        A[:D, :D] = self.G + lam * torch.eye(D, dtype=torch.float64, device=M.device)
        A[:D, D], A[D, :D], A[D, D] = self.s, self.s, self.N
        B = torch.cat([M * w[:, None], w[:, None]], dim=1).t()                # [D+1, C]
        try:
            X = torch.linalg.solve(A, B)
        except Exception:
            X = torch.linalg.lstsq(A, B).solution
        return X[:D].t(), X[D]


@torch.no_grad()
def ridge_head(head, cls_mean, cls_cov, cls_count, hi, lam_rel=1e-2, balanced=True):
    """Ghi nghiệm ridge vào head.weight/bias của `hi` lớp đầu (hàng còn lại giữ nguyên). Mỗi lần gọi tính lại từ mọi lớp ≤ hi;
    RLS.add() cho cùng kết quả khi cộng dồn theo task."""
    dev = head.weight.device
    r = RLS(head.in_features, dev, balanced)
    r.add([cls_mean[c] for c in range(hi)], [cls_cov[c] for c in range(hi)], [cls_count.get(c, 1) for c in range(hi)])
    W, b = r.solve(lam_rel)
    head.weight[:hi] = W.to(head.weight.dtype)
    head.bias[:hi] = b.to(head.bias.dtype)
    return head
