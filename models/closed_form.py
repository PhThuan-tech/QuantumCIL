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
def lda_head(head, cls_mean, cls_cov, cls_count, hi, shrink=0.0):
    """Ghi nghiệm LDA vào head.weight/bias của `hi` lớp đầu (các hàng còn lại giữ nguyên).
    shrink in [0,1]: Σ <- (1-shrink)·Σ + shrink·(tr Σ / D)·I."""
    D = head.in_features
    dev = head.weight.device
    classes = list(range(hi))
    S = pooled_cov(cls_cov, cls_count, classes).double().to(dev)
    if shrink > 0:
        S = (1 - shrink) * S + shrink * (S.diagonal().mean()) * torch.eye(D, device=dev, dtype=S.dtype)
    M = torch.stack([cls_mean[c] for c in classes]).double().to(dev)          # [hi, D]
    L = torch.linalg.cholesky(S)
    W = torch.cholesky_solve(M.t(), L).t()                                    # [hi, D] = (Σ^{-1} μ_c)^T
    b = -0.5 * (W * M).sum(1)
    head.weight[:hi] = W.to(head.weight.dtype)
    head.bias[:hi] = b.to(head.bias.dtype)
    return head
