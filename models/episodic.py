"""Loss tác vụ giả cho lần train adapter đầu (công tắc a1_train_mode trong models/qkd.py; mặc định "ce" = không dùng file này).

Mỗi tác vụ giả lấy mọi lớp của task đầu, mỗi lớp K ảnh support và Q ảnh query. Head dạng đóng tính từ đặc trưng support, loss là CE trên query,
gradient chảy về adapter qua CẢ support lẫn query. Ba head:
  episodic_mean   khoảng cách Euclid bình phương tới trung bình lớp
  episodic_lda    log mật độ Gauss, covariance chung Sw
  episodic_gauss  log mật độ Gauss, Sigma_c = (1 - shrink) C_c + shrink Sw, có log det
Sw luôn được co `iso` về trace/D·I vì số ảnh support thường ít hơn số chiều.

Log mật độ ở 768 chiều có thang rất lớn, nên logit = exp(log_s) · điểm, log_s học được, khởi tạo ở tác vụ đầu sao cho độ lệch chuẩn giữa các lớp = 1
(cùng một cách cho cả ba head).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

HEADS = ("mean", "lda", "gauss")
MODES = ("ce",) + tuple("episodic_" + h for h in HEADS)


def head_scores(head, S, y, Q, C, shrink=0.7, iso=0.3):
    """Điểm [len(Q), C] của các ảnh query, khả vi theo S và Q. y: nhãn 0..C-1, mỗi lớp ít nhất 2 ảnh. Trả float64."""
    S, Q = S.double(), Q.double()
    n = torch.bincount(y, minlength=C).to(S)
    assert int(n.min()) >= 2, "mỗi lớp cần ít nhất 2 ảnh support"
    M = torch.zeros(C, S.shape[1], dtype=S.dtype, device=S.device).index_add(0, y, S) / n[:, None]
    if head == "mean":
        return -((Q[:, None] - M[None]) ** 2).sum(-1)
    D, R = S.shape[1], S - M[y]
    eye = torch.eye(D, dtype=S.dtype, device=S.device)
    Sw = R.t() @ R / (len(S) - C)
    Sw = (1 - iso) * Sw + (iso * Sw.diagonal().mean() + 1e-8) * eye
    if head == "lda":
        L = torch.linalg.cholesky(Sw)
        a, b = (torch.linalg.solve_triangular(L, v.t(), upper=False).t() for v in (Q, M))
        return -0.5 * ((a[:, None] - b[None]) ** 2).sum(-1)
    assert head == "gauss", head
    out = []
    for c in range(C):                                          # từng lớp: đỡ bộ nhớ so với gộp C ma trận D×D
        r = R[y == c]
        L = torch.linalg.cholesky((1 - shrink) * (r.t() @ r) / (n[c] - 1) + shrink * Sw)
        z = torch.linalg.solve_triangular(L, (Q - M[c]).t(), upper=False)
        out.append(-0.5 * (z ** 2).sum(0) - L.diagonal().log().sum())
    return torch.stack(out, 1)


def n_support(n, K, Q):
    """Số ảnh support của một lớp có n ảnh trong tác vụ. Lớp đủ ảnh: K. Lớp ít hơn K+Q ảnh: chia 2 phần support, 1 phần query."""
    return K if n >= K + Q else n - max(1, n // 3)


class EpisodeBatches:
    """Mỗi phần tử là danh sách chỉ số ảnh của một tác vụ: mọi lớp, mỗi lớp min(n_c, K+Q) ảnh khác nhau. Không đụng RNG toàn cục."""

    def __init__(self, labels, K, Q, episodes, seed):
        y = torch.as_tensor(labels).long()
        self.members = [(y == c).nonzero().flatten() for c in y.unique().tolist()]
        assert min(len(m) for m in self.members) >= 3, "có lớp dưới 3 ảnh train"
        self.K, self.Q, self.episodes, self.g = K, Q, episodes, torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.episodes

    def __iter__(self):
        for _ in range(self.episodes):
            yield [int(i) for m in self.members for i in m[torch.randperm(len(m), generator=self.g)[:self.K + self.Q]]]


def split_support(y, K, Q):
    """(mask support, nhãn dồn về 0..C-1, C). Trong tác vụ, mỗi lớp lấy những ảnh đứng trước làm support."""
    classes, yy = y.unique(return_inverse=True)
    sup = torch.zeros_like(y, dtype=torch.bool)
    for c in range(len(classes)):
        i = (yy == c).nonzero().flatten()
        sup[i[:n_support(len(i), K, Q)]] = True
    return sup, yy, len(classes)


class EpisodicTerm(nn.Module):
    """Cộng gradient của weight·CE(query) vào adapter. Chia lô nhỏ (tính đặc trưng trước, rồi lan ngược từng lô) nên không giữ đồ thị ViT của cả tác vụ;
    dropout của hai lượt giống nhau nên gradient đúng bằng khi tính một lần. RNG toàn cục được trả nguyên trạng."""

    def __init__(self, head, K, Q, weight, seed, shrink=0.7, iso=0.3, chunk=96):
        super().__init__()
        assert head in HEADS, head
        self.head, self.K, self.Q, self.weight, self.seed, self.shrink, self.iso, self.chunk = head, K, Q, weight, seed, shrink, iso, chunk
        self.log_s, self.steps = nn.Parameter(torch.zeros(())), 0

    def loss(self, f, y):
        sup, yy, C = split_support(y, self.K, self.Q)
        z = head_scores(self.head, f[sup], yy[sup], f[~sup], C, self.shrink, self.iso)
        if self.steps == 0:
            with torch.no_grad():
                self.log_s.fill_(-math.log(max(1e-12, float(z.detach().std(1).mean()))))
        z = self.log_s.double().exp() * z
        return F.cross_entropy(z, yy[~sup]), float((z.detach().argmax(1) == yy[~sup]).double().mean())

    def accumulate(self, encode, x, y):
        """encode(x) -> đặc trưng có gradient. Trả (loss, độ chính xác query)."""
        dev = y.device
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), torch.enable_grad():
            parts = list(range(0, len(x), self.chunk))
            def feats(i):
                torch.manual_seed(self.seed * 1_000_003 + self.steps * 1009 + i)
                return encode(x[parts[i]:parts[i] + self.chunk])
            with torch.no_grad():
                f = torch.cat([feats(i).float() for i in range(len(parts))])
            f.requires_grad_(True)
            loss, acc = self.loss(f, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss tác vụ giả không hữu hạn ở bước {self.steps}")
            (self.weight * loss).backward()
            for i in range(len(parts)):
                h = feats(i)
                h.backward(f.grad[parts[i]:parts[i] + self.chunk].to(h.dtype))
        self.steps += 1
        return float(loss.detach()), acc
