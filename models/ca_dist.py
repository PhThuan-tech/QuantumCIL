"""T2: thay giả định "mỗi lớp là MỘT Gauss" của CA bằng mixture Gauss hoặc Student-t. Hàm thuần, cùng giao diện với CovModel
(`.sample(c, n)`, `.numel()`) nên dùng được với `align_head_sampler`.

MixtureModel : mỗi lớp = Σ_j w_j N(μ_j, Σ_j), K_eff = min(K, n_c // min_per) thành phần (k-means cứng rồi ước lượng từng thành phần),
               thành phần dùng cùng biểu diễn nén của CovModel (vd hạng thấp r).
StudentModel : bọc một CovModel; x = μ + (g-μ)·sqrt((ν-2)/u), u ~ χ²_ν  ⇒ phân phối t đa biến có ĐÚNG hiệp phương sai của Gauss gốc
               (đuôi nặng hơn, cùng moment bậc hai); đòi ν > 2.
"""
import torch

from models.ca_variants import CovModel


def kmeans(F, K, iters=15, gen=None):
    """k-means cứng (khởi tạo k-means++ đơn giản). Trả nhãn [n]."""
    n = F.shape[0]
    idx = [int(torch.randint(n, (1,), generator=gen))]
    for _ in range(1, K):
        d = torch.cdist(F, F[idx]).min(1).values ** 2
        p = d / d.sum() if d.sum() > 0 else torch.full_like(d, 1.0 / n)
        idx.append(int(torch.multinomial(p, 1, generator=gen)))
    C = F[idx].clone()
    lab = torch.zeros(n, dtype=torch.long, device=F.device)
    for _ in range(iters):
        lab = torch.cdist(F, C).argmin(1)
        for j in range(K):
            m = lab == j
            if m.any():
                C[j] = F[m].mean(0)
    return lab


class MixtureModel:
    def __init__(self, cls_feats, K, kind="lowrank", rank=8, min_per=4, shrink=0.0, shrink_to="shared", seed=0):
        """cls_feats: {c: [n_c, D]} (đặc trưng thật của lớp c)."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.classes = sorted(cls_feats)
        D = cls_feats[self.classes[0]].shape[1]
        dev = cls_feats[self.classes[0]].device
        eye = torch.eye(D, device=dev) * 1e-3
        mean, cov, cnt, self.comp, self.w = {}, {}, {}, {}, {}
        for c in self.classes:
            F = cls_feats[c].float()
            Ke = max(1, min(K, F.shape[0] // min_per))
            lab = kmeans(F.cpu(), Ke, gen=gen).to(dev) if Ke > 1 else torch.zeros(F.shape[0], dtype=torch.long, device=dev)
            ids, ws = [], []
            for j in range(Ke):
                Fj = F[lab == j]
                if Fj.shape[0] < 2:
                    continue
                key = (c, j)
                mean[key], cov[key], cnt[key] = Fj.mean(0), torch.cov(Fj.T) + eye, Fj.shape[0]
                ids.append(key)
                ws.append(float(Fj.shape[0]))
            if not ids:                                           # lớp quá ít điểm: một Gauss trên toàn bộ
                key = (c, 0)
                mean[key], cov[key], cnt[key] = F.mean(0), torch.cov(F.T) + eye, F.shape[0]
                ids, ws = [key], [1.0]
            self.comp[c] = ids
            self.w[c] = torch.tensor(ws, device=dev) / sum(ws)
        self.base = CovModel(mean, cov, cnt, list(mean), kind, rank, shrink, shrink_to)
        self.D, self.mean = D, {c: sum(self.w[c][i] * mean[k] for i, k in enumerate(self.comp[c])) for c in self.classes}
        self.n_comp = sum(len(v) for v in self.comp.values())

    def numel(self):
        return self.base.numel() + self.n_comp                     # + trọng số thành phần

    def sample(self, c, n):
        k = torch.multinomial(self.w[c], n, replacement=True)
        out = []
        for j, key in enumerate(self.comp[c]):
            m = int((k == j).sum())
            if m:
                out.append(self.base.sample(key, m))
        return torch.cat(out)


class StudentModel:
    def __init__(self, base, nu):
        assert nu > 2, "ν phải > 2 để có hiệp phương sai hữu hạn"
        self.base, self.nu = base, float(nu)
        self.mean, self.D = base.mean, base.D

    def numel(self):
        return self.base.numel() + 1

    def sample(self, c, n):
        x = self.base.sample(c, n)
        mu = self.base.mean[c]
        u = torch.distributions.Gamma(torch.tensor(self.nu / 2, device=x.device), torch.tensor(0.5, device=x.device)).sample((n, 1))
        return mu + (x - mu) * ((self.nu - 2.0) / u).sqrt()
