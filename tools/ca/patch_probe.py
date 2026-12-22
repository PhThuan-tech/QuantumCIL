"""Lần đo cuối trước khi chọn hướng đóng góp: nguồn thông tin nào sửa được lỗi của head co 0.7? Chỉ suy luận, KHÔNG train adapter.

    python tools/ca/patch_probe.py extract   --run_dir <run> --cache <c.pt>     # cần GPU + dữ liệu
    python tools/ca/patch_probe.py measure   --cache <c.pt> --out <kq>          # chọn trên 20% ảnh train giữ lại; đo góc pha của cổng
    python tools/ca/patch_probe.py decide    --out <kq>
    python tools/ca/patch_probe.py test      --cache <c.pt> --out <kq>          # chấm test MỘT lần
    python tools/ca/patch_probe.py summarize --out <kq>

Trạng thái lượng tử từ patch token: bỏ trung bình và làm trắng token theo ảnh train của TASK ĐẦU (cố định, không cần ảnh cũ), giữ d = 64 hoặc
128 chiều (6 hoặc 7 qubit), chuẩn hoá mỗi token thành một trạng thái thuần |p_i>. Ảnh x là trạng thái trộn rho_x = 1/196 sum |p_i><p_i|,
lớp c là rho_c = trung bình rho_x trên ảnh train. Ba cách chấm lượng tử:
  qre     tr(rho_x log rho_c)          (entropy tương đối, bỏ phần không phụ thuộc lớp)
  pgm     log tr(rho_x E_c), E_c = S^-1/2 rho_c S^-1/2, S = tổng rho_c   (phép đo khá tốt)
  overlap tr(rho_x rho_c) / sqrt(tr rho_c^2)
Đối chứng cổ điển `gauss2` dùng ĐÚNG các ma trận rho đó như covariance của phân phối Gauss trung bình 0: -1/2 [tr(rho_x rho_c^-1) + log det rho_c].

Cách ghép: trong top-5 của head, điểm = log-softmax(head) + beta * điểm nguồn (chuẩn hoá theo lớp trong từng ảnh).

Head dùng để CHỌN (`refit`): hàng của lớp mới được học lại từ đặc trưng f(x;A_1) của riêng phần ảnh được phép dùng, rồi chạy CA co 0.7. Nhờ đó
head không thấy ảnh giữ lại (lỗi của lần đo trước). Còn lại một rò rỉ: adapter A_1 đã học ảnh giữ lại của task đầu, nên báo thêm số bỏ các lớp đó.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import error_rescoring as E  # noqa: E402
import oracle_gain_location as O  # noqa: E402
from error_rescoring import NAMES, SEEDS, jdump, jload, say  # noqa: E402

# ---------------------------------------------------------------- quy tắc ghi TRƯỚC khi chạy
DATASETS = E.DATASETS
PRIMARY = ("cifar224", "imagenetr", "imageneta")
SURVIVE = 0.3               # (sửa - hỏng)/N trên phần giữ lại, trung bình 3 seed, lớn hơn mức này thì chấm test
WORTH = 0.5                 # test: hơn head co 0.7 đang dùng (A_1) từ mức này, khoảng tin cậy không chứa 0, cùng dấu mọi seed, ở >= 2/3 dataset chính
WRAP_FRAC, WRAP_GAIN = 0.5, 10.0   # góc pha cuộn: >= 50% hiệu góc lớn hơn pi VÀ thu nhỏ W đã học làm định tuyến đúng tăng >= 10 điểm
TOPK = 5
DIMS = (64, 128)
LAMS = (0.3, 0.7, 0.9)      # co rho_c về trung bình mọi lớp
LDA_SHR = (0.1, 0.3, 0.5)
BETAS = (0.25, 0.5, 1.0, 2.0, 4.0)
BASIS_IMAGES = 1000
QUANTUM, STATE = ("qre", "pgm", "overlap"), ("qre", "pgm", "overlap", "gauss2")
SOURCES = {"qre": "patch, entropy tương đối lượng tử", "pgm": "patch, phép đo khá tốt", "overlap": "patch, độ chồng trạng thái",
           "gauss2": "patch, Gauss cùng ma trận (đối chứng của lượng tử)", "meanpatch": "trung bình patch, LDA", "plain": "CLS của ViT không adapter, LDA",
           "mid6": "CLS sau khối 6, LDA", "mid9": "CLS sau khối 9, LDA", "cls_lda": "CLS cũ, LDA (không có thông tin mới)", "cls_qda": "CLS cũ, QDA co 0.7 (không có thông tin mới)"}
CONTROLS = ("gauss2", "meanpatch", "cls_qda")       # luôn chấm test cùng khi có nguồn lượng tử qua
REPLACE = ("a", "b", "c", "d64", "e8", "d1024", "e1024")     # chấm lại kiểu thay thế của lần đo trước; d64 = W của cổng, số tần số thật = 2^n_qubits = 8
R_NAMES = {**{k: E.CAND[k] for k in ("a", "b", "c", "d1024", "e1024")}, "d64": "fidelity, W của cổng (8 tần số)", "e8": "Fourier ngẫu nhiên, 8 tần số"}
PHASE_SCALES = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001)
# A_last của head co 0.7 trên A_1: reports/data/ER_cham_lai_top_k/measure_*.json
EXPECT = {"cifar224": (91.38, 91.36, 90.88), "imagenetr": (77.35, 77.77, 77.78), "imageneta": (56.81, 56.62, 54.38), "cub": (89.61, 89.48, 89.78)}
TOL = 0.15


# ---------------------------------------------------------------- 0. đặc trưng
@torch.no_grad()
def encode_all(net, x, adapter, basis=None):
    """Một lượt ViT: CLS cuối, CLS sau khối 6 và 9, trung bình patch, và (nếu có basis) rho của patch ở từng số chiều."""
    B = x.shape[0]
    t = torch.cat([net.cls_token.expand(B, -1, -1), net.patch_embed(x)], 1) + net.pos_embed
    out = {}
    for i, blk in enumerate(net.blocks):
        t = blk(t, None if adapter is None else adapter[i])
        if i + 1 in (6, 9):
            out[f"mid{i + 1}"] = t[:, 0].float()
    t = net.norm(t).float()
    out["cls"], P = t[:, 0], t[:, 1:]
    out["meanpatch"] = P.mean(1)
    if basis is None:
        out["patch"] = P
        return out
    m0, W = basis
    for d in DIMS:
        if d <= W.shape[1]:
            q = F.normalize((P - m0) @ W[:, :d], dim=-1)
            out[f"rho{d}"] = q.transpose(1, 2) @ q / q.shape[1]
    return out


def loader(ds, a):
    return torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers)


@torch.no_grad()
def extract_run(a):
    from eval_modes import _git_commit
    from models.qkd import Learner
    from utils.data_manager import DataManager

    t0, dev = time.time(), torch.device(a.device)
    args = jload(os.path.join(a.run_dir, "config.json"))
    seed = args["seed"][0] if isinstance(args["seed"], list) else int(args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None, num_workers=a.workers)          # save_dir=None: không ghi đè run cũ
    args.pop("checkpoint_path", None)
    args.setdefault("exp", "eval")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = C, T = dm.nb_classes, dm.nb_tasks
    paths = [os.path.join(a.run_dir, "checkpoints", f"task{t}.pt") for t in range(T)]
    missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
    assert not missing, f"Thiếu snapshot {missing} trong {a.run_dir}"
    cks = [torch.load(p, map_location="cpu") for p in paths]
    net = Learner(args)._network.eval()
    A1 = net.new_adapter().to(dev)
    A1.load_state_dict(cks[0]["adapter"])
    A1.eval()
    sets = [dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test") for ck in cks]
    test = dm.get_dataset(np.arange(0, C), source="test", mode="test")
    order = [int(c) for c in dm._class_order]

    # ---- cơ sở của patch: chỉ từ ảnh train của task đầu
    pick = np.random.default_rng(0).permutation(len(sets[0]))[:BASIS_IMAGES]
    n, s, S = 0, 0, 0
    for _, x, _ in loader(torch.utils.data.Subset(sets[0], pick.tolist()), a):
        P = encode_all(net, x.to(dev), A1)["patch"].reshape(-1, net.dim).double()
        n, s, S = n + len(P), s + P.sum(0), S + P.t() @ P
    m0 = s / n
    lam, U = torch.linalg.eigh(S / n - torch.outer(m0, m0))
    k = max(DIMS)
    W = U[:, -k:].flip(1) * lam[-k:].flip(0).clamp_min(1e-9).rsqrt()
    basis = (m0.float(), W.float())

    vec = {k: [] for k in ("cls", "meanpatch", "mid6", "mid9", "plain")}
    out, ys = {"tr": {k: [] for k in vec}, "te": {k: [] for k in vec}}, {"tr": [], "te": []}
    rho_img = {"ho": {d: [] for d in DIMS}, "te": {d: [] for d in DIMS}}
    fit = {d: torch.zeros(C, d, d, device=dev) for d in DIMS}                           # tổng rho theo lớp, 80% ảnh
    hol = {d: torch.zeros(C, d, d, device=dev) for d in DIMS}                           # như trên, phần giữ lại

    def walk(ds, part, held):
        i = 0
        for _, x, y in loader(ds, a):
            x, y = x.to(dev), y.long()
            z = encode_all(net, x, A1, basis)
            for k in ("cls", "meanpatch", "mid6", "mid9"):
                out[part][k].append(z[k].cpu())
            out[part]["plain"].append(net.encode(x, None).float().cpu())
            ys[part].append(y)
            h = None if held is None else torch.from_numpy(held[i:i + len(y)]).to(dev)
            yd = y.to(dev)
            for d in DIMS:
                r = z[f"rho{d}"]
                if h is None:
                    rho_img["te"][d].append((r * d).half().cpu())
                else:
                    fit[d].index_add_(0, yd[~h], r[~h])
                    hol[d].index_add_(0, yd[h], r[h])
                    rho_img["ho"][d].append((r[h] * d).half().cpu())
            i += len(y)

    for ds in sets:
        walk(ds, "tr", E.holdout_mask(np.asarray(ds.labels), np.asarray(order)))       # mỗi lớp nằm trọn trong một task nên chia theo từng task cũng như chia chung
    walk(test, "te", None)
    cat = lambda v: torch.cat(v)
    ident = cks[-1]["identifier"]
    keep = ("lo", "hi", "head_pre_W", "head_pre_b")
    os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
    torch.save({"meta": {"dataset": args["dataset"], "seed": seed, "init_cls": args["init_cls"], "increment": args["increment"], "n_cls": C, "T": T,
                         "hp": [args.get("ca_lr", 0.005), args.get("crct_epochs", 30), args["batch_size"] * 5],
                         "head_hp": [args["init_lr"] * args.get("head_lr_mult", 0.1), args["epochs"], args["batch_size"], args.get("weight_decay", 5e-4)],
                         "class_order": order, "run_dir": a.run_dir, "commit": _git_commit(), "patch_var_kept": {str(d): float(lam[-d:].sum() / lam.sum()) for d in DIMS}},
                "tr": {k: cat(v) for k, v in out["tr"].items()}, "te": {k: cat(v) for k, v in out["te"].items()}, "ytr": cat(ys["tr"]), "yte": cat(ys["te"]),
                "rho_ho": {d: cat(v) for d, v in rho_img["ho"].items()}, "rho_te": {d: cat(v) for d, v in rho_img["te"].items()},
                "rho_fit": {d: v.cpu() for d, v in fit.items()}, "rho_hol": {d: v.cpu() for d, v in hol.items()},
                "W_enc": ident["encoder.feature_proj.weight"].cpu(), "cks": [{k: ck[k] for k in keep} for ck in cks]}, a.cache)
    say(f"[extract] {args['dataset']} seed{seed}: train {len(cat(ys['tr']))} test {len(cat(ys['te']))} | phương sai patch giữ lại ở 64/128 chiều "
        f"{float(lam[-64:].sum() / lam.sum()):.2f}/{float(lam[-128:].sum() / lam.sum()):.2f} | {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- head
class Ctx:
    def __init__(self, cache, device):
        self.dev = dev = torch.device(device)
        C = self.C = torch.load(cache, map_location="cpu")
        m = self.m = C["meta"]
        self.ds, self.seed, self.n_cls, self.T, self.hp, self.cks = m["dataset"], m["seed"], m["n_cls"], m["T"], list(m["hp"]), C["cks"]
        self.tr, self.te = ({k: v.to(dev) for k, v in C[p].items()} for p in ("tr", "te"))
        self.ytr, self.yte, self.orig = C["ytr"].to(dev), C["yte"].to(dev), np.asarray(m["class_order"])
        self.hold = torch.from_numpy(E.holdout_mask(C["ytr"].numpy(), self.orig)).to(dev)
        self.task_of = torch.tensor([0 if c < m["init_cls"] else 1 + (c - m["init_cls"]) // m["increment"] for c in range(self.n_cls)], device=dev)
        self.stem, self.D = f"{self.ds}_seed{self.seed}", self.tr["cls"].shape[1]

    def rho(self, d, part):
        """(ảnh cần chấm [N,d,d], trung bình theo lớp [C,d,d]). part=ho: lớp từ 80%; te: lớp từ toàn bộ ảnh train."""
        s, y = self.C["rho_fit"][d].to(self.dev).double(), self.ytr
        n = torch.bincount(y[~self.hold], minlength=self.n_cls)
        if part == "te":
            s, n = s + self.C["rho_hol"][d].to(self.dev).double(), torch.bincount(y, minlength=self.n_cls)
        return self.C["rho_" + part][d].to(self.dev).float() / d, s / n[:, None, None]

    def head(self, kind, Fx, y):
        """CA co 0.7 trên A_1. kind: deployed = khởi tạo head_pre của lần train cũ; refit = học lại từ chính (Fx, y); zero = khởi tạo 0."""
        from a1_only import stats
        cks = self.cks
        if kind != "deployed":
            cks = []
            for ck in self.cks:
                lo, hi = ck["lo"], ck["hi"]
                W, b = torch.zeros(hi - lo, self.D, device=self.dev), torch.zeros(hi - lo, device=self.dev)
                if kind == "refit":
                    m = (y >= lo) & (y < hi)
                    W, b = fit_rows(Fx[m], y[m] - lo, hi - lo, self.m["head_hp"], self.seed * 1000 + lo)
                cks.append({"lo": lo, "hi": hi, "head_pre_W": W.cpu(), "head_pre_b": b.cpu()})
        with torch.enable_grad():
            return O.build_ca_head(stats(Fx, y, self.n_cls), cks, self.n_cls, self.D, self.seed, self.hp, self.dev, E.SHRINK)


def fit_rows(X, y, C, hp, seed):
    """Head tuyến tính của một task, cùng công thức lúc train (SGD 0.9, cosine, CE trong task) nhưng trên đặc trưng cố định."""
    lr, epochs, bs, wd = hp
    g = torch.Generator().manual_seed(seed)
    with torch.enable_grad():
        W, b = torch.zeros(C, X.shape[1], device=X.device, requires_grad=True), torch.zeros(C, device=X.device, requires_grad=True)
        opt = torch.optim.SGD([W, b], lr=lr, momentum=0.9, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            p = torch.randperm(len(X), generator=g).to(X.device)
            for i in range(0, len(X), bs):
                j = p[i:i + bs]
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(X[j] @ W.t() + b, y[j]).backward()
                opt.step()
            sch.step()
    return W.detach(), b.detach()


# ---------------------------------------------------------------- điểm của từng nguồn, [N, C]
def lda(Fx, y, Q, C, shrink):
    M = torch.stack([Fx[y == c].mean(0) for c in range(C)]).double()
    R = Fx.double() - M[y]
    S = R.t() @ R / max(1, len(Fx) - C)
    S = (1 - shrink) * S + shrink * S.diagonal().mean() * torch.eye(len(S), device=S.device, dtype=S.dtype)
    W = torch.linalg.solve(S, M.t()).t()
    return (Q.double() @ W.t() - 0.5 * (W * M).sum(1)).float()


def state_scores(name, rx, rc, lam):
    """rx [N,d,d] ảnh, rc [C,d,d] trung bình lớp (double). Mọi cách chấm đều có dạng tr(rho_x A_c) + const_c."""
    rc = (1 - lam) * rc + lam * rc.mean(0)
    d = rc.shape[-1]
    ev, U = torch.linalg.eigh((rc + rc.transpose(1, 2)) / 2)
    ev = ev.clamp_min(1e-9)
    f = lambda v: (U * v[:, None, :]) @ U.transpose(1, 2)
    const = torch.zeros(len(rc), device=rc.device, dtype=rc.dtype)
    if name == "qre":
        A = f(ev.log())
    elif name == "gauss2":
        A, const = -0.5 * f(1 / ev), -0.5 * ev.log().sum(1)
    elif name == "overlap":
        A = f(ev) / (ev ** 2).sum(1).sqrt()[:, None, None]
    else:
        B = E.inv_sqrt(rc.sum(0))
        A = B @ rc @ B
    s = rx.reshape(len(rx), d * d) @ A.reshape(len(A), d * d).t().float() + const.float()
    return s.clamp_min(1e-12).log() if name == "pgm" else s


def src_configs(n):
    if n in STATE:
        return [{"d": d, "lam": l} for d in DIMS for l in LAMS]
    return [{}] if n == "cls_qda" else [{"shrink": s} for s in LDA_SHR]


def src_scores(X, n, cfg, part, memo):
    """part=ho: thống kê từ 80%, chấm ảnh giữ lại. part=te: thống kê từ toàn bộ train, chấm test."""
    m = ~X.hold if part == "ho" else torch.ones_like(X.hold)
    q = (lambda k: X.tr[k][X.hold]) if part == "ho" else (lambda k: X.te[k])
    if n in STATE:
        d = cfg["d"]
        if d not in memo:
            memo[d] = X.rho(d, part)
        return state_scores(n, *memo[d], cfg["lam"])
    if n == "cls_qda":
        from a1_only import stats
        return O.gauss_scorer(*stats(X.tr["cls"][m], X.ytr[m], X.n_cls), E.SHRINK)(q("cls"))
    k = "cls" if n == "cls_lda" else n
    return lda(X.tr[k][m], X.ytr[m], q(k), X.n_cls, cfg["shrink"])


def standard(s):
    return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp_min(1e-9)


def fuse(S, z, beta):
    """Chỉ xếp lại top-5 của head."""
    i = S.topk(min(TOPK, S.shape[1]), 1).indices
    v = torch.log_softmax(S, 1).gather(1, i) + beta * z.gather(1, i)
    return i.gather(1, v.argmax(1, keepdim=True))[:, 0]


# ---------------------------------------------------------------- góc pha của cổng
def phase_probe(X):
    """Độ lớn góc pi W x và định tuyến đúng khi thu nhỏ W. Anchor = 5 tâm k-means mỗi task trên f(x;A_1). Mô tả, chấm trên test, không chọn gì từ đây."""
    Fx, Q, t, tq, W = X.tr["cls"], X.te["cls"].double(), X.task_of[X.ytr], X.task_of[X.yte], X.C["W_enc"].to(X.dev).double()      # 64 bit: thang nhỏ làm hiệu fidelity rất nhỏ
    A = torch.cat([E.kmeans(Fx[t == k], 5, k) for k in range(X.T)]).double()
    M, g = W.shape[0], torch.Generator().manual_seed(11)
    G = {m: torch.randn(m, X.D, generator=g).to(X.dev).double() * W.norm() / math.sqrt(M * X.D) for m in (M, 64, 1024)}    # cùng cỡ phần tử với W đã học
    ang = math.pi * Q @ W.t()
    diff = (ang[:, None] - (math.pi * A @ W.t())[None]).abs()
    own = torch.arange(len(A), device=X.dev)[None] // 5 == tq[:, None]
    acc = lambda K: round(100 * float((K.view(len(Q), X.T, 5).max(2).values.argmax(1) == tq).double().mean()), 2)
    R = {"n_freq": M, "W_norm": float(W.norm()), "x_norm": float(Q.norm(dim=1).mean()), "angle_std_rad": float(ang.std(0).mean()),
         "diff_gt_pi": float((diff[own] > math.pi).double().mean()), "diff_median_rad": float(diff[own].median()),
         "angle_std_per_freq": [round(float(v), 3) for v in ang.std(0)],
         "route": {name: {str(s): acc(E.phase_kernel(Q, A, w * s, "fid")) for s in PHASE_SCALES} for name, w in
                   [("W đã học", W), (f"W ngẫu nhiên, {M} tần số", G[M]), ("W ngẫu nhiên, 64 tần số", G[64]), ("W ngẫu nhiên, 1024 tần số", G[1024])]},
         "route_linear8": acc(-torch.cdist(Q @ W.t(), A @ W.t())), "route_nearest_anchor": acc(-torch.cdist(Q, A)),
         "route_ridge": round(100 * float((E.ridge_scores(E.ridge_fit(Fx, t, X.T), Q.float()).argmax(1) == tq).double().mean()), 2)}
    return R


# ---------------------------------------------------------------- đoán trước cặp lớp dễ nhầm, chỉ từ thống kê train
def pair_measures(X):
    """Mỗi thước đo: lớn = hai lớp gần nhau = dễ nhầm. Trả dict tên -> [P] theo cặp (i<j)."""
    from a1_only import stats
    C, dev = X.n_cls, X.dev
    i, j = torch.triu_indices(C, C, 1, device=dev)
    mean, cov, cnt = stats(X.tr["cls"], X.ytr, C)
    M = torch.stack([mean[c] for c in range(C)]).double()
    Sw = sum(cnt[c] * cov[c].double() for c in range(C)) / sum(cnt.values())
    Z = M @ E.inv_sqrt(Sw)
    Mc = F.normalize(M - M.mean(0), dim=1)
    out = {"CLS: cosine giữa hai trung bình": (Mc @ Mc.t())[i, j], "CLS: −Mahalanobis, cov chung": -torch.cdist(Z, Z)[i, j]}
    _, rc = X.rho(DIMS[0], "te")
    rc = 0.7 * rc + 0.3 * rc.mean(0)
    ev, U = torch.linalg.eigh(rc)
    ev = ev.clamp_min(1e-12)
    f = lambda v: (U * v[:, None, :]) @ U.transpose(1, 2)
    root, log = f(ev.sqrt()), f(ev.log())
    uh, bh, ld = [], [], ev.log().sum(1)
    for s in range(0, len(i), 2000):
        a, b = i[s:s + 2000], j[s:s + 2000]
        uh.append(torch.linalg.eigvalsh(root[a] @ rc[b] @ root[a]).clamp_min(0).sqrt().sum(1) ** 2)
        bh.append(-0.5 * (torch.linalg.eigvalsh((rc[a] + rc[b]) / 2).clamp_min(1e-12).log().sum(1) - 0.5 * (ld[a] + ld[b])))
    own = (rc * log).sum((1, 2))
    cross = rc.reshape(C, -1) @ log.reshape(C, -1).t()
    nrm = F.normalize(rc.reshape(C, -1), dim=1)
    out.update({"patch: fidelity Uhlmann": torch.cat(uh), "patch: −entropy tương đối (đối xứng)": (cross + cross.t())[i, j] - own[i] - own[j],
                "patch: −Bhattacharyya Gauss (đối chứng)": torch.cat(bh), "patch: cosine Frobenius (đối chứng)": (nrm @ nrm.t())[i, j]})
    return {k: v.cpu().numpy() for k, v in out.items()}


def pair_eval(meas, y, pred, C):
    """AUROC phân biệt cặp có lỗi với cặp không lỗi, và phần lỗi test nằm trong 1% / 5% cặp đứng đầu."""
    from scipy.stats import rankdata
    a, b = np.triu_indices(C, 1)
    cnt = np.zeros((C, C))
    w = y != pred
    np.add.at(cnt, (np.minimum(y, pred)[w], np.maximum(y, pred)[w]), 1)
    cnt, R = cnt[a, b], {}
    pos = cnt > 0
    for k, v in meas.items():
        r = rankdata(v)
        o = np.argsort(-v, kind="stable")
        top = lambda q: 100 * cnt[o[:int(q * len(v))]].sum() / max(1, cnt.sum())
        R[k] = {"auroc": float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / max(1, pos.sum() * (~pos).sum())), "top1": float(top(.01)), "top5": float(top(.05))}
    return R


# ---------------------------------------------------------------- 1. chọn trên phần giữ lại + đo mô tả
def expected(ds, seed):
    e = EXPECT.get(ds)
    return None if e is None else e[SEEDS.index(seed)]


@torch.no_grad()
def measure(a):
    t0, X = time.time(), Ctx(a.cache, a.device)
    if a.ca_epochs:
        X.hp[1] = a.ca_epochs
    os.makedirs(a.out, exist_ok=True)
    y, C, full = X.yte, X.n_cls, lambda p: round(100 * float((p == X.yte).double().mean()), 2)
    J = {"meta": X.m, "A_last_a1": {}}
    # ---- ba cách khởi tạo head, test (mô tả: hàng head học lúc train đóng góp bao nhiêu)
    Z = {"orig_class": X.orig[y.cpu().numpy()], "rank": E.ranks(y.cpu().numpy()), "y": y.cpu().numpy().astype(np.int16)}
    for k in ("deployed", "refit", "zero"):
        S = O.linear_scores(X.te["cls"], *X.head(k, X.tr["cls"], X.ytr))
        Z[f"top10|{k}"], Z[f"top10s|{k}"] = E.top10(S)
        torch.save(S.cpu(), a.cache + f".{k}.pt")                                        # dùng lại ở bước test
        J["A_last_a1"][k] = full(S.argmax(1))
    exp = expected(X.ds, X.seed)
    J["checks"] = [] if exp is None or a.ca_epochs else [{"name": "co 0.7 trên A_1", "expected": exp, "got": J["A_last_a1"]["deployed"], "ok": abs(J["A_last_a1"]["deployed"] - exp) <= TOL + 1e-9}]
    say(f"[{X.stem}] A_last trên A_1 theo cách khởi tạo head: {J['A_last_a1']}")
    for c in J["checks"]:
        say(f"[check] {X.stem} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}")
    if not (J["checks"] and J["checks"][0]["ok"]) and not a.allow_mismatch:
        jdump(dict(J, stopped="kiểm tổng lệch hoặc thiếu mốc"), os.path.join(a.out, f"measure_{X.stem}.json"))
        raise SystemExit(f"[DỪNG] {X.stem}: kiểm tổng lệch hoặc thiếu mốc")

    # ---- phần giữ lại
    H = X.hold
    Fx, yx, Fh, yh = X.tr["cls"][~H], X.ytr[~H], X.tr["cls"][H], X.ytr[H]
    S = O.linear_scores(Fh, *X.head("refit", Fx, yx))
    base, new, ok = S.topk(min(TOPK, C), 1).indices, X.task_of[yh] > 0, S.argmax(1) == yh
    ZH = {"orig_class": X.orig[yh.cpu().numpy()], "rank": E.ranks(X.ytr.cpu().numpy())[H.cpu().numpy()], "y": yh.cpu().numpy().astype(np.int16)}
    ZH["top10|refit"], ZH["top10s|refit"] = E.top10(S)
    acc = lambda p: round(100 * float((p == yh).double().mean()), 2)
    J["holdout"] = {"n": len(yh), "head": acc(S.argmax(1)), "top5": round(100 * float((base == yh[:, None]).any(1).double().mean()), 2)}

    def row(cfg, p):
        g = p == yh
        return {"cfg": cfg, **E.net_gain(ok, g), "net_no_task1": E.net_gain(ok[new], g[new])["net"] if new.any() else None}

    J["fuse"], J["source_alone"], memo = {}, {}, {}
    for n in SOURCES:
        rows, alone, best = [], [], None
        for cfg in src_configs(n):
            s = src_scores(X, n, cfg, "ho", memo)
            alone.append(acc(s.argmax(1)))
            z = standard(s)
            for b in BETAS:
                p = fuse(S, z, b)
                rows.append(row(dict(cfg, beta=b), p))
                if best is None or rows[-1]["net"] > best["net"]:
                    best, ZH[f"pred|{n}"] = rows[-1], p.cpu().numpy().astype(np.int16)
        J["fuse"][n], J["source_alone"][n] = rows, max(alone)
        say(f"[{X.stem}] giữ lại, {n:<9} một mình {max(alone):5.2f} | ghép tốt nhất {best['net']:+.2f} (sửa {best['fixed']}, hỏng {best['broken']}) {E.cfg_key(best['cfg'])}")
    from a1_only import stats
    R = E.Rescorer(Fx, yx, stats(Fx, yx, C), C, X.C["W_enc"].to(X.dev))
    J["replace"] = {}
    for n in REPLACE:
        J["replace"][n] = [row(cfg, E.rescore_pred(R, n, cfg, Fh, base)) for cfg in E.configs(n)]
        best = max(J["replace"][n], key=lambda r: r["net"])
        say(f"[{X.stem}] giữ lại, thay bằng {n:<6} tốt nhất {best['net']:+.2f}")
    # ---- cổng và cặp lớp
    J["phase"] = phase_probe(X)
    say(f"[{X.stem}] góc pha: độ lệch chuẩn {J['phase']['angle_std_rad']:.2f} rad, {100 * J['phase']['diff_gt_pi']:.0f}% hiệu góc > pi | định tuyến theo thang W: {J['phase']['route']['W đã học']}")
    J["pairs"] = pair_eval(pair_measures(X), Z["y"].astype(int), Z["top10|deployed"][:, 0].astype(int), C)
    J["task_of_head"] = round(100 * float((X.task_of[torch.from_numpy(Z["top10|deployed"][:, 0].astype(np.int64)).to(X.dev)] == X.task_of[y]).double().mean()), 2)
    J["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.join(a.out, f"holdout_{X.stem}.npz"), **ZH)
    np.savez_compressed(os.path.join(a.out, f"measure_{X.stem}.npz"), **Z)
    jdump(J, os.path.join(a.out, f"measure_{X.stem}.json"))
    say(f"[measure] {X.stem} xong, {J['seconds']:.0f}s")


# ---------------------------------------------------------------- 2. quyết định
def load_measure(out):
    return {d: r for d in DATASETS if (r := {s: jload(p) for s in SEEDS if os.path.exists(p := os.path.join(out, f"measure_{d}_seed{s}.json"))})}


def decide(a):
    path = os.path.join(a.out, "decision.json")
    if os.path.exists(path):
        say("[decide] đã có decision.json, giữ nguyên")
        return jload(path)
    R, D = load_measure(a.out), {}
    miss = [f"{d} seed{s}" for d in DATASETS for s in SEEDS if s not in R.get(d, {}) or "stopped" in R[d][s]]
    assert a.allow_missing or not miss, f"thiếu hoặc lệch kiểm tổng: {miss}"
    for ds, by in R.items():
        D[ds] = {}
        for kind in ("fuse", "replace"):
            for n in next(iter(by.values()))[kind]:
                rows = {}
                for J in by.values():
                    for r in J[kind][n]:
                        rows.setdefault(E.cfg_key(r["cfg"]), []).append(r)
                best = max(rows.values(), key=lambda v: np.mean([r["net"] for r in v]))        # một cấu hình chung cho 3 seed
                no1 = [r["net_no_task1"] for r in best if r["net_no_task1"] is not None]
                net = float(np.mean([r["net"] for r in best]))
                D[ds][f"{kind}:{n}"] = {"cfg": best[0]["cfg"], "net_holdout": round(net, 3), "net_seeds": [r["net"] for r in best], "n_configs": len(rows),
                                        "net_no_task1": round(float(np.mean(no1)), 3) if no1 else None, "survive": bool(net > SURVIVE)}
        ctl = [f"fuse:{c}" for c in CONTROLS] if any(D[ds][f"fuse:{q}"]["survive"] for q in QUANTUM) else []
        ctl += [f"replace:{e}" for d, e in (("d64", "e8"), ("d1024", "e1024")) if D[ds][f"replace:{d}"]["survive"]]
        for c in ctl:
            if not D[ds][c]["survive"]:
                D[ds][c]["control_only"] = True
        say(f"[decide] {ds}: giữ " + (", ".join(f"{n} {v['net_holdout']:+.2f}" for n, v in D[ds].items() if v["survive"]) or "không có"))
    jdump({"rule": f"(sửa - hỏng)/N > {SURVIVE} trên phần giữ lại, trung bình các seed", "decision": D}, path)
    return jload(path)


# ---------------------------------------------------------------- 3. test
def mib(X, n, cfg):
    C, D = X.n_cls, X.D
    if n in STATE:
        return (C * cfg["d"] ** 2 + D * cfg["d"] + D) * 4 / 2 ** 20
    return (C * (D + D * D) + D * D if n == "cls_qda" else C * D + D * D) * 4 / 2 ** 20


@torch.no_grad()
def test(a):
    X = Ctx(a.cache, a.device)
    path = os.path.join(a.out, f"test_{X.stem}.json")
    if os.path.exists(path):
        say(f"[test] {X.stem} đã chấm, không chấm lại")
        return
    D, y = jload(os.path.join(a.out, "decision.json"))["decision"][X.ds], X.yte
    S = {k: torch.load(a.cache + f".{k}.pt").to(X.dev) for k in ("deployed", "refit")}
    J, Z, memo, R = {"candidates": {}}, {"orig_class": X.orig[y.cpu().numpy()], "rank": E.ranks(y.cpu().numpy()), "y": y.cpu().numpy().astype(np.int16)}, {}, None
    top = {k: v.topk(min(TOPK, X.n_cls), 1).indices for k, v in S.items()}
    for key, v in D.items():
        kind, n = key.split(":")
        run, cfg = v["survive"] or v.get("control_only"), v["cfg"]
        if kind == "fuse":
            t = time.perf_counter()
            z = standard(src_scores(X, n, {k: c for k, c in cfg.items() if k != "beta"}, "te", memo))
            # điểm thô của MỌI nguồn (không chấm đúng/sai) để sau này phân tích không phải chạy lại
            Z[f"raw_top5|{n}"] = z.gather(1, top["deployed"]).half().cpu().numpy()
            if not run:
                continue
            P = {k: fuse(s, z, cfg["beta"]) for k, s in S.items()}
            extra = {"mib": round(mib(X, n, cfg), 2)}
        else:
            if not run:
                continue
            if R is None:
                from a1_only import stats
                R = E.Rescorer(X.tr["cls"], X.ytr, stats(X.tr["cls"], X.ytr, X.n_cls), X.n_cls, X.C["W_enc"].to(X.dev))
            P = {k: E.rescore_pred(R, n, cfg, X.te["cls"], top[k]) for k in S}
            extra = {"latency": E.latency(R, n, cfg, X.te["cls"], top["deployed"])}
        J["candidates"][key] = {"cfg": cfg, **extra}
        for k, p in P.items():
            g = p == y
            Z[f"pred|{key}|{k}"], Z[f"ok|{key}|{k}"] = p.cpu().numpy().astype(np.int16), g.cpu().numpy().astype(np.uint8)
            J["candidates"][key][k] = {"acc": round(100 * float(g.double().mean()), 2), **E.net_gain(S[k].argmax(1) == y, g)}
        say(f"[test] {X.stem} {key}: trên head đang dùng {J['candidates'][key]['deployed']['net']:+.2f}, trên head refit {J['candidates'][key]['refit']['net']:+.2f}")
    Z["top5|deployed"] = top["deployed"].cpu().numpy().astype(np.int16)
    Z["logp5|deployed"] = torch.log_softmax(S["deployed"], 1).gather(1, top["deployed"]).cpu().numpy()
    for k, s in S.items():
        Z[f"ok|head|{k}"] = (s.argmax(1) == y).cpu().numpy().astype(np.uint8)
    np.savez_compressed(os.path.join(a.out, f"test_{X.stem}.npz"), **Z)
    jdump(J, path)
    say(f"[test] {X.stem}: {len(J['candidates'])} cấu hình đã chấm")


# ---------------------------------------------------------------- 4. tổng hợp
def summarize(a):
    R = load_measure(a.out)
    assert R, f"không có measure_*.json trong {a.out}"
    ci = lambda x: f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    mean, num = (lambda v: float(np.mean(list(v)))), (lambda x: "-" if x is None else f"{x:+.2f}")
    tab = lambda h: ["| " + " | ".join(h) + " |", "|---" * len(h) + "|"]
    miss = [f"{d} seed{s}" for d in DATASETS for s in SEEDS if s not in R.get(d, {})]
    halted = [f"{d} seed{s}" for d, by in R.items() for s, J in by.items() if "stopped" in J]
    L, V, out = ["# Lần đo cuối: nguồn thông tin nào sửa được lỗi của head co 0.7", "", "Giai đoạn cuối, chỉ suy luận, không train adapter. Số là % hoặc điểm %, trung bình seed.", "", "# A. Số đo", ""], [], {"missing": miss}
    L += tab(["dataset", "seed", "kiểm tổng: co 0.7 trên A_1"])
    L += [f"| {NAMES[d]} | {s} | " + ("; ".join(f"{c['got']:.2f} (mốc {c['expected']:.2f}) {'khớp' if c['ok'] else '**LỆCH**'}" for c in J["checks"]) or "**không có mốc**") + " |" for d, by in R.items() for s, J in by.items()]
    if halted:
        L += ["", f"**DỪNG: kiểm tổng lệch ở {', '.join(halted)}.**"]
        return finish(a.out, L, ["- Không kết luận."], out)
    m = lambda d, f: mean(f(J) for J in R[d].values())
    head = lambda *c: tab([*c, *(NAMES[d] for d in R)])
    L += ["", "## 1. Head co 0.7 trên A_1 theo cách khởi tạo hàng lớp mới (test)", ""] + head("khởi tạo")
    for k, t in (("deployed", "từ lúc train adapter (đang dùng)"), ("refit", "học lại trên đặc trưng cố định"), ("zero", "bằng 0")):
        L.append(f"| {t} | " + " | ".join(f"{m(d, lambda J: J['A_last_a1'][k]):.2f}" for d in R) + " |")
    L.append("| head refit trên phần giữ lại (kiểm độ lệch) | " + " | ".join(f"{m(d, lambda J: J['holdout']['head']):.2f}" for d in R) + " |")
    dp = os.path.join(a.out, "decision.json")
    DD = jload(dp)["decision"] if os.path.exists(dp) else {}
    out["decision"] = DD
    if DD:
        L += ["", f"## 2. Ghép thêm nguồn vào top-5 của head, phần giữ lại: (sửa − hỏng)/N. Giữ khi > {SURVIVE}", "", "Trong ngoặc: accuracy của nguồn khi đứng một mình; số sau khi bỏ lớp của task đầu.", ""] + head("nguồn")
        for n, t in SOURCES.items():
            L.append(f"| `{n}` {t} | " + " | ".join(f"{(v := DD[d]['fuse:' + n])['net_holdout']:+.2f}{' **giữ**' if v['survive'] else ''} ({m(d, lambda J: J['source_alone'][n]):.1f}; {num(v['net_no_task1'])})" for d in R) + " |")
        L += ["", "## 3. Chấm lại kiểu thay thế, chọn lại với head không thấy ảnh giữ lại", ""] + head("ứng viên")
        for n in REPLACE:
            L.append(f"| `{n}` {R_NAMES[n]} | " + " | ".join(f"{(v := DD[d]['replace:' + n])['net_holdout']:+.2f}{' **giữ**' if v['survive'] else ''}" for d in R) + " |")
        L += ["", "## 4. Chấm test một lần", ""] + tab(["dataset", "cấu hình", "accuracy", "so head đang dùng [95%]", "từng seed", "trên head refit [95%]", "MiB thêm"])
        worth, q_win, qrows, T4 = {}, {}, [], {}
        for d in R:
            Z = {s: z for s in R[d] if (z := E.load_npz(a.out, "test", d, s)) is not None}
            J = {s: jload(os.path.join(a.out, f"test_{d}_seed{s}.json")) for s in Z}
            keys = list(next(iter(J.values()))["candidates"]) if J and len(J) == len(R[d]) else []
            if not keys:
                L.append(f"| {NAMES[d]} | không nguồn nào qua, không chấm | - | - | - | - | - |")
            gain = lambda k, h: np.mean([Z[s][f"ok|{k}|{h}"].astype(float) - Z[s][f"ok|head|{h}"] for s in Z], 0)
            for k in keys:
                g, r = O.boot(gain(k, "deployed"), 95), O.boot(gain(k, "refit"), 95)
                sd = [J[s]["candidates"][k]["deployed"]["net"] for s in J]
                good = DD[d][k]["survive"] and g["mean"] >= WORTH and g["lo"] > 0 and min(sd) > 0
                worth.setdefault(k, {})[d] = bool(good)
                T4.setdefault(d, {})[k] = {"deployed": g, "refit": r, "seeds": sd}
                L.append(f"| {NAMES[d]} | {k}{'' if DD[d][k]['survive'] else ' (đối chứng)'} | {mean(J[s]['candidates'][k]['deployed']['acc'] for s in J):.2f} | {ci(g)} | {', '.join(f'{x:+.2f}' for x in sd)} | {ci(r)} | {next(iter(J.values()))['candidates'][k].get('mib', '-')} |")
            qs = [q for q in QUANTUM if f"fuse:{q}" in keys and DD[d][f"fuse:{q}"]["survive"]]
            if qs:
                q = max(qs, key=lambda n: DD[d][f"fuse:{n}"]["net_holdout"])              # chọn cách chấm lượng tử theo phần giữ lại
                res = {}
                for c in CONTROLS:
                    df = {s: Z[s][f"ok|fuse:{q}|deployed"].astype(float) - Z[s][f"ok|fuse:{c}|deployed"] for s in Z}
                    b = O.boot(np.mean(list(df.values()), 0), 95)
                    res[c] = {"pooled": b, "win": bool(b["lo"] > 0 and min(v.mean() for v in df.values()) > 0)}
                q_win[d] = all(x["win"] for x in res.values())
                T4[d]["quantum_vs_controls"] = {"quantum": q, **res}
                qrows.append(f"| {NAMES[d]} | {q} | " + " | ".join(ci(res[c]["pooled"]) for c in CONTROLS) + " |")
        if qrows:
            L += ["", "Nguồn lượng tử trừ đối chứng (test, head đang dùng):", ""] + tab(["dataset", "cách chấm", *(f"− {c}" for c in CONTROLS)]) + qrows
        out["test"] = T4
        win = {k: [d for d, x in v.items() if x and d in PRIMARY] for k, v in worth.items()}
        ok = [f"{k} ({', '.join(NAMES[d] for d in v)})" for k, v in win.items() if len(v) >= 2]
        V.append(f"- **Nguồn đáng làm đóng góp** (test ≥ +{WORTH}, khoảng tin cậy không chứa 0, mọi seed dương, ở ≥ 2/3 dataset chính): **{'; '.join(ok) or 'không có'}**.")
        V.append("- **Phần lượng tử có đóng góp riêng** (hơn cả ba đối chứng gauss2, meanpatch, cls_qda trên test, ở ≥ 2/3 dataset chính): **" +
                 ("có" if sum(q_win.get(d, False) for d in PRIMARY) >= 2 else "không") + "**" + (f" (đạt ở {', '.join(NAMES[d] for d, w in q_win.items() if w) or 'không dataset nào'})" if q_win else " (không cách chấm lượng tử nào qua phần giữ lại)") + ".")
    # ---- cổng
    L += ["", "## 5. Góc pha của cổng", ""] + head("đại lượng")
    for t, f in (("số tần số của W", lambda J: J["phase"]["n_freq"]), ("độ lệch chuẩn góc qua các ảnh (rad)", lambda J: J["phase"]["angle_std_rad"]), ("hiệu góc trung vị tới anchor cùng task (rad)", lambda J: J["phase"]["diff_median_rad"]),
                 ("% hiệu góc lớn hơn π", lambda J: 100 * J["phase"]["diff_gt_pi"])):
        L.append(f"| {t} | " + " | ".join(f"{m(d, f):.2f}" for d in R) + " |")
    L += ["", "Định tuyến đúng trên test (%), 5 anchor mỗi task, khi nhân W với một hệ số:", ""] + head("W", "hệ số")
    for w in ("W đã học", "W ngẫu nhiên, 8 tần số", "W ngẫu nhiên, 64 tần số", "W ngẫu nhiên, 1024 tần số"):
        if all(w in J["phase"]["route"] for by in R.values() for J in by.values()):
            L += [f"| {w} | {s} | " + " | ".join(f"{m(d, lambda J: J['phase']['route'][w][str(s)]):.1f}" for d in R) + " |" for s in PHASE_SCALES]
    for t, f in (("W đã học, khoảng cách tuyến tính (không mã hoá pha)", lambda J: J["phase"]["route_linear8"]), ("anchor gần nhất trong 768 chiều", lambda J: J["phase"]["route_nearest_anchor"]), ("ridge", lambda J: J["phase"]["route_ridge"]),
                 ("task của lớp mà head đoán", lambda J: J["task_of_head"])):
        L.append(f"| {t} | - | " + " | ".join(f"{m(d, f):.1f}" for d in R) + " |")
    W = {}
    for d in R:
        r = {s: m(d, lambda J: J["phase"]["route"]["W đã học"][str(s)]) for s in PHASE_SCALES}
        W[d] = bool(m(d, lambda J: J["phase"]["diff_gt_pi"]) >= WRAP_FRAC and max(r.values()) - r[1.0] >= WRAP_GAIN)
    out["phase_wrapped"] = W
    V.append(f"- **Góc pha cuộn làm mất thông tin** (≥ {WRAP_FRAC:.0%} hiệu góc > π và thu nhỏ W đã học tăng định tuyến ≥ {WRAP_GAIN:.0f} điểm): " + "; ".join(f"{NAMES[d]} **{'đạt' if w else 'không đạt'}**" for d, w in W.items()) + ".")
    # ---- cặp lớp
    L += ["", "## 6. Đoán trước cặp lớp dễ nhầm chỉ từ thống kê train (AUROC; phần lỗi test trong 5% cặp đứng đầu)", ""] + head("thước đo")
    for k in next(iter(next(iter(R.values())).values()))["pairs"]:
        L.append(f"| {k} | " + " | ".join(f"{m(d, lambda J: J['pairs'][k]['auroc']):.3f}; {m(d, lambda J: J['pairs'][k]['top5']):.0f}%" for d in R) + " |")
    L += ["", "Chọn ngẫu nhiên: AUROC 0.5, 5%. Mục 1, 5, 6 là mô tả, không dùng để chọn."]
    if miss:
        V.insert(0, f"- Thiếu run: {', '.join(miss)}. Kết luận dưới đây chỉ là tạm.")
    return finish(a.out, L, V, out)


def finish(folder, L, V, out):
    text = "\n".join(L + ["", "# B. Kết luận theo quy tắc ghi trước", ""] + V) + "\n"
    open(os.path.join(folder, "summary_patch_probe.md"), "w", encoding="utf-8").write(text)
    jdump(out, os.path.join(folder, "summary_patch_probe.json"))
    say(text)
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "measure", "decide", "test", "summarize"])
    ap.add_argument("--run_dir")
    ap.add_argument("--cache")
    ap.add_argument("--out", default="results/PP")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ca_epochs", type=int, default=None, help="chỉ để chạy thử; bỏ kiểm tổng")
    ap.add_argument("--allow_mismatch", action="store_true", help="chỉ để chạy thử")
    ap.add_argument("--allow_missing", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    A = parse()
    {"extract": extract_run, "measure": measure, "decide": decide, "test": test, "summarize": summarize}[A.step](A)
