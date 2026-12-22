"""CA và ghép QDA dùng CHUNG một bộ thống kê hạng thấp (r = 4, co 0.7 về Σ_w). Chỉ suy luận trên checkpoint, luồng chỉ A_1, seed 1993.
Tiền đăng ký: notes/reports/2026-12-22_prereg_ca_qda_lowrank.md (đã duyệt, kể cả mục 9).

    python tools/ca/ca_qda_lowrank.py extract   --run_dir <run> --cache <c.pt>          # cần GPU + dữ liệu
    python tools/ca/ca_qda_lowrank.py gatecheck --sweep <sweep.json> --a1 <a1.json> --out <kq>   # chỉ VTAB: kiểm tổng luồng có cổng
    python tools/ca/ca_qda_lowrank.py run       --cache <c.pt> --out <kq>               # chọn β trên 20% ảnh train giữ lại, chấm test MỘT lần
    python tools/ca/ca_qda_lowrank.py summarize --out <kq>

Nhánh (đều chỉ dùng A_1, không cổng):
  ca_full07     head CA co 0.7, thống kê đầy đủ                              mốc
  ceiling       ca_full07 + ghép QDA co 0.7 đầy đủ vào top-5                 trần
  ca_lr4        head CA hạng thấp r=4 co 0.7                                 mốc gọn
  method        ca_lr4 + ghép QDA hạng thấp r=4, CÙNG thống kê               phương pháp
  fecam         FeCAM trên f(x;A_1)                                          đối thủ cổ điển gần nhất
  mô tả         lr64 (head ca_lr4 + QDA hạng min(64, n_c-1)), qda_lr4 một mình, lda0.3 một mình

Covariance hạng thấp của lớp c (giống CovModel(kind="lowrank", rank=4, shrink=0.7, shrink_to="shared")):
    Σ'_c = 0.3·(A_c A_cᵀ + σ_c² I) + 0.7·Σ_w,   A_c = U_r Λ_r^½ lấy từ cov đầy đủ LÚC lớp xuất hiện (A_1 đóng băng nên không trôi),
    Σ_w = Σ n_c C_c / Σ n_c cộng dồn qua các task.
QDA tính bằng Woodbury trên nền B_c = 0.7·Σ_w + 0.3·σ_c² I: phân rã Σ_w = V diag(γ) Vᵀ một lần, phần hạng r qua ma trận r×r.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

import error_rescoring as E  # noqa: E402
import oracle_gain_location as O  # noqa: E402
import patch_probe as P  # noqa: E402
from error_rescoring import jdump, jload, say  # noqa: E402

# ---------------------------------------------------------------- quy tắc ghi TRƯỚC khi chạy (tiền đăng ký mục 3, 4, 9)
DATASETS = ("cifar224", "imagenetr", "imageneta", "cub", "vtab")
PRIMARY = ("cifar224", "imagenetr")
NAMES = {"cifar224": "CIFAR-100", "imagenetr": "ImageNet-R", "imageneta": "ImageNet-A (mô tả)", "cub": "CUB (mô tả)", "vtab": "VTAB"}
SEED = 1993
SHRINK, RANK, RANK_DESC, LDA_SHR = 0.7, 4, 64, 0.3
BETAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
FECAM_ALPHAS = ((1.0, 0.0), (10.0, 10.0))           # hai bộ (alpha1, alpha2) mã FeCAM gốc dùng cho ViT (CIFAR-100, ImageNet-R)
MAX_LOSS, MIN_GAIN, VTAB_TOL = 0.3, 0.5, 0.3
# kiểm tổng, seed 1993, luồng chỉ A_1: reports/data/PP_nguon_thong_tin (EXPECT của patch_probe; trần = mốc + chênh seed 1993 ở β cũ)
EXPECT_CA = {"cifar224": 91.38, "imagenetr": 77.35, "imageneta": 56.81, "cub": 89.61}
EXPECT_CEIL = {"cifar224": (4.0, 92.10), "imagenetr": (1.0, 78.67), "imageneta": (1.0, 57.67), "cub": (4.0, 89.95)}
TOL = 0.15
GATE_EXPECT = {"ca_full": 92.20, "ca_full_shr0.7": 91.82}   # VTAB seed 1993, luồng có cổng, head_sweep --grid rda (20/12)
GATE_TOL = 0.30
FLOOR = 1e-6
ARMS = ("ca_full07", "ceiling", "ca_lr4", "method", "fecam", "lr64", "qda_lr4", "lda0.3")
FUSED = {"ceiling": ("full", "qda_full"), "method": ("lowrank", "qda_lr4"), "lr64": ("lowrank", "qda_lr64")}     # arm -> (head, nguồn)


def stem(ds):
    return f"{ds}_seed{SEED}"


# ---------------------------------------------------------------- 0. đặc trưng f(x; A_1)
@torch.no_grad()
def extract_run(a):
    from eval_modes import _git_commit, extract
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
    if missing:
        raise SystemExit(f"[DỪNG] thiếu checkpoint {missing} trong {a.run_dir}")
    cks = [torch.load(p, map_location="cpu") for p in paths]
    net = Learner(args)._network.eval()
    A1 = net.new_adapter().to(dev)
    A1.load_state_dict(cks[0]["adapter"])
    A1.eval()
    tr = [extract(net, dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test"), A1, a.bs, a.workers, dev) for ck in cks]
    Fte, yte = extract(net, dm.get_dataset(np.arange(0, C), source="test", mode="test"), A1, a.bs, a.workers, dev)
    keep = ("lo", "hi", "head_pre_W", "head_pre_b")
    os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
    torch.save({"meta": {"dataset": args["dataset"], "seed": seed, "init_cls": args["init_cls"], "increment": args["increment"], "n_cls": C, "T": T,
                         "hp": [args.get("ca_lr", 0.005), args.get("crct_epochs", 30), args["batch_size"] * 5],
                         "head_hp": [args["init_lr"] * args.get("head_lr_mult", 0.1), args["epochs"], args["batch_size"], args.get("weight_decay", 5e-4)],
                         "class_order": [int(c) for c in dm._class_order], "run_dir": a.run_dir, "commit": _git_commit()},
                "Ftr": torch.cat([f for f, _ in tr]).cpu(), "ytr": torch.cat([y for _, y in tr]).cpu(), "Fte": Fte.cpu(), "yte": yte.cpu(),
                "cks": [{k: ck[k] for k in keep} for ck in cks]}, a.cache)
    say(f"[extract] {args['dataset']} seed{seed}: train {sum(len(y) for _, y in tr)} test {len(yte)} | {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- thống kê
def stats(Fx, y, n_cls):
    from a1_only import stats as st
    return st(Fx, y, n_cls)


class LowRank:
    """Thống kê lưu giữa các task: mean, A_c = U_r Λ_r^½ [D, r_c], σ_c, và tổng chạy Σ n_c C_c. Cov đầy đủ của lớp chỉ dùng lúc lớp xuất hiện.
    rank_of(n): hạng của lớp có n ảnh. r=4: cố định 4 như CovModel (để CA và QDA cùng một bộ số); r=64: min(64, n-1)."""

    def __init__(self, D, dev, rank_of):
        self.D, self.rank_of = D, rank_of
        self.mean, self.A, self.s, self.n = {}, {}, {}, {}
        self.sum, self.N = torch.zeros(D, D, dtype=torch.float64, device=dev), 0

    def add(self, c, mean, cov, n):
        D, r = self.D, min(self.rank_of(n), self.D - 1)
        S = cov.float()
        lam, U = torch.linalg.eigh(S.double())                                   # đúng các phép của CovModel (lowrank)
        lam, U = lam[-r:].clamp_min(0), U[:, -r:]
        self.A[c] = (U * lam.sqrt()).float()
        self.s[c] = ((S.diagonal().sum().double() - lam.sum()) / (D - r)).clamp_min(FLOOR).sqrt().float()
        self.mean[c], self.n[c] = mean, n
        self.sum += n * cov.double()
        self.N += n

    def Sw(self):
        return self.sum / self.N

    def ranks(self):
        return [int(self.A[c].shape[1]) for c in sorted(self.A)]

    def mib(self):
        C, D = len(self.A), self.D
        return (C * D + sum(D * r + r + 1 for r in self.ranks()) + D * D) * 4 / 2 ** 20


def lowrank_of(st, n_cls, rank_of):
    mean, cov, cnt = st
    L = LowRank(mean[0].shape[0], mean[0].device, rank_of)
    for c in range(n_cls):                                                       # theo thứ tự lớp = thứ tự task
        L.add(c, mean[c], cov[c], cnt[c])
    return L


def full_mib(n_cls, D):
    return (n_cls * (D + D * D) + D * D) * 4 / 2 ** 20


# ---------------------------------------------------------------- QDA
@torch.no_grad()
def lowrank_scorer(L, shrink=SHRINK):
    """Trả (hàm F -> log mật độ [N, C] bỏ hằng số, log det Σ'_c theo lớp). Cùng quy ước với O.gauss_scorer: -1/2 q - 1/2 log det."""
    g, V = torch.linalg.eigh(L.Sw())
    cls = sorted(L.A)
    P_ = []
    for c in cls:
        d = 1.0 / (shrink * g + (1 - shrink) * L.s[c].double() ** 2)               # B_c^-1 trong cơ sở V
        At = (1 - shrink) ** 0.5 * (V.t() @ L.A[c].double())                     # [D, r]
        M = torch.eye(At.shape[1], dtype=At.dtype, device=At.device) + At.t() @ (d[:, None] * At)
        ld = -d.log().sum() + torch.linalg.slogdet(M)[1]
        P_.append((V.t() @ L.mean[c].double(), d, At, torch.linalg.inv(M), ld))

    def score(Fx):
        xV, out = Fx.double() @ V, []
        for mV, d, At, Mi, ld in P_:
            u = xV - mV
            w = (u * d) @ At
            out.append(-0.5 * ((u * u * d).sum(1) - ((w @ Mi) * w).sum(1)) - 0.5 * ld)
        return torch.stack(out, 1).float()
    return score, torch.stack([p[4] for p in P_])


@torch.no_grad()
def dense_lowrank_score(L, c, Fx, shrink=SHRINK):
    """Bản dựng thẳng Σ'_c 768×768, chỉ để kiểm Woodbury."""
    S = (1 - shrink) * (L.A[c].double() @ L.A[c].double().t() + L.s[c].double() ** 2 * torch.eye(L.D, dtype=torch.float64, device=Fx.device)) + shrink * L.Sw()
    Lc = torch.linalg.cholesky(S)
    z = torch.linalg.solve_triangular(Lc, (Fx.double() - L.mean[c].double()).t(), upper=False)
    return -0.5 * (z ** 2).sum(0) - Lc.diagonal().log().sum()


@torch.no_grad()
def full_logdet(st, shrink=SHRINK):
    mean, cov, cnt = st
    C = len(mean)
    Sw = sum(cnt[c] * cov[c].double() for c in range(C)) / sum(cnt[c] for c in range(C))
    return torch.stack([2 * torch.linalg.cholesky((1 - shrink) * cov[c].double() + shrink * Sw).diagonal().log().sum() for c in range(C)])


# ---------------------------------------------------------------- FeCAM (mã gốc cho ViT: CLS chuẩn hoá L2, không Tukey)
@torch.no_grad()
def fecam_scorer(Fx, y, n_cls, a1, a2):
    Fn = F.normalize(Fx.double(), dim=1)
    D = Fn.shape[1]
    off = ~torch.eye(D, dtype=torch.bool, device=Fx.device)
    mus, Ps = [], []
    for c in range(n_cls):
        X = Fn[y == c]
        S = torch.cov(X.t())                                                     # không chệch (N-1), như np.cov
        v1 = S.diagonal().mean()
        o = S[off]
        o = o[o != 0]
        v2 = o.mean() if len(o) else torch.zeros((), dtype=S.dtype, device=S.device)
        S = S + a1 * v1 * torch.eye(D, dtype=S.dtype, device=S.device) + a2 * v2 * off.to(S.dtype)
        sd = S.diagonal().clamp_min(1e-12).sqrt()
        S = S / torch.outer(sd, sd)
        mus.append(X.mean(0))
        Ps.append(torch.linalg.pinv(S))

    def score(Q):
        Qn = F.normalize(Q.double(), dim=1)
        return torch.stack([-(((Qn - m) @ Pc) * (Qn - m)).sum(1) for m, Pc in zip(mus, Ps)], 1).float()
    return score


# ---------------------------------------------------------------- head CA tuần tự (như O.build_ca_head, thêm kiểu hạng thấp)
def ca_variant(kind):
    return {"method": "ca", "kind": "full", "shrink": SHRINK} if kind == "full" else \
        {"method": "ca", "kind": "lowrank", "rank": RANK, "shrink": SHRINK, "shrink_to": "shared"}


def build_head(st, cks, n_cls, D, seed, hp, dev, kind):
    from head_sweep import make_model
    from models.ca_variants import align_head_sampler
    mean, cov, cnt = st
    ca_lr, ca_ep, n_per = hp
    W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    for t, ck in enumerate(cks):
        hi = ck["hi"]
        head = nn.Linear(D, n_cls).to(dev)
        with torch.no_grad():
            head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
        torch.manual_seed(seed * 1000 + t)
        if t > 0:
            align_head_sampler(head, make_model(ca_variant(kind), mean, cov, cnt, hi).sample, hi, dev, ca_lr, ca_ep, n_per)
        with torch.no_grad():
            W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
    return W, b


def refit_cks(cks, Fx, y, head_hp, seed, dev):
    """Hàng head lớp mới học lại chỉ từ (Fx, y) (= 80% ảnh train), như patch_probe."""
    out = []
    for ck in cks:
        lo, hi = ck["lo"], ck["hi"]
        m = (y >= lo) & (y < hi)
        W, b = P.fit_rows(Fx[m], y[m] - lo, hi - lo, head_hp, seed * 1000 + lo)
        out.append({"lo": lo, "hi": hi, "head_pre_W": W.cpu(), "head_pre_b": b.cpu()})
    return out


# ---------------------------------------------------------------- chung cho phần giữ lại và test
class Data:
    def __init__(self, cache, device):
        self.dev = dev = torch.device(device)
        C = torch.load(cache, map_location="cpu")
        self.m = m = C["meta"]
        self.ds, self.seed, self.n_cls, self.hp, self.cks = m["dataset"], m["seed"], m["n_cls"], list(m["hp"]), C["cks"]
        self.Ftr, self.ytr, self.Fte, self.yte = (C[k].to(dev) for k in ("Ftr", "ytr", "Fte", "yte"))
        self.hold = torch.from_numpy(E.holdout_mask(C["ytr"].numpy(), np.asarray(m["class_order"]))).to(dev)
        self.D = self.Ftr.shape[1]


def components(X, Fx, y, cks):
    """Mọi thứ dựng từ (Fx, y): hai head, các nguồn điểm, thống kê. cks: khởi tạo hàng head."""
    st = stats(Fx, y, X.n_cls)
    L4 = lowrank_of(st, X.n_cls, lambda n: RANK)
    L64 = lowrank_of(st, X.n_cls, lambda n: min(RANK_DESC, n - 1))
    with torch.enable_grad():
        heads = {k: build_head(st, cks, X.n_cls, X.D, X.seed, X.hp, X.dev, k) for k in ("full", "lowrank")}
    src = {"qda_full": O.gauss_scorer(*st, SHRINK), "qda_lr4": lowrank_scorer(L4)[0], "qda_lr64": lowrank_scorer(L64)[0]}
    return st, L4, L64, heads, src


def acc(p, y):
    return round(100 * float((p == y).double().mean()), 2)


def fused_preds(S, z, betas):
    return {b: P.fuse(S, z, b) for b in betas}


# ---------------------------------------------------------------- 1. chọn trên phần giữ lại, chấm test một lần
@torch.no_grad()
def run(a):
    t0, X = time.time(), Data(a.cache, a.device)
    if a.ca_epochs:
        X.hp[1] = a.ca_epochs
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"result_{stem(X.ds)}.json")
    if os.path.exists(path):
        say(f"[run] {stem(X.ds)} đã có kết quả, không chấm lại")
        return
    assert X.seed == SEED or a.allow_mismatch, f"tiền đăng ký chỉ cho seed {SEED}"
    J = {"meta": X.m, "rule": {"max_loss_vs_ceiling": MAX_LOSS, "min_gain_vs_ca_full07": MIN_GAIN, "betas": BETAS, "fecam_alphas": FECAM_ALPHAS}}
    if X.ds == "vtab":                                                            # VTAB: phải qua kiểm tổng luồng có cổng trước
        gp = os.path.join(a.out, f"gate_{stem(X.ds)}.json")
        G = jload(gp) if os.path.exists(gp) else None
        if not (G and G["ok"]) and not a.allow_mismatch:
            jdump(dict(J, stopped="VTAB chưa qua kiểm tổng luồng có cổng"), path.replace("result_", "stopped_"))
            raise SystemExit("[DỪNG] VTAB: chưa qua kiểm tổng luồng có cổng (gate_vtab_seed1993.json)")

    # ---- phần giữ lại: head học lại và thống kê chỉ từ 80%
    H = X.hold
    Fx, yx, Fh, yh = X.Ftr[~H], X.ytr[~H], X.Ftr[H], X.ytr[H]
    _, _, _, heads, src = components(X, Fx, yx, refit_cks(X.cks, Fx, yx, X.m["head_hp"], X.seed, X.dev))
    J["holdout"] = {"n": int(H.sum()), "beta": {}, "acc": {}}
    for arm, (h, s) in FUSED.items():
        S, z = O.linear_scores(Fh, *heads[h]), P.standard(src[s](Fh))
        A = {b: acc(p, yh) for b, p in fused_preds(S, z, BETAS).items()}
        best = max(BETAS, key=lambda b: (A[b], -b))                              # hoà thì lấy β nhỏ hơn
        J["holdout"]["beta"][arm], J["holdout"]["acc"][arm] = best, A
        say(f"[{stem(X.ds)}] giữ lại {arm:<8} β={best} | " + " ".join(f"{b}:{v:.2f}" for b, v in A.items()))
    FA = {}
    for a1, a2 in FECAM_ALPHAS:
        FA[f"{a1},{a2}"] = acc(fecam_scorer(Fx, yx, X.n_cls, a1, a2)(Fh).argmax(1), yh)
    fk = max(FA, key=lambda k: (FA[k], -list(FA).index(k)))
    J["holdout"]["fecam"], J["holdout"]["fecam_alpha"] = FA, [float(v) for v in fk.split(",")]
    say(f"[{stem(X.ds)}] giữ lại FeCAM {FA} -> chọn {fk}")

    # ---- test: thống kê và head từ toàn bộ ảnh train, khởi tạo hàng head như lúc train (deployed)
    st, L4, L64, heads, src = components(X, X.Ftr, X.ytr, X.cks)
    y, Q = X.yte, X.Fte
    S = {k: O.linear_scores(Q, *v) for k, v in heads.items()}
    Zs = {k: P.standard(f(Q)) for k, f in src.items()}
    pred = {"ca_full07": S["full"].argmax(1), "ca_lr4": S["lowrank"].argmax(1)}
    for arm, (h, s) in FUSED.items():
        pred[arm] = P.fuse(S[h], Zs[s], J["holdout"]["beta"][arm])
    pred["fecam"] = fecam_scorer(X.Ftr, X.ytr, X.n_cls, *J["holdout"]["fecam_alpha"])(Q).argmax(1)
    pred["qda_lr4"] = Zs["qda_lr4"].argmax(1)
    pred["lda0.3"] = P.lda(X.Ftr, X.ytr, Q, X.n_cls, LDA_SHR).argmax(1)
    J["A_last"] = {k: acc(v, y) for k, v in pred.items()}

    # ---- kiểm tổng (bốn bộ có mốc): lệch thì dừng dataset này
    checks = []
    if X.ds in EXPECT_CA:
        b_old, exp = EXPECT_CEIL[X.ds]
        checks += [{"name": "CA co 0.7 trên A_1", "expected": EXPECT_CA[X.ds], "got": J["A_last"]["ca_full07"]},
                   {"name": f"trần ở β cũ = {b_old}", "expected": exp, "got": acc(P.fuse(S["full"], Zs["qda_full"], b_old), y)}]
    else:                                                                         # VTAB: CA co 0.7 trên A_1 phải khớp a1_only (cùng thủ tục)
        G = jload(os.path.join(a.out, f"gate_{stem(X.ds)}.json")) if os.path.exists(os.path.join(a.out, f"gate_{stem(X.ds)}.json")) else {}
        if G.get("a1"):
            checks.append({"name": "CA co 0.7 trên A_1 so với a1_only", "expected": G["a1"]["a1"], "got": J["A_last"]["ca_full07"]})
    for c in checks:
        c["ok"] = abs(c["got"] - c["expected"]) <= TOL + 1e-9
        say(f"[check] {stem(X.ds)} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}")
    # Σ_w cộng dồn so với pooled_cov; Woodbury so với dựng thẳng (vài lớp, 256 ảnh)
    from models.closed_form import pooled_cov
    Sw_ref = pooled_cov(st[1], st[2], range(X.n_cls)).double()
    rel_sw = float((L4.Sw() - Sw_ref).norm() / Sw_ref.norm())
    f4, _ = lowrank_scorer(L4)
    q = Q[:256]
    s4 = f4(q).double()
    rel_wb = max(float(((s4[:, c] - dense_lowrank_score(L4, c, q)).abs() / dense_lowrank_score(L4, c, q).abs().clamp_min(1.0)).max()) for c in (0, X.n_cls // 2, X.n_cls - 1))
    checks += [{"name": "Σ_w cộng dồn so với pooled_cov (sai lệch tương đối)", "expected": 0.0, "got": rel_sw, "ok": rel_sw < 1e-5},
               {"name": "Woodbury so với dựng thẳng (sai lệch tương đối, fp32 đầu ra)", "expected": 0.0, "got": rel_wb, "ok": rel_wb < 1e-4}]
    J["checks"] = checks
    if not all(c["ok"] for c in checks) and not a.allow_mismatch:
        jdump(dict(J, stopped="kiểm tổng lệch"), path.replace("result_", "stopped_"))
        raise SystemExit(f"[DỪNG] {stem(X.ds)}: kiểm tổng lệch")

    # ---- so sánh ghép cặp theo ảnh
    ok = {k: (v == y).double().cpu().numpy() for k, v in pred.items()}
    J["paired"] = {f"{k}-{r}": O.boot(ok[k] - ok[r], 95) for k, r in (("method", "ca_full07"), ("method", "ceiling"), ("ceiling", "ca_full07"),
                                                                     ("ca_lr4", "ca_full07"), ("method", "ca_lr4"), ("lr64", "method"), ("method", "fecam"))}
    # ---- mô tả: bộ nhớ, hạng thật, log det
    C, D = X.n_cls, X.D
    ld_lr, ld_full = lowrank_scorer(L4)[1], full_logdet(st)
    dl = (ld_lr - ld_full).cpu().numpy()
    r64 = np.asarray(L64.ranks())
    J["memory_mib"] = {"full (CA + trần, lúc học và lúc suy luận)": round(full_mib(C, D), 2), "lowrank r=4 (CA + QDA, lúc học và lúc suy luận)": round(L4.mib(), 2),
                       "lr64 (mô tả: QDA r=64 + head r=4)": round(L64.mib() + L4.mib() - (C * D + D * D) * 4 / 2 ** 20, 2), "fecam": round(C * (D + D * D) * 4 / 2 ** 20, 2)}
    J["rank64"] = {"min": int(r64.min()), "median": float(np.median(r64)), "max": int(r64.max()), "frac_below_64": round(float((r64 < RANK_DESC).mean()), 3),
                   "n_c": {"min": int(min(L64.n.values())), "median": float(np.median(list(L64.n.values()))), "max": int(max(L64.n.values()))}}
    J["logdet_lr4_minus_full"] = {"median": float(np.median(dl)), "p10": float(np.percentile(dl, 10)), "p90": float(np.percentile(dl, 90)),
                                  "median_abs_full": float(np.median(np.abs(ld_full.cpu().numpy())))}
    J["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.join(a.out, f"pred_{stem(X.ds)}.npz"), y=y.cpu().numpy().astype(np.int16), orig_class=np.asarray(X.m["class_order"])[y.cpu().numpy()],
                        **{f"pred|{k}": v.cpu().numpy().astype(np.int16) for k, v in pred.items()})
    jdump(J, path)
    say(f"[run] {stem(X.ds)}: " + " ".join(f"{k} {v:.2f}" for k, v in J["A_last"].items()) + f" | {J['seconds']:.0f}s")


# ---------------------------------------------------------------- VTAB: kiểm tổng luồng có cổng + chỉ A_1 so với có cổng
def gatecheck(a):
    sw = {r["variant"]: r["gate-select"]["A_last"] for r in jload(a.sweep)["records"]}
    G = {"checks": [], "a1": None}
    for k, e in GATE_EXPECT.items():
        got = sw.get(k)
        G["checks"].append({"name": f"{k}, luồng có cổng", "expected": e, "got": got, "ok": got is not None and abs(got - e) <= GATE_TOL + 1e-9})
    if a.a1 and os.path.exists(a.a1):
        r = jload(a.a1)["records"]["ca_full_shr0.7"]
        G["a1"] = {"gate": r["gate-select"]["A_last"], "a1": r["a1"]["A_last"], "a1_minus_gate": r["a1_minus_gate"], "se": r["a1_minus_gate_se"]}
    G["ok"] = all(c["ok"] for c in G["checks"])
    for c in G["checks"]:
        say(f"[check] vtab {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}")
    if G["a1"]:
        say(f"[vtab] chỉ A_1 {G['a1']['a1']} so với có cổng {G['a1']['gate']}: {G['a1']['a1_minus_gate']:+.2f} ± {G['a1']['se']:.2f}")
    os.makedirs(a.out, exist_ok=True)
    jdump(G, os.path.join(a.out, f"gate_{stem('vtab')}.json"))
    if not G["ok"]:
        raise SystemExit("[DỪNG] VTAB: kiểm tổng luồng có cổng lệch")


# ---------------------------------------------------------------- 2. tổng hợp và kết luận theo quy tắc
def summarize(a):
    R = {d: jload(p) for d in DATASETS if os.path.exists(p := os.path.join(a.out, f"result_{stem(d)}.json"))}
    stopped = {d: jload(p).get("stopped") for d in DATASETS if d not in R and os.path.exists(p := os.path.join(a.out, f"stopped_{stem(d)}.json"))}
    G = jload(p) if os.path.exists(p := os.path.join(a.out, f"gate_{stem('vtab')}.json")) else None
    tab = lambda h: ["| " + " | ".join(h) + " |", "|---" * len(h) + "|"]
    ci = lambda x: f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    cols = [d for d in DATASETS if d in R]
    L = ["# CA và ghép QDA dùng chung thống kê hạng thấp: kết quả", "", f"Seed {SEED}, luồng chỉ A_1, A_last %. Tiền đăng ký: `2026-12-22_prereg_ca_qda_lowrank.md`.", ""]
    if stopped:
        L += ["**Dừng:** " + "; ".join(f"{NAMES[d]}: {m}" for d, m in stopped.items()), ""]
    L += ["## Kiểm tổng", ""] + tab(["dataset", "kiểm", "cần", "được", ""])
    for d in cols:
        L += [f"| {NAMES[d]} | {c['name']} | {c['expected']:.4g} | {c['got']:.4g} | {'khớp' if c['ok'] else '**LỆCH**'} |" for c in R[d]["checks"]]
    if G:
        L += [f"| VTAB | {c['name']} | {c['expected']} | {c['got']} | {'khớp' if c['ok'] else '**LỆCH**'} |" for c in G["checks"]]
    names = {"ca_full07": "CA co 0.7 (mốc)", "ceiling": "CA co 0.7 + ghép QDA đầy đủ (trần)", "ca_lr4": "CA hạng thấp r=4 (mốc gọn)",
             "method": "**CA r=4 + ghép QDA r=4, cùng thống kê (phương pháp)**", "fecam": "FeCAM", "lr64": "mô tả: head r=4 + ghép QDA r=64",
             "qda_lr4": "mô tả: QDA r=4 một mình", "lda0.3": "mô tả: LDA co 0.3"}
    L += ["", "## A_last", ""] + tab(["nhánh", *(NAMES[d] for d in cols)])
    L += [f"| {t} | " + " | ".join(f"{R[d]['A_last'][k]:.2f}" for d in cols) + " |" for k, t in names.items()]
    L += ["", "## Hiệu ghép cặp [95%, lấy mẫu lại theo ảnh test]", ""] + tab(["hiệu", *(NAMES[d] for d in cols)])
    L += [f"| {k} | " + " | ".join(ci(R[d]["paired"][k]) for d in cols) + " |" for k in next(iter(R.values()))["paired"]] if R else []
    L += ["", "## β chọn trên phần giữ lại; FeCAM (α1, α2)", ""] + tab(["", *(NAMES[d] for d in cols)])
    L += [f"| β {k} | " + " | ".join(str(R[d]["holdout"]["beta"][k]) for d in cols) + " |" for k in FUSED]
    L += ["| FeCAM α | " + " | ".join(str(R[d]["holdout"]["fecam_alpha"]) for d in cols) + " |"]
    L += ["", "## Bộ nhớ thống kê (MiB, fp32)", ""] + tab(["", *(NAMES[d] for d in cols)])
    L += [f"| {k} | " + " | ".join(f"{R[d]['memory_mib'][k]:.2f}" for d in cols) + " |" for k in next(iter(R.values()))["memory_mib"]] if R else []
    L += ["", "## Mô tả: hạng thật khi r = 64; log det r=4 − đầy đủ", ""] + tab(["", *(NAMES[d] for d in cols)])
    if R:
        L += ["| hạng thật min / trung vị / max | " + " | ".join(f"{R[d]['rank64']['min']} / {R[d]['rank64']['median']:.0f} / {R[d]['rank64']['max']}" for d in cols) + " |",
              "| tỉ lệ lớp có hạng < 64 | " + " | ".join(f"{R[d]['rank64']['frac_below_64']:.2f}" for d in cols) + " |",
              "| ảnh/lớp min / trung vị / max | " + " | ".join(f"{R[d]['rank64']['n_c']['min']} / {R[d]['rank64']['n_c']['median']:.0f} / {R[d]['rank64']['n_c']['max']}" for d in cols) + " |",
              "| log det r=4 − đầy đủ: trung vị [p10, p90] | " + " | ".join(f"{R[d]['logdet_lr4_minus_full']['median']:+.1f} [{R[d]['logdet_lr4_minus_full']['p10']:+.1f}, {R[d]['logdet_lr4_minus_full']['p90']:+.1f}]" for d in cols) + " |"]
    if G and G.get("a1"):
        L += ["", f"VTAB, cùng head CA co 0.7: chỉ A_1 {G['a1']['a1']:.2f}, có cổng {G['a1']['gate']:.2f}, hiệu {G['a1']['a1_minus_gate']:+.2f} ± {G['a1']['se']:.2f} (sai số chuẩn theo ảnh)."]

    # ---- quy tắc
    V, verdict = [], {"per_dataset": {}}
    for d in PRIMARY:
        if d not in R:
            continue
        A = R[d]["A_last"]
        v = {"method_minus_ceiling": round(A["method"] - A["ceiling"], 2), "method_minus_ca_full07": round(A["method"] - A["ca_full07"], 2)}
        v["ok"] = v["method_minus_ceiling"] >= -MAX_LOSS - 1e-9 and v["method_minus_ca_full07"] >= MIN_GAIN - 1e-9
        verdict["per_dataset"][d] = v
    if all(d in verdict["per_dataset"] for d in PRIMARY):
        verdict["pass"] = all(verdict["per_dataset"][d]["ok"] for d in PRIMARY)
        V.append(f"- **{'ĐẠT' if verdict['pass'] else 'KHÔNG ĐẠT'}**: " + "; ".join(
            f"{NAMES[d]} phương pháp − trần {v['method_minus_ceiling']:+.2f} (cần ≥ −{MAX_LOSS}), − CA co 0.7 {v['method_minus_ca_full07']:+.2f} (cần ≥ +{MIN_GAIN})"
            for d, v in verdict["per_dataset"].items()) + ".")
        V.append("- " + ("Chạy seed 1994/1995." if verdict["pass"] else "Bài dùng bản QDA đầy đủ, ghi rõ bộ nhớ; không dò thêm r. Nhánh r=64 chỉ để giải thích."))
    else:
        verdict["pass"] = None
        V.append(f"- **Chưa kết luận**: thiếu {', '.join(NAMES[d] for d in PRIMARY if d not in verdict['per_dataset'])}.")
    if "vtab" in R:
        g = R["vtab"]["A_last"]["method"] - R["vtab"]["A_last"]["ca_full07"]
        verdict["vtab_method_minus_ca_full07"], verdict["vtab_limit"] = round(g, 2), bool(g < -VTAB_TOL - 1e-9)
        V.append(f"- VTAB: phương pháp − CA co 0.7 = {g:+.2f}" + (f" (kém quá {VTAB_TOL}: ghi là giới hạn)." if g < -VTAB_TOL - 1e-9 else "."))
    text = "\n".join(L + ["", "## Kết luận theo quy tắc ghi trước", ""] + V) + "\n"
    open(os.path.join(a.out, "summary_ca_qda_lowrank.md"), "w", encoding="utf-8").write(text)
    jdump(verdict, os.path.join(a.out, "verdict_ca_qda_lowrank.json"))
    say(text)
    return verdict


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "gatecheck", "run", "summarize"])
    ap.add_argument("--run_dir")
    ap.add_argument("--cache")
    ap.add_argument("--sweep")
    ap.add_argument("--a1")
    ap.add_argument("--out", default="results/CQL")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ca_epochs", type=int, default=None, help="chỉ để chạy thử")
    ap.add_argument("--allow_mismatch", action="store_true", help="chỉ để chạy thử")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    A = parse()
    {"extract": extract_run, "gatecheck": gatecheck, "run": run, "summarize": summarize}[A.step](A)
