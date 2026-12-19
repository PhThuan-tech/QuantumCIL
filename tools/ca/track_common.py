"""Phần chung của ba nhánh A (mức co chọn bỏ-một-ảnh), B (head dạng đóng trên f(x;A_1)), C (loss kéo covariance).

Quy tắc chốt trước khi chạy:
  * siêu tham số của PHƯƠNG ÁN chỉ chọn từ ảnh train (bỏ-một-ảnh hoặc 5-fold); test chỉ chấm cấu hình đã chọn;
  * mốc so sánh mỗi dataset = tốt hơn trong {LDA (mức co tốt nhất), co cố định 0.7 về cov chung}, cùng không gian đặc trưng.
    Hai mốc này được chọn/đã biết theo test nên mốc cao hơn mức công bằng, tức bất lợi cho phương án;
  * ĐẠT (mở seed): CUB (phương án - mốc) >= +0.3 và ImageNet-A >= 0 (A_last). Seed 1993 đạt mới chạy 1994, 1995;
  * KHÔNG THUA MỐC (chỉ để kết luận, không chặn seed): CIFAR-100 >= 0, ImageNet-R >= 0 (nhánh A, B).

    python tools/ca/track_common.py report <thư mục kết quả> <A|B|C>
"""
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

from head_sweep import JITTER, NU_GRID, select_nu, shrink_to_shared  # noqa: E402
from qkd_modes import Metrics, gate_fid, mix_features, routing_weights, task_ids  # noqa: E402
from runlog import parse_train_log  # noqa: E402
from eval_modes import extract, _git_commit  # noqa: E402
from models.ca_variants import CovModel, align_head_sampler  # noqa: E402
from models.closed_form import lda_head, pooled_cov  # noqa: E402

# cách chia đã dùng cho MỌI hàng được so (qkd, CA-OAS, A_1-only, quan_adapter chạy lại 19/12)
EXPECT = {"cub": {"init_cls": 20, "increment": 20, "n_tasks": 10, "n_train": 9430, "n_test": 2358},
          "imageneta": {"init_cls": 10, "increment": 10, "n_tasks": 20, "n_train": 5981, "n_test": 1519},
          "cifar224": {"init_cls": 10, "increment": 10, "n_tasks": 10, "n_train": 50000, "n_test": 10000},
          "imagenetr": {"init_cls": 20, "increment": 20, "n_tasks": 10, "n_train": 24000, "n_test": 6000}}
NEED = {"cub": 0.3, "imageneta": 0.0}          # quyết định việc chạy seed 1994/95
KEEP = {"cifar224": 0.0, "imagenetr": 0.0}     # ghi trước khi có số; chỉ để kết luận
NAMES = {"cub": "CUB", "imageneta": "ImageNet-A", "cifar224": "CIFAR-100", "imagenetr": "ImageNet-R"}
AUTHOR = {"cub": {1993: 88.72}, "imageneta": {1993: 54.44, 1994: 54.05, 1995: 54.05},   # quan_adapter, A_last
          "cifar224": {1993: 90.35}, "imagenetr": {1993: 75.38}}
A1_CA_FULL = {"cub": {1993: 89.57, 1994: 89.82, 1995: 89.61},                            # A_1-only đã đo (CA-Full)
              "imageneta": {1993: 53.65, 1994: 54.38, 1995: 51.68},
              "cifar224": {1993: 91.74, 1994: 91.84, 1995: 91.35},
              "imagenetr": {1993: 76.48, 1994: 76.65, 1995: 75.90}}
LOG_TOL = 1.0
LDA_SHRINKS = (0.0, 0.01, 0.05, 0.1, 0.3)
K_GRID = (16, 32, 64)
FOLDS = 5


def say(*a):
    print(*a, flush=True)


def stop(msg):
    raise SystemExit(f"[preflight] LỆCH, dừng: {msg}")


# ----------------------------------------------------------------------------- kiểm trước khi chạy + đặc trưng
class Run:
    """Một lần train cũ: config, snapshot, dữ liệu, mạng. Kiểm cách chia trước khi trích bất cứ gì."""

    def __init__(self, run_dir, device, workers=4, bs=128):
        from models.qkd import Learner
        from utils.data_manager import DataManager

        args = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
        seed = args["seed"][0] if isinstance(args["seed"], list) else int(args["seed"])
        ds = args["dataset"]
        if args.get("model_name") != "qkd" or ds not in EXPECT:
            stop(f"{run_dir}: model_name={args.get('model_name')} dataset={ds}")
        e = EXPECT[ds]
        for k in ("init_cls", "increment"):
            if args[k] != e[k]:
                stop(f"{ds}: {k}={args[k]}, các hàng so sánh dùng {e[k]}")
        paths = [os.path.join(run_dir, "checkpoints", f"task{t}.pt") for t in range(e["n_tasks"])]
        missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
        if missing:
            stop(f"{run_dir}: thiếu {missing}")
        dev = torch.device(device)
        args.update(seed=seed, device=[dev], save_dir=None, num_workers=workers)
        args.pop("checkpoint_path", None)
        args.setdefault("exp", "eval")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dm = DataManager(ds, args["shuffle"], seed, args["init_cls"], args["increment"], args)
        args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
        cls = np.arange(dm.nb_classes)
        n_tr = len(dm.get_dataset(cls, source="train", mode="test"))
        n_te = len(dm.get_dataset(cls, source="test", mode="test"))
        if (dm.nb_tasks, n_tr, n_te) != (e["n_tasks"], e["n_train"], e["n_test"]):
            stop(f"{ds}: task/train/test = {dm.nb_tasks}/{n_tr}/{n_te}, cần {e['n_tasks']}/{e['n_train']}/{e['n_test']}")
        self.run_dir, self.args, self.seed, self.ds, self.dev, self.workers, self.bs = run_dir, args, seed, ds, dev, workers, bs
        self.dm, self.n_cls, self.init, self.inc = dm, dm.nb_classes, args["init_cls"], args["increment"]
        self.cks = [torch.load(p, map_location="cpu") for p in paths]
        self.learner = Learner(args)
        self.net = self.learner._network.eval()
        self.hp = (args.get("ca_lr", 0.005), args.get("crct_epochs", 30), args["batch_size"] * 5)
        self.pre_W = torch.cat([c["head_pre_W"] for c in self.cks]).to(dev)
        self.pre_b = torch.cat([c["head_pre_b"] for c in self.cks]).to(dev)
        say(f"[preflight] {ds} seed{seed}: {e['n_tasks']} snapshot, train {n_tr}, test {n_te} -> khớp")

    def adapter(self, t):
        ad = self.net.new_adapter().to(self.dev)
        ad.load_state_dict(self.cks[t]["adapter"])
        return ad.eval()

    def feats(self, classes, source, adapter):
        ds = self.dm.get_dataset(classes, source=source, mode="test")
        return extract(self.net, ds, adapter, self.bs, self.workers, self.dev)


def class_stats(F, y, n_cls):
    """Đúng như head_sweep / Learner._collect_stats: cov không chệch + 1e-3·I."""
    eye = torch.eye(F.shape[1], device=F.device) * 1e-3
    mean, cov, cnt = {}, {}, {}
    for c in range(n_cls):
        fc = F[y == c]
        mean[c], cnt[c] = fc.mean(0), fc.shape[0]
        cov[c] = torch.cov(fc.T) + eye
    return mean, cov, cnt


def make_space(Ftr, ytr, stages, n_cls):
    mean, cov, cnt = class_stats(Ftr, ytr, n_cls)
    return dict(Ftr=Ftr, ytr=ytr, stages=stages, mean=mean, cov=cov, cnt=cnt)


def a1_space(run, adapter):
    """Một adapter cho mọi lớp, không định tuyến."""
    cls = np.arange(run.n_cls)
    Ftr, ytr = run.feats(cls, "train", adapter)
    Fte, yte = run.feats(cls, "test", adapter)
    stages = []
    for ck in run.cks:
        idx = (yte < ck["hi"]).nonzero(as_tuple=True)[0]
        stages.append((yte[idx], Fte[idx]))
    return make_space(Ftr, ytr, stages, run.n_cls)


def pipeline_space(run):
    """Pipeline hiện tại: thống kê lớp qua adapter của task chứa lớp; test qua adapter do cổng chọn."""
    adapters = [run.adapter(t) for t in range(len(run.cks))]
    Fte, fs, ys = [], [], []
    for ad in adapters:
        f, yte = run.feats(np.arange(run.n_cls), "test", ad)
        Fte.append(f)
    for t, ck in enumerate(run.cks):
        f, y = run.feats(np.arange(ck["lo"], ck["hi"]), "train", adapters[t])
        fs.append(f)
        ys.append(y)
    ident = run.net.quantum_identifier
    ytask = task_ids(yte.cpu(), run.init, run.inc).to(run.dev)
    assert run.args.get("quantum_input_adapter", True), "chỉ hỗ trợ quantum_input_adapter=true"
    stages = []
    for t, ck in enumerate(run.cks):
        ident.load_state_dict(ck["identifier"])
        idx = (yte < ck["hi"]).nonzero(as_tuple=True)[0]
        fid, sel_gate = gate_fid(ident, Fte[0][idx], t + 1)
        W, _ = routing_weights("gate-select", t + 1, ytask[idx], fid=fid, sel_gate=sel_gate)
        stages.append((yte[idx], mix_features(W, Fte, idx)))
    return make_space(torch.cat(fs), torch.cat(ys), stages, run.n_cls)


# ----------------------------------------------------------------------------- head
def _linear(W, b, hi, D, n_cls, dev):
    with torch.random.fork_rng(devices=[]):                      # khởi tạo không được làm lệch RNG đã đặt seed (khớp head_sweep)
        head = nn.Linear(D, n_cls).to(dev)
    with torch.no_grad():
        head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
    return head


class LDA:
    def __init__(self, sp, run, shrink=0.0):
        self.sp, self.run, self.shrink = sp, run, shrink

    def mib(self, hi, D):
        return (hi * D + D * D) * 4 / 2 ** 20

    def step(self, t, hi, W, b, f):
        head = _linear(W, b, hi, f.shape[1], self.run.n_cls, f.device)
        lda_head(head, self.sp["mean"], self.sp["cov"], self.sp["cnt"], hi, self.shrink)
        W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
        return (f @ W[:hi].t() + b[:hi]).argmax(-1)


class CA:
    """CA như pipeline (head tuyến tính train trên mẫu Gauss); cov_fn(t, hi) cho biết cov mỗi lớp dùng để sinh mẫu."""

    def __init__(self, sp, run, cov_fn=None, shrink=0.0, floats=None):
        self.sp, self.run, self.cov_fn, self.shrink, self.floats = sp, run, cov_fn, shrink, floats
        self._mib = None

    def mib(self, hi, D):
        return self._mib

    def step(self, t, hi, W, b, f):
        head = _linear(W, b, hi, f.shape[1], self.run.n_cls, f.device)
        cov = self.sp["cov"] if self.cov_fn is None else self.cov_fn(t, hi)
        m = CovModel(self.sp["mean"], cov, self.sp["cnt"], range(hi), "full", 0, self.shrink)
        self._mib = (self.floats(hi, f.shape[1]) if self.floats else m.numel()) * 4 / 2 ** 20
        ca_lr, ca_ep, n_per = self.run.hp
        with torch.enable_grad():
            align_head_sampler(head, m.sample, hi, f.device, ca_lr, ca_ep, n_per)
        W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
        return (f @ W[:hi].t() + b[:hi]).argmax(-1)


class QDA:
    """Phân biệt Gauss dạng đóng, tiên nghiệm đều: -1/2 (x-μ)ᵀΣ_c⁻¹(x-μ) - 1/2 log|Σ_c|."""

    def __init__(self, sp, cov_fn):
        self.sp, self.cov_fn = sp, cov_fn

    def mib(self, hi, D):
        return hi * (D + D * D) * 4 / 2 ** 20

    @torch.no_grad()
    def step(self, t, hi, W, b, f):
        cov = self.cov_fn(t, hi)
        x = f.double()
        score = torch.empty(x.shape[0], hi, dtype=torch.float64, device=x.device)
        for c in range(hi):
            L = torch.linalg.cholesky(cov[c].double())
            d = (x - self.sp["mean"][c].double()).t()
            score[:, c] = -0.5 * torch.linalg.solve_triangular(L, d, upper=False).pow(2).sum(0) - L.diagonal().log().sum()
        return score.argmax(-1)


class QuadHead(nn.Module):
    """logit_c = w_c·x + b_c - 1/2 Σ_k a_ck (u_k·x)²."""

    def __init__(self, P, W, b, A):
        super().__init__()
        self.register_buffer("P", P)
        self.weight, self.bias, self.A = nn.Parameter(W), nn.Parameter(b), nn.Parameter(A)

    def forward(self, x):
        p = x @ self.P
        return x @ self.weight.t() + self.bias - 0.5 * (p * p) @ self.A.t()


class Quad:
    """Head bậc hai cơ sở chung: Σ_c = Σ_w chỉ đổi phương sai trên K trục liên hợp theo Σ_w (thành phần chính chung).

    Trục lấy từ không gian con U0 (K_max thành phần chính của Σ_w task đầu) rồi chéo hoá lại theo Σ_w hiện tại, nên chỉ
    cần lưu ma trận B_c = U0ᵀ Σ_c U0 (K_max×K_max) mỗi lớp. trained=False: nghiệm đóng; True: train trên mẫu Gauss."""

    def __init__(self, sp, run, U0, K, nu_of_class, trained=False):
        self.sp, self.run, self.U0, self.K, self.nu, self.trained = sp, run, U0, K, nu_of_class, trained
        self.B = {c: U0.t() @ sp["cov"][c].double() @ U0 for c in sp["cov"]}

    def mib(self, hi, D):
        K0 = self.U0.shape[1]
        return (hi * D + D * D + D * K0 + hi * K0 * K0) * 4 / 2 ** 20

    def parts(self, hi):
        sp, K = self.sp, self.K
        Sw = pooled_cov(sp["cov"], sp["cnt"], range(hi)).double()
        UK = self.U0[:, :K]
        g, E = torch.linalg.eigh(UK.t() @ Sw @ UK)
        U = UK @ E                                                   # Uᵀ Σ_w U = diag(g)
        s = torch.stack([(E.t() @ self.B[c][:K, :K] @ E).diagonal() for c in range(hi)])
        n = torch.tensor([sp["cnt"][c] for c in range(hi)], dtype=torch.float64, device=g.device)[:, None]
        nu = torch.tensor([self.nu[c] for c in range(hi)], dtype=torch.float64, device=g.device)[:, None]
        lam = (nu * g + (n - 1) * s) / ((nu + n - 1) * g)            # tỉ lệ phương sai lớp / chung, co về 1
        a = 1.0 / lam - 1.0
        M = torch.stack([sp["mean"][c] for c in range(hi)]).double()
        L = torch.linalg.cholesky(Sw)
        Wl = torch.cholesky_solve(M.t(), L).t()
        bl = -0.5 * (Wl * M).sum(1)
        P = U / g.sqrt()                                             # Pᵀ Σ_w P = I
        return dict(Sw=Sw, L=L, M=M, Wl=Wl, bl=bl, P=P, m=M @ P, a=a, lam=lam)

    def closed(self, q, x):
        p = x @ q["P"]
        a, m = q["a"], q["m"]
        quad = (p * p) @ a.t() - 2.0 * p @ (a * m).t() + (a * m * m).sum(1)
        return x @ q["Wl"].t() + q["bl"] - 0.5 * quad - 0.5 * q["lam"].log().sum(1)

    def step(self, t, hi, W, b, f):
        q = self.parts(hi)
        if not self.trained:
            return self.closed(q, f.double()).argmax(-1)
        a, m = q["a"], q["m"]
        head = QuadHead(q["P"].float(),
                        (q["Wl"] + (a * m) @ q["P"].t()).float(),
                        (q["bl"] - 0.5 * (a * m * m).sum(1) - 0.5 * q["lam"].log().sum(1)).float(),
                        a.float().clone())
        Lw, P, M = q["L"].float(), q["P"].float(), q["M"].float()
        back = (q["Sw"] @ q["P"]).float()                            # Σ_w P
        gain = q["lam"].clamp_min(0).sqrt().float() - 1.0

        def sample(c, n):                                            # N(μ_c, Σ_c): giãn mẫu N(0, Σ_w) dọc K trục
            z = torch.randn(n, Lw.shape[0], device=Lw.device) @ Lw.t()
            return M[c] + z + ((z @ P) * gain[c]) @ back.t()

        ca_lr, ca_ep, n_per = self.run.hp
        with torch.enable_grad():
            align_head_sampler(head, sample, hi, f.device, ca_lr, ca_ep, n_per)
        with torch.no_grad():
            return head(f).argmax(-1)


# ----------------------------------------------------------------------------- Bures
def sym_sqrt(S):
    """(S^{1/2}, S^{-1/2}) của ma trận đối xứng xác định dương."""
    g, E = torch.linalg.eigh(S)
    g = g.clamp_min(1e-12)
    return (E * g.sqrt()) @ E.t(), (E / g.sqrt()) @ E.t()


def bures_factor(F, R, Rinv):
    """C = F Fᵀ. Trả (B, σ) với T = B diag(σ) Bᵀ là ánh xạ vận chuyển tối ưu từ N(0, Σ_w) sang N(0, C)."""
    _, sig, Vh = torch.linalg.svd(F.t() @ R, full_matrices=False)
    return Rinv @ Vh.t(), sig


def bures_cov(s, B, sig, Sw):
    """Điểm s trên đường trắc địa Bures-Wasserstein: s=0 -> Σ_w, s=1 -> C_c (cộng s·1e-3·I để luôn khả nghịch)."""
    I = torch.eye(Sw.shape[0], dtype=Sw.dtype, device=Sw.device)
    M = (1 - s) * I + (s * B * sig) @ B.t()
    S = M @ Sw @ M + s * JITTER * I
    return (S + S.t()) / 2


class BuresCov:
    """cov_fn cho QDA / CA: trọng số lớp s_c = (n_c-1)/(ν+n_c-1), cùng lịch với co tuyến tính, chỉ khác đường đi."""

    def __init__(self, sp, nu_of_class):
        self.sp, self.nu, self.F, self.cache = sp, nu_of_class, {}, (None, None)

    def factor(self, c):
        if c not in self.F:                                          # C_c = F Fᵀ, chỉ từ thống kê đã lưu
            C = self.sp["cov"][c].double()
            C = C - JITTER * torch.eye(C.shape[0], dtype=C.dtype, device=C.device)
            g, E = torch.linalg.eigh(C)
            r = min(self.sp["cnt"][c] - 1, C.shape[0])
            self.F[c] = E[:, -r:] * g[-r:].clamp_min(0).sqrt()
        return self.F[c]

    def __call__(self, t, hi):
        if self.cache[0] != t:
            Sw = pooled_cov(self.sp["cov"], self.sp["cnt"], range(hi)).double()
            R, Rinv = sym_sqrt(Sw)
            out = {}
            for c in range(hi):
                n = self.sp["cnt"][c]
                B, sig = bures_factor(self.factor(c), R, Rinv)
                out[c] = bures_cov((n - 1) / (self.nu[c] + n - 1), B, sig, Sw).float()
            self.cache = (t, out)
        return self.cache[1]


# ----------------------------------------------------------------------------- chọn siêu tham số, chỉ từ train
def cv_folds(sp, lo, hi, seed, folds=FOLDS):
    """Sinh từng fold: (Σ_w không có ảnh bị giữ lại, [(lớp, X_tr đã trừ mean, mean_tr, X_giữ)])."""
    cov, cnt = sp["cov"], sp["cnt"]
    D = sp["Ftr"].shape[1]
    I = torch.eye(D, dtype=torch.float64, device=sp["Ftr"].device)
    P, N = 0, 0
    for c in range(hi):
        P, N = P + cnt[c] * (cov[c].double() - JITTER * I), N + cnt[c]
    g = torch.Generator().manual_seed(seed * 7 + lo)
    X, split = {}, {}
    for c in range(lo, hi):
        X[c] = sp["Ftr"][sp["ytr"] == c].double()
        perm = torch.randperm(len(X[c]), generator=g).to(X[c].device)
        k = min(folds, len(X[c]))
        split[c] = [perm[i::k] for i in range(k)]
    for f in range(folds):
        Pf, Nf, parts = P.clone(), N, []
        for c in range(lo, hi):
            if f >= len(split[c]):
                continue
            held = split[c][f]
            keep = torch.ones(len(X[c]), dtype=torch.bool, device=X[c].device)
            keep[held] = False
            Xtr = X[c][keep]
            mu = Xtr.mean(0)
            Dm = Xtr - mu
            n_tr = len(Xtr)
            Ctr = Dm.t() @ Dm / (n_tr - 1) if n_tr > 1 else torch.zeros_like(I)
            Pf += n_tr * Ctr - cnt[c] * (cov[c].double() - JITTER * I)
            Nf -= len(held)
            parts.append((c, Dm, mu, X[c][held]))
        yield Pf / Nf + JITTER * I, parts


@torch.no_grad()
def cv_quad(sp, lo, hi, seed, U0, Ks):
    """log-likelihood giữ lại của mô hình Quad cho từng (K, ν); phần LDA chung cho mọi (K, ν) nên bỏ."""
    score = {(K, nu): 0.0 for K in Ks for nu in NU_GRID}
    for Sw, parts in cv_folds(sp, lo, hi, seed):
        for K in Ks:
            UK = U0[:, :K]
            g, E = torch.linalg.eigh(UK.t() @ Sw @ UK)
            U = UK @ E
            for _, Dm, mu, Xh in parts:
                n = len(Dm)
                s = (Dm @ U).pow(2).sum(0) / (n - 1) + JITTER if n > 1 else torch.zeros_like(g)
                p2 = ((Xh - mu) @ U).pow(2).sum(0)
                for nu in NU_GRID:
                    lam = (nu * g + (n - 1) * s) / ((nu + n - 1) * g)
                    score[K, nu] += float(-0.5 * (((1 / lam - 1) * p2 / g).sum() + len(Xh) * lam.log().sum()))
    return score


@torch.no_grad()
def cv_bures(sp, lo, hi, seed):
    """log-likelihood giữ lại của QDA với Σ_c trên đường Bures, cho từng ν."""
    score = {nu: 0.0 for nu in NU_GRID}
    for Sw, parts in cv_folds(sp, lo, hi, seed):
        R, Rinv = sym_sqrt(Sw)
        for _, Dm, mu, Xh in parts:
            n = len(Dm)
            B, sig = bures_factor(Dm.t() / math.sqrt(max(n - 1, 1)), R, Rinv)
            for nu in NU_GRID:
                L = torch.linalg.cholesky(bures_cov((n - 1) / (nu + n - 1), B, sig, Sw))
                q = torch.linalg.solve_triangular(L, (Xh - mu).t(), upper=False).pow(2).sum()
                score[nu] += float(-0.5 * q - len(Xh) * L.diagonal().log().sum())
    return score


def nu_by_class(cks, nu_task):
    return {c: nu_task[t] for t, ck in enumerate(cks) for c in range(ck["lo"], ck["hi"])}


def select_rda(sp, run):
    nu_task = [select_nu(sp["Ftr"], sp["ytr"], sp["cov"], sp["cnt"], ck["lo"], ck["hi"]) for ck in run.cks]
    return nu_task, nu_by_class(run.cks, nu_task)


def rda_method(sp, run, nu_of_class):
    return CA(sp, run, lambda t, hi: shrink_to_shared(sp["cov"], sp["cnt"], nu_of_class, hi)[0])


def reference_methods(sp, run):
    """LDA các mức co + co cố định 0.7 (mốc), CA-Full (tham khảo)."""
    M = {f"lda_shr{l}": (LDA(sp, run, l), "ref") for l in LDA_SHRINKS}
    M["ca_full_shr0.7"] = (CA(sp, run, shrink=0.7), "ref")
    M["ca_full"] = (CA(sp, run), "info")
    return M


# ----------------------------------------------------------------------------- đánh giá tuần tự
def evaluate(method, sp, run):
    """Head theo từng giai đoạn như head_sweep: task đầu dùng head_pre, từ task 2 phương án dựng head."""
    W, b = run.pre_W.clone(), run.pre_b.clone()
    met = Metrics(run.init, run.inc)
    t0 = time.time()
    for t, ck in enumerate(run.cks):
        lo, hi = ck["lo"], ck["hi"]
        W[lo:hi], b[lo:hi] = run.pre_W[lo:hi], run.pre_b[lo:hi]
        y, f = sp["stages"][t]
        if t == 0:
            pred = (f @ W[:hi].t() + b[:hi]).argmax(-1)
        else:
            torch.manual_seed(run.seed * 1000 + t)
            pred = method.step(t, hi, W, b, f)
        met.add(pred.cpu().numpy(), y.cpu().numpy(), lo, 0.0)
    s = met.summary()
    D = sp["Ftr"].shape[1]
    return dict(A=s["A"], A_last=s["AB"], curve=s["top1_curve"], mib=round(method.mib(run.n_cls, D), 3),
                seconds=round(time.time() - t0, 1)), (pred == y).cpu().numpy()


def run_methods(methods, space_name, ref_space, sp, run, records, correct):
    for name, (method, role) in methods.items():
        rec, cor = evaluate(method, sp, run)
        key = f"{space_name}:{name}"
        rec.update(space=space_name, ref_space=ref_space, role=role, name=name)
        records[key], correct[key] = rec, cor
        say(f"[{key:<28}] A_last={rec['A_last']:6.2f} Ā={rec['A']:6.2f} {rec['mib']:9.2f} MiB {rec['seconds']}s ({role})")


def result_stem(out, track, ds, seed):
    return os.path.join(out, f"track{track}_{ds}_seed{seed}")


def save_result(out, track, run, records, correct, extra):
    os.makedirs(out, exist_ok=True)
    stem = result_stem(out, track, run.ds, run.seed)
    np.savez_compressed(stem + ".npz", **{k.replace(":", "|"): v for k, v in correct.items()})
    meta = {"track": track, "dataset": run.ds, "seed": run.seed, "run_dir": run.run_dir, "n_tasks": len(run.cks),
            "n_test": int(len(next(iter(correct.values())))), "commit": _git_commit(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    json.dump({"meta": meta, "records": records, "extra": extra}, open(stem + ".json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    say("[output]", stem + ".json")


# ----------------------------------------------------------------------------- thống kê ghép cặp
def mcnemar_p(b, c):
    """McNemar chính xác (nhị thức hai phía) trên số mẫu bất đồng."""
    n = b + c
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(min(b, c) + 1)]
    return min(1.0, 2.0 * sum(math.exp(v) for v in logs))


def paired(a, b, boot=10000, seed=0):
    """(Δ điểm %, cận dưới, cận trên 95% bootstrap ghép cặp, p McNemar)."""
    d = a.astype(np.float64) - b.astype(np.float64)
    rng = np.random.default_rng(seed)
    means = np.concatenate([d[rng.integers(0, len(d), (1000, len(d)))].mean(1) for _ in range(boot // 1000)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi, mcnemar_p(int((d > 0).sum()), int((d < 0).sum()))


# ----------------------------------------------------------------------------- báo cáo
def load(out, track):
    R = {}
    for f in sorted(glob.glob(os.path.join(out, f"track{track}_*_seed*.json"))):
        J = json.load(open(f, encoding="utf-8"))
        z = np.load(f[:-5] + ".npz")
        J["correct"] = {k.replace("|", ":"): z[k] for k in z.files}
        R.setdefault(J["meta"]["dataset"], {})[J["meta"]["seed"]] = J
    return R


def report(out, track):
    """Bảng + kết luận theo tiêu chí; ghi <out>/notes/reports/2026-12-19_track<X>.md và <out>/verdict_<X>.json."""
    R = load(out, track)
    assert R, f"Không có track{track}_*.json trong {out}"
    L = [f"# Nhánh {track}: kết quả", "",
         "Mốc = tốt hơn trong {LDA mức co tốt nhất, co cố định 0.7 về cov chung}, cùng không gian đặc trưng. Mốc được chọn "
         "theo test (bất lợi cho phương án). CI = bootstrap ghép cặp 95% trên ảnh test; p = McNemar.", ""]
    deltas = {}
    for ds, by_seed in sorted(R.items()):
        seeds = sorted(by_seed)
        keys = list(by_seed[seeds[0]]["records"])
        rec = lambda s, k: by_seed[s]["records"][k]
        mean = lambda k, f: float(np.mean([rec(s, k)[f] for s in seeds]))
        L += [f"## {ds} · seed {', '.join(map(str, seeds))} · test {by_seed[seeds[0]]['meta']['n_test']}", "",
              "| phương án | vai trò | A_last | Ā | MiB | mốc dùng | Δ so mốc [CI] (p), từng seed | Δ TB | Δ so quan_adapter |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k in keys:
            r = rec(seeds[0], k)
            refs = [j for j in keys if rec(seeds[0], j)["role"] == "ref" and rec(seeds[0], j)["space"] == r["ref_space"]]
            au = [rec(s, k)["A_last"] - AUTHOR[ds][s] for s in seeds if s in AUTHOR.get(ds, {})]
            au = f"{np.mean(au):+.2f} ({len(au)} seed)" if au else "-"
            row = f"| {k} | {r['role']} | {mean(k, 'A_last'):.2f} | {mean(k, 'A'):.2f} | {r['mib']:.2f} |"
            if r["role"] == "ref" or not refs:
                L.append(f"{row} - | - | - | {au} |")
                continue
            best = max(refs, key=lambda j: mean(j, "A_last"))
            cells, ds_ = [], []
            for s in seeds:
                d, lo, hi, p = paired(by_seed[s]["correct"][k], by_seed[s]["correct"][best])
                d = rec(s, k)["A_last"] - rec(s, best)["A_last"]
                cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] (p={p:.2g})")
                ds_.append(d)
            deltas.setdefault(k, {})[ds] = (float(np.mean(ds_)), len(seeds), r["role"])
            L.append(f"{row} {best} | {'; '.join(cells)} | {np.mean(ds_):+.2f} | {au} |")
        L.append("")
        pairs = by_seed[seeds[0]]["extra"].get("pairs", [])
        if pairs:
            L += ["So cặp (tách tác động):", ""]
            for x, y in pairs:
                cells = []
                for s in seeds:
                    _, lo, hi, p = paired(by_seed[s]["correct"][x], by_seed[s]["correct"][y])
                    cells.append(f"{rec(s, x)['A_last'] - rec(s, y)['A_last']:+.2f} [{lo:+.2f}, {hi:+.2f}] (p={p:.2g})")
                L.append(f"- {x} − {y}: {'; '.join(cells)}")
            L.append("")
        for s in seeds:
            for line in by_seed[s]["extra"].get("notes", []):
                L.append(f"- seed {s}: {line}")
        L.append("")
    verdict, keep = {}, {}
    cols = list(NEED) + [d for d in KEEP if d in R]
    extra = len(cols) > len(NEED)
    L += ["## Kết luận theo tiêu chí", "",
          "Mở seed: " + ", ".join(f"{NAMES.get(d, d)} ≥ {v:+.1f}" for d, v in NEED.items()) + "."
          + (" Không thua mốc (chỉ để kết luận): " + ", ".join(f"{NAMES[d]} ≥ {KEEP[d]:+.1f}" for d in cols if d in KEEP) + "." if extra else ""), "",
          "| phương án chính | " + " | ".join(NAMES.get(d, d) for d in cols) + " | số seed | mở seed |" + (" không thua mốc |" if extra else ""),
          "|" + "---|" * (len(cols) + 3 + extra)]
    for k, v in deltas.items():
        if not any(role == "primary" for _, _, role in v.values()):
            continue
        full = set(NEED) <= set(v)
        ok = full and all(v[d][0] >= NEED[d] - 1e-9 for d in NEED)
        n = min(x[1] for x in v.values())
        verdict[k] = bool(ok)
        cells = [f"{v[d][0]:+.2f}" if d in v else "⏳" for d in cols]
        row = f"| {k} | " + " | ".join(cells) + f" | {n} | {('ĐẠT' if ok else 'TRƯỢT') if full else 'CHƯA ĐỦ DATASET'} |"
        if extra:
            ks = [d for d in cols if d in KEEP]
            keep[k] = bool(all(d in v and v[d][0] >= KEEP[d] - 1e-9 for d in ks))
            row += f" {'ĐẠT' if keep[k] else 'TRƯỢT'} |"
        L.append(row)
    L += ["", "Vai trò: primary = xét tiêu chí; secondary / ablation / info = chỉ để hiểu, không dùng để kết luận; ref = mốc.",
          "Cỡ test nhỏ: 0.3 điểm trên CUB là khoảng 7 ảnh, và CI trên ImageNet-A thường rộng hơn ±0.5 điểm.", ""]
    md = "\n".join(L)
    path = os.path.join(out, "notes", "reports", f"2026-12-19_track{track}.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write(md)
    json.dump({"pass": verdict, "keep": keep, "run_more": any(verdict.values())},
              open(os.path.join(out, f"verdict_{track}.json"), "w", encoding="utf-8"), indent=1)
    return md


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    assert sys.argv[1] == "report", "dùng: track_common.py report <thư mục> <A|B|C>"
    sys.stdout.write(report(sys.argv[2], sys.argv[3]))
