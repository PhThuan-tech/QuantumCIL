"""Chuẩn bị giai đoạn mở rộng: khoảng dư khi biết đúng task (head co 0.7), từ chối theo độ tự tin của router,
lỗi của head nằm ở đâu, và chấm lại top-k có sửa được lỗi không. Chỉ suy luận trên snapshot cũ, KHÔNG train adapter.

    python tools/ca/error_rescoring.py extract   --run_dir <run> --cache <c.pt>      # cần GPU + dữ liệu
    python tools/ca/error_rescoring.py measure   --cache <c.pt> --out <kq>           # việc 1, 2 + phần ảnh train giữ lại của việc 4
    python tools/ca/error_rescoring.py decide    --out <kq>                          # chọn cấu hình CHỈ từ phần giữ lại -> decision.json
    python tools/ca/error_rescoring.py test      --cache <c.pt> --out <kq>           # chấm test MỘT lần, chỉ các ứng viên còn lại
    python tools/ca/error_rescoring.py summarize --out <kq>

Head chính `ca0.7`: CA với Sigma_c = 0.3 C_c + 0.7 Sigma_w (head tuyến tính train trên mẫu sinh; "ca_full_shr0.7" trong các bảng cũ).
Đối chiếu: `ca_saved` (head CA của pipeline lưu trong snapshot) và `gauss0.7` (cùng thống kê, dạng đóng bậc hai).

Phần giữ lại: 20% ảnh train mỗi lớp, chia cố định theo lớp gốc nên giống nhau ở mọi seed. Thống kê lớp, head và router dùng để chọn
được dựng lại từ 80% còn lại. Adapter và head_pre đã học trên TOÀN BỘ ảnh train của task, không sửa được nếu không train lại: phần
giữ lại không hoàn toàn mới với lớp của task đầu (đặc trưng f(x;A_1)), nên báo thêm số bỏ các lớp đó.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

import oracle_gain_location as O  # noqa: E402

# ---------------------------------------------------------------- quy tắc ghi TRƯỚC khi chạy
DATASETS = ("cifar224", "imagenetr", "imageneta", "cub")
SEEDS = (1993, 1994, 1995)
NAMES = {"cifar224": "CIFAR-100", "imagenetr": "ImageNet-R", "imageneta": "ImageNet-A", "cub": "CUB (mô tả)"}
HEADS = ("ca0.7", "ca_saved", "gauss0.7")
SHRINK = 0.7
HOLD = 0.20                 # phần ảnh train giữ lại mỗi lớp
OWN_EPS = 0.3               # việc 1: |adapter riêng - A_1| trong đúng task phải nhỏ hơn mức này, 4 dataset x 3 seed
REJECT_Q = 0.30             # việc 2: phân vị cố định của điểm router trên phần giữ lại của chính task đó
REJECT_GAIN = 0.3           # việc 2: hơn max(chỉ A_1, cổng hiện tại)
REJECT_DATASET = "cifar224"
PAIR_FRAC, PAIR_COVER = 0.05, 0.50          # việc 3: <= 5% cặp lớp phủ >= 50% lỗi thì mới dựng phân xử theo cặp
SURVIVE = 0.3               # việc 4: (sửa được - làm hỏng)/N trên phần giữ lại, trung bình 3 seed, phải LỚN HƠN mức này (điểm %)
KS = (2, 3, 4, 5)
LDA_SHRINK = 0.3            # (c): co Sigma_w về đẳng hướng, mức đã dùng cho mốc LDA
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
N_ANCHOR = 5                # như cổng hiện tại: tối đa 5 anchor
TOPN = 10
# A_last đã ghi của ca_full_shr0.7 (cổng, đúng task): reports/data/{RDA,OAS}_<ds>_seed<seed>.json
EXPECT = {("cifar224", 1993): (91.51, 92.72), ("cifar224", 1994): (91.34, 92.61), ("cifar224", 1995): (91.16, 92.21),
          ("imagenetr", 1993): (77.05, 78.07), ("imagenetr", 1994): (77.18, 78.38), ("imagenetr", 1995): (77.32, 78.63),
          ("imageneta", 1993): (57.27, 58.06), ("imageneta", 1994): (56.29, 57.27), ("imageneta", 1995): (55.50, 56.09),
          ("cub", 1993): (89.65, 90.50), ("cub", 1994): (89.57, 90.67), ("cub", 1995): (89.61, 90.71)}
TOL07, TOL_LOG = 0.15, 0.30
CAND = {"a": "phân xử theo cặp, Gauss co 0.7", "b": "QDA co 0.7", "c": "Mahalanobis, cov chung co 0.3",
        "d64": "fidelity, W của cổng (2^n_qubits tần số: 8 trong config hiện tại, KHÔNG phải 64)", "e64": "Fourier ngẫu nhiên, 64 tần số",
        "d1024": "fidelity, W ngẫu nhiên (1024 tần số)", "e1024": "Fourier ngẫu nhiên, 1024 tần số"}
CONTROL = {"d64": "e64", "d1024": "e1024"}


def say(*a):
    print(*a, flush=True)


def jdump(x, path):
    json.dump(x, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def jload(path):
    return json.load(open(path, encoding="utf-8"))


# ---------------------------------------------------------------- 0. đặc trưng (phần duy nhất cần ảnh và mạng)
def extract_run(a):
    from a1_only import CACHE_TOL
    from eval_modes import _git_commit, extract
    from models.qkd import Learner
    from qkd_modes import gate_fid
    from runlog import parse_train_log
    from utils.data_manager import DataManager

    t0, dev = time.time(), torch.device(a.device)
    args = jload(os.path.join(a.run_dir, "config.json"))
    seed = args["seed"][0] if isinstance(args["seed"], list) else int(args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None, num_workers=a.workers)          # save_dir=None: không ghi đè run cũ
    args.pop("checkpoint_path", None)
    args.setdefault("exp", "eval")
    assert args.get("quantum_input_adapter", True), "chỉ hỗ trợ quantum_input_adapter=true"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    T, n_cls = dm.nb_tasks, dm.nb_classes
    paths = [os.path.join(a.run_dir, "checkpoints", f"task{t}.pt") for t in range(T)]
    missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
    assert not missing, f"Thiếu snapshot {missing} trong {a.run_dir}"
    cks = [torch.load(p, map_location="cpu") for p in paths]
    net = Learner(args)._network.eval()
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())
    sets = [dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test") for ck in cks]

    def train_feats(adapter_of):
        out = [extract(net, ds, adapters[adapter_of(t)], a.bs, a.workers, dev) for t, ds in enumerate(sets)]
        return torch.cat([f for f, _ in out]), torch.cat([y for _, y in out])

    old = os.path.join(a.run_dir, "features_cache_sweep.pt")
    C = torch.load(old, map_location=dev) if os.path.exists(old) and not a.no_cache else {}
    F1, y1 = train_feats(lambda t: 0)
    if C:
        n0 = len(sets[0])
        same = "Ftr" in C and C["Ftr"].shape == F1.shape and torch.equal(C["ytr"], y1)
        if not same or float((C["Ftr"][:n0].mean(0) - F1[:n0].mean(0)).abs().max()) > CACHE_TOL:
            say("[cache] KHÔNG khớp đặc trưng trích mới: bỏ cache, trích lại")
            C = {}
    used = bool(C)
    if "Fte" not in C:
        ds, C["Fte"] = dm.get_dataset(np.arange(0, n_cls), source="test", mode="test"), []
        for ad in adapters:
            f, C["yte"] = extract(net, ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
    if "Ftr" not in C:
        C["Ftr"], C["ytr"] = train_feats(lambda t: t)
    ident = net.quantum_identifier
    ident.load_state_dict(cks[-1]["identifier"])
    fid, sel = gate_fid(ident, C["Fte"][0], T)
    log = os.path.join(a.run_dir, "train.log")
    ref = parse_train_log(log).get("curve") if os.path.exists(log) else None
    keep = ("lo", "hi", "head_pre_W", "head_pre_b", "head_post_W", "head_post_b")
    cpu = lambda x: x.detach().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
    torch.save({"meta": {"dataset": args["dataset"], "seed": seed, "init_cls": args["init_cls"], "increment": args["increment"], "n_cls": n_cls, "T": T,
                         "hp": [args.get("ca_lr", 0.005), args.get("crct_epochs", 30), args["batch_size"] * 5], "class_order": [int(c) for c in dm._class_order],
                         "log_gate": ref[-1] if ref else None, "run_dir": a.run_dir, "commit": _git_commit(), "used_feature_cache": used},
                "F1": cpu(F1), "Ftr": cpu(C["Ftr"]), "ytr": cpu(y1), "Fte": [cpu(f) for f in C["Fte"]], "yte": cpu(C["yte"]),
                "gate_fid": cpu(fid), "gate_sel": cpu(sel), "W_enc": cpu(ident.encoder.feature_proj.weight), "cks": [{k: ck[k] for k in keep} for ck in cks]}, a.cache)
    say(f"[extract] {args['dataset']} seed{seed}: test {len(C['yte'])} train {len(y1)} T={T} | cache cũ: {used} | {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- tiện ích chung
def ranks(y):
    """Thứ tự ảnh trong lớp (DataManager giữ nguyên thứ tự) -> cùng với lớp gốc là id ảnh ổn định qua seed."""
    y, r = np.asarray(y), np.zeros(len(y), dtype=np.int64)
    for c in np.unique(y):
        m = np.flatnonzero(y == c)
        r[m] = np.arange(len(m))
    return r


def holdout_mask(y, orig, frac=HOLD):
    """True = ảnh train giữ lại. Chia theo lớp GỐC với hạt giống cố định nên mọi seed có cùng phần giữ lại; lớp < 3 ảnh thì không giữ."""
    y, m = np.asarray(y), np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        n = max(1, int(round(frac * len(i)))) if len(i) >= 3 else 0
        m[i[np.random.default_rng([20261220, int(orig[c])]).permutation(len(i))[:n]]] = True
    return m


def ridge_fit(X, t, T, lam=1.0):
    """Cùng công thức route_rebuild.ridge_task nhưng trả trọng số: điểm ra là ước lượng tuyến tính của xác suất task."""
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)
    G = X.t() @ X
    G += lam * G.diagonal().mean() * torch.eye(G.shape[0], device=G.device) * 1e-3 + lam * torch.eye(G.shape[0], device=G.device)
    return torch.linalg.solve(G, X.t() @ torch.nn.functional.one_hot(t, T).float())


def ridge_scores(W, X):
    return torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1) @ W


def top10(S):
    v, i = S.topk(min(TOPN, S.shape[1]), 1)
    return i.cpu().numpy().astype(np.int16), v.cpu().numpy().astype(np.float32)


class Ctx:
    def __init__(self, cache, device):
        self.dev = dev = torch.device(device)
        C = torch.load(cache, map_location="cpu")
        m = self.m = C["meta"]
        self.ds, self.seed, self.n_cls, self.T, self.hp = m["dataset"], m["seed"], m["n_cls"], m["T"], m["hp"]
        self.F1, self.Ftr, self.ytr, self.yte = (C[k].to(dev) for k in ("F1", "Ftr", "ytr", "yte"))
        self.Fte = [f.to(dev) for f in C["Fte"]]
        self.gate_fid, self.gate_sel, self.W_enc, self.cks = C["gate_fid"].to(dev), C["gate_sel"].to(dev), C["W_enc"].to(dev), C["cks"]
        self.D, self.orig = self.F1.shape[1], np.asarray(m["class_order"])
        self.hold = torch.from_numpy(holdout_mask(C["ytr"].numpy(), self.orig)).to(dev)
        self.task_of = torch.tensor([self.task(c) for c in range(self.n_cls)], device=dev)
        self.stem = f"{self.ds}_seed{self.seed}"

    def task(self, c):
        return 0 if c < self.m["init_cls"] else 1 + (c - self.m["init_cls"]) // self.m["increment"]

    def stats(self, F, y):
        from a1_only import stats
        return stats(F, y, self.n_cls)

    def ca(self, st, shrink):
        with torch.enable_grad():
            return O.build_ca_head(st, self.cks, self.n_cls, self.D, self.seed, self.hp, self.dev, shrink)

    def ids(self, y):
        y = y.cpu().numpy()
        return {"orig_class": self.orig[y], "rank": ranks(y), "y": y.astype(np.int16)}


# ---------------------------------------------------------------- việc 4: các cách chấm lại top-k
def inv_sqrt(S):
    lam, U = torch.linalg.eigh(S.double())
    return (U * lam.clamp_min(1e-12).rsqrt()) @ U.t()


def kmeans(X, k, seed, it=15):
    if len(X) <= k:
        return X[torch.arange(k, device=X.device) % len(X)]
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(it):
        z = torch.nn.functional.one_hot(torch.cdist(X, C).argmin(1), k).to(X.dtype)
        n = z.sum(0)
        C = torch.where(n[:, None] > 0, z.t() @ X / n.clamp_min(1)[:, None], C)
    return C


def phase_kernel(X, A, W, kind, bs=2048):
    """psi(x) = exp(i pi W x)/sqrt(M). fid: |<psi(x)|psi(a)>|^2 (phần mạch unitary cố định không đổi giá trị này, bias cũng vậy).
    rff: Re<psi(x)|psi(a)> = trung bình cos(pi w(x-a)), đúng kernel Fourier ngẫu nhiên với cùng số tần số."""
    pa = math.pi * A @ W.t()
    ca, sa, out = pa.cos(), pa.sin(), []
    for i in range(0, len(X), bs):
        px = math.pi * X[i:i + bs] @ W.t()
        c, s = px.cos(), px.sin()
        re = (c @ ca.t() + s @ sa.t()) / W.shape[0]
        out.append(re if kind == "rff" else re ** 2 + ((s @ ca.t() - c @ sa.t()) / W.shape[0]) ** 2)
    return torch.cat(out)


class Rescorer:
    """score(name, cfg, F, idx): điểm [N, k] cho các lớp ứng viên idx [N, k]; lớp được chọn = argmax."""

    def __init__(self, F, y, st, n_cls, W_enc):
        self.F, self.y, self.n_cls, self.dev, self.W_enc = F, y, n_cls, F.device, W_enc
        mean, cov, cnt = st
        self.M = torch.stack([mean[c] for c in range(n_cls)])
        self.cov, self.st, self.D, self.memo = cov, st, F.shape[1], {}
        self.Sw = sum(cnt[c] * cov[c].double() for c in range(n_cls)) / sum(cnt.values())

    def get(self, key, fn):
        if key not in self.memo:
            self.memo[key] = fn()
        return self.memo[key]

    # (a) mỗi cặp lớp một biệt thức tuyến tính, cov = 0.3 * trung bình cov hai lớp + 0.7 * cov chung
    def pair_rows(self, idx):
        C = self.n_cls
        P = self.get("pairs", lambda: {"row": torch.full((C * C,), -1, dtype=torch.long, device=self.dev), "w": torch.zeros(0, self.D, device=self.dev),
                                       "b": torch.zeros(0, device=self.dev)})
        k = idx.shape[1]
        key = torch.unique(torch.cat([torch.minimum(idx[:, i], idx[:, j]) * C + torch.maximum(idx[:, i], idx[:, j]) for i in range(k) for j in range(i + 1, k)]))
        new = key[P["row"][key] < 0]
        ws, bs, base = [P["w"]], [P["b"]], len(P["w"])
        for s in range(0, len(new), 32):
            q = new[s:s + 32]
            i, j = (q // C).tolist(), (q % C).tolist()
            S = torch.stack([(1 - SHRINK) * 0.5 * (self.cov[x] + self.cov[z]) for x, z in zip(i, j)]) + SHRINK * self.Sw.float()
            d, mid = self.M[i] - self.M[j], (self.M[i] + self.M[j]) / 2
            w = torch.cholesky_solve(d[:, :, None], torch.linalg.cholesky(S))[:, :, 0]
            P["row"][q] = torch.arange(len(q), device=self.dev) + base + s
            ws.append(w)
            bs.append(-(w * mid).sum(1))
        P["w"], P["b"] = torch.cat(ws), torch.cat(bs)
        return P

    def pairwise(self, F, idx):
        P, k = self.pair_rows(idx), idx.shape[1]
        out = torch.zeros(idx.shape, device=self.dev)
        for i in range(k):
            for j in range(i + 1, k):
                lo, hi = torch.minimum(idx[:, i], idx[:, j]), torch.maximum(idx[:, i], idx[:, j])
                r = P["row"][lo * self.n_cls + hi]
                d = (F * P["w"][r]).sum(1) + P["b"][r]                       # > 0: nghiêng về lớp có chỉ số nhỏ hơn
                d = torch.where(idx[:, i] == lo, d, -d)
                out[:, i] += torch.nn.functional.logsigmoid(d)
                out[:, j] += torch.nn.functional.logsigmoid(-d)
        return out

    def kernel(self, name, cfg):
        scale, mode, space = cfg["scale"], cfg["rep"], cfg["input"]
        B = self.get("white", lambda: inv_sqrt(self.Sw).float()) if space == "white" else None
        tf = (lambda X: X @ B) if B is not None else (lambda X: X)

        def anchors():
            if mode == "mean":
                return tf(self.M)
            return torch.cat([kmeans(tf(self.F[self.y == c]), N_ANCHOR, c) for c in range(self.n_cls)])

        def med():                                                          # trung vị khoảng cách giữa các ảnh train
            X = tf(self.F[torch.randperm(len(self.F), generator=torch.Generator().manual_seed(0))[:2000].to(self.dev)])
            return float(torch.cdist(X, X)[~torch.eye(len(X), dtype=torch.bool, device=self.dev)].median())

        A = self.get(("anchor", mode, space), anchors)
        if name == "d64":
            W = self.W_enc * scale
        else:
            n = int(name[1:])
            G = self.get(("G", n), lambda: torch.randn(n, self.D, generator=torch.Generator().manual_seed(7)).to(self.dev))     # d1024 và e1024 dùng CHUNG tần số
            W = G * scale / (math.pi * self.get(("med", space), med))
        return tf, A, W, "fid" if name[0] == "d" else "rff"

    def score(self, name, cfg, F, idx):
        if name == "a":
            return self.pairwise(F, idx)
        if name == "b":
            return self.get("qda", lambda: O.gauss_scorer(*self.st, SHRINK))(F).gather(1, idx)
        if name == "c":
            def lda():
                S = (1 - LDA_SHRINK) * self.Sw + LDA_SHRINK * self.Sw.diagonal().mean() * torch.eye(self.D, device=self.dev, dtype=torch.float64)
                W = torch.linalg.solve(S, self.M.double().t()).t()
                return W.float(), (-0.5 * (W * self.M.double()).sum(1)).float()
            W, b = self.get("lda", lda)
            return (F @ W.t() + b).gather(1, idx)
        tf, A, W, kind = self.kernel(name, cfg)
        K = phase_kernel(tf(F), A, W, kind)
        return K.view(len(F), self.n_cls, -1).max(2).values.gather(1, idx)

    def floats(self, name, cfg):
        """Số float phải giữ THÊM ngoài head tuyến tính để chấm lại lúc suy luận."""
        C, D = self.n_cls, self.D
        if name in ("a", "b"):
            return C * (D + D * D) + D * D
        if name == "c":
            return C * D + D * D
        m = 1 if cfg["rep"] == "mean" else N_ANCHOR
        M = 64 if name.endswith("64") else 1024
        return M * D + C * m * M + (D * D if cfg["input"] == "white" else 0)       # anchor lưu dưới dạng góc pha


def configs(name):
    if name in ("a", "b", "c"):
        base = [{}]
    else:
        spaces = ("raw",) if name == "d64" else ("raw", "white")                   # W của cổng chỉ có nghĩa trên đặc trưng gốc
        base = [{"scale": s, "rep": r, "input": sp} for s in SCALES for r in ("mean", "anchor5") for sp in spaces]
    return [dict(c, k=k) for c in base for k in KS]


def cfg_key(c):
    return "|".join(f"{k}={c[k]}" for k in sorted(c))


def rescore_pred(R, name, cfg, F, idx):
    i = idx[:, :min(cfg["k"], R.n_cls)]
    return i.gather(1, R.score(name, cfg, F, i).argmax(1, keepdim=True))[:, 0]


def net_gain(head_ok, cand_ok):
    fixed, broken = int((~head_ok & cand_ok).sum()), int((head_ok & ~cand_ok).sum())
    return {"fixed": fixed, "broken": broken, "n": len(head_ok), "net": round(100 * (fixed - broken) / len(head_ok), 3)}


def pair_cover(y, pred, n_cls, fracs=(0.01, 0.05, 0.10), top=None):
    """Tỉ lệ lỗi nằm trong x% cặp lớp (không thứ tự) hay nhầm nhất. `top`: thứ hạng cặp lấy từ tập KHÁC."""
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    w = y != pred
    key = np.minimum(y, pred)[w] * n_cls + np.maximum(y, pred)[w]
    u, k = np.unique(key, return_counts=True)
    P = n_cls * (n_cls - 1) // 2
    order = u[np.argsort(-k, kind="stable")] if top is None else top
    n = dict(zip(u.tolist(), k.tolist()))
    cov = {f: (sum(n.get(int(q), 0) for q in order[:math.floor(f * P + 1e-9)]) / max(1, int(w.sum()))) for f in fracs}
    return cov, order, int(w.sum())


def cover_random(n_err, n_cls, fracs=(0.01, 0.05, 0.10), reps=200):
    """Mức phủ nếu lỗi rơi NGẪU NHIÊN ĐỀU vào các cặp: cần để đọc tiêu chí khi số lỗi ít hơn số cặp."""
    P, rng = n_cls * (n_cls - 1) // 2, np.random.default_rng(0)
    X = -np.sort(-rng.multinomial(n_err, np.full(P, 1 / P), size=reps), 1)
    return {f: float(X[:, :math.floor(f * P + 1e-9)].sum(1).mean() / max(1, n_err)) for f in fracs}


# ---------------------------------------------------------------- 1. đo: việc 1, việc 2, phần giữ lại
@torch.no_grad()
def measure(a):
    t0, X = time.time(), Ctx(a.cache, a.device)
    dev, n_cls, T, y = X.dev, X.n_cls, X.T, X.yte
    if a.ca_epochs:
        X.hp[1] = a.ca_epochs
    N, ar, yt = len(y), torch.arange(len(y), device=dev), X.task_of[y]
    os.makedirs(a.out, exist_ok=True)
    # ---- việc 1
    rs = ridge_scores(ridge_fit(X.F1, X.task_of[X.ytr], T), X.Fte[0])
    sel = {"oracle": yt, "a1": torch.zeros_like(yt), "gate": X.gate_sel, "ridge": rs.argmax(1)}
    g = torch.Generator().manual_seed(X.seed)
    rnd = [torch.randint(0, T, (N,), generator=g).to(dev) for _ in range(O.N_RANDOM)]
    in_task = X.task_of[None, :] == yt[:, None]
    st_pipe, st_a1 = X.stats(X.Ftr, X.ytr), X.stats(X.F1, X.ytr)
    lin = lambda W, b: (lambda F: O.linear_scores(F, W, b))
    heads = {"ca0.7": (lin(*X.ca(st_pipe, SHRINK)), lin(*X.ca(st_a1, SHRINK))),
             "ca_saved": (lin(X.cks[-1]["head_post_W"].to(dev), X.cks[-1]["head_post_b"].to(dev)), lin(*X.ca(st_a1, 0.0))),
             "gauss0.7": (O.gauss_scorer(*st_pipe, SHRINK), O.gauss_scorer(*st_a1, SHRINK))}
    Z = {**X.ids(y), "true_task": yt.cpu().numpy(), "ridge_scores": rs.cpu().numpy(), "gate_fidelity": X.gate_fid.cpu().numpy(),
         **{f"sel_{k}": v.cpu().numpy() for k, v in sel.items()}, **{f"sel_random{i}": r.cpu().numpy() for i, r in enumerate(rnd)}}
    rec, keep = {}, {}
    for h, (f_pipe, f_a1) in heads.items():
        S, S1 = torch.stack([f_pipe(F) for F in X.Fte]), f_a1(X.Fte[0])
        cut = lambda s: s.masked_fill(~in_task, float("-inf"))
        full = {"a1_pipe_head": S[0], "a1_own_head": S1, **{k: S[sel[k], ar] for k in ("ridge", "gate", "oracle")}}
        other = {**{f"random{i}": S[r, ar] for i, r in enumerate(rnd)}, "task_a1_own_head": cut(S1), "task_a1_pipe_head": cut(S[0]), "task_oracle": cut(S[yt, ar])}
        for k, s in full.items():
            Z[f"top10|{h}|{k}"], Z[f"top10s|{h}|{k}"] = top10(s)
        rec[h] = {}
        for k, s in {**full, **other}.items():
            p = s.argmax(1)
            Z[f"pred|{h}|{k}"], Z[f"{h}|{k}"] = p.cpu().numpy().astype(np.int16), (p == y).cpu().numpy().astype(np.uint8)
            rec[h][k] = round(100 * float((p == y).double().mean()), 2)
        if h == "ca0.7":
            keep = {"S": S, "S1": S1}
        say(f"[{X.stem}] [{h:<8}] " + " ".join(f"{k}={rec[h][k]:.2f}" for k in full))
    # ---- kiểm tổng
    checks = []
    if (X.ds, X.seed) in EXPECT and not a.ca_epochs:
        for k, v in zip(("gate", "oracle"), EXPECT[(X.ds, X.seed)]):
            checks.append({"name": f"ca0.7 {k}", "expected": v, "got": rec["ca0.7"][k], "ok": abs(rec["ca0.7"][k] - v) <= TOL07 + 1e-9})
    if X.m["log_gate"] is not None:
        v = round(X.m["log_gate"], 2)
        checks.append({"name": "ca_saved gate (train.log)", "expected": v, "got": rec["ca_saved"]["gate"], "ok": abs(rec["ca_saved"]["gate"] - v) <= TOL_LOG + 1e-9})
    right = Z["sel_ridge"] == Z["true_task"]
    for h in HEADS:
        assert np.array_equal(Z[f"{h}|ridge"][right], Z[f"{h}|oracle"][right]), "nhóm router đúng phải trùng cột biết đúng task"
        c = O.contributions({k: Z[f"{h}|{k}"].astype(float) for k in ("oracle", "ridge", "a1_own_head")}, right, "a1_own_head")
        a1 = Z[f"{h}|a1_own_head"].mean()
        assert abs(a1 + c["G_correct"].mean() + c["G_wrong"].mean() - Z[f"{h}|oracle"].mean()) < 1e-9
        assert abs(a1 + c["G_correct"].mean() + c["C_wrong"].mean() - Z[f"{h}|ridge"].mean()) < 1e-9
    for c in checks:
        say(f"[check] {X.stem} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}")
    J = {"meta": {**X.m, "n_test": N, "n_tasks": T, "torch": torch.__version__, "ca_epochs": X.hp[1]}, "checks": checks,
         "route_acc": {k: round(100 * float((v == yt).double().mean()), 2) for k, v in sel.items()}, "A_last": rec}
    if not (checks and all(c["ok"] for c in checks)) and not a.allow_mismatch:
        np.savez_compressed(os.path.join(a.out, f"measure_{X.stem}.npz"), **Z)
        jdump(dict(J, stopped="kiểm tổng lệch hoặc không có mốc"), os.path.join(a.out, f"measure_{X.stem}.json"))
        raise SystemExit(f"[DỪNG] {X.stem}: kiểm tổng lệch hoặc thiếu mốc, không đo tiếp")

    # ---- phần giữ lại: thống kê, head, router dựng từ 80%
    H, fit = X.hold, ~X.hold
    Fh, yh = X.F1[H], X.ytr[H]
    st_fit = X.stats(X.F1[fit], X.ytr[fit])
    Sh = O.linear_scores(Fh, *X.ca(st_fit, SHRINK))
    rsh = ridge_scores(ridge_fit(X.F1[fit], X.task_of[X.ytr[fit]], T), Fh)
    th = X.task_of[yh]
    ZH = {"orig_class": X.orig[yh.cpu().numpy()], "rank": ranks(X.ytr.cpu().numpy())[H.cpu().numpy()], "y": yh.cpu().numpy().astype(np.int16),
          "true_task": th.cpu().numpy(), "ridge_scores": rsh.cpu().numpy()}
    ZH["top10|head"], ZH["top10s|head"] = top10(Sh)
    idx = Sh.topk(min(max(KS), n_cls), 1).indices
    head_ok = idx[:, 0] == yh
    J["holdout"] = {"n": int(H.sum()), "n_fit": int(fit.sum()), "head_acc": round(100 * float(head_ok.double().mean()), 2),
                    "router_acc": round(100 * float((rsh.argmax(1) == th).double().mean()), 2)}

    # ---- việc 2 (chỉ CIFAR-100): ngưỡng mỗi task = phân vị 30% của điểm router cho CHÍNH task đó trên ảnh giữ lại của nó
    if X.ds == REJECT_DATASET or a.force_reject:
        own = [rsh[th == t, t] for t in range(T)]
        s_top, k_top = rs.max(1)

        def reject(q):
            thr = torch.stack([torch.quantile(o, q) for o in own]) if 0 < q < 1 else torch.full((T,), -float("inf") if q <= 0 else float("inf"), device=dev)
            rej = s_top < thr[k_top]
            return thr, rej, torch.where(rej, keep["S1"].argmax(1), keep["S"][k_top, ar].argmax(1))

        pct = lambda m: round(100 * float(m.double().mean()), 2) if len(m) else None
        thr, rej, pred = reject(REJECT_Q)
        Z["reject|rejected"], Z["reject|pred"], Z["reject|ok"] = rej.cpu().numpy(), pred.cpu().numpy().astype(np.int16), (pred == y).cpu().numpy().astype(np.uint8)
        J["reject"] = {"q": REJECT_Q, "thresholds": [round(float(v), 5) for v in thr], "reject_rate": pct(rej), "acc": pct(pred == y),
                       "reject_rate_router_right": pct(rej[k_top == yt]), "reject_rate_router_wrong": pct(rej[k_top != yt]),
                       "curve_exploratory": [{"q": round(float(q), 2), "reject_rate": pct(r), "acc": pct(p == y)} for q in np.linspace(0, 1, 21) for _, r, p in [reject(float(q))]]}
        say(f"[{X.stem}] từ chối {J['reject']['reject_rate']:.1f}% ảnh: {J['reject']['acc']:.2f} (chỉ A_1 {rec['ca0.7']['a1_own_head']:.2f}, cổng {rec['ca0.7']['gate']:.2f})")

    # ---- việc 4 trên phần giữ lại
    cov, _, n_err = pair_cover(yh.cpu().numpy(), idx[:, 0].cpu().numpy(), n_cls)
    J["pair_gate_holdout"] = {"cover": {str(k): round(100 * v, 2) for k, v in cov.items()}, "random": {str(k): round(100 * v, 2) for k, v in cover_random(n_err, n_cls).items()},
                              "n_err": n_err, "n_pairs": n_cls * (n_cls - 1) // 2, "ok": bool(cov[PAIR_FRAC] >= PAIR_COVER)}
    R = Rescorer(X.F1[fit], X.ytr[fit], st_fit, n_cls, X.W_enc)
    new = th > 0
    J["rescore_holdout"] = {}
    for name in CAND:
        if name == "a" and not J["pair_gate_holdout"]["ok"]:
            continue
        rows, best = [], None
        for cfg in configs(name):
            p = rescore_pred(R, name, cfg, Fh, idx)
            ok_c = p == yh
            rows.append({"cfg": cfg, **net_gain(head_ok, ok_c), "net_no_task1": net_gain(head_ok[new], ok_c[new])["net"] if new.any() else None})
            if best is None or rows[-1]["net"] > best["net"]:
                best, ZH[f"pred|{name}"] = rows[-1], p.cpu().numpy().astype(np.int16)       # cấu hình tốt nhất của riêng seed này
        J["rescore_holdout"][name] = rows
        say(f"[{X.stem}] giữ lại, ({name}) tốt nhất {best['net']:+.2f} (sửa {best['fixed']}, hỏng {best['broken']}) {cfg_key(best['cfg'])}")
    J["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.join(a.out, f"holdout_{X.stem}.npz"), **ZH)
    np.savez_compressed(os.path.join(a.out, f"measure_{X.stem}.npz"), **Z)
    jdump(J, os.path.join(a.out, f"measure_{X.stem}.json"))
    say(f"[measure] {X.stem} xong, {J['seconds']:.0f}s")


# ---------------------------------------------------------------- 2. quyết định, chỉ đọc số của phần giữ lại
def load_measure(out):
    R = {}
    for ds in DATASETS:
        for s in SEEDS:
            p = os.path.join(out, f"measure_{ds}_seed{s}.json")
            if os.path.exists(p):
                R.setdefault(ds, {})[s] = jload(p)
    return R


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
        for name in CAND:
            if not all(name in J["rescore_holdout"] for J in by.values()):
                D[ds][name] = {"survive": False, "why": "cổng việc 3: ≤ 5% cặp lớp không phủ ≥ 50% lỗi ở đủ 3 seed"}
                continue
            rows = {}
            for J in by.values():
                for r in J["rescore_holdout"][name]:
                    rows.setdefault(cfg_key(r["cfg"]), []).append(r)
            best = max(rows.values(), key=lambda v: np.mean([r["net"] for r in v]))        # một cấu hình chung cho cả 3 seed
            net = float(np.mean([r["net"] for r in best]))
            no1 = [r["net_no_task1"] for r in best if r["net_no_task1"] is not None]
            D[ds][name] = {"survive": bool(net > SURVIVE), "cfg": best[0]["cfg"], "net_holdout": round(net, 3), "net_seeds": [r["net"] for r in best],
                           "net_no_task1": round(float(np.mean(no1)), 3) if no1 else None, "n_configs": len(rows)}
        for d, e in CONTROL.items():                                                       # (d) lên test thì phải có (e) đi kèm để đối chứng
            if D[ds][d]["survive"] and not D[ds][e]["survive"]:
                D[ds][e]["control_only"] = True
    jdump({"rule": f"(sửa - hỏng)/N > {SURVIVE} trên phần giữ lại, trung bình các seed; cấu hình chọn chung cho các seed của một dataset", "decision": D}, path)
    for ds, v in D.items():
        say(f"[decide] {ds}: " + ", ".join(f"{n} {x['net_holdout'] if 'net_holdout' in x else 'cổng đóng'}{' GIỮ' if x['survive'] else (' (đối chứng)' if x.get('control_only') else ' loại')}" for n, x in v.items()))
    return jload(path)


# ---------------------------------------------------------------- 3. chấm test một lần
def latency(R, name, cfg, F, idx):
    """ms/ảnh cho riêng bước chấm lại (không tính ViT). (a): thêm số khi phải giải hệ tại chỗ cho từng ảnh (không lưu sẵn các cặp)."""
    sync = (lambda: torch.cuda.synchronize()) if F.device.type == "cuda" else (lambda: None)
    i = idx[:, :min(cfg["k"], R.n_cls)]

    def clock(lo, hi):
        sync()
        s = time.perf_counter()
        R.score(name, cfg, F[lo:hi], i[lo:hi])
        sync()
        return 1000 * (time.perf_counter() - s)

    n = min(len(F), 256)
    clock(0, n)
    r = {"ms_batch256": round(float(np.median([clock(0, n) for _ in range(5)])) / n, 4), "ms_single": round(float(np.median([clock(j, j + 1) for j in range(min(50, len(F)))])), 3)}
    if name == "a":
        cold = []
        for j in range(min(10, len(F))):
            R.memo.pop("pairs", None)
            cold.append(clock(j, j + 1))
        r["ms_single_solve_on_the_fly"] = round(float(np.median(cold)), 2)
    return r


@torch.no_grad()
def test(a):
    X = Ctx(a.cache, a.device)
    path = os.path.join(a.out, f"test_{X.stem}.json")
    if os.path.exists(path):
        say(f"[test] {X.stem} đã chấm, không chấm lại")
        return
    D = jload(os.path.join(a.out, "decision.json"))["decision"][X.ds]
    run = [n for n, v in D.items() if v["survive"] or v.get("control_only")]
    J, Z = {"candidates": {}}, X.ids(X.yte)
    if run:
        M = np.load(os.path.join(a.out, f"measure_{X.stem}.npz"))
        idx = torch.from_numpy(M["top10|ca0.7|a1_own_head"].astype(np.int64)).to(X.dev)      # head đã chấm ở việc 1, không dựng lại
        head_ok = idx[:, 0] == X.yte
        R = Rescorer(X.F1, X.ytr, X.stats(X.F1, X.ytr), X.n_cls, X.W_enc)
        for n in run:
            cfg = D[n]["cfg"]
            p = rescore_pred(R, n, cfg, X.Fte[0], idx)
            ok = p == X.yte
            Z[f"pred|{n}"], Z[f"ok|{n}"] = p.cpu().numpy().astype(np.int16), ok.cpu().numpy().astype(np.uint8)
            J["candidates"][n] = {"cfg": cfg, "acc": round(100 * float(ok.double().mean()), 2), **net_gain(head_ok, ok), "mib": round(R.floats(n, cfg) * 4 / 2 ** 20, 2),
                                  **latency(R, n, cfg, X.Fte[0], idx)}
            say(f"[test] {X.stem} ({n}) {J['candidates'][n]}")
    else:
        say(f"[test] {X.stem}: không ứng viên nào qua phần giữ lại, KHÔNG chấm test")
    J["device"] = torch.cuda.get_device_name(0) if X.dev.type == "cuda" else "cpu"
    np.savez_compressed(os.path.join(a.out, f"test_{X.stem}.npz"), **Z)
    jdump(J, path)


# ---------------------------------------------------------------- 4. tổng hợp (chỉ đọc json/npz)
def load_npz(out, kind, ds, s):
    p = os.path.join(out, f"{kind}_{ds}_seed{s}.npz")
    if not os.path.exists(p):
        return None
    Z = dict(np.load(p))
    o = np.lexsort((Z["rank"], Z["orig_class"]))
    return {k: v[o] for k, v in Z.items()}


def same_task(Z, task_of, n_cls, head):
    """Lỗi rơi vào lớp cùng task: tỉ lệ đo được, mức ngẫu nhiên, và theo giai đoạn học của lớp thật."""
    y, p = Z["y"].astype(int), Z[f"pred|{head}|a1_own_head"].astype(int)
    w = y != p
    size = np.bincount(task_of)
    same, chance, stage = (task_of[y] == task_of[p])[w].astype(float), ((size[task_of[y]] - 1) / (n_cls - 1))[w], task_of[y][w]
    ex, T = same - chance, len(size)
    old, new = ex[stage < T // 2], ex[stage >= T - T // 2]
    rng = np.random.default_rng(0)
    d = [rng.choice(old, len(old)).mean() - rng.choice(new, len(new)).mean() for _ in range(2000)] if len(old) and len(new) else [float("nan")]
    per = [(int((stage == t).sum()), 100 * float(same[stage == t].mean()) if (stage == t).any() else 0.0) for t in range(T)]
    m = lambda x: 100 * float(x.mean()) if len(x) else float("nan")
    return {"n_err": int(w.sum()), "same": m(same), "chance": m(chance), "excess": O.boot(ex, 95), "per_stage": per, "old": m(old), "new": m(new),
            "old_minus_new": {"mean": round(m(old) - m(new), 2), "lo": round(100 * float(np.percentile(d, 2.5)), 2), "hi": round(100 * float(np.percentile(d, 97.5)), 2)}}


def summarize(a):
    R = load_measure(a.out)
    assert R, f"không có measure_*.json trong {a.out}"
    ci = lambda x: f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    mean = lambda v: float(np.mean(list(v)))
    tab = lambda h: ["| " + " | ".join(h) + " |", "|---" * len(h) + "|"]
    miss = [f"{d} seed{s}" for d in DATASETS for s in SEEDS if s not in R.get(d, {})]
    bad = [f"{d} seed{s}" for d, by in R.items() for s, J in by.items() if not J["checks"] or not all(c["ok"] for c in J["checks"])]
    halted = [f"{d} seed{s}" for d, by in R.items() for s, J in by.items() if "stopped" in J]
    full = not miss and not bad
    L, V, out = ["# A. Số đo", "", "## Kiểm tổng", ""], [], {"missing": miss, "check_failed": bad}
    L += tab(["dataset", "seed", "ảnh test", "router ridge đúng", "đối chiếu"])
    for ds, by in R.items():
        for s, J in by.items():
            L.append(f"| {NAMES[ds]} | {s} | {J['meta']['n_test']} | {J['route_acc']['ridge']:.1f} | " +
                     ("; ".join(f"{c['name']} {c['got']:.2f} (mốc {c['expected']:.2f}) {'khớp' if c['ok'] else '**LỆCH**'}" for c in J["checks"]) or "**không có mốc**") + " |")
    if halted:
        L += ["", f"**DỪNG: kiểm tổng lệch ở {', '.join(halted)}. Không tổng hợp phần sau.**"]
        return finish(a.out, L, ["- Không kết luận: kiểm tổng lệch."], out)
    MZ = {ds: {s: load_npz(a.out, "measure", ds, s) for s in by} for ds, by in R.items()}

    # ---- việc 1
    L += ["", "## 1. Khoảng dư khi biết đúng task (điểm A_last, trung bình seed, [khoảng tin cậy 95%])", ""]
    L += tab(["dataset", "head", "cổng", "chỉ A_1", "theo router", "đúng task", "G_correct", "G_wrong", "C_wrong", "trần chọn từng ảnh: A_1 hoặc router", "trần: A_1 hoặc đúng task"])
    Q = {ds: {h: O.analyse({s: (None, MZ[ds][s]) for s in by}, h)["q"] for h in HEADS} for ds, by in R.items()}
    for ds, by in R.items():
        for h in HEADS:
            m = lambda k: mean(J["A_last"][h][k] for J in by.values())
            L.append(f"| {NAMES[ds]} | {h} | {m('gate'):.2f} | {m('a1_own_head'):.2f} | {m('ridge'):.2f} | {m('oracle'):.2f} | " +
                     " | ".join(ci(Q[ds][h][f"a1_own_head:{k}"]["pooled95"]) for k in ("G_correct", "G_wrong", "C_wrong", "either_ridge", "either_oracle")) + " |")
    L += ["", "Chỉ phân biệt lớp trong đúng task: adapter riêng − A_1 (thống kê khớp không gian đặc trưng)", ""]
    L += tab(["dataset", "head", *(f"seed {s}" for s in SEEDS), "gộp"])
    for ds in R:
        for h in HEADS:
            q = Q[ds][h]["own_minus_a1_in_task"]
            L.append(f"| {NAMES[ds]} | {h} | " + " | ".join(ci(q["seeds"][str(s)]) if str(s) in q["seeds"] else "-" for s in SEEDS) + f" | {ci(q['pooled95'])} |")
    own = {ds: {str(s): abs(Q[ds]["ca0.7"]["own_minus_a1_in_task"]["seeds"][str(s)]["mean"]) < OWN_EPS for s in by} for ds, by in R.items()}
    holds = all(v for x in own.values() for v in x.values())
    out["task1"] = {"holds": bool(holds and full), "per_seed": own, "quantities": Q}
    V.append("- **Việc 1**, \"khoảng dư = thông tin nhận diện task\" (|adapter riêng − A_1| < 0.3 ở 4 dataset × 3 seed, head ca0.7): " +
             ("chưa kết luận, thiếu run hoặc lệch kiểm tổng" if not full else "**đạt**" if holds else "**không đạt**, vượt ở " + ", ".join(f"{NAMES[d]} {s}" for d, x in own.items() for s, v in x.items() if not v)) + ".")

    # ---- việc 2
    rej = {s: J for s, J in R.get(REJECT_DATASET, {}).items() if "reject" in J}
    if rej:
        L += ["", f"## 2. Từ chối theo độ tự tin của router (CIFAR-100, ngưỡng phân vị {REJECT_Q}, head ca0.7)", ""]
        L += tab(["seed", "chỉ A_1", "cổng", "luôn theo router", "có từ chối", "tỉ lệ từ chối", "từ chối khi router đúng / sai", "hơn mốc tốt hơn [95%]"])
        good = []
        for s, J in rej.items():
            Z, A = MZ[REJECT_DATASET][s], J["A_last"]["ca0.7"]
            b = "a1_own_head" if A["a1_own_head"] >= A["gate"] else "gate"
            q, r = O.boot(Z["reject|ok"].astype(float) - Z[f"ca0.7|{b}"], 95), J["reject"]
            good.append(q["mean"] >= REJECT_GAIN and q["lo"] > 0)
            L.append(f"| {s} | {A['a1_own_head']:.2f} | {A['gate']:.2f} | {A['ridge']:.2f} | {r['acc']:.2f} | {r['reject_rate']:.1f}% | {r['reject_rate_router_right']}% / {r['reject_rate_router_wrong']}% | {ci(q)} |")
        L += ["", "Đường accuracy theo tỉ lệ từ chối trên test (**thăm dò**, không dùng để chọn ngưỡng):", ""]
        L += tab(["phân vị", *(f"seed {s}: từ chối / accuracy" for s in rej)])
        for i in range(0, 21, 2):
            c = [J["reject"]["curve_exploratory"][i] for J in rej.values()]
            L.append(f"| {c[0]['q']:.1f} | " + " | ".join(f"{x['reject_rate']:.0f}% / {x['acc']:.2f}" for x in c) + " |")
        ok = all(good) and len(good) == len(SEEDS)
        out["task2"] = {"pass": bool(ok), "per_seed": [bool(g) for g in good]}
        V.append(f"- **Việc 2**, từ chối hơn max(chỉ A_1, cổng) ≥ {REJECT_GAIN}, khoảng tin cậy không chứa 0, 3/3 seed: **{'đạt' if ok else 'không đạt'}** ({sum(good)}/{len(good)} seed).")

    # ---- việc 3
    L += ["", "## 3. Lỗi của head nằm ở đâu (head ca0.7, đặc trưng A_1, test, trung bình seed)", ""]
    L += tab(["dataset", *(f"lớp đúng trong top-{k}" for k in range(1, 6))])
    P3 = {}
    for ds, by in R.items():
        cov = [mean((Z["top10|ca0.7|a1_own_head"][:, :k] == Z["y"][:, None]).any(1).mean() * 100 for Z in MZ[ds].values()) for k in range(1, 6)]
        P3[ds] = {"topk": [round(c, 2) for c in cov]}
        L.append(f"| {NAMES[ds]} | " + " | ".join(f"{c:.2f}" for c in cov) + " |")
    L += ["", "Phần lỗi nằm trong x% cặp lớp hay nhầm nhất. \"Ngẫu nhiên\" = mức phủ nếu lỗi rơi đều vào mọi cặp. "
          "\"Cặp từ phần giữ lại\" = xếp hạng cặp trên ảnh train giữ lại rồi đếm lỗi test.", ""]
    L += tab(["dataset", "số lỗi / số cặp", "1%", "5%", "10%", "5% ngẫu nhiên", "5%, cặp từ phần giữ lại", "5% trên phần giữ lại (dùng cho cổng)", "5% ngẫu nhiên trên phần giữ lại"])
    for ds, by in R.items():
        n, rows = next(iter(by.values()))["meta"]["n_cls"], []
        for s, J in by.items():
            Z, ZH, g = MZ[ds][s], load_npz(a.out, "holdout", ds, s), J["pair_gate_holdout"]
            y, p = Z["y"], Z["pred|ca0.7|a1_own_head"]
            c, _, e = pair_cover(y, p, n)
            top = pair_cover(ZH["y"], ZH["top10|head"][:, 0], n)[1]
            rows.append([e, c[.01], c[.05], c[.10], cover_random(e, n)[.05], pair_cover(y, p, n, top=top)[0][.05], g["cover"]["0.05"] / 100, g["random"]["0.05"] / 100])
        m, gate = np.mean(rows, 0), [J["pair_gate_holdout"]["ok"] for J in by.values()]
        P3[ds].update(errors=m[0], cover={"1": m[1], "5": m[2], "10": m[3]}, random5=m[4], crossfit5=m[5], holdout5=m[6], holdout_random5=m[7], gate=gate)
        L.append(f"| {NAMES[ds]} | {m[0]:.0f} / {n * (n - 1) // 2} | " + " | ".join(f"{100 * x:.1f}" for x in m[1:]) + " |")
    L += ["", "Lỗi rơi vào lớp cùng task (tỉ lệ % số lỗi)", ""]
    L += tab(["dataset", "head", "cùng task", "mức ngẫu nhiên", "phần vượt", "vượt ở nửa task đầu", "vượt ở nửa task sau", "đầu − sau, từng seed [95%]"])
    for ds, by in R.items():
        meta = next(iter(by.values()))["meta"]
        task_of = np.array([0 if c < meta["init_cls"] else 1 + (c - meta["init_cls"]) // meta["increment"] for c in range(meta["n_cls"])])
        for h in ("ca0.7", "gauss0.7"):
            q = [same_task(Z, task_of, meta["n_cls"], h) for Z in MZ[ds].values()]
            d = [x["old_minus_new"] for x in q]
            P3[ds][f"same_task|{h}"] = q
            P3[ds][f"stage_dependent|{h}"] = bool(len(d) == len(SEEDS) and (all(x["lo"] > 0 for x in d) or all(x["hi"] < 0 for x in d)))
            L.append(f"| {NAMES[ds]} | {h} | {mean(x['same'] for x in q):.1f} | {mean(x['chance'] for x in q):.1f} | {mean(x['excess']['mean'] for x in q):+.1f} | " +
                     f"{mean(x['old'] for x in q):+.1f} | {mean(x['new'] for x in q):+.1f} | " + "; ".join(ci(x) for x in d) + " |")
    L += ["", "Tỉ lệ lỗi cùng task theo giai đoạn học của lớp thật (task đầu → task cuối, head ca0.7, gộp seed):", ""]
    for ds in R:
        q = [x["per_stage"] for x in P3[ds]["same_task|ca0.7"]]
        L.append(f"- {NAMES[ds]}: " + ", ".join(f"{sum(x[t][0] * x[t][1] for x in q) / max(1, sum(x[t][0] for x in q)):.0f}" for t in range(len(q[0]))))
    out["task3"] = P3
    V.append("- **Việc 3**, cổng cho phân xử theo cặp (≤ 5% cặp phủ ≥ 50% lỗi, xét trên phần giữ lại, đủ 3 seed): " + "; ".join(f"{NAMES[d]} **{'mở' if all(x['gate']) and len(x['gate']) == 3 else 'đóng'}**" for d, x in P3.items()) +
             ". So với cột \"ngẫu nhiên\" trước khi đọc: lỗi ít hơn số cặp thì tiêu chí này dễ đạt dù lỗi không tập trung.")
    V.append("- **Việc 3**, phần vượt lỗi cùng task có phụ thuộc giai đoạn học không (nửa đầu khác nửa sau, 3/3 seed cùng dấu, khoảng tin cậy không chứa 0): " +
             "; ".join(f"{NAMES[d]} {'có' if x['stage_dependent|ca0.7'] else 'chưa thấy'}" for d, x in P3.items()) + ".")

    # ---- việc 4
    dp = os.path.join(a.out, "decision.json")
    if os.path.exists(dp):
        DD = jload(dp)["decision"]
        out["decision"] = DD
        L += ["", f"## 4. Chấm lại top-k trên phần giữ lại: (sửa − hỏng)/N, điểm %, trung bình seed. Giữ khi > {SURVIVE}", ""]
        L += tab(["ứng viên", *(NAMES[d] for d in DD)])
        num = lambda x: "-" if x is None else f"{x:+.2f}"
        for n, t in CAND.items():
            L.append(f"| ({n}) {t} | " + " | ".join((f"{x['net_holdout']:+.2f} (k={x['cfg']['k']}; bỏ lớp task đầu {num(x['net_no_task1'])}){' **giữ**' if x['survive'] else ''}" if "net_holdout" in x else "cổng đóng") for x in (v[n] for v in DD.values())) + " |")
        L += ["", "(d), (e) được chọn trong 40–80 cấu hình nên số trên phần giữ lại hơi lạc quan. Accuracy của head trên phần giữ lại: " +
              "; ".join(f"{NAMES[d]} {mean(J['holdout']['head_acc'] for J in by.values()):.2f}" for d, by in R.items()) + ".", "", "### Chấm test một lần", ""]
        rows, T4, qv = [], {}, []
        for ds, v in DD.items():
            run = [n for n, x in v.items() if x["survive"] or x.get("control_only")]
            Z = {s: z for s in R[ds] if (z := load_npz(a.out, "test", ds, s)) is not None}
            if not run or len(Z) < len(R[ds]):
                rows.append(f"| {NAMES[ds]} | " + ("không ứng viên nào qua, không chấm test" if not run else "chưa chấm đủ") + " |" + " - |" * 6)
                continue
            J = {s: jload(os.path.join(a.out, f"test_{ds}_seed{s}.json")) for s in Z}
            for n in run:
                diff = lambda ref: np.mean([Z[s][f"ok|{n}"].astype(float) - MZ[ds][s][ref] for s in Z], 0)
                q, g = O.boot(diff("ca0.7|a1_own_head"), 95), O.boot(diff("ca0.7|gate"), 95)
                c = [J[s]["candidates"][n] for s in J]
                sd = [x["net"] for x in c]
                T4.setdefault(ds, {})[n] = {"vs_head": q, "vs_pipeline": g, "seeds": sd, "control_only": not v[n]["survive"]}
                lat = f"{mean(x['ms_batch256'] for x in c):.3f} / {mean(x['ms_single'] for x in c):.2f}" + (f" (giải tại chỗ {mean(x['ms_single_solve_on_the_fly'] for x in c):.1f})" if n == "a" else "")
                rows.append(f"| {NAMES[ds]} | ({n}){' đối chứng' if not v[n]['survive'] else ''} | {mean(x['acc'] for x in c):.2f} | {ci(q)} | {', '.join(f'{x:+.2f}' for x in sd)} | {ci(g)} | {c[0]['mib']:.1f} | {lat} |")
            for d, e in CONTROL.items():
                if v[d]["survive"]:
                    per = [O.boot(Z[s][f"ok|{d}"].astype(float) - Z[s][f"ok|{e}"], 95) for s in Z]
                    q = O.boot(np.mean([Z[s][f"ok|{d}"].astype(float) - Z[s][f"ok|{e}"] for s in Z], 0), 95)
                    win = q["lo"] > 0 and all(x["mean"] > 0 for x in per)
                    T4[ds][f"{d}_minus_{e}"] = {"pooled": q, "seeds": per, "quantum_contribution": bool(win)}
                    qv.append(f"{NAMES[ds]} ({d}) − ({e}) = {ci(q)} → {'có' if win else 'không'}")
        L += tab(["dataset", "ứng viên", "accuracy", "so head ca0.7 trên A_1 [95%]", "từng seed", "so ca0.7 + cổng [95%]", "MiB thêm", "ms/ảnh: lô 256 / từng ảnh"]) + rows
        out["task4"] = T4
        V.append("- **Việc 4**, ứng viên qua phần giữ lại: " + "; ".join(f"{NAMES[d]}: {', '.join(n for n, x in v.items() if x['survive']) or 'không có'}" for d, v in DD.items()) + ".")
        V.append("- **Việc 4**, (d) là đóng góp lượng tử (hơn (e) trên test, khoảng tin cậy gộp không chứa 0, cùng dấu mọi seed): " + ("; ".join(qv) if qv else "không xét, (d) không qua phần giữ lại ở dataset nào") + ".")
    if miss:
        V.insert(0, f"- Thiếu run: {', '.join(miss)}. Mọi kết luận dưới đây chỉ là tạm.")
    return finish(a.out, L, V, out)


def finish(folder, L, V, out):
    L = ["# Chuẩn bị giai đoạn mở rộng: khoảng dư, từ chối, lỗi của head, chấm lại top-k", "", "Giai đoạn cuối, chỉ suy luận, không train adapter. Số là % hoặc điểm %.", ""] + L
    L += ["", "# B. Kết luận theo quy tắc ghi trước", ""] + V
    text = "\n".join(L) + "\n"
    open(os.path.join(folder, "summary_error_rescoring.md"), "w", encoding="utf-8").write(text)
    json.dump(out, open(os.path.join(folder, "summary_error_rescoring.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    say(text)
    return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "measure", "decide", "test", "summarize"])
    ap.add_argument("--run_dir")
    ap.add_argument("--cache")
    ap.add_argument("--out", default="results/ER")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--ca_epochs", type=int, default=None, help="chỉ để chạy thử; bỏ mốc ca0.7")
    ap.add_argument("--allow_mismatch", action="store_true", help="chỉ để chạy thử")
    ap.add_argument("--allow_missing", action="store_true")
    ap.add_argument("--force_reject", action="store_true", help="chỉ để chạy thử")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    A = parse()
    {"extract": extract_run, "measure": measure, "decide": decide, "test": test, "summarize": summarize}[A.step](A)
