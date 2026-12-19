"""Cổng quyết định cho hướng feature map: ánh xạ phi tuyến CỔ ĐIỂN trên đặc trưng ViT có vượt được CA đầy đủ không?

    python tools/quantum/feature_map_gate.py --config exps/cub/qkd.json --seed 1993 --space a1 \\
        --run_dir results/A/cub/train/seed1993 --out results/G
    python tools/quantum/feature_map_gate.py --summarize results/G

Đặc trưng: MỘT không gian chung cho mọi lớp (tránh lẫn khác biệt giữa các adapter):
    a1        f(x; A_1), adapter của task đầu, lấy từ <run_dir>/checkpoints/task0.pt
    backbone  ViT đóng băng không adapter (không cần snapshot)
So sánh, cùng head, có và không có ánh xạ:
    ánh xạ: none | rff (random Fourier, xấp xỉ kernel RBF) | relu (chiếu ngẫu nhiên + ReLU, kiểu RanPAC)
    head  : ridge | lda (covariance chung, co về đẳng hướng)     -- cả hai chỉ cần thống kê cộng dồn, không cần mẫu cũ
    đối chứng: CA đầy đủ (mean + cov 768x768 mỗi lớp, train lại head bằng SGD, dùng align_head của repo)
Siêu tham số chọn trên validation tách từ train; test chỉ chấm cấu hình đã chọn (train lại trên toàn bộ train).
ĐẠT (mỗi dataset): ứng viên có ánh xạ tốt nhất hơn (a) bản không ánh xạ cùng head và (b) CA đầy đủ, đều >= --margin điểm.
Số ở đây KHÔNG so trực tiếp được với A_last của pipeline (không có định tuyến, một không gian đặc trưng).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

LAM_GRID = [10.0 ** k for k in range(-7, 3)]     # λ tương đối: λ = rel * tr(G)/M (ridge) hoặc rel * tr(Σ_w)/M (lda)
GAMMA_MULTS = [0.25, 0.5, 1.0, 2.0]              # rff: gamma = hệ số / median(||x-x'||^2)
CA_LRS = [0.005, 0.02, 0.05]
CA_INITS = ["zero", "lda"]                       # lda: head khởi tạo từ nghiệm LDA (cho đối chứng CA một khởi đầu mạnh)


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- đặc trưng
def train_task0(config, run_dir, seed, device, workers):
    """Chỉ train task đầu, đúng thứ tự của trainer.py, để có <run_dir>/checkpoints/task0.pt (khi không còn snapshot cũ)."""
    import logging
    from trainer import _set_random
    from models.qkd import Learner
    from utils.data_manager import DataManager
    args = json.load(open(config, encoding="utf-8"))
    args.update(seed=seed, device=[torch.device(device)], save_dir=run_dir, num_workers=workers)
    args.setdefault("exp", "gate")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s => %(message)s", stream=sys.stdout)
    _set_random(seed)
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    Learner(args).incremental_train(dm)
    say(f"[train] đã lưu {os.path.join(run_dir, 'checkpoints', 'task0.pt')}")


def load_features(a):
    """Trả (Xtr, ytr, Xte, yte, meta). Cache trong --out để chạy lại không trích lại."""
    if a.features:
        C = torch.load(a.features, map_location=a.device)
        return C["Ftr"], C["ytr"], C["Fte"], C["yte"], C.get("meta", {"dataset": "file"})
    from models.qkd import Learner
    from utils.data_manager import DataManager
    from eval_modes import extract, _git_commit

    cfg_path = a.config
    if a.run_dir and os.path.exists(os.path.join(a.run_dir, "config.json")):
        cfg_path = os.path.join(a.run_dir, "config.json")          # đúng cấu hình adapter của snapshot
    args = json.load(open(cfg_path, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    cache =os.path.join(a.out, f"features_gate_{args['dataset']}_seed{a.seed}_{a.space}.pt")
    if os.path.exists(cache):
        say(f"[extract] dùng cache {cache}")
        C = torch.load(cache, map_location=a.device)
        return C["Ftr"], C["ytr"], C["Fte"], C["yte"], C["meta"]
    dev = torch.device(a.device)
    if a.space == "a1" and a.train_task0:
        assert a.run_dir, "--train_task0 cần --run_dir để lưu snapshot"
        if not os.path.exists(os.path.join(a.run_dir, "checkpoints", "task0.pt")):
            say("[train] không có snapshot task0 -> train task đầu")
            train_task0(a.config, a.run_dir, a.seed, a.device, a.workers)
    args.update(seed=a.seed, device=[dev], save_dir=None)
    args.setdefault("exp", "gate")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], a.seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    net = Learner(args)._network.eval()
    adapter = None
    if a.space == "a1":
        assert a.run_dir, "--space a1 cần --run_dir (thư mục có checkpoints/task0.pt), hoặc dùng --space backbone"
        ck = torch.load(os.path.join(a.run_dir, "checkpoints", "task0.pt"), map_location="cpu")
        adapter = net.new_adapter().to(dev)
        adapter.load_state_dict(ck["adapter"])
        adapter.eval()
    t0 = time.time()
    classes = np.arange(0, dm.nb_classes)
    Ftr, ytr = extract(net, dm.get_dataset(classes, source="train", mode="test"), adapter, a.bs, a.workers, dev)
    Fte, yte = extract(net, dm.get_dataset(classes, source="test", mode="test"), adapter, a.bs, a.workers, dev)
    meta = {"dataset": args["dataset"], "seed": a.seed, "space": a.space, "run_dir": a.run_dir, "commit": _git_commit()}
    torch.save({"Ftr": Ftr.cpu(), "ytr": ytr.cpu(), "Fte": Fte.cpu(), "yte": yte.cpu(), "meta": meta}, cache + ".tmp")
    os.replace(cache + ".tmp", cache)
    say(f"[extract] train {tuple(Ftr.shape)} | test {tuple(Fte.shape)} | {time.time() - t0:.0f} s -> {cache}")
    del net
    return Ftr, ytr, Fte, yte, meta


def split_val(y, frac, seed):
    """Chỉ số (fit, val) phân tầng theo lớp; mỗi lớp giữ ít nhất 2 mẫu cho fit (torch.cov)."""
    g = torch.Generator().manual_seed(seed)
    fit, val = [], []
    for c in torch.unique(y.cpu()).tolist():
        idx = torch.nonzero(y.cpu() == c).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        nv = min(max(1, int(round(frac * len(idx)))), max(len(idx) - 2, 0))
        val.append(idx[:nv])
        fit.append(idx[nv:])
    return torch.cat(fit).to(y.device), torch.cat(val).to(y.device)


def preprocess(X, kind):
    """raw | l2 (chuẩn hoá độ dài rồi nhân sqrt(D) để mỗi chiều cỡ 1, giữ nguyên tác dụng của +1e-3·I trong cov)."""
    if kind == "raw":
        return X.float()
    return (torch.nn.functional.normalize(X.float(), dim=1) * X.shape[1] ** 0.5)


# ----------------------------------------------------------------------------- ánh xạ
def median_sqdist(X, seed, n=2000):
    g = torch.Generator().manual_seed(seed)
    S = X[torch.randperm(len(X), generator=g)[:n].to(X.device)].double()
    d2 = torch.pdist(S) ** 2
    return float(d2.median())


def make_map(kind, gamma_mult, M, D, med2, seed, device):
    """Trả hàm X [n,D] -> H [n,M] float32. 'none' trả nguyên X."""
    if kind == "none":
        return lambda X: X
    g = torch.Generator().manual_seed(1000 + seed)
    W = torch.randn(D, M, generator=g).to(device)
    if kind == "relu":
        fn = lambda Z: torch.relu(Z @ W)
    else:
        gamma = gamma_mult / med2                      # k(x,x') = exp(-gamma ||x-x'||^2)  <=>  w ~ N(0, 2 gamma I)
        W = W * (2.0 * gamma) ** 0.5
        b = (torch.rand(M, generator=g) * 2 * np.pi).to(device)
        fn = lambda Z: torch.cos(Z @ W + b) * (2.0 / M) ** 0.5
    return lambda X: torch.cat([fn(X[i:i + 4096]) for i in range(0, len(X), 4096)])


# ----------------------------------------------------------------------------- head dạng đóng từ thống kê cộng dồn
@torch.no_grad()
def accumulate(H, y, C, balanced, chunk=2048):
    """(n [C], S [C,M] tổng theo lớp, G [M,M] = Σ v_y h hᵀ). Cộng dồn được qua các task, không cần mẫu cũ."""
    dev, M = H.device, H.shape[1]
    n = torch.bincount(y, minlength=C).double()
    v = (n.mean() / n.clamp_min(1)) if balanced else torch.ones(C, dtype=torch.float64, device=dev)
    S = torch.zeros(C, M, dtype=torch.float64, device=dev)
    G = torch.zeros(M, M, dtype=torch.float64, device=dev)
    for i in range(0, len(H), chunk):
        h, yy = H[i:i + chunk].double(), y[i:i + chunk]
        S.index_add_(0, yy, h)
        hv = h * v[yy].sqrt()[:, None]
        G += hv.t() @ hv
    return n, S, G, v


def chol_solve(A, lam, B):
    """(A + lam I)^-1 B; trả None nếu không xác định dương."""
    A = A.clone()
    A.diagonal().add_(lam)
    L, info = torch.linalg.cholesky_ex(A)
    if int(info) != 0:
        return None
    return torch.cholesky_solve(B, L)


@torch.no_grad()
def ridge_solver(n, S, G, v):
    """Ridge lên one-hot, bias không bị phạt. Trả hàm rel -> (W [M,C], b [C]) hoặc None."""
    w = v * n
    N = w.sum()
    hbar = (v[:, None] * S).sum(0) / N
    ybar = w / N
    Gc = G - N * torch.outer(hbar, hbar)
    Cc = (v[:, None] * S).t() - N * torch.outer(hbar, ybar)
    scale = float(Gc.diagonal().sum()) / Gc.shape[0]

    def solve(rel):
        W = chol_solve(Gc, rel * scale, Cc)
        return None if W is None else (W, ybar - hbar @ W)
    return solve


@torch.no_grad()
def lda_solver(n, S, G):
    """LDA, Σ_w chung + rel·tr(Σ_w)/M·I. G phải là tổng KHÔNG cân bằng."""
    mu = S / n[:, None]
    Sw = (G - (mu * n[:, None]).t() @ mu) / (n.sum() - len(n))
    scale = float(Sw.diagonal().sum()) / Sw.shape[0]

    def solve(rel):
        W = chol_solve(Sw, rel * scale, mu.t())
        return None if W is None else (W, -0.5 * (mu * W.t()).sum(1))
    return solve


def solvers(H, y, C):
    """[(head, balanced, solve)] cho một tập đặc trưng."""
    n, S, G, v = accumulate(H, y, C, balanced=False)
    out = [("lda", False, lda_solver(n, S, G)), ("ridge", False, ridge_solver(n, S, G, v))]
    n2, S2, G2, v2 = accumulate(H, y, C, balanced=True)
    out.append(("ridge", True, ridge_solver(n2, S2, G2, v2)))
    return out


@torch.no_grad()
def predict(H, W, b, chunk=4096):
    return torch.cat([(H[i:i + chunk].double() @ W + b).argmax(1) for i in range(0, len(H), chunk)])


def stat_mib(method, C, D, M):
    """Bộ nhớ (MiB, fp32) của thống kê phải giữ giữa các task."""
    if method == "ca":
        floats = C * (D + D * D)
    else:                                              # ridge/lda: một ma trận dim x dim + tổng/mean theo lớp
        dim = D if method == "none" else M
        floats = dim * dim + C * dim
    return floats * 4 / 2 ** 20


# ----------------------------------------------------------------------------- CA đầy đủ (đối chứng)
def run_ca(X, y, C, lr, init, epochs, batch_size, seed, ca_fn=None):
    from models.qkd import align_head
    from eval_modes import class_stats
    dev = X.device
    mean, cov = class_stats(X, y, range(C), "covariance", dev)
    head = nn.Linear(X.shape[1], C).to(dev)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        if init == "lda":
            n, S, G, _ = accumulate(X, y, C, balanced=False)
            sol = lda_solver(n, S, G)(1e-2)
            head.weight.copy_(sol[0].t())
            head.bias.copy_(sol[1])
    torch.manual_seed(seed)
    with torch.enable_grad():
        align_head(head, mean, cov, C, dev, lr, epochs, batch_size * 5, "covariance")
    return head.weight.detach().t().double(), head.bias.detach().double()


# ----------------------------------------------------------------------------- chạy một dataset
def accuracy(pred, y):
    return float((pred == y).float().mean()) * 100


def paired(a_correct, b_correct):
    """(chênh trung bình, sai số chuẩn) theo từng mẫu test, điểm phần trăm."""
    d = (a_correct - b_correct) * 100
    return float(d.mean()), float(d.std(unbiased=True) / d.numel() ** 0.5)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    Xtr, ytr, Xte, yte, meta = load_features(a)
    dev = torch.device(a.device)
    Xtr, ytr, Xte, yte = Xtr.to(dev), ytr.to(dev).long(), Xte.to(dev), yte.to(dev).long()
    C, D = int(ytr.max()) + 1, Xtr.shape[1]
    ifit, ival = split_val(ytr, a.val_frac, a.seed)
    yfit, yval = ytr[ifit], ytr[ival]
    say(f"[data] {meta.get('dataset')} | C={C} D={D} | fit {len(ifit)} val {len(ival)} test {len(yte)}")

    # ---- 1. chọn siêu tham số của ridge/lda trên validation
    trials = []
    for pre in a.pre:
        X = preprocess(Xtr, pre)
        Xfit, Xval = X[ifit], X[ival]
        med2 = median_sqdist(Xfit, a.seed)
        specs = [("none", None)] + [("rff", g) for g in GAMMA_MULTS] + [("relu", None)]
        for kind, gm in specs:
            t0 = time.time()
            phi = make_map(kind, gm, a.M, D, med2, 0, dev)
            Hfit, Hval = phi(Xfit), phi(Xval)
            best_here = 0.0
            for head, bal, solve in solvers(Hfit, yfit, C):
                for rel in LAM_GRID:
                    sol = solve(rel)
                    if sol is None:
                        continue
                    acc = accuracy(predict(Hval, *sol), yval)
                    best_here = max(best_here, acc)
                    trials.append({"pre": pre, "map": kind, "gamma_mult": gm, "head": head, "balanced": bal, "lam_rel": rel, "val": acc})
            say(f"[val] pre={pre} map={kind} gm={gm} best={best_here:.2f} ({time.time() - t0:.0f} s)")
            del Hfit, Hval

    # ---- 2. chọn cấu hình CA trên validation
    ca_trials = []
    for pre in a.pre:
        X = preprocess(Xtr, pre)
        for lr in CA_LRS:
            for init in CA_INITS:
                t0 = time.time()
                W, b = run_ca(X[ifit], yfit, C, lr, init, a.ca_epochs, a.ca_batch, a.seed)
                acc = accuracy(predict(X[ival], W, b), yval)
                ca_trials.append({"pre": pre, "lr": lr, "init": init, "val": acc})
                say(f"[val] CA pre={pre} lr={lr} init={init} val={acc:.2f} ({time.time() - t0:.0f} s)")

    best = lambda rows: max(rows, key=lambda r: r["val"])
    base = {h: best([t for t in trials if t["map"] == "none" and t["head"] == h]) for h in ("lda", "ridge")}
    per_map = {m: best([t for t in trials if t["map"] == m]) for m in ("rff", "relu")}
    cand = best(list(per_map.values()))
    ca = best(ca_trials)

    # ---- 3. train lại trên toàn bộ train, chấm test
    def eval_closed(cfg, map_seed=0):
        X, T = preprocess(Xtr, cfg["pre"]), preprocess(Xte, cfg["pre"])
        med2 = median_sqdist(X[ifit], a.seed)
        phi = make_map(cfg["map"], cfg["gamma_mult"], a.M, D, med2, map_seed, dev)
        H = phi(X)
        solve = next(s for h, bal, s in solvers(H, ytr, C) if h == cfg["head"] and bal == cfg["balanced"])
        sol = solve(cfg["lam_rel"])
        assert sol is not None, f"Cholesky thất bại khi train lại: {cfg}"
        return (predict(phi(T), *sol) == yte).float()

    results = {}
    for h, cfg in base.items():
        ok = eval_closed(cfg)
        results[f"none+{h}"] = {"cfg": cfg, "test": float(ok.mean()) * 100, "mib": stat_mib("none", C, D, a.M), "_ok": ok}
    for m, cfg in per_map.items():
        oks = torch.stack([eval_closed(cfg, s) for s in range(a.map_seeds)])
        accs = oks.mean(1) * 100
        results[f"{m}+{cfg['head']}"] = {"cfg": cfg, "test": float(accs.mean()), "test_std_map_seed": float(accs.std(unbiased=False)),
                                         "mib": stat_mib(m, C, D, a.M), "_ok": oks.mean(0)}
    Xca, Tca = preprocess(Xtr, ca["pre"]), preprocess(Xte, ca["pre"])
    Wc, bc = run_ca(Xca, ytr, C, ca["lr"], ca["init"], a.ca_epochs, a.ca_batch, a.seed)
    okc = (predict(Tca, Wc, bc) == yte).float()
    results["ca_full"] = {"cfg": ca, "test": float(okc.mean()) * 100, "mib": stat_mib("ca", C, D, a.M), "_ok": okc}

    ck, bk = f"{cand['map']}+{cand['head']}", f"none+{cand['head']}"
    d_base, se_base = paired(results[ck]["_ok"], results[bk]["_ok"])
    d_ca, se_ca = paired(results[ck]["_ok"], results["ca_full"]["_ok"])
    verdict = {"candidate": ck, "same_head_base": bk, "margin": a.margin,
               "delta_vs_same_head": d_base, "se_vs_same_head": se_base,
               "delta_vs_ca_full": d_ca, "se_vs_ca_full": se_ca,
               "passed": bool(d_base >= a.margin and d_ca >= a.margin)}
    for r in results.values():
        r.pop("_ok")

    edge = []
    for name, r in results.items():
        c = r["cfg"]
        if "lam_rel" in c and c["lam_rel"] in (LAM_GRID[0], LAM_GRID[-1]):
            edge.append(f"{name}: lam_rel={c['lam_rel']:g} ở biên lưới")
        if c.get("gamma_mult") in (GAMMA_MULTS[0], GAMMA_MULTS[-1]):
            edge.append(f"{name}: gamma_mult={c['gamma_mult']} ở biên lưới")

    out = {"meta": dict(meta, seed=a.seed, M=a.M, val_frac=a.val_frac, ca_epochs=a.ca_epochs, map_seeds=a.map_seeds, n_test=len(yte)),
           "results": results, "verdict": verdict, "edge_warnings": edge, "trials": trials, "ca_trials": ca_trials}
    stem = os.path.join(a.out, f"gate_{meta.get('dataset')}_seed{a.seed}_{meta.get('space', 'file')}")
    json.dump(out, open(stem + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(stem + ".md", "w", encoding="utf-8").write(to_markdown(out))
    say(to_markdown(out))
    say(f"[output] {stem}.json / .md")
    return out


def to_markdown(out):
    m, v = out["meta"], out["verdict"]
    L = [f"## {m.get('dataset')} · seed {m.get('seed')} · đặc trưng {m.get('space')} · M={m['M']}", "",
         "| phương án | A_last test | MiB | tiền xử lý | cấu hình chọn trên val | val |", "|---|---|---|---|---|---|"]
    for name, r in out["results"].items():
        c = r["cfg"]
        if name == "ca_full":
            desc = f"lr={c['lr']}, init={c['init']}"
        else:
            desc = f"λ_rel={c['lam_rel']:g}" + (", cân bằng" if c["balanced"] else "") + (f", gm={c['gamma_mult']}" if c["gamma_mult"] else "")
        std = f" ± {r['test_std_map_seed']:.2f}" if "test_std_map_seed" in r else ""
        L.append(f"| {name} | {r['test']:.2f}{std} | {r['mib']:.1f} | {c['pre']} | {desc} | {c['val']:.2f} |")
    L += ["", f"Ứng viên (chọn trên val): **{v['candidate']}**",
          f"- so với {v['same_head_base']}: {v['delta_vs_same_head']:+.2f} ± {v['se_vs_same_head']:.2f} điểm",
          f"- so với CA đầy đủ: {v['delta_vs_ca_full']:+.2f} ± {v['se_vs_ca_full']:.2f} điểm",
          f"- ngưỡng {v['margin']} điểm cho cả hai -> **{'ĐẠT' if v['passed'] else 'KHÔNG ĐẠT'}**"]
    L += [f"- cảnh báo: {w}" for w in out["edge_warnings"]]
    return "\n".join(L) + "\n"


def summarize(folder, n_datasets=2, n_seeds=3):
    """Kết luận theo quy tắc ghi trước:
    - chỉ có 1 seed: ĐẠT khi mọi dataset đạt ở seed đó (-> chạy thêm seed);
    - nhiều seed: ĐẠT khi ở MỌI dataset, trung bình qua n_seeds seed của cả hai chênh lệch đều >= margin."""
    files = sorted(glob.glob(os.path.join(folder, "gate_*.json")))
    assert files, f"Không có gate_*.json trong {folder}"
    outs = [json.load(open(f, encoding="utf-8")) for f in files]
    text = "\n".join(to_markdown(o) for o in outs)
    by_ds = {}
    for o in outs:
        by_ds.setdefault(o["meta"].get("dataset"), []).append(o)
    margin = outs[0]["verdict"]["margin"]
    rows = ["", f"## Tổng hợp theo dataset (ngưỡng {margin})", "",
            "| dataset | số seed | seed đạt riêng lẻ | Δ so cùng head | Δ so CA đầy đủ | CA đầy đủ (test) | ứng viên (test) | ứng viên từng seed |",
            "|---|---|---|---|---|---|---|---|"]
    mean_pass = {}
    for ds, group in by_ds.items():
        group.sort(key=lambda o: o["meta"]["seed"])
        arr = {k: np.array([o["verdict"][k] for o in group]) for k in ("delta_vs_same_head", "delta_vs_ca_full")}
        ca = np.array([o["results"]["ca_full"]["test"] for o in group])
        cand = np.array([o["results"][o["verdict"]["candidate"]]["test"] for o in group])
        ms = lambda x: f"{x.mean():+.2f} ± {x.std():.2f}"
        rows.append(f"| {ds} | {len(group)} | {sum(o['verdict']['passed'] for o in group)}/{len(group)} | {ms(arr['delta_vs_same_head'])} | "
                    f"{ms(arr['delta_vs_ca_full'])} | {ca.mean():.2f} ± {ca.std():.2f} | {cand.mean():.2f} ± {cand.std():.2f} | "
                    + ", ".join(f"{o['meta']['seed']}: {o['verdict']['candidate']}" for o in group) + " |")
        mean_pass[ds] = bool(arr["delta_vs_same_head"].mean() >= margin and arr["delta_vs_ca_full"].mean() >= margin)
    counts = sorted({len(g) for g in by_ds.values()})
    if len(by_ds) < n_datasets:
        end = f"Mới có {len(by_ds)} dataset: chưa kết luận được."
    elif counts == [1]:
        n_pass = sum(o["verdict"]["passed"] for o in outs)
        end = (f"Seed đầu ĐẠT ở mọi dataset -> chạy đủ {n_seeds} seed." if n_pass == len(outs)
               else f"KHÔNG ĐẠT ở seed đầu ({n_pass}/{len(outs)} dataset đạt) -> cơ sở cho hướng feature map yếu, dừng.")
    elif counts != [n_seeds]:
        end = f"Chưa đủ {n_seeds} seed ở mọi dataset (đang có {counts}): chưa kết luận được."
    elif all(mean_pass.values()):
        end = f"ĐẠT qua {n_seeds} seed ở mọi dataset -> có cơ sở để thiết kế quantum feature map (phải vượt bản cổ điển tốt nhất)."
    else:
        end = f"KHÔNG ĐẠT qua {n_seeds} seed ({sum(mean_pass.values())}/{len(mean_pass)} dataset đạt) -> dừng hướng feature map."
    text += "\n".join(rows) + f"\n\n**Kết luận cổng:** {end}\n"
    open(os.path.join(folder, "gate_summary.md"), "w", encoding="utf-8").write(text)
    say(text)
    return end


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="exps/<ds>/qkd.json (bị thay bằng <run_dir>/config.json nếu có)")
    ap.add_argument("--run_dir", help="thư mục train có checkpoints/task0.pt (cho --space a1)")
    ap.add_argument("--space", default="a1", choices=["a1", "backbone"])
    ap.add_argument("--train_task0", action="store_true", help="thiếu <run_dir>/checkpoints/task0.pt thì train task đầu (cần --config)")
    ap.add_argument("--features", help="file .pt có Ftr,ytr,Fte,yte (bỏ qua bước trích)")
    ap.add_argument("--out", default="results/G")
    ap.add_argument("--seed", type=int, default=1993)
    ap.add_argument("--M", type=int, default=10000, help="số chiều của ánh xạ ngẫu nhiên")
    ap.add_argument("--map_seeds", type=int, default=3)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--pre", default="raw,l2", type=lambda s: s.split(","))
    ap.add_argument("--ca_epochs", type=int, default=30)
    ap.add_argument("--ca_batch", type=int, default=32, help="batch_size; CA sinh 5*batch mẫu/lớp mỗi epoch")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize", help="thư mục chứa gate_*.json: in kết luận chung rồi thoát")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    summarize(a.summarize) if a.summarize else run(a)
