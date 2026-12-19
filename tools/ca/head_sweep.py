"""Hướng "nén bộ nhớ CA" (T1): train MỘT lần (snapshot), rồi quét nhiều cách xây head từ thống kê lớp — KHÔNG train lại adapter.

    python tools/ca/head_sweep.py --run_dir results/A/cub/train/seed1993 --results_root results [--grid full] [--stages all]

Với mỗi biến thể (CA đầy đủ/chéo/chung/hạng thấp/chéo+hạng thấp/shrinkage, LDA, LDA+shrinkage, ridge/RLS dạng đóng):
  * thống kê lớp (mean, cov) tính trên f(x; A_task(c)) của dữ liệu train (đúng như Learner._collect_stats);
  * head theo từng giai đoạn: hàng lớp mới lấy từ snapshot (head_pre), hàng lớp cũ từ head của CHÍNH biến thể ở giai đoạn trước,
    rồi chạy CA (30 epoch, cùng siêu tham số trong config) trên mẫu sinh từ thống kê đã nén; LDA và ridge là nghiệm đóng (ghi `build_seconds`: thời gian dựng head, để so với 30 epoch SGD của CA);
  * đánh giá với routing gate-select (như suy luận thật) và oracle (tách riêng chất lượng head khỏi lỗi định tuyến).
--stages all  : đủ các giai đoạn -> Ā và A_last (đúng quy trình tuần tự)
--stages last : chỉ giai đoạn cuối (head khởi tạo từ head_pre mọi task rồi CA một lần) -> chỉ A_last, nhanh hơn nhiều.
Bộ nhớ (MiB, fp32) = số float thống kê phải lưu ở giai đoạn cuối (mean + biểu diễn cov + cov chung), xem models/ca_variants.py.
Ra: results_root/H/<dataset>/seed<seed>/sweep.json + sweep.csv (hoặc sweep_shard<k>of<n>.* khi --shard).
Song song: chạy --prepare_only một lần, rồi n tiến trình --shard k/n; plot_acc_mem.py tự gộp các shard.
"""
import argparse
import csv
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

from qkd_modes import Metrics, gate_fid, mix_features, routing_weights, task_ids  # noqa: E402
from runlog import parse_train_log  # noqa: E402
from eval_modes import extract, _git_commit  # noqa: E402
from models.ca_variants import CovModel, align_head_sampler  # noqa: E402
from models.closed_form import lda_head, pooled_cov, ridge_head  # noqa: E402
from models.quant_store import nbytes  # noqa: E402

RANKS = (1, 2, 4, 8, 16, 32, 64)


JITTER = 1e-3               # phần +1e-3·I đã cộng vào cov (như Learner._collect_stats)


def oas_lambda(C, n):
    """Cường độ co OAS (đúng công thức sklearn.covariance.oas). C: covariance không chệch (chia n-1) của n mẫu."""
    S = C.double() * (n - 1) / n                 # sklearn dùng cov chia n
    d = S.shape[0]
    mu2 = (float(S.diagonal().sum()) / d) ** 2
    alpha = float((S ** 2).mean())
    den = (n + 1) * (alpha - mu2 / d)
    return 1.0 if den == 0 else min((alpha + mu2) / den, 1.0)


def shrink_per_class(cov, cnt, lam=None):
    """Co covariance từng lớp về (tr(C_c)/d)·I. lam=None: λ_c theo OAS. Trả (cov mới, {lớp: λ})."""
    out, used = {}, {}
    for c, S in cov.items():
        eye = torch.eye(S.shape[0], device=S.device, dtype=S.dtype)
        C = S - JITTER * eye
        used[c] = oas_lambda(C, cnt[c]) if lam is None else float(lam)
        out[c] = (1 - used[c]) * C + used[c] * (C.diagonal().sum() / S.shape[0]) * eye + JITTER * eye
    return out, used


NU_GRID = (1, 3, 10, 30, 100, 300, 1000)


def loo_loglik(X, P, N, nu):
    """Tổng log-likelihood Gauss bỏ-một-ảnh (bỏ hằng số) của một lớp dưới Σ = (ν·Σ_w + S)/(ν + n - 2) + εI,
    với ảnh bị bỏ ra khỏi cả cov lớp và Σ_w. X [n,d]: đặc trưng lớp (n ≥ 2); P = Σ_c n_c·C_c và N = Σ_c n_c
    trên mọi lớp đã thấy (C_c không chệch, chưa cộng εI); Σ_w = P/N. Công thức hạ hạng 1: một lần Cholesky cho cả lớp."""
    X = X.double()
    n = X.shape[0]
    D = X - X.mean(0)
    S = D.T @ D
    k = n / (n - 1)
    a = (n - 1) / (n - 2) if n > 2 else 0.0                     # hệ số của cov lớp còn lại trong Σ_w
    den = nu + n - 2
    A = (nu * (P + (a - k) * S) / (N - 1) + S) / den + JITTER * torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
    beta = k * (nu * a / (N - 1) + 1) / den
    L = torch.linalg.cholesky(A)
    q = (torch.linalg.solve_triangular(L, D.T, upper=False) ** 2).sum(0)
    rem = (1 - beta * q).clamp_min(1e-12)
    return float(-0.5 * (n * 2 * L.diagonal().log().sum() + (torch.log(rem) + k * k * q / rem).sum()))


def select_nu(Ftr, ytr, cov, cnt, lo, hi):
    """ν₀ của một task: chọn trong NU_GRID bằng loo_loglik trên ảnh train các lớp [lo, hi). Không dùng test."""
    eye = JITTER * torch.eye(Ftr.shape[1], device=Ftr.device, dtype=torch.float64)
    P, N = 0, 0
    for c in range(hi):
        P, N = P + cnt[c] * (cov[c].double() - eye), N + cnt[c]
    score = {nu: sum(loo_loglik(Ftr[ytr == c], P, N, nu) for c in range(lo, hi) if cnt[c] >= 2) for nu in NU_GRID}
    return max(score, key=score.get)


def shrink_to_shared(cov, cnt, nu_of_class, hi):
    """Σ_c = (ν_c·Σ_w + (n_c - 1)·C_c) / (ν_c + n_c - 1) + εI cho các lớp < hi. Trả (cov mới, {lớp: λ_c})."""
    Sw = pooled_cov(cov, cnt, range(hi))
    eye = JITTER * torch.eye(Sw.shape[0], device=Sw.device, dtype=Sw.dtype)
    out, used = {}, {}
    for c in range(hi):
        used[c] = nu_of_class[c] / (nu_of_class[c] + cnt[c] - 1)
        out[c] = (1 - used[c]) * (cov[c] - eye) + used[c] * (Sw - eye) + eye
    return out, used


def build_grid(name):
    """Danh sách biến thể: dict(name, method=ca|lda, kind, rank, shrink, shrink_to). 'core' ~12 biến thể, 'full' ~50."""
    if name == "oas":                                            # đề cương CA-OAS: LDA, CA-Full, CA-Fixed 0.3, CA-OAS
        return [dict(name="lda", method="lda", shrink=0.0)] + \
               [dict(name=f"lda_shr{l}", method="lda", shrink=l) for l in (0.01, 0.05, 0.1, 0.3)] + \
               [dict(name="ca_full", method="ca", kind="full"),
                dict(name="ca_fixed0.3", method="ca", kind="full", class_shrink=0.3),
                dict(name="ca_oas", method="ca", kind="full", class_shrink="oas")]
    if name == "rda":                                            # đề cương co về cov chung theo n_c
        return [dict(name="lda", method="lda", shrink=0.0)] + \
               [dict(name=f"lda_shr{l}", method="lda", shrink=l) for l in (0.01, 0.05, 0.1, 0.3)] + \
               [dict(name="ca_full", method="ca", kind="full"),
                dict(name="ca_full_shr0.7", method="ca", kind="full", shrink=0.7),
                dict(name="ca_oas", method="ca", kind="full", class_shrink="oas"),
                dict(name="ca_rda_loo", method="ca", kind="full", class_shrink="loo")]
    V = [dict(name="ca_full", method="ca", kind="full"),
         dict(name="ca_diag", method="ca", kind="diag"),
         dict(name="ca_shared", method="ca", kind="shared"),
         dict(name="lda", method="lda", shrink=0.0)]
    if name == "quant":                                          # đo ảnh hưởng của lưu fp16/int8 (+ lân cận iso/rank để kiểm tra chọn biến thể)
        bases = [dict(name="ca_full", method="ca", kind="full"), dict(name="lda", method="lda", shrink=0.0),
                 dict(name="lda_shr0.3", method="lda", shrink=0.3)]
        bases += [dict(name=f"ca_lr_r{r}", method="ca", kind="lowrank", rank=r) for r in (4, 8, 16)]
        bases += [dict(name="ca_dlr_r8", method="ca", kind="diag_lowrank", rank=8),
                  dict(name="ca_lr_r4_shr0.5", method="ca", kind="lowrank", rank=4, shrink=0.5),
                  dict(name="ca_lr_r4_shr0.7", method="ca", kind="lowrank", rank=4, shrink=0.7)]
        bases += [dict(name=f"ca_lr_r8_iso{l}", method="ca", kind="lowrank", rank=8, shrink=l, shrink_to="iso") for l in (0.1, 0.2, 0.3, 0.4)]
        return [dict(b, name=b["name"] + sfx, quant=q) for b in bases for sfx, q in (("", None), ("_q16", "fp16"), ("_q8", "int8"))]
    if name == "core":
        V += [dict(name=f"ridge_l{l:g}", method="ridge", lam=l) for l in (1e-3, 1e-2, 1e-1)]
        V += [dict(name=f"ca_lr_r{r}", method="ca", kind="lowrank", rank=r) for r in (4, 16, 64)]
        V += [dict(name=f"ca_dlr_r{r}", method="ca", kind="diag_lowrank", rank=r) for r in (4, 16)]
        V += [dict(name="ca_full_shr0.5", method="ca", kind="full", shrink=0.5),
              dict(name="ca_lr_r16_shr0.5", method="ca", kind="lowrank", rank=16, shrink=0.5),
              dict(name="lda_shr0.1", method="lda", shrink=0.1)]
        return V
    V += [dict(name=f"lda_shr{l}", method="lda", shrink=l) for l in (0.01, 0.05, 0.1, 0.3)]
    V += [dict(name=f"ridge_l{l:g}", method="ridge", lam=l) for l in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)]
    V += [dict(name="ridge_nb_l0.01", method="ridge", lam=1e-2, balanced=False)]       # trọng số theo số mẫu thật (không cân bằng lớp)
    V += [dict(name=f"ca_lr_r{r}", method="ca", kind="lowrank", rank=r) for r in RANKS]
    V += [dict(name=f"ca_dlr_r{r}", method="ca", kind="diag_lowrank", rank=r) for r in RANKS]
    V += [dict(name=f"ca_full_shr{l}", method="ca", kind="full", shrink=l) for l in (0.1, 0.3, 0.5, 0.7, 0.9)]
    V += [dict(name=f"ca_lr_r{r}_shr{l}", method="ca", kind="lowrank", rank=r, shrink=l)
          for r in (4, 8, 16, 32) for l in (0.3, 0.5, 0.7)]
    V += [dict(name=f"ca_lr_r{r}_iso{l}", method="ca", kind="lowrank", rank=r, shrink=l, shrink_to="iso")
          for r in (8, 16, 32) for l in (0.3, 0.6)]
    return V


def make_model(v, mean, cov, cnt, hi):
    return CovModel(mean, cov, cnt, range(hi), v.get("kind", "full"), v.get("rank", 0), v.get("shrink", 0.0),
                    v.get("shrink_to", "shared"), v.get("quant"))


def lda_numel(hi, D):
    return hi * D + D * D


def run(a):
    from models.qkd import Learner
    from utils.data_manager import DataManager

    dev = torch.device(a.device)
    args = json.load(open(a.config or os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = a.seed if a.seed is not None else (args["seed"][0] if isinstance(args["seed"], list) else args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None)
    args.setdefault("exp", "eval")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, nb_cls = args["init_cls"], args["increment"], dm.nb_classes
    ckdir = os.path.join(a.run_dir, "checkpoints")
    T_all = len([f for f in os.listdir(ckdir) if f.startswith("task")])
    assert T_all == dm.nb_tasks, f"Thiếu snapshot: {T_all}/{dm.nb_tasks} trong {ckdir}"
    cks = [torch.load(os.path.join(ckdir, f"task{t}.pt"), map_location="cpu") for t in range(T_all)]
    q_ia = args.get("quantum_input_adapter", True)
    ca_lr, ca_ep, n_per = args.get("ca_lr", 0.005), a.ca_epochs or args.get("crct_epochs", 30), args["batch_size"] * 5

    learner = Learner(args)
    net = learner._network.eval()
    ident = net.quantum_identifier
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())

    # ---- đặc trưng (cache): test qua mọi adapter; train của lớp c qua adapter của task chứa c
    t0 = time.time()
    cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
    if os.path.exists(cache) and not a.no_cache:
        C = torch.load(cache, map_location=dev)
    else:
        C = {}
    test_ds = dm.get_dataset(np.arange(0, nb_cls), source="test", mode="test")
    if "Fte" not in C:
        C["Fte"] = []
        for ad in adapters:
            f, y = extract(net, test_ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
            C["yte"] = y
    if "Ftr" not in C:
        fs, ys = [], []
        for t, ck in enumerate(cks):
            ds = dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test")
            f, y = extract(net, ds, adapters[t], a.bs, a.workers, dev)
            fs.append(f)
            ys.append(y)
        C["Ftr"], C["ytr"] = torch.cat(fs), torch.cat(ys)
    if not a.no_cache and not os.path.exists(cache):
        torch.save(C, cache + ".tmp")
        os.replace(cache + ".tmp", cache)                       # nguyên tử: các shard song song không đọc phải file dở
    if a.prepare_only:
        print(f"[extract] chỉ chuẩn bị cache đặc trưng -> {cache}")
        return None
    Fte, yte, Ftr, ytr = C["Fte"], C["yte"], C["Ftr"], C["ytr"]
    ytask = task_ids(yte.cpu(), init_cls, inc).to(dev)
    print(f"[extract] {time.time() - t0:.0f}s | test N={len(yte)} train N={len(ytr)} T={T_all}")

    # ---- thống kê lớp (giữ trên GPU)
    eye = torch.eye(Ftr.shape[1], device=dev) * 1e-3
    mean, cov, cnt = {}, {}, {}
    for c in range(nb_cls):
        fc = Ftr[ytr == c]
        mean[c], cnt[c] = fc.mean(0), fc.shape[0]
        cov[c] = torch.cov(fc.T) + eye
    D = Ftr.shape[1]

    # ---- đặc trưng đã định tuyến theo giai đoạn (độc lập với head) cho 2 chế độ routing
    ROUT = ("gate-select", "oracle")
    stage_data = {}
    stages = list(range(T_all)) if a.stages == "all" else [T_all - 1]
    for t in stages:
        ck, T, hi = cks[t], t + 1, cks[t]["hi"]
        ident.load_state_dict(ck["identifier"])
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        y, yt = yte[idx], ytask[idx]
        hq = (Fte[0] if q_ia else None)[idx]
        assert q_ia, "head_sweep hiện chỉ hỗ trợ quantum_input_adapter=true (mặc định của repo)"
        fid, sel_gate = gate_fid(ident, hq, T)
        feats = {}
        for r in ROUT:
            W, sel = routing_weights(r, T, yt, fid=fid, sel_gate=sel_gate)
            feats[r] = (mix_features(W, Fte, idx), 100.0 * (sel == yt).float().mean().item())
        stage_data[t] = (y, feats)

    pre_W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    pre_b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    if getattr(a, "export_t2", None):                                              # T2: xuất đặc trưng giai đoạn cuối (nhỏ, chạy T2 không cần backbone/dữ liệu)
        t = T_all - 1
        if t not in stage_data:                                  # --stages last vẫn có; "all" cũng có
            raise SystemExit("export_t2 cần giai đoạn cuối trong stage_data")
        y, feats = stage_data[t]
        out = {"Ftr": Ftr.cpu().half(), "ytr": ytr.cpu(), "yte": y.cpu(), "pre_W": pre_W.cpu(), "pre_b": pre_b.cpu(),
               "n_per": n_per, "ca_lr": ca_lr, "ca_ep": ca_ep, "nb_cls": nb_cls, "seed": seed,
               "dataset": args["dataset"], "init_cls": init_cls, "inc": inc,
               "Fte": {r: feats[r][0].cpu().half() for r in ROUT}, "route_acc": {r: feats[r][1] for r in ROUT}}
        os.makedirs(os.path.dirname(os.path.abspath(a.export_t2)), exist_ok=True)
        torch.save(out, a.export_t2)
        print(f"[export_t2] {a.export_t2} ({os.path.getsize(a.export_t2) / 2 ** 20:.1f} MiB)")
        if getattr(a, "export_only", False):
            return None
    variants = build_grid(a.grid)
    if a.only:
        keep = set(a.only.split(","))
        variants = [v for v in variants if v["name"] in keep]
    sk, sn = (int(x) for x in a.shard.split("/"))
    assert 0 <= sk < sn, a.shard
    variants = variants[sk::sn]                                  # chia vòng tròn cho cân tải giữa các tiến trình
    ref = parse_train_log(os.path.join(a.run_dir, "train.log")) if os.path.exists(os.path.join(a.run_dir, "train.log")) else {}
    nu_task = None
    if any(v.get("class_shrink") == "loo" for v in variants):   # ν₀ mỗi task, chỉ từ ảnh train (lớp đã thấy tới task đó)
        nu_task = [select_nu(Ftr, ytr, cov, cnt, ck["lo"], ck["hi"]) for ck in cks]
        nu_of_class = {c: nu_task[t] for t, ck in enumerate(cks) for c in range(ck["lo"], ck["hi"])}
        print(f"[loo] ν₀ theo task: {nu_task}")
    records = []
    ca_full_mem = nb_cls * (D + D * D) * 4 / 2 ** 20            # theo công thức, để shard nào cũng tính được tỉ lệ
    for v in variants:
        tv = time.time()
        vcov, lams = cov, None
        loo = v.get("class_shrink") == "loo"                     # Σ_w đổi theo giai đoạn nên dựng cov trong vòng lặp
        if v.get("class_shrink") is not None and not loo:                    # co riêng từng lớp TRƯỚC khi sinh mẫu; phần CA giữ nguyên
            vcov, lams = shrink_per_class(cov, cnt, None if v["class_shrink"] == "oas" else v["class_shrink"])
        met = {r: Metrics(init_cls, inc) for r in ROUT}
        Wst, bst = pre_W.clone(), pre_b.clone()                 # trạng thái head của biến thể (mọi lớp), khởi tạo từ head_pre
        last_acc, mem, build_s, build_last = {}, None, 0.0, 0.0
        per_class = None
        for t in range(T_all):
            lo, hi = cks[t]["lo"], cks[t]["hi"]
            final = t == T_all - 1
            if a.stages == "last" and not final:
                continue
            if a.stages == "all":                                # tuần tự: hàng lớp mới từ head_pre, hàng lớp cũ từ head của biến thể
                Wst[lo:hi], bst[lo:hi] = pre_W[lo:hi], pre_b[lo:hi]
            head = nn.Linear(D, nb_cls).to(dev)
            with torch.no_grad():
                head.weight[:hi], head.bias[:hi] = Wst[:hi], bst[:hi]
            do_ca = t > 0
            torch.manual_seed(seed * 1000 + t)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            tb = time.time()
            if v["method"] in ("lda", "ridge"):
                if do_ca:
                    if v["method"] == "lda":
                        lda_head(head, mean, cov, cnt, hi, v.get("shrink", 0.0), v.get("quant"))
                    else:
                        ridge_head(head, mean, cov, cnt, hi, v["lam"], v.get("balanced", True))
                nm, nq = lda_numel(hi, D), hi + 1
            else:
                if loo:
                    vcov, lams = shrink_to_shared(cov, cnt, nu_of_class, hi)
                m = make_model(v, mean, vcov, cnt, hi)
                if do_ca:
                    align_head_sampler(head, m.sample, hi, dev, ca_lr, ca_ep, n_per)
                nm, nq = m.numel(), m.n_qtensors()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - tb
            build_s += dt
            build_last = dt
            with torch.no_grad():
                Wst[:hi], bst[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
                y, feats = stage_data[t]
                for r in ROUT:
                    f, racc = feats[r]
                    pred = (f @ head.weight[:hi].t() + head.bias[:hi]).argmax(-1)
                    if a.stages == "all":
                        met[r].add(pred.cpu().numpy(), y.cpu().numpy(), lo, racc)
                    else:
                        last_acc[r] = 100.0 * (pred == y).float().mean().item()
            if final:
                mem, memq = nm, nq
                if a.grid == "rda":                              # độ chính xác từng lớp (gate-select) để xem theo số ảnh
                    f = stage_data[t][1]["gate-select"][0]
                    ok = ((f @ head.weight[:hi].t() + head.bias[:hi]).argmax(-1) == stage_data[t][0]).float()
                    per_class = [round(100.0 * ok[stage_data[t][0] == c].mean().item(), 2) for c in range(hi)]
        rec = {"variant": v["name"], "method": v["method"], "kind": v.get("kind"), "rank": v.get("rank"),
               "shrink": v.get("shrink", 0.0), "shrink_to": v.get("shrink_to"), "mem_floats": int(mem), "quant": v.get("quant") or "fp32",
               "mem_mib": round(nbytes(mem, v.get("quant"), memq) / 2 ** 20, 3), "seconds": round(time.time() - tv, 1),
               "build_seconds": round(build_s, 3), "build_seconds_last": round(build_last, 3)}
        for r in ROUT:
            if a.stages == "all":
                s = met[r].summary()
                rec[r] = {"A": s["A"], "A_last": s["AB"], "curve": s["top1_curve"]}
            else:
                rec[r] = {"A": None, "A_last": round(last_acc[r], 2), "curve": None}
        if lams:
            x, n = np.array(list(lams.values())), np.array([cnt[c] for c in lams])
            rec["lambda"] = {"min": round(float(x.min()), 4), "median": round(float(np.median(x)), 4), "max": round(float(x.max()), 4)}
            rec["n_per_class"] = {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}
        if per_class:
            rec["per_class_last"], rec["n_c"] = per_class, [cnt[c] for c in range(len(per_class))]
        if loo:
            rec["nu_task"] = nu_task
        records.append(rec)
        g = rec["gate-select"]
        print(f"[{v['name']:<22}] mem={rec['mem_mib']:>9.2f} MiB | gate: A={g['A']} last={g['A_last']} | "
              f"oracle last={rec['oracle']['A_last']} | {rec['seconds']}s")
    for rec in records:
        rec["ratio_vs_ca_full"] = round(rec["mem_mib"] / ca_full_mem, 5)

    out = os.path.join(a.results_root, "H", args["dataset"], f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    meta = {"dataset": args["dataset"], "seed": seed, "stages": a.stages, "grid": a.grid, "ca_epochs": ca_ep,
            "n_classes": nb_cls, "D": D, "n_tasks": T_all, "commit": _git_commit(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "train_log_top1_curve": ref.get("curve"), "train_log_A": ref.get("avg"),
            "memory_definition": "float32 (biến thể *_q16 = fp16, *_q8 = int8 + 1 hệ số fp32/tensor); mean theo lớp + biểu diễn cov (+ cov chung/đẳng hướng nếu shrink) ở giai đoạn cuối; "
                                 "cov dày D*D (không tính nửa tam giác); không tính backbone/adapter/head"}
    suffix = "" if sn == 1 else f"_shard{sk}of{sn}"
    meta["shard"] = a.shard
    json.dump({"meta": meta, "records": records}, open(os.path.join(out, f"sweep{suffix}.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    with open(os.path.join(out, f"sweep{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "method", "kind", "rank", "shrink", "shrink_to", "mem_mib", "ratio_vs_ca_full",
                    "A_gate", "Alast_gate", "A_oracle", "Alast_oracle", "seconds", "build_s", "build_s_last"])
        for r in records:
            w.writerow([r["variant"], r["method"], r["kind"], r["rank"], r["shrink"], r["shrink_to"], r["mem_mib"],
                        r["ratio_vs_ca_full"], r["gate-select"]["A"], r["gate-select"]["A_last"], r["oracle"]["A"],
                        r["oracle"]["A_last"], r["seconds"], r["build_seconds"], r["build_seconds_last"]])
    cf = next((r for r in records if r["variant"] == "ca_full"), None)
    if cf and ref.get("curve") and a.stages == "all":
        d = np.abs(np.array(cf["gate-select"]["curve"]) - np.array(ref["curve"]))
        print(f"[check] ca_full (sweep) vs log huấn luyện: max|Δ top1|={d.max():.2f} điểm, "
              f"ΔĀ={abs(cf['gate-select']['A'] - ref['avg']):.2f} (khác nhau do RNG/thứ tự lấy mẫu; vài phần mười điểm là bình thường)")
    print("[output]", out)
    return records


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--grid", default="core", choices=["core", "full", "quant", "oas", "rda"])
    ap.add_argument("--only", default=None, help="vd ca_full,lda,ca_lr_r16 (lọc theo tên biến thể)")
    ap.add_argument("--stages", default="all", choices=["all", "last"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ca_epochs", type=int, default=None, help="mặc định: crct_epochs trong config")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--shard", default="0/1", help="k/n: chỉ chạy biến thể thứ k, k+n, ... (chạy n tiến trình song song rồi gộp)")
    ap.add_argument("--export_t2", default=None, help="ghi đặc trưng giai đoạn cuối (fp16) cho tools/ca/t2_gauss.py")
    ap.add_argument("--export_only", action="store_true", help="chỉ xuất --export_t2 rồi thoát, không quét biến thể")
    ap.add_argument("--prepare_only", action="store_true", help="chỉ trích đặc trưng + ghi cache (chạy trước khi mở các shard)")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
