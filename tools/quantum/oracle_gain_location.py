"""Khoảng dư khi biết đúng task nằm ở đâu? Chỉ suy luận trên snapshot cũ, giai đoạn cuối, KHÔNG train adapter.

    python tools/quantum/oracle_gain_location.py --run_dir <run có checkpoints/ + config.json> --out results/OG
    python tools/quantum/oracle_gain_location.py --summarize results/OG

Bảng 1: chia ảnh test theo router ridge đoán đúng / sai task, so các cấu hình trên CÙNG nhóm ảnh.
Bảng 2: biết task thật, {đặc trưng A_1, đặc trưng adapter của task} x {head trên mọi lớp, head chỉ trên các lớp của task}.

Head (mỗi loại có bản pipeline = thống kê qua adapter của task, và bản A_1 = thống kê qua A_1):
  ca_saved  head sau CA lưu trong snapshot (bản pipeline); bản A_1 dựng CA tuần tự trên thống kê A_1 như a1_only.py   [chính]
  ca_rerun  bản pipeline chạy lại CA với cùng nhiễu như bản A_1 (kiểm ảnh hưởng của nhiễu CA)
  gauss0.7  dạng đóng: log N(x; mean_c, 0.3 C_c + 0.7 Sigma_w), prior đều. Đây là head BẬC HAI, không phải LDA.

Router ridge: hồi quy ridge one-hot task trên f(x; A_1), lambda = 1 cố định. Chỉ cần tổng X'X và X'Y, cộng dồn được qua các task nên
KHÔNG cần lưu ảnh cũ. Fit trên ảnh train thật (không phải mẫu sinh), không nhìn test. Cùng công thức route_rebuild.py.

Đại lượng (điểm % đóng góp vào A_last, chia cho TỔNG số ảnh test):
  G_correct = tổng (đúng task - A_1) trên nhóm router đúng ; G_wrong = như vậy trên nhóm router sai
  C_wrong   = tổng (router chọn - A_1) trên nhóm router sai
A_1 có hai bản: head của pipeline (cùng head, chỉ đổi adapter) và head riêng của A_1 (hệ thống chỉ-adapter-đầu thật). Bản chính: head riêng.
"""
import argparse
import json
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

# ---- quy tắc ghi TRƯỚC khi chạy
PRIMARY = ("cifar224", "imagenetr")      # dataset dùng để kết luận; CUB chỉ mô tả (2358 ảnh test)
MIN_EFFECT = 0.3                         # điểm A_last
SHARE_WRONG = 0.70                       # G_wrong chiếm từ mức này trở lên của khoảng dư
MIN_OWN = 0.5                            # bảng 2: adapter riêng hơn A_1 trong phạm vi một task
CI_MAIN = 98.75                          # 2 đại lượng chính x 2 dataset, Bonferroni cho mức 95%
N_RANDOM = 5
HEADS = ("ca_saved", "ca_rerun", "gauss0.7")
SHRINK = 0.7
# A_last đã đo (data/route_rebuild_cub_seed*.json): head lưu trong snapshot, giai đoạn cuối
EXPECT = {("cub", 1993): {"ridge": 89.57, "gate": 89.31, "oracle": 90.59},
          ("cub", 1994): {"ridge": 89.61, "gate": 89.78, "oracle": 91.22},
          ("cub", 1995): {"ridge": 89.19, "gate": 89.14, "oracle": 90.46}}
TOL_EXPECT, TOL_LOG = 0.10, 0.30


# ------------------------------------------------------------------ hàm thuần
@torch.no_grad()
def linear_scores(F, W, b):
    return F @ W.t() + b


@torch.no_grad()
def gauss_scorer(mean, cov, cnt, shrink):
    """Trả hàm F -> log mật độ [N, C] (bỏ hằng số) với Sigma_c = (1-shrink) C_c + shrink Sigma_w."""
    C = len(mean)
    N = sum(cnt[c] for c in range(C))
    Sw = sum(cnt[c] * cov[c].double() for c in range(C)) / N
    Ls, mus, lds = [], [], []
    for c in range(C):
        L = torch.linalg.cholesky((1 - shrink) * cov[c].double() + shrink * Sw)
        Ls.append(L.float())
        mus.append(mean[c])
        lds.append(float(L.diagonal().log().sum()))

    def score(F):
        out = []
        for L, m, ld in zip(Ls, mus, lds):
            z = torch.linalg.solve_triangular(L, (F - m).t(), upper=False)
            out.append(-0.5 * (z ** 2).sum(0) - ld)
        return torch.stack(out, 1)
    return score


def boot(values, level, n_boot=10000, seed=0):
    """Trung bình và khoảng tin cậy bootstrap (điểm %) theo ảnh. Lấy lại mẫu chính xác qua số đếm của từng giá trị khác nhau."""
    v = np.round(np.asarray(values, dtype=float), 9)
    u, k = np.unique(v, return_counts=True)
    m = np.random.default_rng(seed).multinomial(len(v), k / len(v), size=n_boot) @ u / len(v) * 100
    a = (100 - level) / 2
    return {"mean": round(100 * float(v.mean()), 3), "lo": round(float(np.percentile(m, a)), 3), "hi": round(float(np.percentile(m, 100 - a)), 3)}


def contributions(cor, right, a1):
    """Vector theo ảnh; trung bình của mỗi vector = đóng góp vào A_last. right: router đoán đúng task."""
    r, d = right.astype(float), cor["oracle"] - cor[a1]
    return {"gap": d, "G_correct": d * r, "G_wrong": d * (1 - r), "C_wrong": (cor["ridge"] - cor[a1]) * (1 - r)}


# ------------------------------------------------------------------ một run
def build_ca_head(st, cks, n_cls, D, seed, hp, dev, shrink=0.0):
    """CA đầy đủ, tuần tự qua các task (cùng thủ tục và cùng seed nhiễu như a1_only.build_and_eval). Trả (W, b) giai đoạn cuối."""
    from a1_only import make_model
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
            align_head_sampler(head, make_model({"method": "ca", "kind": "full", "shrink": shrink}, mean, cov, cnt, hi).sample, hi, dev, ca_lr, ca_ep, n_per)
        with torch.no_grad():
            W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
    return W, b


def run(a):
    from a1_only import CACHE_TOL, stats
    from eval_modes import _git_commit, extract
    from models.qkd import Learner
    from qkd_modes import gate_fid, task_ids
    from route_rebuild import ridge_task
    from runlog import parse_train_log
    from utils.data_manager import DataManager

    t0 = time.time()
    dev = torch.device(a.device)
    args = json.load(open(os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = args["seed"][0] if isinstance(args["seed"], list) else int(args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None, num_workers=a.workers)      # save_dir=None: không ghi đè run cũ
    args.pop("checkpoint_path", None)
    args.setdefault("exp", "eval")
    assert args.get("quantum_input_adapter", True), "chỉ hỗ trợ quantum_input_adapter=true"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, n_cls, T = args["init_cls"], args["increment"], dm.nb_classes, dm.nb_tasks
    paths = [os.path.join(a.run_dir, "checkpoints", f"task{t}.pt") for t in range(T)]
    assert all(os.path.exists(p) for p in paths), f"Thiếu snapshot (cần {T} task): {a.run_dir}"
    cks = [torch.load(p, map_location="cpu") for p in paths]
    net = Learner(args)._network.eval()
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())

    # ---- đặc trưng (chỉ đọc cache cũ, không ghi)
    sets = [dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test") for ck in cks]

    def train_feats(adapter_of):
        out = [extract(net, ds, adapters[adapter_of(t)], a.bs, a.workers, dev) for t, ds in enumerate(sets)]
        return torch.cat([f for f, _ in out]), torch.cat([y for _, y in out])

    cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
    C = torch.load(cache, map_location=dev) if os.path.exists(cache) and not a.no_cache else {}
    F1, y1 = train_feats(lambda t: 0)
    if C:
        n0 = len(sets[0])
        same = "Ftr" in C and C["Ftr"].shape == F1.shape and torch.equal(C["ytr"], y1)
        if not same or float((C["Ftr"][:n0].mean(0) - F1[:n0].mean(0)).abs().max()) > CACHE_TOL:
            print("[cache] KHÔNG khớp đặc trưng trích mới: bỏ cache, trích lại")
            C = {}
    used_cache = bool(C)
    if "Fte" not in C:
        ds, C["Fte"] = dm.get_dataset(np.arange(0, n_cls), source="test", mode="test"), []
        for ad in adapters:
            f, C["yte"] = extract(net, ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
    if "Ftr" not in C:
        C["Ftr"], C["ytr"] = train_feats(lambda t: t)
    Fte, y, N, D = C["Fte"], C["yte"], len(C["yte"]), F1.shape[1]
    yt = task_ids(y.cpu(), init_cls, inc).to(dev)
    ar = torch.arange(N, device=dev)
    print(f"[extract] {time.time() - t0:.0f}s | test N={N} train N={len(y1)} T={T} | cache cũ: {used_cache}")

    # ---- chọn adapter
    ident = net.quantum_identifier
    ident.load_state_dict(cks[-1]["identifier"])
    sel = {"oracle": yt, "a1": torch.zeros_like(yt), "gate": gate_fid(ident, Fte[0], T)[1],
           "ridge": ridge_task(F1, task_ids(y1.cpu(), init_cls, inc).to(dev), T, Fte[0])}
    g = torch.Generator().manual_seed(seed)
    rnd = [torch.randint(0, T, (N,), generator=g).to(dev) for _ in range(N_RANDOM)]
    in_task = torch.stack([task_ids(torch.arange(n_cls), init_cls, inc) == t for t in range(T)]).to(dev)[yt]      # [N, C]: lớp thuộc task thật

    # ---- head
    st = {"pipe": stats(C["Ftr"], C["ytr"], n_cls), "a1": stats(F1, y1, n_cls)}
    hp = (args.get("ca_lr", 0.005), a.ca_epochs or args.get("crct_epochs", 30), args["batch_size"] * 5)
    t1 = time.time()
    Wp, bp = build_ca_head(st["pipe"], cks, n_cls, D, seed, hp, dev)
    Wa, ba = build_ca_head(st["a1"], cks, n_cls, D, seed, hp, dev)
    Ws, bs = cks[-1]["head_post_W"].to(dev), cks[-1]["head_post_b"].to(dev)
    lin = lambda W, b: (lambda F: linear_scores(F, W, b))
    heads = {"ca_saved": (lin(Ws, bs), lin(Wa, ba)), "ca_rerun": (lin(Wp, bp), lin(Wa, ba)),
             "gauss0.7": (gauss_scorer(*st["pipe"], SHRINK), gauss_scorer(*st["a1"], SHRINK))}
    print(f"[head] {time.time() - t1:.0f}s")

    per_image, records = {}, {}
    ok = lambda S: (S.argmax(1) == y).cpu().numpy().astype(np.uint8)
    for h, (f_pipe, f_a1) in heads.items():
        S = torch.stack([f_pipe(F) for F in Fte])                      # [T, N, C] điểm head pipeline trên đặc trưng của từng adapter
        S1 = f_a1(Fte[0])
        cut = lambda X: X.masked_fill(~in_task, float("-inf"))
        cor = {"a1_pipe_head": ok(S[0]), "a1_own_head": ok(S1),
               **{k: ok(S[sel[k], ar]) for k in ("ridge", "gate", "oracle")},
               **{f"random{i}": ok(S[r, ar]) for i, r in enumerate(rnd)},
               "task_a1_own_head": ok(cut(S1)), "task_a1_pipe_head": ok(cut(S[0])), "task_oracle": ok(cut(S[yt, ar]))}
        per_image[h] = cor
        records[h] = {k: round(100 * float(v.mean()), 2) for k, v in cor.items()}
        records[h]["random"] = round(float(np.mean([records[h][f"random{i}"] for i in range(N_RANDOM)])), 2)
        print(f"[{h:<9}] " + " ".join(f"{k}={records[h][k]:.2f}" for k in ("a1_pipe_head", "a1_own_head", "ridge", "gate", "random", "oracle")))

    # ---- kiểm tổng với số đã ghi
    log = os.path.join(a.run_dir, "train.log")
    ref = parse_train_log(log).get("curve") if os.path.exists(log) else None
    R0, checks = records["ca_saved"], []
    for k, v in EXPECT.get((args["dataset"], seed), {}).items():
        checks.append({"name": f"{k} (đã đo)", "expected": v, "got": R0[k], "ok": abs(R0[k] - v) <= TOL_EXPECT + 1e-9})
    if ref:
        checks.append({"name": "gate (train.log)", "expected": round(ref[-1], 2), "got": R0["gate"], "ok": abs(R0["gate"] - ref[-1]) <= TOL_LOG + 1e-9})
    right = (sel["ridge"] == yt).cpu().numpy()
    c = per_image["ca_saved"]
    assert np.array_equal(c["ridge"][right], c["oracle"][right]), "nhóm router đúng phải trùng cột biết đúng task"
    for x in checks:
        print(f"[check] {x['name']}: cần {x['expected']}, được {x['got']} -> {'khớp' if x['ok'] else 'LỆCH'}")
    if not checks:
        print("[check] không có mốc nào để đối chiếu (thiếu train.log)")

    # ---- id ảnh ổn định qua seed: (lớp gốc, thứ tự trong lớp); DataManager giữ thứ tự ảnh trong lớp
    yn = y.cpu().numpy()
    rank = np.zeros(N, dtype=np.int64)
    for cl in range(n_cls):
        m = np.flatnonzero(yn == cl)
        rank[m] = np.arange(len(m))
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, f"og_{args['dataset']}_seed{seed}")
    np.savez_compressed(stem + ".npz", orig_class=np.asarray(dm._class_order)[yn], rank=rank, true_task=yt.cpu().numpy(),
                        **{f"sel_{k}": v.cpu().numpy() for k, v in sel.items()}, **{f"sel_random{i}": r.cpu().numpy() for i, r in enumerate(rnd)},
                        **{f"{h}|{k}": v for h, cor in per_image.items() for k, v in cor.items()})
    out = {"meta": {"dataset": args["dataset"], "seed": seed, "n_test": N, "n_tasks": T, "run_dir": a.run_dir, "commit": _git_commit(),
                    "torch": torch.__version__, "used_feature_cache": used_cache, "ca_epochs": hp[1], "seconds": round(time.time() - t0, 1),
                    "ridge": "one-hot task trên f(x;A_1), lambda=1, fit trên ảnh train; thống kê X'X, X'Y cộng dồn được (không cần ảnh cũ)"},
           "checks": checks, "route_acc": {k: round(100 * float((v == yt).float().mean()), 2) for k, v in sel.items()}, "A_last": records}
    json.dump(out, open(stem + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[output]", stem + ".{json,npz}")


# ------------------------------------------------------------------ gộp seed và báo cáo
A1S = {"a1_own_head": "A_1, head riêng", "a1_pipe_head": "A_1, head pipeline"}


def load(folder):
    R = {}
    for f in sorted(os.listdir(folder)):
        if f.startswith("og_") and f.endswith(".json"):
            J = json.load(open(os.path.join(folder, f), encoding="utf-8"))
            Z = dict(np.load(os.path.join(folder, f[:-5] + ".npz")))
            order = np.lexsort((Z["rank"], Z["orig_class"]))                  # cùng thứ tự ảnh cho mọi seed
            R.setdefault(J["meta"]["dataset"], {})[J["meta"]["seed"]] = (J, {k: v[order] for k, v in Z.items()})
    return R


def analyse(by_seed, head):
    """Gộp seed: lấy trung bình theo TỪNG ẢNH qua các seed rồi bootstrap theo ảnh (các seed chung tập test nên không độc lập)."""
    ids = [np.stack([Z["orig_class"], Z["rank"]]) for _, Z in by_seed.values()]
    assert all(np.array_equal(ids[0], x) for x in ids), "các seed không cùng tập ảnh test"
    per, rows = {}, []
    for s, (J, Z) in by_seed.items():
        cor = {k.split("|")[1]: v.astype(float) for k, v in Z.items() if k.startswith(head + "|")}
        right, v = Z["sel_ridge"] == Z["true_task"], {}
        for a1 in A1S:
            v.update({f"{a1}:{k}": x for k, x in contributions(cor, right, a1).items()})
            # đối chứng: chia nhóm theo router ngẫu nhiên, độc lập với độ khó của ảnh
            v[f"{a1}:G_wrong_random"] = np.mean([(cor["oracle"] - cor[a1]) * (Z[f"sel_random{i}"] != Z["true_task"]) for i in range(N_RANDOM)], 0)
            v[f"{a1}:either_ridge"] = np.maximum(cor[a1], cor["ridge"]) - cor[a1]
            v[f"{a1}:either_oracle"] = np.maximum(cor[a1], cor["oracle"]) - cor[a1]
        v["own_minus_a1_in_task"] = cor["task_oracle"] - cor["task_a1_own_head"]
        per[s] = v
        g = {}
        for name, m in (("đúng", right), ("sai", ~right)):
            g[name] = {"n": int(m.sum()), **{k: round(100 * float(x[m].mean()), 2) if m.any() else None for k, x in cor.items() if not k.startswith(("random", "task_"))},
                       "random": round(100 * float(np.mean([cor[f"random{i}"][m].mean() for i in range(N_RANDOM)])), 2) if m.any() else None}
        rows.append((s, g, {k: round(100 * float(x.mean()), 2) for k, x in cor.items()}))
    keys = list(next(iter(per.values())))
    q = {k: {"pooled95": boot(np.mean([v[k] for v in per.values()], 0), 95), "pooled_main": boot(np.mean([v[k] for v in per.values()], 0), CI_MAIN),
             "seeds": {str(s): boot(v[k], 95) for s, v in per.items()}} for k in keys}
    return {"groups": rows, "q": q}


def sure(x, sign=1):
    """Đủ lớn, khoảng tin cậy không chứa 0, cùng dấu ở mọi seed."""
    m, side = x["pooled_main"], "lo" if sign > 0 else "hi"
    return bool(sign * m["mean"] >= MIN_EFFECT and sign * m[side] > 0 and all(sign * s["mean"] > 0 for s in x["seeds"].values()))


def verdict(q, a1):
    gc, gw, cw, gap = (q[f"{a1}:{k}"] for k in ("G_correct", "G_wrong", "C_wrong", "gap"))
    total = gap["pooled95"]["mean"]
    if total < MIN_EFFECT:
        return "khoảng dư nhỏ"
    if sure(gc):
        return "bù trừ" if cw["pooled_main"]["hi"] < 0 else "lợi ở nhóm router đúng"
    if sure(gw) and gc["pooled95"]["mean"] < MIN_EFFECT and gw["pooled95"]["mean"] / total >= SHARE_WRONG:
        return "lợi ở nhóm router sai"
    return "chưa kết luận được"


def summarize(folder):
    R = load(folder)
    assert R, f"Không có og_*.json trong {folder}"
    ci = lambda x: f"{x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    L, out = ["# Khoảng dư khi biết đúng task nằm ở đâu", "", "Giai đoạn cuối, chỉ suy luận. Số là % hoặc điểm %. Head chính: `ca_saved`.", "",
              "# A. Số đo", "", "## Kiểm tổng với số đã ghi", "", "| dataset | seed | số ảnh test | router ridge đúng task | đối chiếu |", "|---|---|---|---|---|"], {}
    bad = set()
    for ds, by in R.items():
        for s, (J, _) in by.items():
            t = "; ".join(f"{c['name']} {c['got']:.2f} (mốc {c['expected']:.2f}) {'khớp' if c['ok'] else '**LỆCH**'}" for c in J["checks"]) or "**không có mốc**"
            L.append(f"| {ds} | {s} | {J['meta']['n_test']} | {J['route_acc']['ridge']:.1f} | {t} |")
            if not J["checks"] or not all(c["ok"] for c in J["checks"]):
                bad.add(ds)
    for ds, by in R.items():
        out[ds] = {h: analyse(by, h) for h in HEADS}
        G = out[ds]["ca_saved"]["groups"]
        cols = ["a1_pipe_head", "a1_own_head", "ridge", "oracle", "random"]
        L += ["", f"## {ds}: bảng 1, accuracy trên cùng nhóm ảnh (head `ca_saved`)", "",
              "| seed | nhóm | số ảnh | A_1, head pipeline | A_1, head riêng | adapter router chọn | đúng task | router ngẫu nhiên |", "|---|---|---|---|---|---|---|---|"]
        for s, g, _ in G:
            for n, r in g.items():
                L.append(f"| {s} | router {n} | {r['n']} | " + " | ".join("-" if r[c] is None else f"{r[c]:.2f}" for c in cols) + " |")
        L += ["", f"## {ds}: đóng góp vào A_last, gộp {len(by)} seed, [khoảng tin cậy 95%]", "",
              "| head | A_1 dùng | khoảng dư | G_correct | G_wrong | C_wrong | G_wrong nếu chia nhóm ngẫu nhiên | trần chọn từng ảnh: A_1 hoặc router | trần: A_1 hoặc đúng task |",
              "|---|---|---|---|---|---|---|---|---|"]
        for h in HEADS:
            for a1, name in A1S.items():
                q = out[ds][h]["q"]
                L.append(f"| {h} | {name} | " + " | ".join(ci(q[f"{a1}:{k}"]["pooled95"]) for k in
                         ("gap", "G_correct", "G_wrong", "C_wrong", "G_wrong_random", "either_ridge", "either_oracle")) + " |")
        L += ["", f"### {ds}: từng seed, head `ca_saved`, A_1 head riêng", "", "| seed | khoảng dư | G_correct | G_wrong | C_wrong |", "|---|---|---|---|---|"]
        q = out[ds]["ca_saved"]["q"]
        for s in by:
            L.append(f"| {s} | " + " | ".join(ci(q[f"a1_own_head:{k}"]["seeds"][str(s)]) for k in ("gap", "G_correct", "G_wrong", "C_wrong")) + " |")
        L += ["", f"## {ds}: bảng 2, biết task thật (trung bình seed)", "",
              "| head | A_1, mọi lớp | adapter riêng, mọi lớp | A_1, chỉ lớp của task | adapter riêng, chỉ lớp của task | adapter riêng − A_1 trong task |", "|---|---|---|---|---|---|"]
        for h in HEADS:
            m = lambda k: np.mean([r[k] for _, _, r in out[ds][h]["groups"]])
            L.append(f"| {h} | {m('a1_own_head'):.2f} | {m('oracle'):.2f} | {m('task_a1_own_head'):.2f} | {m('task_oracle'):.2f} | "
                     f"{ci(out[ds][h]['q']['own_minus_a1_in_task']['pooled95'])} |")

    # ---- đọc theo quy tắc ghi trước
    full = all(d in R and len(R[d]) >= 3 for d in PRIMARY)
    V = {ds: {h: {a1: verdict(out[ds][h]["q"], a1) for a1 in A1S} for h in HEADS} for ds in R}
    own = {ds: {h: bool((x := out[ds][h]["q"]["own_minus_a1_in_task"])["pooled95"]["mean"] >= MIN_OWN and x["pooled_main"]["lo"] > 0
                        and all(s["mean"] > 0 for s in x["seeds"].values())) for h in HEADS} for ds in R}
    L += ["", "# B. Đọc theo quy tắc ghi trước", "",
          f"Quy tắc: đóng góp được tính khi ≥ {MIN_EFFECT} điểm, khoảng tin cậy {CI_MAIN}% không chứa 0 và cùng dấu mọi seed. "
          f"\"Lợi ở nhóm router sai\" cần thêm G_correct < {MIN_EFFECT} và G_wrong ≥ {SHARE_WRONG:.0%} khoảng dư. "
          f"Kết luận cần CIFAR-100 và ImageNet-R giống nhau; CUB chỉ mô tả.", "",
          "| dataset | " + " | ".join(f"{h}, {n}" for h in HEADS for n in A1S.values()) + " |", "|---" * (1 + len(HEADS) * len(A1S)) + "|"]
    L += [f"| {ds}{' (mô tả)' if ds not in PRIMARY else ''} | " + " | ".join(V[ds][h][a1] for h in HEADS for a1 in A1S) + " |" for ds in R]
    main = [V[d]["ca_saved"]["a1_own_head"] for d in PRIMARY if d in R]
    if not full:
        final = "chưa đủ 3 seed trên CIFAR-100 và ImageNet-R"
    elif bad & set(PRIMARY):
        final = "không kết luận: kiểm tổng lệch ở " + ", ".join(sorted(bad & set(PRIMARY)))
    elif len(set(main)) > 1:
        final = "hai dataset chính cho kết quả khác nhau: " + " / ".join(main)
    else:
        final = main[0]
    agree = full and all(V[d][h][a1] == main[0] for d in PRIMARY for h in HEADS for a1 in A1S)
    L += ["", f"**Kết quả chính: {final}.** " + ("Mọi loại head và cả hai bản A_1 cùng cho kết quả này." if agree else
          "Các loại head hoặc hai bản A_1 KHÔNG cùng kết quả (xem bảng): kết luận phụ thuộc cách dựng head."), "",
          "Adapter riêng hơn A_1 trong phạm vi một task (≥ " + f"{MIN_OWN}): " +
          "; ".join(f"{ds}: " + ", ".join(f"{h} {'có' if own[ds][h] else 'không'}" for h in HEADS) for ds in R) + ".", "",
          "Ý nghĩa đã định trước:", "- bù trừ: làm định tuyến có từ chối, quay về A_1.", "- lợi ở nhóm router đúng: router ridge đã lấy được một phần; xem C_wrong trước khi thêm từ chối.",
          "- lợi ở nhóm router sai: dừng việc cải thiện cổng chọn adapter để tăng A_last.", "- khoảng dư nhỏ: không còn gì để lấy từ việc chọn adapter.", "",
          "Lưu ý khi đọc: nhóm router sai vốn gồm ảnh khó hơn, nên chỉ so trong cùng một hàng. G_correct là trần của từ chối khi chỉ biết router đúng hay sai; "
          "từ chối theo từng ảnh có thể cao hơn (cột trần). Khoảng tin cậy phản ánh việc lấy mẫu ảnh test, không phản ánh nhiễu khi train adapter."]
    text = "\n".join(L) + "\n"
    open(os.path.join(folder, "summary_oracle_gain.md"), "w", encoding="utf-8").write(text)
    json.dump({"final": final, "heads_agree": bool(agree), "verdict": V, "own_adapter_better_in_task": own, "check_failed": sorted(bad),
               "quantities": {ds: {h: out[ds][h]["q"] for h in HEADS} for ds in R}},
              open(os.path.join(folder, "summary_oracle_gain.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return text


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir")
    ap.add_argument("--out", default="results/OG")
    ap.add_argument("--ca_epochs", type=int, default=None, help="mặc định: crct_epochs trong config")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--summarize", default=None, help="thư mục chứa og_*.json + og_*.npz")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    if a.summarize:
        sys.stdout.reconfigure(encoding="utf-8")
        print(summarize(a.summarize))
    else:
        assert a.run_dir, "cần --run_dir"
        run(a)
