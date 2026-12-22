"""Train adapter đầu (A_1) qua head Gauss khả vi trên tác vụ giả có làm thống kê của lớp TƯƠNG LAI dễ tách hơn không?

    python tools/ca/a1_gauss.py run       --config exps/cifar/qkd.json --train_seed 0 --out <kq>      # mọi nhánh của 1 dataset, 1 lần train lại
    python tools/ca/a1_gauss.py summarize --out <kq gộp> [--report file.md]                          # áp quy tắc ghi trước

Bốn nhánh chỉ khác cách train A_1 ở task đầu: ce | episodic_mean | episodic_lda | episodic_gauss (models/episodic.py). Thứ tự lớp cố định seed 1993.
Mỗi nhánh tác vụ giả tự chọn w_ce CHỈ từ ảnh train của task đầu: train trên nửa số lớp, chấm nửa còn lại (lớp chưa thấy) rồi đổi vai.
Sau đó mọi thứ giống nhau: đặc trưng f(x;A_1) của mọi lớp, hàng head học lại trên đặc trưng cố định, CA co 0.7, ghép QDA vào top-5. Không có cổng.
Chạy lại lệnh thì bỏ qua phần đã có kết quả. Quy tắc đọc: PASS_* bên dưới, ghi trước khi chạy.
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
ROOT = os.path.dirname(os.path.dirname(HERE))
for d in (ROOT, HERE, os.path.join(ROOT, "tools", "eval"), os.path.join(ROOT, "tools", "quantum")):
    sys.path.insert(0, d)
import error_rescoring as E  # noqa: E402
import oracle_gain_location as O  # noqa: E402
import patch_probe as P  # noqa: E402
from a1_only import make_model, stats  # noqa: E402
from error_rescoring import jdump, jload, say  # noqa: E402
from models.episodic import MODES, head_scores  # noqa: E402

# ---------------------------------------------------------------- quy tắc ghi TRƯỚC khi chạy
ARMS = MODES                                     # ce, episodic_mean, episodic_lda, episodic_gauss
MAIN_ARM = "episodic_gauss"
PRIMARY = ("cifar224", "imagenetr")
TRAIN_SEEDS = (0, 1, 2)
PASS_MIN, PASS_STD = 0.3, 2.0                    # Gauss - nhánh tốt nhất trong ba nhánh kia >= max(0.3, 2 x std gộp của nhánh CE), ở CẢ hai dataset
W_CE = (1.0, 0.3, 0.1)                           # loss = CE_query + w_ce CE, viết lại thành CE + (1/w_ce) CE_query; hoà thì lấy w_ce lớn hơn
FOLDS = 5
BETA = {"cifar224": 4.0, "imagenetr": 1.0, "imageneta": 1.0, "cub": 4.0}      # đã chọn trên train giữ lại ở lần đo trước, giữ nguyên
REF = {"cifar224": 92.07, "imagenetr": 78.47}    # seed 1993, head refit + QDA: data/PP_nguon_thong_tin; nhánh CE lệch hơn REF_TOL thì dừng
REF_TOL = 1.5
READOUTS = {"main": "CA co 0.7 + ghép QDA", "ca": "chỉ CA co 0.7", "qda": "chỉ QDA co 0.7", "lda": "LDA co 0.3"}
NAMES = {**E.NAMES}
SHORT = {"ce": "cross-entropy", "episodic_mean": "tác vụ giả, trung bình lớp", "episodic_lda": "tác vụ giả, LDA", "episodic_gauss": "tác vụ giả, Gauss bậc hai"}


# ---------------------------------------------------------------- train
class Bench:
    def __init__(self, a):
        from utils.data_manager import DataManager
        self.a, self.dev = a, torch.device(a.device)
        g = self.args = jload(a.config)
        g.update(seed=a.order_seed, device=[self.dev], save_dir=None, num_workers=a.workers, exp="a1_gauss")
        g.update(json.loads(a.override))
        self.dm = DataManager(g["dataset"], g["shuffle"], a.order_seed, g["init_cls"], g["increment"], g)
        self.C, self.T, self.init, self.ds = self.dm.nb_classes, self.dm.nb_tasks, g["init_cls"], g["dataset"]
        g["nb_classes"], g["nb_tasks"] = self.C, self.T
        self.order = np.asarray(self.dm._class_order)

    def path(self, kind, arm, ext="json"):
        return os.path.join(self.a.out, f"{kind}_{self.ds}_{arm}_t{self.a.train_seed}.{ext}")

    def train(self, arm, w_ce=1.0, classes=None):
        """Đúng Learner._train_adapter của task đầu; classes: chỉ dùng các lớp này (bước chọn w_ce)."""
        from models.qkd import Learner
        from trainer import _set_random
        t0, s = time.time(), self.a.train_seed
        _set_random(s)
        L = Learner(dict(self.args, a1_train_mode=arm, a1_w_ce=w_ce, a1_ep_seed=s))
        L._cur_task, L._known_classes, L._total_classes = 0, 0, self.init
        ds = self.dm.get_dataset(np.arange(self.init) if classes is None else classes, source="train", mode="train")
        L.train_loader = torch.utils.data.DataLoader(ds, batch_size=L.bs, shuffle=True, num_workers=L.workers)
        L._train_adapter()
        L._network.eval()
        L.wall = round(time.time() - t0, 1)
        return L

    @torch.no_grad()
    def feats(self, L, classes, source):
        ds, F_, Y = self.dm.get_dataset(classes, source=source, mode="test"), [], []
        for _, x, y in torch.utils.data.DataLoader(ds, batch_size=self.a.bs, shuffle=False, num_workers=self.a.workers):
            F_.append(L._network.encode(x.to(self.dev), L._network.cur_adapter).float())
            Y.append(y.long())
        return torch.cat(F_), torch.cat(Y).to(self.dev)

    # ---- chọn w_ce: chỉ ảnh train của task đầu, chấm trên lớp không dùng để train
    def unseen_score(self, arm, w):
        half = np.random.default_rng(self.a.train_seed).permutation(self.init)
        A, B, right, n = np.sort(half[:self.init // 2]), np.sort(half[self.init // 2:]), {"lda": 0, "gauss": 0}, 0
        for tr, un in ((A, B), (B, A)):
            Fx, y = self.feats(self.train(arm, w, tr), un, "train")
            yy = torch.unique(y, return_inverse=True)[1]
            r = torch.from_numpy(E.ranks(yy.cpu().numpy())).to(self.dev) % FOLDS                # thứ tự ảnh trong lớp là cố định
            for k in range(FOLDS):
                te = r == k
                for h in right:
                    right[h] += int((head_scores(h, Fx[~te], yy[~te], Fx[te], len(un)).argmax(1) == yy[te]).sum())
            n += len(y)
        acc = {h: 100 * v / n for h, v in right.items()}
        return {"score": (acc["lda"] + acc["gauss"]) / 2, **acc, "n": n}

    def select(self, arm):
        f = self.path("select", arm)
        J = jload(f) if os.path.exists(f) else {"arm": arm, "dataset": self.ds, "train_seed": self.a.train_seed, "rows": {}}
        for w in (W_CE if arm != "ce" else (1.0,)):
            if str(w) in J["rows"]:
                continue
            t0 = time.time()
            try:
                J["rows"][str(w)] = self.unseen_score(arm, w)
            except (FloatingPointError, torch.linalg.LinAlgError) as e:
                J["rows"][str(w)] = {"score": None, "error": str(e)[:200]}
            J["rows"][str(w)]["seconds"] = round(time.time() - t0, 1)
            jdump(J, f)
            say(f"[chọn] {self.ds} {arm} w_ce={w}: lớp chưa thấy {J['rows'][str(w)]}")
        good = {float(w): r["score"] for w, r in J["rows"].items() if r["score"] is not None}
        if not good:
            raise SystemExit(f"[DỪNG] {self.ds} {arm}: mọi mức w_ce đều phân kỳ")
        J["w_ce"] = max(good, key=lambda w: (good[w], w))
        jdump(J, f)
        return J["w_ce"]

    # ---- train thật + chấm test một lần
    def final(self, arm, w_ce):
        f = self.path("final", arm)
        if os.path.exists(f):
            return jload(f)
        t0 = time.time()
        L = self.train(arm, w_ce)
        J, Z = readout(*self.feats(L, np.arange(self.C), "train"), *self.feats(L, np.arange(self.C), "test"), self)
        from eval_modes import _git_commit
        J = {"dataset": self.ds, "arm": arm, "train_seed": self.a.train_seed, "order_seed": self.a.order_seed, "w_ce": None if arm == "ce" else w_ce, **J,
             "curve": L.a1_curve, "train_seconds": L.wall, "total_seconds": round(time.time() - t0, 1), "commit": _git_commit(),
             "config": {k: v for k, v in self.args.items() if k != "device"},
             "episode": {"K": L.a1_K, "Q": L.a1_Q, "per_epoch": L.a1_eps}}
        torch.save({k: v.cpu() for k, v in L._network.cur_adapter.state_dict().items()}, self.path("adapter", arm, "pt"))
        np.savez_compressed(self.path("pred", arm, "npz"), **Z)
        jdump(J, f)                                                                                      # ghi cuối cùng: có file này nghĩa là đủ
        say(f"[xong] {self.ds} {arm} t{self.a.train_seed}: " + " | ".join(f"{k} {v:.2f}" for k, v in J["A_last"].items()) + f" | {J['total_seconds']:.0f}s")
        return J


# ---------------------------------------------------------------- phần sau, giống nhau cho mọi nhánh
def ca_stages(st, cks, C, D, seed, hp, dev):
    """Như oracle_gain_location.build_ca_head (co 0.7) nhưng trả head ở mọi giai đoạn."""
    from models.ca_variants import align_head_sampler
    lr, ep, n = hp
    W, b, out = torch.cat([c["head_pre_W"] for c in cks]).to(dev), torch.cat([c["head_pre_b"] for c in cks]).to(dev), []
    for t, ck in enumerate(cks):
        hi, head = ck["hi"], torch.nn.Linear(D, C).to(dev)
        with torch.no_grad():
            head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
        torch.manual_seed(seed * 1000 + t)
        if t > 0:
            with torch.enable_grad():
                align_head_sampler(head, make_model({"method": "ca", "kind": "full", "shrink": E.SHRINK}, *st, hi).sample, hi, dev, lr, ep, n)
        W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
        out.append((W[:hi].clone(), b[:hi].clone()))
    return out


@torch.no_grad()
def readout(Fx, y, Q, yq, B):
    C, D, g, dev = B.C, Fx.shape[1], B.args, Fx.device
    seed = B.a.order_seed                                                                                # nhiễu của head giống nhau giữa các nhánh
    bounds, lo = [], 0
    for t in range(B.T):
        bounds.append((lo, lo + B.dm.get_task_size(t)))
        lo = bounds[-1][1]
    st = stats(Fx, y, C)
    hp_row = [g["init_lr"] * g.get("head_lr_mult", 0.1), g["epochs"], g["batch_size"], g.get("weight_decay", 5e-4)]
    cks = []
    for lo, hi in bounds:
        m = (y >= lo) & (y < hi)
        W, b = P.fit_rows(Fx[m], y[m] - lo, hi - lo, hp_row, seed * 1000 + lo)
        cks.append({"lo": lo, "hi": hi, "head_pre_W": W.cpu(), "head_pre_b": b.cpu()})
    heads = ca_stages(st, cks, C, D, seed, [g.get("ca_lr", 0.005), g.get("crct_epochs", 30), g["batch_size"] * 5], dev)
    stages, main_by_stage = [], np.full((B.T, len(yq)), -1, np.int16)
    for (lo, hi), (W, b) in zip(bounds, heads):
        q = yq < hi
        S = O.linear_scores(Q[q], W, b)
        sub = [{c: d[c] for c in range(hi)} for d in st]
        G = O.gauss_scorer(*sub, E.SHRINK)(Q[q])
        p = P.fuse(S, P.standard(G), BETA.get(B.ds, 1.0))
        ok, new = p == yq[q], yq[q] >= lo
        rate = lambda v: None if len(v) == 0 else round(100 * float(v.double().mean()), 3)
        stages.append({"hi": hi, "all": rate(ok), "old": rate(ok[~new]), "new": rate(ok[new])})
        main_by_stage[len(stages) - 1, q.cpu().numpy()] = p.cpu().numpy()
    pred = {"main": p, "ca": S.argmax(1), "qda": G.argmax(1), "lda": P.lda(Fx, y, Q, C, 0.3).argmax(1)}
    acc = {k: round(100 * float((v == yq).double().mean()), 3) for k, v in pred.items()}

    # ---- mô tả thống kê các lớp tương lai (không nằm trong task đầu)
    N = sum(st[2].values())
    ev = torch.stack([torch.linalg.eigvalsh(st[1][c].double()).flip(0) for c in range(C)]).clamp_min(0)
    fut = range(B.init, C)
    M = torch.stack([st[0][c] for c in fut]).double()
    Sw = sum(st[2][c] * st[1][c].double() for c in fut) / sum(st[2][c] for c in fut)
    Sb = torch.cov(M.t(), correction=0)
    pr = ev.sum(1) ** 2 / (ev ** 2).sum(1)
    q = ev / ev.sum(1, keepdim=True)
    ent = (-(q * q.clamp_min(1e-30).log()).sum(1)).exp()
    f = slice(B.init, C)
    diag = {"eff_rank_participation": float(pr[f].mean()), "eff_rank_entropy": float(ent[f].mean()), "trace_within": float(Sw.trace()),
            "trace_between_over_within": float(Sb.trace() / Sw.trace()),
            "fisher_shrunk": float(torch.linalg.solve(0.7 * Sw + 0.3 * Sw.diagonal().mean() * torch.eye(D, device=dev, dtype=Sw.dtype), Sb).trace())}
    i10, s10 = E.top10(S)
    g10, gs10 = E.top10(G)
    yn = yq.cpu().numpy()
    Z = {"y": yn.astype(np.int16), "orig_class": B.order[yn], "rank": E.ranks(yn), "n_train": np.asarray([st[2][c] for c in range(C)]),
         **{f"pred|{k}": v.cpu().numpy().astype(np.int16) for k, v in pred.items()}, "main_by_stage": main_by_stage,
         "top10|ca": i10, "top10s|ca": s10, "top10|qda": g10, "top10s|qda": gs10,
         "class_mean": torch.stack([st[0][c] for c in range(C)]).cpu().numpy(), "cov_eigvals": ev.float().cpu().numpy(),
         "pooled_cov": (sum(st[2][c] * st[1][c].double() for c in range(C)) / N).float().cpu().numpy()}
    return {"A_last": acc, "A_avg_main": round(float(np.mean([s["all"] for s in stages])), 3), "stages": stages, "future_stats": diag, "beta": BETA.get(B.ds, 1.0)}, Z


def run(a):
    os.makedirs(a.out, exist_ok=True)
    B = Bench(a)
    say(f"[bắt đầu] {B.ds} train_seed {a.train_seed}: {B.C} lớp, {B.T} task, task đầu {B.init} lớp")
    ce, ref = B.final("ce", 1.0)["A_last"]["main"], REF.get(B.ds)
    if ref is not None and not a.no_check:
        say(f"[kiểm] {B.ds} nhánh CE {ce:.2f}, mốc {ref:.2f}, lệch {ce - ref:+.2f} (cho phép {REF_TOL})")
        if abs(ce - ref) > REF_TOL:
            raise SystemExit(f"[DỪNG] {B.ds}: nhánh CE lệch mốc {ce - ref:+.2f} điểm")
    B.select("ce")                                                                                       # không chọn gì, chỉ để so độ chính xác lớp chưa thấy
    for arm in ARMS[1:]:
        B.final(arm, B.select(arm))


# ---------------------------------------------------------------- tổng hợp
def boot_ci(d, n_boot=10000, seed=0):
    """Khoảng tin cậy 95% của trung bình d, lấy mẫu lại theo ảnh test (đa thức trên các giá trị khác nhau)."""
    v, c = np.unique(np.round(d, 9), return_counts=True)
    m = np.random.default_rng(seed).multinomial(len(d), c / len(d), size=n_boot) @ v / len(d)
    return [100 * float(x) for x in np.quantile(m, [0.025, 0.975])]


def pooled_std(groups):
    return math.sqrt(np.mean([np.var(g, ddof=1) for g in groups]))


def verdict(A):
    """A[dataset][nhánh] = [A_last main theo train_seed]. Áp nguyên văn quy tắc ghi trước."""
    std = pooled_std([A[d]["ce"] for d in PRIMARY])
    need, rows, ok = max(PASS_MIN, PASS_STD * std), {}, True
    for d in PRIMARY:
        m = {k: float(np.mean(v)) for k, v in A[d].items()}
        best = max((k for k in ARMS if k != MAIN_ARM), key=lambda k: m[k])
        pair = [x - y for x, y in zip(A[d][MAIN_ARM], A[d]["ce"])]
        margin = m[MAIN_ARM] - m[best]
        rows[d] = {"best_other": best, "margin": margin, "margin_ok": margin >= need, "paired_vs_ce": pair, "paired_ok": all(x > 0 for x in pair)}
        ok &= rows[d]["margin_ok"] and rows[d]["paired_ok"]
    return {"ce_pooled_std": std, "threshold": need, "datasets": rows, "PASS": bool(ok)}


def summarize(a):
    J, Z = {}, {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("final_") and f.endswith(".json"):
            j = jload(os.path.join(a.out, f))
            k = (j["dataset"], j["arm"], j["train_seed"])
            J[k], Z[k] = j, np.load(os.path.join(a.out, f.replace("final_", "pred_").replace(".json", ".npz")))
    missing = [f"{d} {m} t{s}" for d in PRIMARY for m in ARMS for s in TRAIN_SEEDS if (d, m, s) not in J]
    if missing:
        say(f"THIẾU {len(missing)} lần chạy, chưa kết luận: {missing}")
    L, V = ["# Train A_1 qua head Gauss trên tác vụ giả", "", "A_last (%), thứ tự lớp seed 1993, trung bình ± std qua các lần train lại.", "", "# A. Số đo", ""], None
    dsets = [d for d in PRIMARY if any(k[0] == d for k in J)]
    get = lambda d, m, r: [J[d, m, s]["A_last"][r] for s in TRAIN_SEEDS if (d, m, s) in J]
    ms = lambda v: "-" if not v else f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "")
    for d in dsets:
        L += [f"## {NAMES[d]}", "", "| nhánh train A_1 | " + " | ".join(READOUTS.values()) + " | w_ce đã chọn | lớp chưa thấy của task đầu |", "|---" * (len(READOUTS) + 3) + "|"]
        for m in ARMS:
            js = [J[d, m, s] for s in TRAIN_SEEDS if (d, m, s) in J]
            sel = [jload(p) for s in TRAIN_SEEDS if os.path.exists(p := os.path.join(a.out, f"select_{d}_{m}_t{s}.json"))]
            un = [x["rows"][str(x.get("w_ce", 1.0))]["score"] for x in sel if str(x.get("w_ce", 1.0)) in x["rows"]]
            L.append(f"| {SHORT[m]} | " + " | ".join(ms(get(d, m, r)) for r in READOUTS) + f" | {', '.join(str(x['w_ce']) for x in js)} | {ms(un)} |")
        L += ["", "Gauss trừ từng nhánh (head chính), ghép cặp theo lần train lại:", "", "| trừ | từng lần | trung bình [95% theo ảnh test] |", "|---|---|---|"]
        for m in ARMS:
            ss = [s for s in TRAIN_SEEDS if (d, m, s) in J and (d, MAIN_ARM, s) in J]
            if m == MAIN_ARM or not ss:
                continue
            ok = lambda k: (Z[k]["pred|main"] == Z[k]["y"]).astype(float)
            dd = [ok((d, MAIN_ARM, s)) - ok((d, m, s)) for s in ss]
            lo, hi = boot_ci(np.mean(dd, 0))
            L.append(f"| {SHORT[m]} | {', '.join(f'{100 * x.mean():+.2f}' for x in dd)} | {100 * np.mean(dd):+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        L += ["", "Thống kê lớp tương lai (mô tả):", "", "| nhánh | hạng hiệu dụng (tỉ số tham gia) | hạng hiệu dụng (entropy) | vết giữa/trong lớp | Fisher (co 0.3) | A trung bình các giai đoạn |", "|---|---|---|---|---|---|"]
        for m in ARMS:
            js = [J[d, m, s] for s in TRAIN_SEEDS if (d, m, s) in J]
            if js:
                L.append(f"| {SHORT[m]} | " + " | ".join(ms([j["future_stats"][k] for j in js]) for k in ("eff_rank_participation", "eff_rank_entropy", "trace_between_over_within", "fisher_shrunk")) + f" | {ms([j['A_avg_main'] for j in js])} |")
        T = max(len(J[k]["stages"]) for k in J if k[0] == d)
        L += ["", "Lớp cũ / lớp mới theo giai đoạn (head chính):", "", "| nhánh | " + " | ".join(str(t + 1) for t in range(T)) + " |", "|---" * (T + 1) + "|"]
        for m in ARMS:
            js = [J[d, m, s] for s in TRAIN_SEEDS if (d, m, s) in J]
            if js:
                c = lambda t, k: "-" if js[0]["stages"][t][k] is None else f"{np.mean([j['stages'][t][k] for j in js]):.1f}"
                L.append(f"| {SHORT[m]} | " + " | ".join(f"{c(t, 'old')} / {c(t, 'new')}" for t in range(T)) + " |")
        ss = [s for s in TRAIN_SEEDS if (d, "ce", s) in J and (d, MAIN_ARM, s) in J]
        if ss:
            z = Z[d, "ce", ss[0]]
            n, y = z["n_train"], z["y"].astype(int)
            gain = np.mean([(Z[d, MAIN_ARM, s]["pred|main"] == y).astype(float) - (Z[d, "ce", s]["pred|main"] == y) for s in ss], 0)
            if n.min() == n.max():
                L += ["", f"Mọi lớp có {n[0]} ảnh train nên không chia được theo số ảnh."]
            else:
                e = np.quantile(n, [0, 1 / 3, 2 / 3, 1])
                L += ["", "Gauss − CE theo số ảnh train của lớp (mô tả): " + "; ".join(
                    f"{e[i]:.0f}–{e[i + 1]:.0f} ảnh {100 * gain[k].mean():+.2f}" for i in range(3) if (k := (n[y] >= e[i]) & ((n[y] < e[i + 1]) | (i == 2))).any())]
        L.append("")
    if not missing:
        V = verdict({d: {m: get(d, m, "main") for m in ARMS} for d in PRIMARY})
        L += ["# B. Kết luận theo quy tắc ghi trước", "", f"std gộp của nhánh CE {V['ce_pooled_std']:.3f} ⇒ ngưỡng max({PASS_MIN}, {PASS_STD:g} × std) = {V['threshold']:.3f}.", ""]
        for d, r in V["datasets"].items():
            L.append(f"- {NAMES[d]}: hơn nhánh tốt nhất còn lại ({SHORT[r['best_other']]}) {r['margin']:+.2f} → {'đạt' if r['margin_ok'] else 'không đạt'}; "
                     f"so CE từng lần {', '.join(f'{x:+.2f}' for x in r['paired_vs_ce'])} → {'đạt 3/3' if r['paired_ok'] else 'không đủ 3/3'}")
        L += ["", f"**{'ĐẠT' if V['PASS'] else 'KHÔNG ĐẠT'}**"]
    else:
        L += ["# B. Chưa kết luận", "", f"Thiếu {len(missing)} lần chạy: " + ", ".join(missing)]
    out = a.report or os.path.join(a.out, "summary_a1_gauss.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    jdump({"verdict": V, "missing": missing}, os.path.join(a.out, "verdict_a1_gauss.json"))
    print("\n".join(L))
    return V


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "summarize"))
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_seed", type=int, default=0)
    ap.add_argument("--order_seed", type=int, default=1993)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--report")
    ap.add_argument("--no_check", action="store_true", help="bỏ kiểm nhánh CE với mốc (chỉ để thử máy)")
    ap.add_argument("--override", default="{}", help="JSON ghi đè config (chỉ để thử máy)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    {"run": run, "summarize": summarize}[args.step](args)
