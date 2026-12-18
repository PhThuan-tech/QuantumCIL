"""T4 — Độ trôi prototype thật khi adapter đổi (hướng SSIAT). Hai thí nghiệm, từ snapshot của một run (`--run_dir`):

E1 `cross` (không train, dùng cache đặc trưng của head_sweep): lớp c thuộc task k, prototype lưu = trung bình đặc trưng qua adapter k
   (đúng như CA). Nếu lúc test đặc trưng của mẫu lại đi qua adapter j ≠ k (routing sai / fuse / adapter dùng chung) thì lệch bao nhiêu?
   - ma trận [k, j]: trôi tương đối ‖μ_j−μ_k‖/‖μ_k‖, cosine, trôi tính theo khoảng cách tới lớp gần nhất, và độ chính xác NCM
     (prototype lưu, đặc trưng qua adapter j) trên mẫu test của các lớp task k. Đường chéo = routing đúng (trôi = 0 theo thiết kế).
E2 `seq` (có train): mô phỏng kịch bản SSIAT — MỘT adapter dùng chung, train tiếp qua từng task (khởi tạo = adapter task 0, CE trên lớp mới
   với head tạm, cùng lr/epoch/augment như config). Sau mỗi task đo trôi prototype của các lớp cũ (so với lúc lớp đó vừa học xong) và
   NCM với prototype cũ (stale) so với prototype tính lại (fresh) = trần lợi ích của bù trôi. Chỉ là xấp xỉ SSIAT (không có KD/bù trôi).

    python tools/ca/t4_drift.py --run_dir results/A/cub/train/seed1993 --out results/T4/cub/seed1993 [--exp both] [--seq_epochs N]
Ghi: out/t4_e1.json, out/t4_e2.json, out/t4_summary.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]
from qkd_modes import task_ids  # noqa: E402


def means(F_, y, classes):
    return torch.stack([F_[y == c].mean(0) for c in classes])


def ncm_pred(X, P, bs=4096):
    """argmin ‖x − P_c‖ -> chỉ số hàng của P."""
    out = []
    for i in range(0, X.shape[0], bs):
        out.append(torch.cdist(X[i:i + bs], P).argmin(1))
    return torch.cat(out)


def drift_stats(mu_new, mu_ref, mu_nn_ref):
    """mu_new, mu_ref: [n,D] (cùng thứ tự lớp). Trả (rel, cos, over_nn) trung bình theo lớp.
    mu_nn_ref: [n] khoảng cách từ mu_ref tới prototype lớp khác gần nhất (đơn vị 'độ tách lớp')."""
    d = (mu_new - mu_ref).norm(dim=1)
    rel = d / mu_ref.norm(dim=1)
    cos = F.cosine_similarity(mu_new, mu_ref, dim=1)
    return float(rel.mean()), float(cos.mean()), float((d / mu_nn_ref).mean())


def nn_dist(P):
    """Khoảng cách từ mỗi prototype tới prototype khác gần nhất."""
    D = torch.cdist(P, P)
    D.fill_diagonal_(float("inf"))
    return D.min(1).values


# ----------------------------------------------------------------------------- E1
@torch.no_grad()
def cross_metrics(Ftr, ytr, Fte, yte, init_cls, inc):
    """Ftr [N,D] đặc trưng train qua adapter CỦA LỚP; Fte: list T tensor [Nte,D] (test qua từng adapter); yte [Nte]."""
    T = len(Fte)
    C = int(ytr.max()) + 1
    tk = task_ids(torch.arange(C), init_cls, inc).to(Ftr.device)
    yte = yte.to(Ftr.device)
    P = means(Ftr, ytr, range(C))                                   # prototype lưu (adapter riêng của lớp)
    # trung bình test của từng lớp qua từng adapter
    MU = torch.stack([means(Fte[j], yte, range(C)) for j in range(T)])        # [T, C, D]
    nn_own = nn_dist(torch.stack([MU[int(tk[c]), c] for c in range(C)]))          # [C] trong không gian "adapter riêng"
    rel = np.zeros((T, T)); cos = np.zeros((T, T)); onn = np.zeros((T, T)); acc = np.zeros((T, T))
    for k in range(T):
        cls = (tk == k).nonzero(as_tuple=True)[0]
        m = torch.isin(yte, cls)
        for j in range(T):
            rel[k, j], cos[k, j], onn[k, j] = drift_stats(MU[j][cls], MU[k][cls], nn_own[cls])
            acc[k, j] = 100.0 * (cls[ncm_pred(Fte[j][m], P[cls])] == yte[m]).float().mean().item()     # NCM trong riêng các lớp của task k
    # NCM trên TOÀN BỘ lớp (đúng bài toán phân loại cuối) khi ép dùng adapter j cho mọi mẫu của task k
    acc_all = np.zeros((T, T))
    for k in range(T):
        cls = (tk == k).nonzero(as_tuple=True)[0]
        m = torch.isin(yte, cls)
        for j in range(T):
            acc_all[k, j] = 100.0 * (ncm_pred(Fte[j][m], P) == yte[m]).float().mean().item()
    inter = float((torch.cdist(P, P).fill_diagonal_(0).sum() / (C * (C - 1))) / P.norm(dim=1).mean())
    d = np.arange(T)
    off = ~np.eye(T, dtype=bool)
    return dict(T=T, rel=rel.tolist(), cos=cos.tolist(), over_nn=onn.tolist(), ncm_task=acc.tolist(), ncm_all=acc_all.tolist(),
                summary=dict(rel_offdiag=float(rel[off].mean()), cos_offdiag=float(cos[off].mean()), over_nn_offdiag=float(onn[off].mean()),
                             ncm_all_diag=float(acc_all[d, d].mean()), ncm_all_offdiag=float(acc_all[off].mean()),
                             ncm_all_force_last=float(acc_all[:-1, -1].mean()) if T > 1 else None,
                             ncm_all_force_first=float(acc_all[1:, 0].mean()) if T > 1 else None,
                             interclass_rel_dist=inter, nn_dist_over_norm=float((nn_own / P.norm(dim=1)).mean())))


# ----------------------------------------------------------------------------- E2
@torch.no_grad()
def extract_ds(net, adapter, ds, bs, workers, dev):
    net.eval()
    fs, ys = [], []
    for _, x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        fs.append(net.encode(x.to(dev), adapter).float())
        ys.append(y.long())
    return torch.cat(fs), torch.cat(ys).to(dev)


def seq_drift(net, A0_state, get_ds, T, bounds, cfg, dev, log=print):
    """get_ds(lo, hi, source, mode) -> Dataset; bounds[t] = (lo, hi). cfg: lr, wd, epochs, bs, workers, min_lr."""
    S = net.new_adapter().to(dev)
    S.load_state_dict(A0_state)
    ref_mu, stale, recs = {}, {}, []                     # ref_mu[c]: trung bình TEST của lớp c lúc vừa học xong; stale[c]: prototype train lúc đó
    for t in range(T):
        lo, hi = bounds[t]
        tt = time.time()
        if t > 0:
            for p in net.parameters():
                p.requires_grad = False
            head = nn.Linear(net.dim, hi - lo).to(dev)
            params = list(S.parameters())
            for p in params:
                p.requires_grad = True
            opt = torch.optim.SGD([{"params": params, "lr": cfg["lr"]}, {"params": head.parameters(), "lr": cfg["lr"]}],
                                  momentum=0.9, weight_decay=cfg["wd"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["min_lr"])
            tr = DataLoader(get_ds(lo, hi, "train", "train"), batch_size=cfg["bs"], shuffle=True, num_workers=cfg["workers"])
            for ep in range(cfg["epochs"]):
                net.eval(); S.train()
                tot, n = 0.0, 0
                for _, x, y in tr:
                    x, y = x.to(dev), y.to(dev).long() - lo
                    loss = F.cross_entropy(head(net.encode(x, S)), y)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    tot += loss.item(); n += 1
                sched.step()
            log(f"  [seq] task {t}: train {cfg['epochs']} ep, CE {tot / max(n, 1):.3f}, {time.time() - tt:.0f}s")
        S.eval()
        Ftr, ytr = extract_ds(net, S, get_ds(0, hi, "train", "test"), cfg["bs"] * 2, cfg["workers"], dev)
        Fte, yte = extract_ds(net, S, get_ds(0, hi, "test", "test"), cfg["bs"] * 2, cfg["workers"], dev)
        fresh = means(Ftr, ytr, range(hi))                                   # prototype tính lại bằng adapter hiện tại
        mu_te = means(Fte, yte, range(hi))
        for c in range(lo, hi):                                              # lớp mới: ghi prototype "stale" & mốc tham chiếu
            stale[c], ref_mu[c] = fresh[c].clone(), mu_te[c].clone()
        Pst = torch.stack([stale[c] for c in range(hi)])
        a_st = (ncm_pred(Fte, Pst) == yte).float()
        a_fr = (ncm_pred(Fte, fresh) == yte).float()
        old = yte < lo
        rec = dict(task=t, n_classes=hi, acc_stale=100 * float(a_st.mean()), acc_fresh=100 * float(a_fr.mean()),
                   acc_new_stale=100 * float(a_st[~old].mean()))
        if t > 0:
            oc = list(range(lo))
            Mref = torch.stack([ref_mu[c] for c in oc])
            nnd = nn_dist(Mref)
            rec["rel"], rec["cos"], rec["over_nn"] = drift_stats(mu_te[:lo], Mref, nnd)
            rec["acc_old_stale"] = 100 * float(a_st[old].mean())
            rec["acc_old_fresh"] = 100 * float(a_fr[old].mean())
            rec["proto_shift_rel_train"] = float(((fresh[:lo] - Pst[:lo]).norm(dim=1) / Pst[:lo].norm(dim=1)).mean())
        recs.append(rec)
        log("  [seq] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}))
    return recs


# ----------------------------------------------------------------------------- tóm tắt
def summarize(e1, e2, path, meta):
    L = [f"# T4 — độ trôi prototype · {meta}", ""]
    if e1:
        s = e1["summary"]
        L += ["## E1: prototype adapter-riêng, đặc trưng đi qua adapter j (T = %d)" % e1["T"], "",
              f"- Routing đúng (đường chéo): trôi = 0; NCM toàn bộ lớp = **{s['ncm_all_diag']:.2f}**%.",
              f"- Ép adapter ≠ adapter của lớp (ngoài đường chéo): trôi tương đối TB **{s['rel_offdiag']:.3f}**, cos {s['cos_offdiag']:.3f}, "
              f"trôi / khoảng cách lớp-gần-nhất **{s['over_nn_offdiag']:.2f}**; NCM toàn bộ lớp **{s['ncm_all_offdiag']:.2f}**%.",
              f"- Ép adapter mới nhất cho task cũ: NCM {s['ncm_all_force_last']:.2f}%; ép adapter 1: {s['ncm_all_force_first']:.2f}%.",
              f"- Tham chiếu: khoảng cách giữa 2 prototype khác lớp / ‖μ‖ = {s['interclass_rel_dist']:.3f}; khoảng cách lớp gần nhất / ‖μ‖ = {s['nn_dist_over_norm']:.3f}.", "",
              "NCM toàn bộ lớp (hàng k = task của mẫu, cột j = adapter dùng để trích đặc trưng):", ""]
        T = e1["T"]
        L += ["| k\\j | " + " | ".join(str(j) for j in range(T)) + " |", "|---|" + "---|" * T]
        for k in range(T):
            L.append(f"| {k} | " + " | ".join(f"{e1['ncm_all'][k][j]:.1f}" for j in range(T)) + " |")
        L.append("")
    if e2:
        L += ["## E2: một adapter dùng chung, train tiếp qua các task (xấp xỉ SSIAT, không bù trôi)", "",
              "| task | #lớp | trôi rel (lớp cũ) | cos | trôi/NN | NCM cũ stale | NCM cũ fresh | NCM tất cả stale | NCM tất cả fresh |", "|---|---|---|---|---|---|---|---|---|"]
        for r in e2:
            if r["task"] == 0:
                L.append(f"| 0 | {r['n_classes']} | – | – | – | – | – | {r['acc_stale']:.2f} | {r['acc_fresh']:.2f} |")
            else:
                L.append(f"| {r['task']} | {r['n_classes']} | {r['rel']:.3f} | {r['cos']:.3f} | {r['over_nn']:.2f} | {r['acc_old_stale']:.2f} | "
                         f"{r['acc_old_fresh']:.2f} | {r['acc_stale']:.2f} | {r['acc_fresh']:.2f} |")
        L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L))


def run(a):
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from models.qkd import Learner
    from utils.data_manager import DataManager
    args = json.load(open(a.config or os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = a.seed if a.seed is not None else (args["seed"][0] if isinstance(args["seed"], list) else args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None)
    args.setdefault("exp", "eval")
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, nb_cls = args["init_cls"], args["increment"], dm.nb_classes
    ckdir = os.path.join(a.run_dir, "checkpoints")
    T_all = len([f for f in os.listdir(ckdir) if f.startswith("task")])
    assert T_all == dm.nb_tasks, f"Thiếu snapshot: {T_all}/{dm.nb_tasks}"
    cks = [torch.load(os.path.join(ckdir, f"task{t}.pt"), map_location="cpu") for t in range(T_all)]
    net = Learner(args)._network.eval()
    os.makedirs(a.out, exist_ok=True)
    e1 = e2 = None
    if a.exp in ("cross", "both"):
        cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
        assert os.path.exists(cache), f"Thiếu {cache}: chạy trước tools/ca/head_sweep.py --prepare_only --run_dir {a.run_dir}"
        C = torch.load(cache, map_location=dev)
        e1 = cross_metrics(C["Ftr"].float(), C["ytr"], [f.float() for f in C["Fte"]], C["yte"], init_cls, inc)
        json.dump(e1, open(os.path.join(a.out, "t4_e1.json"), "w"), indent=1)
        print("[E1]", json.dumps(e1["summary"]))
    if a.exp in ("seq", "both"):
        bounds = [(c["lo"], c["hi"]) for c in cks]
        cfg = dict(lr=args["init_lr"], wd=args.get("weight_decay") or 5e-4, epochs=a.seq_epochs or args["epochs"], bs=args["batch_size"],
                   workers=a.workers, min_lr=args.get("min_lr", 0))
        get_ds = lambda lo, hi, src, mode: dm.get_dataset(np.arange(lo, hi), source=src, mode=mode)
        net.to(dev)
        e2 = seq_drift(net, cks[0]["adapter"], get_ds, T_all, bounds, cfg, dev)
        json.dump(e2, open(os.path.join(a.out, "t4_e2.json"), "w"), indent=1)
    summarize(e1, e2, os.path.join(a.out, "t4_summary.md"), f"{args['dataset']} seed {seed}")
    print("[ghi]", os.path.join(a.out, "t4_summary.md"))
    return e1, e2


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--exp", default="both", choices=["cross", "seq", "both"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seq_epochs", type=int, default=None, help="epoch train tiếp mỗi task ở E2 (mặc định = epochs trong config)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
