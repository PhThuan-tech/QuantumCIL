"""Hướng "nén bộ nhớ CA" (T1): train MỘT lần (snapshot), rồi quét nhiều cách xây head từ thống kê lớp — KHÔNG train lại adapter.

    python tools/head_sweep.py --run_dir results/A/cub/train/seed1993 --results_root results [--grid full] [--stages all]

Với mỗi biến thể (CA đầy đủ/chéo/chung/hạng thấp/chéo+hạng thấp/shrinkage, LDA, LDA+shrinkage):
  * thống kê lớp (mean, cov) tính trên f(x; A_task(c)) của dữ liệu train (đúng như Learner._collect_stats);
  * head theo từng giai đoạn: hàng lớp mới lấy từ snapshot (head_pre), hàng lớp cũ từ head của CHÍNH biến thể ở giai đoạn trước,
    rồi chạy CA (30 epoch, cùng siêu tham số trong config) trên mẫu sinh từ thống kê đã nén; LDA là nghiệm đóng;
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
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from qkd_modes import Metrics, gate_fid, mix_features, routing_weights, task_ids  # noqa: E402
from runlog import parse_train_log  # noqa: E402
from eval_modes import extract, _git_commit  # noqa: E402
from models.ca_variants import CovModel, align_head_sampler  # noqa: E402
from models.closed_form import lda_head  # noqa: E402

RANKS = (1, 2, 4, 8, 16, 32, 64)


def build_grid(name):
    """Danh sách biến thể: dict(name, method=ca|lda, kind, rank, shrink, shrink_to). 'core' ~12 biến thể, 'full' ~50."""
    V = [dict(name="ca_full", method="ca", kind="full"),
         dict(name="ca_diag", method="ca", kind="diag"),
         dict(name="ca_shared", method="ca", kind="shared"),
         dict(name="lda", method="lda", shrink=0.0)]
    if name == "core":
        V += [dict(name=f"ca_lr_r{r}", method="ca", kind="lowrank", rank=r) for r in (4, 16, 64)]
        V += [dict(name=f"ca_dlr_r{r}", method="ca", kind="diag_lowrank", rank=r) for r in (4, 16)]
        V += [dict(name="ca_full_shr0.5", method="ca", kind="full", shrink=0.5),
              dict(name="ca_lr_r16_shr0.5", method="ca", kind="lowrank", rank=16, shrink=0.5),
              dict(name="lda_shr0.1", method="lda", shrink=0.1)]
        return V
    V += [dict(name=f"lda_shr{l}", method="lda", shrink=l) for l in (0.01, 0.05, 0.1, 0.3)]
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
                    v.get("shrink_to", "shared"))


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
    variants = build_grid(a.grid)
    if a.only:
        keep = set(a.only.split(","))
        variants = [v for v in variants if v["name"] in keep]
    sk, sn = (int(x) for x in a.shard.split("/"))
    assert 0 <= sk < sn, a.shard
    variants = variants[sk::sn]                                  # chia vòng tròn cho cân tải giữa các tiến trình
    ref = parse_train_log(os.path.join(a.run_dir, "train.log")) if os.path.exists(os.path.join(a.run_dir, "train.log")) else {}
    records = []
    ca_full_mem = nb_cls * (D + D * D) * 4 / 2 ** 20            # theo công thức, để shard nào cũng tính được tỉ lệ
    for v in variants:
        tv = time.time()
        met = {r: Metrics(init_cls, inc) for r in ROUT}
        Wst, bst = pre_W.clone(), pre_b.clone()                 # trạng thái head của biến thể (mọi lớp), khởi tạo từ head_pre
        last_acc, mem = {}, None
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
            if v["method"] == "lda":
                if do_ca:
                    lda_head(head, mean, cov, cnt, hi, v.get("shrink", 0.0))
                nm = lda_numel(hi, D)
            else:
                m = make_model(v, mean, cov, cnt, hi)
                if do_ca:
                    align_head_sampler(head, m.sample, hi, dev, ca_lr, ca_ep, n_per)
                nm = m.numel()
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
                mem = nm
        rec = {"variant": v["name"], "method": v["method"], "kind": v.get("kind"), "rank": v.get("rank"),
               "shrink": v.get("shrink", 0.0), "shrink_to": v.get("shrink_to"), "mem_floats": int(mem),
               "mem_mib": round(mem * 4 / 2 ** 20, 3), "seconds": round(time.time() - tv, 1)}
        for r in ROUT:
            if a.stages == "all":
                s = met[r].summary()
                rec[r] = {"A": s["A"], "A_last": s["AB"], "curve": s["top1_curve"]}
            else:
                rec[r] = {"A": None, "A_last": round(last_acc[r], 2), "curve": None}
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
            "memory_definition": "float32; mean theo lớp + biểu diễn cov (+ cov chung/đẳng hướng nếu shrink) ở giai đoạn cuối; "
                                 "cov dày D*D (không tính nửa tam giác); không tính backbone/adapter/head"}
    suffix = "" if sn == 1 else f"_shard{sk}of{sn}"
    meta["shard"] = a.shard
    json.dump({"meta": meta, "records": records}, open(os.path.join(out, f"sweep{suffix}.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    with open(os.path.join(out, f"sweep{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "method", "kind", "rank", "shrink", "shrink_to", "mem_mib", "ratio_vs_ca_full",
                    "A_gate", "Alast_gate", "A_oracle", "Alast_oracle", "seconds"])
        for r in records:
            w.writerow([r["variant"], r["method"], r["kind"], r["rank"], r["shrink"], r["shrink_to"], r["mem_mib"],
                        r["ratio_vs_ca_full"], r["gate-select"]["A"], r["gate-select"]["A_last"], r["oracle"]["A"],
                        r["oracle"]["A_last"], r["seconds"]])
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
    ap.add_argument("--grid", default="core", choices=["core", "full"])
    ap.add_argument("--only", default=None, help="vd ca_full,lda,ca_lr_r16 (lọc theo tên biến thể)")
    ap.add_argument("--stages", default="all", choices=["all", "last"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ca_epochs", type=int, default=None, help="mặc định: crct_epochs trong config")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--shard", default="0/1", help="k/n: chỉ chạy biến thể thứ k, k+n, ... (chạy n tiến trình song song rồi gộp)")
    ap.add_argument("--prepare_only", action="store_true", help="chỉ trích đặc trưng + ghi cache (chạy trước khi mở các shard)")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
