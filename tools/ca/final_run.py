"""Lần chạy cuối, phần A và B: chỉ A_1 + head CA co 0.7 (hàng lớp mới HỌC LẠI trên f(x; A_1), kể cả task đầu) + ghép QDA co 0.7, beta = 1,
đánh giá ở MỌI giai đoạn. Tiền đăng ký: notes/reports/2026-12-22_prereg_final_run.md (lead duyệt 22/12, cả C1-C12).

    python tools/ca/final_run.py extract   --run_dir <run qkd> --cache <c.pt>        # GPU + dữ liệu; = ca_qda_lowrank.extract_run + chi phí train
    python tools/ca/final_run.py run       --cache <c.pt> --out <kq> [--train_log <train.log>]
    python tools/ca/final_run.py summarize --out <kq> [--quan <thư mục quan_vtab_seed*.json/npz>]

Bốn họ head, cùng thủ tục tuần tự (seed CA = seed·1000 + t, lr / epoch / số mẫu như train), chỉ khác khởi tạo và nguồn mẫu CA:
  P      : học lại + mẫu Gauss co 0.7                  -> PHƯƠNG PHÁP (bảng chính)
  Pfull  : học lại + mẫu Gauss co 0 (CA-Full)           -> mô tả (C3: tách J1 - P)
  J1     : học lại + rút có lặp từ đặc trưng train thật  -> mốc tham chiếu, cố ý dùng đặc trưng lớp cũ (phần C)
  pre    : head_pre (train cùng A_t) + mẫu co 0.7       -> chỉ để kiểm tổng với số cũ
Mỗi họ có nhánh `head` và `qda` (= head + 1·z(QDA co 0.7) trong top-5); riêng `pre` dùng beta cũ (mô tả, cách chọn không hợp lệ).
QDA, Σ_w, chuẩn hoá z và mọi mẫu CA ở giai đoạn t chỉ dùng lớp < hi (assert).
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

import a1_stagewise as S1  # noqa: E402
import ca_qda_lowrank as CQ  # noqa: E402
import oracle_gain_location as O  # noqa: E402
import patch_probe as P  # noqa: E402
from error_rescoring import jdump, jload, say  # noqa: E402

# ---------------------------------------------------------------- ghi TRƯỚC khi chạy (tiền đăng ký mục 4-6)
DATASETS, SEEDS, NAMES = S1.DATASETS, S1.SEEDS, S1.NAMES
SHRINK, BETA = 0.7, 1.0
BETA_OLD = S1.BETA_OLD
FAMILIES = {"P": ("refit", SHRINK, "gauss"), "Pfull": ("refit", 0.0, "gauss"), "J1": ("refit", SHRINK, "real"), "pre": ("pre", SHRINK, "gauss")}
ARMS = ("P_head", "P_qda", "Pfull_head", "Pfull_qda", "J1_head", "J1_qda", "pre_head", "pre_qda_bold")
MAIN = ("P_head", "P_qda")
ARM_NAMES = {"P_head": "A_1 + head CA co 0.7", "P_qda": "**A_1 + head CA co 0.7 + QDA (β = 1)** (phương pháp)",
             "Pfull_head": "mô tả: head CA co 0 (CA-Full)", "Pfull_qda": "mô tả: head CA co 0 + QDA (β = 1)",
             "J1_head": "tham chiếu J1: head từ đặc trưng thật", "J1_qda": "tham chiếu J1: head từ đặc trưng thật + QDA (β = 1)",
             "pre_head": "kiểm: head_pre + co 0.7", "pre_qda_bold": "mô tả: head_pre + QDA β cũ (cách chọn không hợp lệ)"}
EXPECT_P_MEAN = {"cifar224": 91.06, "imagenetr": 77.76, "imageneta": 56.46, "cub": 89.96}   # trung bình 3 seed, summary_patch_probe.md §1
TOL, TOL_VTAB, TOL_QUAN = 0.15, 0.30, 0.15


def expected(ds, seed):
    """{nhánh: (mốc, dung sai, chặn?)}. Bốn bộ: head_pre và β cũ từng seed (chặn). VTAB seed 1993: A_last lúc train (chặn), head_pre (mô tả)."""
    if ds in S1.EXPECT_HEAD and seed in SEEDS:
        i = SEEDS.index(seed)
        return {"pre_head": (S1.EXPECT_HEAD[ds][i], TOL, True), "pre_qda_bold": (S1.EXPECT_OLD[ds][i], TOL, True)}
    if ds == "vtab" and seed == 1993:
        E = S1.EXPECT_VTAB_1993
        return {"pre_head": (E["head"], TOL_VTAB, False), "pre_qda_bold": (E["fuse_bold"], TOL_VTAB, False), "train_log": (E["train_log"], TOL_VTAB, True)}
    return {}


# ---------------------------------------------------------------- bộ rút mẫu
class Guarded:
    """Bọc sample(c, n): assert chỉ rút lớp < hi (kiểm rò rỉ)."""

    def __init__(self, sample, hi):
        self.f, self.hi = sample, hi

    def __call__(self, c, n):
        assert c < self.hi, f"rút mẫu lớp {c} ≥ hi={self.hi}"
        return self.f(c, n)


class RealSampler:
    """sample(c, n): rút ngẫu nhiên CÓ LẶP n đặc trưng train thật của lớp c (RNG torch toàn cục, đã đặt seed·1000 + t)."""

    def __init__(self, F, y):
        self.idx = {int(c): (y == c).nonzero(as_tuple=True)[0] for c in torch.unique(y)}
        self.F = F

    def sample(self, c, n):
        i = self.idx[c]
        return self.F[i[torch.randint(len(i), (n,), device=i.device)]]


def refit_rows(Ftr, ytr, cks, head_hp, seed):
    """Hàng head lớp mới của từng task học lại CHỈ trên ảnh train của task đó (patch_probe.fit_rows, seed·1000 + lo)."""
    W, b = [], []
    for ck in cks:
        lo, hi = ck["lo"], ck["hi"]
        m = (ytr >= lo) & (ytr < hi)
        assert int(m.sum()) > 0
        w_, b_ = P.fit_rows(Ftr[m], ytr[m] - lo, hi - lo, head_hp, seed * 1000 + lo)
        W.append(w_), b.append(b_)
    return torch.cat(W), torch.cat(b)


def stagewise(st, cks, Ftr, ytr, Fte, yte, n_cls, D, seed, hp, head_hp, dev, beta_old, on_stage, families=FAMILIES):
    """Mọi họ head đi song song qua các giai đoạn; on_stage(t, lo, hi, y, preds{arm}, extra) nhận dự đoán trên lớp < hi.
    Trả {họ: (W, b)} giai đoạn cuối."""
    from head_sweep import make_model
    from models.ca_variants import align_head_sampler
    mean, cov, cnt = st
    ca_lr, ca_ep, n_per = hp
    Wpre = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    bpre = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    Wre, bre = refit_rows(Ftr, ytr, cks, head_hp, seed)
    real = RealSampler(Ftr, ytr)
    Hs = {k: ((Wre if init == "refit" else Wpre).clone(), (bre if init == "refit" else bpre).clone()) for k, (init, _, _) in families.items()}
    secs = {k: 0.0 for k in families}
    for t, ck in enumerate(cks):
        lo, hi = ck["lo"], ck["hi"]
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        Q, y = Fte[idx], yte[idx]
        sub = S1.subset(st, hi)
        assert max(sub[0]) == hi - 1 and len(sub[0]) == hi
        z = P.standard(O.gauss_scorer(*sub, SHRINK)(Q))                # QDA, Σ_w, chuẩn hoá: chỉ lớp < hi
        preds, extra = {}, {}
        for k, (init, shrink, source) in families.items():
            t0 = time.time()
            W, b = Hs[k]
            head = nn.Linear(D, n_cls).to(dev)
            with torch.no_grad():
                head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
            torch.manual_seed(seed * 1000 + t)
            if t > 0:
                smp = real.sample if source == "real" else make_model({"method": "ca", "kind": "full", "shrink": shrink}, mean, cov, cnt, hi).sample
                align_head_sampler(head, Guarded(smp, hi), hi, dev, ca_lr, ca_ep, n_per)
            with torch.no_grad():
                W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
                S = O.linear_scores(Q, W[:hi], b[:hi])
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            secs[k] += time.time() - t0
            preds[f"{k}_head"] = S.argmax(1)
            if k == "pre":
                preds["pre_qda_bold"] = P.fuse(S, z, beta_old)
            else:
                preds[f"{k}_qda"] = P.fuse(S, z, BETA)
            if k == "P":
                i = S.topk(min(P.TOPK, hi), 1).indices
                extra = {"top5_idx": i, "top5_logsoftmax": torch.log_softmax(S, 1).gather(1, i), "top5_z": z.gather(1, i)}
        on_stage(t, lo, hi, y, preds, extra)
    return Hs, secs


# ---------------------------------------------------------------- các bước
def extract(a):
    """ca_qda_lowrank.extract_run, rồi ghi thêm chi phí train của A_1 (run_info.json) và số tham số adapter vào meta."""
    CQ.extract_run(a)
    X = torch.load(a.cache, map_location="cpu")
    ri = os.path.join(a.run_dir, "run_info.json")
    info = json.load(open(ri, encoding="utf-8")) if os.path.exists(ri) else {}
    ck0 = torch.load(os.path.join(a.run_dir, "checkpoints", "task0.pt"), map_location="cpu")
    X["meta"]["cost"] = {"adapter_params": int(sum(v.numel() for v in ck0["adapter"].values())),
                         "task0_stage_seconds": (info.get("task_stage_seconds") or [None])[0],
                         "qkd_total_seconds": info.get("total_seconds"), "qkd_stage_seconds_total": info.get("stage_seconds_total"),
                         "gpu": info.get("gpu")}
    torch.save(X, a.cache)
    say(f"[extract] chi phí: {X['meta']['cost']}")


def mib(n_cls, D):
    """MiB fp32: thống kê lúc học (mean + cov đầy đủ), lúc suy luận (QDA: mean + Cholesky đầy đủ; head D·C + C)."""
    return {"stats_train": round(n_cls * (D + D * D) * 4 / 2 ** 20, 2), "qda_infer": round(n_cls * (D + D * D) * 4 / 2 ** 20, 2),
            "head": round((n_cls * D + n_cls) * 4 / 2 ** 20, 3)}


@torch.no_grad()
def run(a):
    from qkd_modes import Metrics
    t0, X = time.time(), CQ.Data(a.cache, a.device)
    ds, seed, m = X.ds, X.seed, X.m
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"result_{S1.stem(ds, seed)}.json")
    if os.path.exists(path):
        say(f"[run] {S1.stem(ds, seed)} đã có kết quả, không chấm lại")
        return
    st = CQ.stats(X.Ftr, X.ytr, X.n_cls)
    met = {k: Metrics(m["init_cls"], m["increment"]) for k in ARMS}
    npz = {}

    def on_stage(t, lo, hi, y, preds, extra):
        yn = y.cpu().numpy()
        npz[f"y|{t}"] = yn.astype(np.int16)
        for k, p in preds.items():
            pn = p.cpu().numpy()
            assert pn.max() < hi
            met[k].add(pn, yn, lo)
            npz[f"pred|{k}|{t}"] = pn.astype(np.int16)
        if t == len(X.cks) - 1:
            npz["top5_idx|P"] = extra["top5_idx"].cpu().numpy().astype(np.int16)
            npz["top5_logsoftmax|P"] = extra["top5_logsoftmax"].cpu().numpy().astype(np.float32)
            npz["top5_z|P"] = extra["top5_z"].cpu().numpy().astype(np.float32)

    with torch.enable_grad():
        _, secs = stagewise(st, X.cks, X.Ftr, X.ytr, X.Fte, X.yte, X.n_cls, X.D, seed, X.hp, m["head_hp"], X.dev, BETA_OLD[ds], on_stage)
    S = {k: v.summary() for k, v in met.items()}
    J = {"meta": dict(m, beta=BETA, beta_old=BETA_OLD[ds], shrink=SHRINK, families={k: list(v) for k, v in FAMILIES.items()}),
         "arms": {k: {"A_last": s["AB"], "A_avg": s["A"], "forgetting": s["forgetting"], "curve": s["top1_curve"],
                      "acc_matrix_task_by_stage": s["acc_matrix_group_by_stage"], "group_keys": s["group_keys"]} for k, s in S.items()},
         "forgetting_definition": S["P_head"]["forgetting_definition"],
         "cost": dict(m.get("cost") or {}, head_build_seconds={k: round(v, 1) for k, v in secs.items()}, mib=mib(X.n_cls, X.D),
                      head_params=X.n_cls * X.D + X.n_cls)}
    got = {k: J["arms"][k]["A_last"] for k in ARMS}
    got["train_log"] = S1.train_log_last(a.train_log)
    checks = []
    for k, (exp, tol, blk) in expected(ds, seed).items():
        g = got.get(k)
        checks.append({"name": k, "expected": exp, "got": g, "tol": tol, "ok": g is not None and abs(g - exp) <= tol + 1e-9, "blocking": blk})
    for c in checks:
        say(f"[check] {S1.stem(ds, seed)} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}" + ("" if c["blocking"] else " (chỉ mô tả)"))
    if not checks:
        say(f"[check] {S1.stem(ds, seed)}: không có mốc cũ (lần chạy mới)")
    J["checks"], J["seconds"] = checks, round(time.time() - t0, 1)
    if not all(c["ok"] for c in checks if c["blocking"]) and not a.allow_mismatch:
        jdump(dict(J, stopped="kiểm tổng lệch"), path.replace("result_", "stopped_"))
        raise SystemExit(f"[DỪNG] {S1.stem(ds, seed)}: kiểm tổng lệch")
    np.savez_compressed(os.path.join(a.out, f"pred_{S1.stem(ds, seed)}.npz"), **npz)
    jdump(J, path)
    say(f"[run] {S1.stem(ds, seed)}: " + " | ".join(f"{k} {J['arms'][k]['A_last']:.2f}/{J['arms'][k]['A_avg']:.2f}/{J['arms'][k]['forgetting']:.2f}" for k in ARMS)
        + f" | {J['seconds']:.0f}s")


# ---------------------------------------------------------------- tổng hợp
def quan_of(ds, seed, qdir):
    if ds in S1.QUAN:
        return S1.QUAN[ds].get(seed)
    p = os.path.join(qdir or "", f"quan_{ds}_seed{seed}.json")
    if qdir and os.path.exists(p):
        j = jload(p)
        return (j["A_last"], j["A_avg"], j["forgetting"])
    return None


def p_mean_check(R, ds):
    """Kiểm P (học lại) với trung bình 3 seed của patch_probe; chỉ khi đủ 3 seed."""
    if ds not in EXPECT_P_MEAN:
        return None
    v = [R[ds, s]["arms"]["P_head"]["A_last"] for s in SEEDS if (ds, s) in R]
    if len(v) < len(SEEDS):
        return {"expected": EXPECT_P_MEAN[ds], "got": None, "ok": None, "note": f"mới có {len(v)}/3 seed"}
    g = round(float(np.mean(v)), 3)
    return {"expected": EXPECT_P_MEAN[ds], "got": g, "ok": abs(g - EXPECT_P_MEAN[ds]) <= TOL + 1e-9}


def summarize(a):
    R = {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("result_") and f.endswith(".json"):
            j = jload(os.path.join(a.out, f))
            R[(j["meta"]["dataset"], j["meta"]["seed"])] = j
    have = [d for d in DATASETS if any(k[0] == d for k in R)]
    stopped = sorted(f for f in os.listdir(a.out) if f.startswith("stopped_") and not os.path.exists(os.path.join(a.out, f.replace("stopped_", "result_"))))
    pchk = {d: p_mean_check(R, d) for d in have}
    bad = [d for d, c in pchk.items() if c and c["ok"] is False]
    L = ["# Lần chạy cuối, phần A/B: chỉ A_1 + head CA co 0.7 (học lại hàng lớp mới) + QDA, β = 1, mọi giai đoạn", "",
         "Tiền đăng ký: `2026-12-22_prereg_final_run.md`. A_last, Ā, Forgetting (%, công thức `trainer.py`), trung bình ± std qua seed.",
         "J1 dùng đặc trưng thật của lớp cũ: **mốc tham chiếu, cố ý vi phạm điều kiện học tăng dần**. β cũ: chỉ mô tả, cách chọn không hợp lệ.", ""]
    if stopped:
        L += ["**Dừng vì kiểm tổng lệch:** " + ", ".join(stopped), ""]
    missing = [S1.stem(d, s) for d in have for s in SEEDS if (d, s) not in R]
    if missing:
        L += [f"**Thiếu {len(missing)} run:** " + ", ".join(missing), ""]
    if bad:
        L += ["**Kiểm P (trung bình 3 seed) lệch, không đưa vào bảng chính:** " + ", ".join(NAMES[d] for d in bad), ""]
    L += ["## Kiểm tổng", "", "| run | kiểm | cần | được | |", "|---|---|---|---|---|"]
    for (d, s), j in sorted(R.items()):
        for c in j["checks"]:
            L.append(f"| {S1.stem(d, s)} | {c['name']} | {c['expected']} | {c['got']} | {'khớp' if c['ok'] else 'LỆCH'}{'' if c.get('blocking', True) else ' (mô tả)'} |")
    for d, c in pchk.items():
        if c:
            L.append(f"| {NAMES[d]} (TB 3 seed) | P_head học lại | {c['expected']} | {c['got'] if c['got'] is not None else c['note']} | "
                     f"{'–' if c['ok'] is None else ('khớp' if c['ok'] else 'LỆCH')} |")
    for s in SEEDS:
        qp = os.path.join(a.quan or "", f"quan_vtab_seed{s}.json")
        if a.quan and os.path.exists(qp):
            for c in jload(qp).get("checks", []):
                L.append(f"| quan_adapter vtab_seed{s} | {c['name']} | {c['expected']} | {c['got']} | {'khớp' if c['ok'] else 'LỆCH'} |")
    L.append("")
    table = {}
    for metric, key, idx in (("Final Acc (A_last)", "A_last", 0), ("Average Acc (Ā)", "A_avg", 1), ("Forgetting (thấp hơn là tốt hơn)", "forgetting", 2)):
        L += [f"## {metric}", "", "| phương án | " + " | ".join(NAMES[d] for d in have) + " |", "|---" * (len(have) + 1) + "|"]
        L.append("| Paper QKD (Bảng 1, dòng riêng) | " + " | ".join(f"{S1.PAPER[d][idx]:.2f}" if idx < 2 else "–" for d in have) + " |")
        qv = {d: [(quan_of(d, s, a.quan) or (None,) * 3)[idx] for s in SEEDS] for d in have}
        L.append("| `quan_adapter` | " + " | ".join(S1.ms(qv[d]) for d in have) + " |")
        for arm in ARMS:
            v = {d: [R[d, s]["arms"][arm][key] if (d, s) in R else None for s in SEEDS] for d in have}
            table[key, arm] = v
            L.append(f"| {ARM_NAMES[arm]} | " + " | ".join(S1.ms(v[d]) + (" ⚠" if d in bad and arm in MAIN else "") for d in have) + " |")
        for arm in MAIN:
            diff = {d: [x - y for x, y in zip(table[key, arm][d], qv[d]) if x is not None and y is not None] for d in have}
            L.append(f"| {ARM_NAMES[arm]} − `quan_adapter`, từng seed | " + " | ".join(
                (", ".join(f"{x:+.2f}" for x in diff[d]) + f" (TB {np.mean(diff[d]):+.2f} ± {np.std(diff[d], ddof=1) if len(diff[d]) > 1 else 0:.2f})") if diff[d] else "–"
                for d in have) + " |")
        L.append("")
    # phân rã head (C2, C3): trung bình 3 seed, A_last
    L += ["## Mô tả: dư địa ở head (A_last, trung bình qua seed; từng seed trong ngoặc)", "",
          "J1 − P = (J1 − Pfull) + (Pfull − P). Nhánh +QDA: QDA của P và J1 dùng cùng thống kê A_1, nên chênh chỉ do head (C6).", "",
          "| hiệu | " + " | ".join(NAMES[d] for d in have) + " |", "|---" * (len(have) + 1) + "|"]
    for lab, x, y in (("J1 − P (head)", "J1_head", "P_head"), ("J1 − P (+QDA)", "J1_qda", "P_qda"), ("J1 − Pfull (head)", "J1_head", "Pfull_head"),
                      ("Pfull − P (head)", "Pfull_head", "P_head"), ("P(+QDA) − P(head)", "P_qda", "P_head"), ("P(+QDA) − head_pre β cũ", "P_qda", "pre_qda_bold")):
        cells = []
        for d in have:
            v = [R[d, s]["arms"][x]["A_last"] - R[d, s]["arms"][y]["A_last"] for s in SEEDS if (d, s) in R]
            cells.append(f"{np.mean(v):+.2f} ({', '.join(f'{u:+.2f}' for u in v)})" if v else "–")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    # ghép cặp (VTAB có dự đoán từng ảnh của quan_adapter)
    L += ["## Khoảng tin cậy 95% ghép cặp theo ảnh so với `quan_adapter` (giai đoạn cuối)", "", "| run | nhánh − quan_adapter |", "|---|---|"]
    for d in have:
        for s in SEEDS:
            for arm in MAIN:
                r = S1.paired_vs_quan(a.out, d, s, a.quan, arm)
                if r is not None:
                    txt = r["error"] if "error" in r else "{:+.2f} [{:+.2f}, {:+.2f}]".format(r["mean"], r["lo"], r["hi"])
                    L.append(f"| {S1.stem(d, s)} {ARM_NAMES[arm]} | {txt} |")
    L.append("")
    # chi phí
    L += ["## Chi phí (seed đầu có số)", "", "| dataset | train A_1 (s, task 0 giai đoạn 1) | train qkd đầy đủ (s) | tham số adapter | tham số head | dựng head P (s) | MiB thống kê lúc học | MiB QDA lúc suy luận |",
          "|---|---|---|---|---|---|---|---|"]
    for d in have:
        j = next((R[d, s] for s in SEEDS if (d, s) in R), None)
        c = j["cost"]
        t0s = (c.get("task0_stage_seconds") or {}).get("stage1_adapter")
        L.append(f"| {NAMES[d]} | {t0s if t0s is not None else '–'} | {c.get('qkd_total_seconds') or '–'} | {c.get('adapter_params', '–')} | {c['head_params']} | "
                 f"{c['head_build_seconds']['P']} | {c['mib']['stats_train']} | {c['mib']['qda_infer']} |")
    L += ["", "Thời gian train lấy từ `run_info.json` của run `qkd` cũ (GPU ghi trong đó); nhiều job chạy song song trên một GPU thì số này dài hơn khi chạy riêng.", ""]
    md = "\n".join(L) + "\n"
    open(os.path.join(a.out, "summary_final_run.md"), "w", encoding="utf-8").write(md)
    jdump({"missing": missing, "stopped": stopped, "p_mean_check": pchk, "excluded": bad,
           "table": {f"{k}|{arm}": v for (k, arm), v in table.items()}}, os.path.join(a.out, "table_final_run.json"))
    say(md)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("extract", "run", "summarize"))
    ap.add_argument("--run_dir")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--train_log", default=None, help="train.log của run qkd (VTAB seed 1993: kiểm A_last lúc train)")
    ap.add_argument("--quan", default=None, help="thư mục quan_{ds}_seed{s}.json/.npz (VTAB)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow_mismatch", action="store_true", help="chỉ để thử máy")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse()
    {"extract": extract, "run": run, "summarize": summarize}[args.step](args)
