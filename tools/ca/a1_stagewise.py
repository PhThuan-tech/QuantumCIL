"""Số cho bảng chính: chỉ A_1 + head CA co 0.7 + ghép QDA co 0.7 đầy đủ, beta = 1 CỐ ĐỊNH, đánh giá ở MỌI giai đoạn.
Tiền đăng ký: notes/reports/2026-12-22_prereg_bang_chinh_beta1.md (lead duyệt một lần chạy, 22/12).

    python tools/ca/a1_stagewise.py extract   --run_dir <run qkd> --cache <c.pt>          # cần GPU + dữ liệu (dùng lại ca_qda_lowrank.extract_run)
    python tools/ca/a1_stagewise.py run       --cache <c.pt> --out <kq> [--train_log <train.log>]
    python tools/ca/a1_stagewise.py summarize --out <kq> [--quan <thư mục quan_*.json/npz>]

Ở giai đoạn t (lớp < hi):
  head   : head CA co 0.7 tuần tự (khởi tạo hàng lớp mới từ head_pre, CA trên mẫu sinh từ thống kê lớp < hi; Σ_w chỉ gộp lớp < hi)
  fuse_b1: head + beta * standard(QDA co 0.7) trong top-5 của head, beta = 1; QDA, Σ_w và phép chuẩn hoá chỉ trên lớp < hi
  fuse_bold: như trên với beta cũ (4/1/1/4, VTAB 4), CHỈ ĐỂ MÔ TẢ: beta cũ chọn trên ảnh giữ lại của mọi lớp, không hợp lệ
Không có phần giữ lại, không chọn gì: mọi số chấm test một lần.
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

import ca_qda_lowrank as CQ  # noqa: E402
import oracle_gain_location as O  # noqa: E402
import patch_probe as P  # noqa: E402
from error_rescoring import jdump, jload, say  # noqa: E402

# ---------------------------------------------------------------- ghi TRƯỚC khi chạy (tiền đăng ký mục 1, 4)
DATASETS = ("cifar224", "imagenetr", "imageneta", "cub", "vtab")
SEEDS = (1993, 1994, 1995)
NAMES = {"cifar224": "CIFAR-100", "imagenetr": "ImageNet-R", "imageneta": "ImageNet-A (20 task)", "cub": "CUB", "vtab": "VTAB"}
SHRINK = 0.7
BETA_MAIN = 1.0
BETA_OLD = {"cifar224": 4.0, "imagenetr": 1.0, "imageneta": 1.0, "cub": 4.0, "vtab": 4.0}
ARMS = ("head", "fuse_b1", "fuse_bold")
ARM_NAMES = {"head": "chỉ head CA co 0.7", "fuse_b1": "+ ghép QDA, β = 1 (chính)", "fuse_bold": "+ ghép QDA, β cũ (mô tả, cách chọn không hợp lệ)"}
TOL, TOL_VTAB = 0.15, 0.30
# A_last giai đoạn cuối: head co 0.7 trên A_1 (kiểm tổng patch_probe) và ghép QDA ở β cũ (= head + chênh từng seed, summary_patch_probe.md)
EXPECT_HEAD = {"cifar224": (91.38, 91.36, 90.88), "imagenetr": (77.35, 77.77, 77.78), "imageneta": (56.81, 56.62, 54.38), "cub": (89.61, 89.48, 89.78)}
EXPECT_OLD = {"cifar224": (92.10, 92.26, 92.11), "imagenetr": (78.67, 78.69, 78.36), "imageneta": (57.67, 57.15, 54.78), "cub": (89.95, 89.65, 89.99)}
EXPECT_VTAB_1993 = {"head": 91.58, "fuse_bold": 91.87, "train_log": 92.20}          # train lại: dung sai TOL_VTAB
# quan_adapter (A_last, Ā, Forgetting) từ log: seed 1993 CIFAR/CUB/IN-R = log 02/12 (git 01756ca, tools/outs/QKD_Repo/logs/quan_adapter);
# seed 1994/1995 = notes/reports/data/AUTHOR3_run_*.log; IN-A 20 task = AUTHOR_ina20_seed*.log. VTAB: chạy lại trong notebook (có dự đoán từng ảnh).
QUAN = {
    "cifar224": {1993: (90.35, 93.906, 4.978), 1994: (89.99, 93.536, 4.989), 1995: (90.35, 93.28, 4.633)},
    "imagenetr": {1993: (75.38, 80.221, 7.081), 1994: (75.30, 80.223, 7.238), 1995: (75.33, 79.87, 7.429)},
    "imageneta": {1993: (54.44, 65.024, 10.834), 1994: (54.05, 64.029, 11.092), 1995: (54.05, 62.536, 10.815)},
    "cub": {1993: (88.72, 92.84, 3.873), 1994: (88.55, 92.678, 4.284), 1995: (88.30, 91.085, 3.189)},
}
QUAN_VTAB_1993 = 92.34
PAPER = {"cifar224": (90.20, 94.08), "imagenetr": (77.67, 81.79), "imageneta": (55.56, 65.77), "cub": (90.12, 93.54), "vtab": (92.20, 95.81)}   # (A_B, Ā), Bảng 1 arXiv 2604.11112


def stem(ds, seed):
    return f"{ds}_seed{seed}"


def expected(ds, seed):
    """Trả {kiểm: (mốc, dung sai)} cho run này."""
    if ds in EXPECT_HEAD and seed in SEEDS:
        i = SEEDS.index(seed)
        return {"head": (EXPECT_HEAD[ds][i], TOL), "fuse_bold": (EXPECT_OLD[ds][i], TOL)}
    if ds == "vtab" and seed == 1993:
        return {k: (v, TOL_VTAB) for k, v in EXPECT_VTAB_1993.items()}
    return {}


def blocking(ds, name):
    """VTAB train lại không lặp lại tuyệt đối (hai lần train trước: 92.16 và 92.42), nên head/β cũ chỉ để mô tả; chỉ train.log là kiểm chặn."""
    return ds != "vtab" or name == "train_log"


# ---------------------------------------------------------------- đánh giá từng giai đoạn
def subset(st, hi):
    mean, cov, cnt = st
    return ({c: mean[c] for c in range(hi)}, {c: cov[c] for c in range(hi)}, {c: cnt[c] for c in range(hi)})


def stagewise(st, cks, Fte, yte, n_cls, D, seed, hp, dev, betas, on_stage):
    """Đúng các bước của CQ.build_head (kind="full"), thêm đánh giá sau mỗi giai đoạn. Trả (W, b) cuối để so với build_head.
    on_stage(t, lo, hi, y, preds{arm: pred}) nhận dự đoán của các lớp < hi."""
    from head_sweep import make_model
    from models.ca_variants import align_head_sampler
    mean, cov, cnt = st
    ca_lr, ca_ep, n_per = hp
    W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    for t, ck in enumerate(cks):
        lo, hi = ck["lo"], ck["hi"]
        head = nn.Linear(D, n_cls).to(dev)
        with torch.no_grad():
            head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
        torch.manual_seed(seed * 1000 + t)
        if t > 0:
            align_head_sampler(head, make_model(CQ.ca_variant("full"), mean, cov, cnt, hi).sample, hi, dev, ca_lr, ca_ep, n_per)
        with torch.no_grad():
            W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
            idx = (yte < hi).nonzero(as_tuple=True)[0]
            Q, y = Fte[idx], yte[idx]
            S = O.linear_scores(Q, W[:hi], b[:hi])
            z = P.standard(O.gauss_scorer(*subset(st, hi), SHRINK)(Q))           # QDA, Σ_w và chuẩn hoá: chỉ lớp < hi
            preds = {"head": S.argmax(1)}
            for arm, beta in betas.items():
                preds[arm] = P.fuse(S, z, beta)
            on_stage(t, lo, hi, y, preds)
    return W, b


def train_log_last(path):
    from runlog import parse_train_log
    c = parse_train_log(path).get("curve") if path and os.path.exists(path) else None
    return float(c[-1]) if c else None


@torch.no_grad()
def run(a):
    from qkd_modes import Metrics
    t0, X = time.time(), CQ.Data(a.cache, a.device)
    ds, seed, m = X.ds, X.seed, X.m
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"result_{stem(ds, seed)}.json")
    if os.path.exists(path):
        say(f"[run] {stem(ds, seed)} đã có kết quả, không chấm lại")
        return
    st = CQ.stats(X.Ftr, X.ytr, X.n_cls)
    met = {k: Metrics(m["init_cls"], m["increment"]) for k in ARMS}
    npz = {}

    def on_stage(t, lo, hi, y, preds):
        yn = y.cpu().numpy()
        npz[f"y|{t}"] = yn.astype(np.int16)
        for k, p in preds.items():
            pn = p.cpu().numpy()
            met[k].add(pn, yn, lo)
            npz[f"pred|{k}|{t}"] = pn.astype(np.int16)

    with torch.enable_grad():
        stagewise(st, X.cks, X.Fte, X.yte, X.n_cls, X.D, seed, X.hp, X.dev, {"fuse_b1": BETA_MAIN, "fuse_bold": BETA_OLD[ds]}, on_stage)
    S = {k: v.summary() for k, v in met.items()}
    J = {"meta": dict(m, beta_main=BETA_MAIN, beta_old=BETA_OLD[ds], shrink=SHRINK),
         "arms": {k: {"A_last": s["AB"], "A_avg": s["A"], "forgetting": s["forgetting"], "curve": s["top1_curve"],
                      "acc_matrix_task_by_stage": s["acc_matrix_group_by_stage"], "group_keys": s["group_keys"]} for k, s in S.items()},
         "forgetting_definition": S["head"]["forgetting_definition"]}
    # ---- kiểm tổng
    got = {k: J["arms"][k]["A_last"] for k in ARMS}
    got["train_log"] = train_log_last(a.train_log)
    checks = []
    for k, (exp, tol) in expected(ds, seed).items():
        g = got.get(k)
        checks.append({"name": k, "expected": exp, "got": g, "tol": tol, "ok": g is not None and abs(g - exp) <= tol + 1e-9, "blocking": blocking(ds, k)})
    for c in checks:
        say(f"[check] {stem(ds, seed)} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}" + ("" if c["blocking"] else " (chỉ mô tả)"))
    if not checks:
        say(f"[check] {stem(ds, seed)}: không có mốc cũ (lần chạy mới)")
    J["checks"], J["seconds"] = checks, round(time.time() - t0, 1)
    if not all(c["ok"] for c in checks if c["blocking"]) and not a.allow_mismatch:
        jdump(dict(J, stopped="kiểm tổng lệch"), path.replace("result_", "stopped_"))
        raise SystemExit(f"[DỪNG] {stem(ds, seed)}: kiểm tổng lệch")
    np.savez_compressed(os.path.join(a.out, f"pred_{stem(ds, seed)}.npz"), **npz)
    jdump(J, path)
    say(f"[run] {stem(ds, seed)}: " + " | ".join(f"{k} A_last {J['arms'][k]['A_last']:.2f} Ā {J['arms'][k]['A_avg']:.2f} F {J['arms'][k]['forgetting']:.2f}" for k in ARMS)
        + f" | {J['seconds']:.0f}s")


# ---------------------------------------------------------------- tổng hợp
def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else "")


def quan_of(ds, seed, qdir):
    """(A_last, Ā, Forgetting) của quan_adapter: hằng số từ log (4 bộ) hoặc quan_{ds}_seed{s}.json do run_with_preds ghi (VTAB)."""
    if ds in QUAN:
        return QUAN[ds].get(seed)
    p = os.path.join(qdir or "", f"quan_{ds}_seed{seed}.json")
    if qdir and os.path.exists(p):
        j = jload(p)
        return (j["A_last"], j["A_avg"], j["forgetting"])
    return None


def paired_vs_quan(out, ds, seed, qdir, arm):
    """Khoảng tin cậy 95% ghép cặp theo ảnh, giai đoạn cuối: arm − quan_adapter. Chỉ khi có dự đoán từng ảnh và cùng thứ tự ảnh."""
    qp = os.path.join(qdir or "", f"quan_{ds}_seed{seed}.npz")
    mp = os.path.join(out, f"pred_{stem(ds, seed)}.npz")
    if not (qdir and os.path.exists(qp) and os.path.exists(mp)):
        return None
    q, z = np.load(qp), np.load(mp)
    T = max(int(k.split("|")[1]) for k in z.files if k.startswith("y|"))
    yq, pq = q[f"y|{T}"], q[f"pred|{T}"]
    y, p = z[f"y|{T}"], z[f"pred|{arm}|{T}"]
    if len(yq) != len(y) or not np.array_equal(yq.astype(np.int64), y.astype(np.int64)):
        return {"error": "thứ tự ảnh test khác nhau, không ghép cặp được"}
    return O.boot((p == y).astype(float) - (pq == yq).astype(float), 95)


def summarize(a):
    R = {}
    for f in sorted(os.listdir(a.out)):
        if f.startswith("result_") and f.endswith(".json"):
            j = jload(os.path.join(a.out, f))
            R[(j["meta"]["dataset"], j["meta"]["seed"])] = j
    stopped = sorted(f for f in os.listdir(a.out) if f.startswith("stopped_") and not os.path.exists(os.path.join(a.out, f.replace("stopped_", "result_"))))
    L = ["# Bảng chính: chỉ A_1 + head CA co 0.7 + ghép QDA đầy đủ, β = 1 cố định, mọi giai đoạn", "",
         "Tiền đăng ký: `2026-12-22_prereg_bang_chinh_beta1.md`. A_last, Ā, Forgetting (%, Forgetting theo công thức trainer.py), trung bình ± std qua seed.",
         "β cũ chọn trên ảnh giữ lại của mọi lớp (cần ảnh lớp cũ): **chỉ để mô tả**.", ""]
    if stopped:
        L += ["**Dừng vì kiểm tổng lệch:** " + ", ".join(stopped), ""]
    missing = [stem(d, s) for d in DATASETS for s in SEEDS if (d, s) not in R]
    if missing:
        L += [f"**Thiếu {len(missing)} run:** " + ", ".join(missing), ""]
    # kiểm tổng
    L += ["## Kiểm tổng", "", "| run | kiểm | cần | được | |", "|---|---|---|---|---|"]
    for (d, s), j in sorted(R.items()):
        for c in j["checks"]:
            L.append(f"| {stem(d, s)} | {c['name']} | {c['expected']} | {c['got']} | {'khớp' if c['ok'] else 'LỆCH'}{'' if c.get('blocking', True) else ' (mô tả)'} |")
    for s in SEEDS:
        qp = os.path.join(a.quan or "", f"quan_vtab_seed{s}.json")
        if a.quan and os.path.exists(qp):
            qj = jload(qp)
            for c in qj.get("checks", []):
                L.append(f"| quan_adapter vtab_seed{s} | {c['name']} | {c['expected']} | {c['got']} | {'khớp' if c['ok'] else 'LỆCH'} |")
    L.append("")
    table = {}
    for metric, key, idx in (("Final Acc (A_last)", "A_last", 0), ("Average Acc (Ā)", "A_avg", 1), ("Forgetting (thấp hơn là tốt hơn)", "forgetting", 2)):
        L += [f"## {metric}", "", "| phương án | " + " | ".join(NAMES[d] for d in DATASETS) + " |", "|---" * (len(DATASETS) + 1) + "|"]
        if idx < 2:
            L.append("| Paper QKD (Bảng 1) | " + " | ".join(f"{PAPER[d][idx]:.2f}" for d in DATASETS) + " |")
        else:
            L.append("| Paper QKD (Bảng 1) | " + " | ".join("–" for _ in DATASETS) + " |")
        qv = {d: [quan_of(d, s, a.quan)[idx] if quan_of(d, s, a.quan) else None for s in SEEDS] for d in DATASETS}
        L.append("| `quan_adapter` | " + " | ".join(ms(qv[d]) for d in DATASETS) + " |")
        for arm in ARMS:
            v = {d: [R[d, s]["arms"][arm][key] if (d, s) in R else None for s in SEEDS] for d in DATASETS}
            table[key, arm] = v
            L.append(f"| {ARM_NAMES[arm]} | " + " | ".join(ms(v[d]) for d in DATASETS) + " |")
        for arm in ("head", "fuse_b1"):
            diff = {d: [x - y for x, y in zip(table[key, arm][d], qv[d]) if x is not None and y is not None] for d in DATASETS}
            L.append(f"| {ARM_NAMES[arm]} − `quan_adapter`, từng seed | " + " | ".join(
                (", ".join(f"{x:+.2f}" for x in diff[d]) + f" (TB {np.mean(diff[d]):+.2f})") if diff[d] else "–" for d in DATASETS) + " |")
        L.append("")
    # ghép cặp VTAB
    L += ["## Khoảng tin cậy 95% ghép cặp theo ảnh so với `quan_adapter` (giai đoạn cuối)", "",
          "Chỉ VTAB có dự đoán từng ảnh của `quan_adapter`.", "", "| run | nhánh − quan_adapter |", "|---|---|"]
    for s in SEEDS:
        for arm in ("head", "fuse_b1"):
            r = paired_vs_quan(a.out, "vtab", s, a.quan, arm)
            if r is not None:
                txt = r["error"] if "error" in r else f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"
                L.append(f"| vtab_seed{s} {ARM_NAMES[arm]} | {txt} |")
    L.append("")
    # β = 1 so với β cũ
    L += ["## Mô tả: β = 1 trừ β cũ (A_last, từng seed)", "", "| dataset | từng seed |", "|---|---|"]
    for d in DATASETS:
        v = [R[d, s]["arms"]["fuse_b1"]["A_last"] - R[d, s]["arms"]["fuse_bold"]["A_last"] for s in SEEDS if (d, s) in R]
        L.append(f"| {NAMES[d]} | {', '.join(f'{x:+.2f}' for x in v) or '–'} |")
    md = "\n".join(L) + "\n"
    open(os.path.join(a.out, "summary_a1_stagewise.md"), "w", encoding="utf-8").write(md)
    jdump({"missing": missing, "stopped": stopped,
           "table": {f"{k}|{arm}": v for (k, arm), v in table.items()}}, os.path.join(a.out, "table_a1_stagewise.json"))
    print(md)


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
    if args.step == "extract":
        CQ.extract_run(args)
    else:
        {"run": run, "summarize": summarize}[args.step](args)
