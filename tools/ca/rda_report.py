"""Bảng kết luận cho đề cương "co về cov chung theo n_c" từ head_sweep --grid rda.

    python tools/ca/rda_report.py <results_root>          # đọc <results_root>/H/<dataset>/seed*/sweep.json

Tiêu chí chốt trước khi chạy (A_last, gate-select, chênh theo cặp cùng seed rồi lấy trung bình):
ca_rda_loo - LDA tốt nhất >= NEED và ca_rda_loo - ca_full_shr0.7 >= -0.3, ở cả bốn dataset, 3 seed.
Seed 1993 chỉ để loại sớm: dừng nếu có ô thấp hơn ngưỡng quá 0.7.
"""
import glob
import json
import os
import sys

import numpy as np

NEED = {"cifar224": 0.5, "cub": 0.5, "imagenetr": 0.5, "imageneta": 0.0}
NEED_SHR = -0.3
EARLY_SLACK = 0.7
LOG_TOL = 1.0               # |ca_full - train.log| lớn hơn thì coi như không tái lập, loại khỏi bảng
NEW, FIXED = "ca_rda_loo", "ca_full_shr0.7"
# mã tác giả quan_adapter, A_last (seed 1993: log 02/12 và lần chạy 19/12 cho IN-A)
AUTHOR = {"cifar224": {1993: 90.35}, "cub": {1993: 88.72}, "imagenetr": {1993: 75.38},
          "imageneta": {1993: 54.44, 1994: 54.05, 1995: 54.05}}


def load(root):
    R, bad = {}, []
    for f in sorted(glob.glob(os.path.join(root, "H", "*", "seed*", "sweep.json"))):
        J = json.load(open(f, encoding="utf-8"))
        m, rec = J["meta"], {r["variant"]: r for r in J["records"]}
        ref = m.get("train_log_top1_curve")
        if ref and abs(rec["ca_full"]["gate-select"]["A_last"] - ref[-1]) > LOG_TOL:
            bad.append(f"{m['dataset']} seed{m['seed']} (lệch {rec['ca_full']['gate-select']['A_last'] - ref[-1]:+.2f})")
            continue
        R.setdefault(m["dataset"], {})[m["seed"]] = rec
    return R, bad


def last(rec, v):
    return rec[v]["gate-select"]["A_last"]


def deltas(by_seed):
    """(tên LDA tốt nhất, Δ so LDA từng seed, Δ so shr0.7 từng seed)."""
    lda = max((v for v in next(iter(by_seed.values())) if v.startswith("lda")),
              key=lambda v: np.mean([last(r, v) for r in by_seed.values()]))
    seeds = sorted(by_seed)
    return lda, [last(by_seed[s], NEW) - last(by_seed[s], lda) for s in seeds], [last(by_seed[s], NEW) - last(by_seed[s], FIXED) for s in seeds]


def too_low(by_seed, ds):
    """Luật loại sớm trên seed quyết định."""
    _, a, b = deltas(by_seed)
    return np.mean(a) < NEED[ds] - EARLY_SLACK - 1e-9 or np.mean(b) < NEED_SHR - EARLY_SLACK - 1e-9


def report(root):
    R, bad = load(root)
    assert R or bad, f"Không có sweep.json trong {root}/H"
    L = ["# CA co về cov chung theo n_c (gate-select, %)", "",
         "| dataset | số seed | cấu hình | A_last | Ā | oracle A_last |", "|---|---|---|---|---|---|"]
    T = ["", "| dataset | mới − LDA | mới − shr0.7 | mới − CA-Full | mới − CA-OAS | mới − quan_adapter (số seed) | kết quả |",
         "|---|---|---|---|---|---|---|"]
    M, failed = [], []
    for ds, by_seed in R.items():
        lda, a, b = deltas(by_seed)
        for v in (lda, "ca_full", FIXED, "ca_oas", NEW):
            m = lambda r, k: np.mean([by_seed[s][v][r][k] for s in by_seed])
            L.append(f"| {ds} | {len(by_seed)} | {v} | {m('gate-select', 'A_last'):.2f} | {m('gate-select', 'A'):.2f} | {m('oracle', 'A_last'):.2f} |")
        ok = np.mean(a) >= NEED[ds] - 1e-9 and np.mean(b) >= NEED_SHR - 1e-9
        failed += [] if ok else [ds]
        d = lambda v: np.mean([last(r, NEW) - last(r, v) for r in by_seed.values()])
        au = [last(by_seed[s], NEW) - AUTHOR[ds][s] for s in by_seed if s in AUTHOR.get(ds, {})]
        T.append(f"| {ds} | {np.mean(a):+.2f} (cần ≥ {NEED[ds]:+.1f}) | {np.mean(b):+.2f} (cần ≥ {NEED_SHR:+.1f}) | {d('ca_full'):+.2f} | "
                 f"{d('ca_oas'):+.2f} | " + (f"{np.mean(au):+.2f} ({len(au)})" if au else "-") + f" | {'đạt' if ok else 'TRƯỢT'} |")
        first = by_seed[sorted(by_seed)[0]]
        r = first[NEW]
        M.append(f"- **{ds}**: ν₀ theo task (seed {sorted(by_seed)[0]}) = {r['nu_task']}; λ_c min/giữa/max = "
                 f"{r['lambda']['min']} / {r['lambda']['median']} / {r['lambda']['max']}")
        if "n_c" in r:                                           # nhóm lớp theo số ảnh (ba phần bằng nhau)
            order = np.argsort(np.array(r["n_c"]), kind="stable")
            for name, idx in zip(("ít ảnh", "vừa", "nhiều ảnh"), np.array_split(order, 3)):
                n = np.array(r["n_c"])[idx]
                diff = np.mean([np.mean(np.array(s[NEW]["per_class_last"])[idx] - np.array(s[FIXED]["per_class_last"])[idx])
                                for s in by_seed.values()])
                M.append(f"  - {name} (n_c {n.min()}–{n.max()}): mới − shr0.7 = {diff:+.2f} (trung bình theo lớp)")
    complete = set(R) == set(NEED)
    seeds = min((len(s) for s in R.values()), default=0)
    head = "KHÔNG ĐẠT" if failed else ("ĐẠT" if complete else "CHƯA ĐỦ DATASET")
    L += T + ["", f"**{head}** ({'3 seed' if seeds >= 3 else 'sơ bộ, chưa đủ 3 seed'}). Trượt: {', '.join(failed) or 'không'}.", "", "## Cơ chế", ""] + M
    if bad:
        L += ["", "Loại vì không tái lập được train.log: " + "; ".join(bad)]
    md = "\n".join(L) + "\n"
    open(os.path.join(root, "summary_rda.md"), "w", encoding="utf-8").write(md)
    return md


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(report(sys.argv[1]))
