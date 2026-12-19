"""Bảng kết luận cho đề cương CA-OAS từ head_sweep --grid oas.

    python tools/ca/oas_report.py <results_root>          # đọc <results_root>/H/<dataset>/seed*/sweep.json

Tiêu chí ghi trước khi chạy (A_last, gate-select, CA-OAS - LDA tốt nhất, trung bình seed). Đạt khi CẢ BỐN dataset đạt.
"""
import glob
import json
import os
import sys

import numpy as np

NEED = {"cifar224": 0.5, "cub": 0.5, "imagenetr": -0.5, "imageneta": 0.0}
LOG_TOL = 1.0               # |ca_full - train.log| lớn hơn thì coi như không tái lập, loại khỏi bảng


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


def passes(by_seed, ds):
    """(đạt?, Δ trung bình, tên LDA tốt nhất, Δ từng seed)."""
    mean = lambda v, k="A_last", r="gate-select": float(np.mean([by_seed[s][v][r][k] for s in by_seed]))
    lda = max((v for v in next(iter(by_seed.values())) if v.startswith("lda")), key=mean)
    per = [by_seed[s]["ca_oas"]["gate-select"]["A_last"] - by_seed[s][lda]["gate-select"]["A_last"] for s in sorted(by_seed)]
    d = float(np.mean(per))
    return d >= NEED[ds] - 1e-9, d, lda, per


def report(root):
    R, bad = load(root)
    assert R or bad, f"Không có sweep.json trong {root}/H"
    L = ["# CA-OAS (gate-select, %)", "",
         "| dataset | số seed | cấu hình | A_last | Ā | oracle A_last |", "|---|---|---|---|---|---|"]
    verdict = []
    for ds, by_seed in R.items():
        ok, d, lda, per = passes(by_seed, ds)
        for v in (lda, "ca_full", "ca_fixed0.3", "ca_oas"):
            m = lambda r, k: np.mean([by_seed[s][v][r][k] for s in by_seed])
            L.append(f"| {ds} | {len(by_seed)} | {v} | {m('gate-select', 'A_last'):.2f} | {m('gate-select', 'A'):.2f} | {m('oracle', 'A_last'):.2f} |")
        first = by_seed[sorted(by_seed)[0]]["ca_oas"]
        delta = lambda a: np.mean([by_seed[s]["ca_oas"]["gate-select"]["A_last"] - by_seed[s][a]["gate-select"]["A_last"] for s in by_seed])
        verdict.append((ds, ok, f"| {ds} | {d:+.2f} (cần ≥ {NEED[ds]:+.1f}) | {', '.join(f'{x:+.2f}' for x in per)} | {delta('ca_full'):+.2f} | "
                        f"{delta('ca_fixed0.3'):+.2f} | {first['lambda']['min']} / {first['lambda']['median']} / {first['lambda']['max']} | "
                        f"{first['n_per_class']['min']} / {first['n_per_class']['median']:.0f} / {first['n_per_class']['max']} | {'đạt' if ok else 'TRƯỢT'} |"))
    L += ["", "| dataset | CA-OAS − LDA | từng seed | − CA-Full | − CA-Fixed | λ min/giữa/max | n_c min/giữa/max | kết quả |",
          "|---|---|---|---|---|---|---|---|"] + [v[2] for v in verdict]
    complete = set(R) == set(NEED)
    failed = [ds for ds, ok, _ in verdict if not ok]
    seeds = min((len(s) for s in R.values()), default=0)
    head = "KHÔNG ĐẠT" if failed else ("ĐẠT" if complete else "CHƯA ĐỦ DATASET")
    L += ["", f"**{head}** ({'3 seed' if seeds >= 3 else 'sơ bộ, chưa đủ 3 seed'}). Trượt: {', '.join(failed) or 'không'}."]
    if bad:
        L += ["", "Loại vì không tái lập được train.log: " + "; ".join(bad)]
    md = "\n".join(L) + "\n"
    open(os.path.join(root, "summary_oas.md"), "w", encoding="utf-8").write(md)
    return md


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(report(sys.argv[1]))
