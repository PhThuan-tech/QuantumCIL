"""Nhánh A (P0): CA với Σ_c co về cov chung, ν₀ mỗi task chọn bằng bỏ-một-ảnh trên ảnh train (ca_rda_loo).

    python tools/ca/track_a.py --run_dir <run có checkpoints/ + config.json> --out results/TA

Bản chính chạy trong không gian pipeline (cổng chọn adapter). Thêm không gian f(x;A_1) để so với nhánh B và C.
"""
import argparse
import csv
import os

import numpy as np
import torch

import track_common as T
from head_sweep import shrink_to_shared
from runlog import parse_train_log


def lambda_table(sp, run, nu_task, nu, cor_new, cor_ref, path):
    """Mỗi lớp: số ảnh train, λ_c, độ chính xác test của bản mới và của shr0.7 (giai đoạn cuối)."""
    yte = sp["stages"][-1][0].cpu().numpy()
    rows = []
    for t, ck in enumerate(run.cks):
        for c in range(ck["lo"], ck["hi"]):
            n = sp["cnt"][c]
            m = yte == c
            rows.append([c, t, n, round(nu[c] / (nu[c] + n - 1), 4), nu_task[t],
                         round(100 * float(cor_new[m].mean()), 2), round(100 * float(cor_ref[m].mean()), 2), int(m.sum())])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "task", "n_c", "lambda_c", "nu0", "acc_rda", "acc_shr0.7", "n_test"])
        w.writerows(rows)
    a = np.array([[r[2], r[3], r[5], r[6]] for r in rows], dtype=float)
    notes = [f"ν₀ theo task: {nu_task}"]
    for name, idx in zip(("ít ảnh", "vừa", "nhiều ảnh"), np.array_split(np.argsort(a[:, 0], kind="stable"), 3)):
        s = a[idx]
        notes.append(f"{name} (n_c {int(s[:, 0].min())}–{int(s[:, 0].max())}): λ_c trung vị {np.median(s[:, 1]):.3f}; "
                     f"rda − shr0.7 = {np.mean(s[:, 2] - s[:, 3]):+.2f} (trung bình theo lớp)")
    return notes + ["λ_c = ν₀/(ν₀+n_c−1) nên giảm theo n_c là do công thức, không phải phát hiện; chi tiết ở file CSV"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="results/TA")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args(argv)
    run = T.Run(a.run_dir, a.device, a.workers, a.bs)
    records, correct, notes = {}, {}, []

    sp = T.pipeline_space(run)
    # kiểm tái lập trước mọi thứ khác: CA-Full phải khớp train.log
    log = os.path.join(a.run_dir, "train.log")
    ref = parse_train_log(log).get("curve") if os.path.exists(log) else None
    T.run_methods({"ca_full": (T.CA(sp, run), "info")}, "pipeline", "pipeline", sp, run, records, correct)
    if ref is None:
        notes.append("không có train.log: KHÔNG kiểm được tái lập")
    else:
        gap = records["pipeline:ca_full"]["A_last"] - ref[-1]
        notes.append(f"CA-Full so với train.log: {gap:+.2f} điểm")
        if abs(gap) > T.LOG_TOL:
            T.stop(f"CA-Full lệch train.log {gap:+.2f} điểm (kiểm tra dataset / trọng số)")

    for space, sp_ in (("pipeline", sp), ("a1", None)):
        sp_ = sp_ or T.a1_space(run, run.adapter(0))
        nu_task, nu = T.select_rda(sp_, run)
        T.say(f"[loo] {space}: ν₀ = {nu_task}")
        M = T.reference_methods(sp_, run)
        if space == "pipeline":
            M.pop("ca_full")
        M["ca_rda_loo"] = (T.rda_method(sp_, run, nu), "primary" if space == "pipeline" else "secondary")
        T.run_methods(M, space, space, sp_, run, records, correct)
        if space == "pipeline":
            os.makedirs(a.out, exist_ok=True)
            notes += lambda_table(sp_, run, nu_task, nu, correct["pipeline:ca_rda_loo"], correct["pipeline:ca_full_shr0.7"],
                                  T.result_stem(a.out, "A", run.ds, run.seed) + "_lambda.csv")
    T.save_result(a.out, "A", run, records, correct, {"notes": notes})


if __name__ == "__main__":
    main()
