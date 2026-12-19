"""Nhánh B (P1): head dạng đóng trên f(x;A_1) của snapshot.

    python tools/ca/track_b.py --run_dir <run> --out results/TB

  quad       (chính)  head bậc hai cơ sở chung, nghiệm đóng; (K, ν₀) chọn bằng 5-fold ở task 1, ν₀ mỗi task sau đó
  bures_qda  (chính)  QDA với Σ_c co theo trắc địa Bures về cov chung, nghiệm đóng; ν₀ mỗi task bằng 5-fold
  quad_ca, bures_ca (phụ)  cùng mô hình nhưng head train trên mẫu Gauss như CA
  qda_lin    (đối chứng)   QDA với co tuyến tính (cùng lịch trọng số), để tách tác dụng của đường Bures
"""
import argparse

import torch

import track_common as T
from head_sweep import shrink_to_shared
from models.closed_form import pooled_cov


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="results/TB")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args(argv)
    run = T.Run(a.run_dir, a.device, a.workers, a.bs)
    sp = T.a1_space(run, run.adapter(0))
    records, correct, notes = {}, {}, []

    T.run_methods({"ca_full": (T.CA(sp, run), "info")}, "a1", "a1", sp, run, records, correct)
    known = T.A1_CA_FULL.get(run.ds, {}).get(run.seed)
    if known is not None:
        gap = records["a1:ca_full"]["A_last"] - known
        notes.append(f"CA-Full trên f(x;A_1) so với lần đo A_1-only: {gap:+.2f} điểm")
        if abs(gap) > T.LOG_TOL:
            T.stop(f"CA-Full f(x;A_1) lệch lần đo trước {gap:+.2f} điểm")

    # ---- chọn siêu tham số, chỉ từ ảnh train
    Sw1 = pooled_cov(sp["cov"], sp["cnt"], range(run.init)).double()
    U0 = torch.linalg.eigh(Sw1)[1][:, -max(T.K_GRID):].flip(1)           # thành phần chính lớn nhất trước
    ck0 = run.cks[0]
    first = T.cv_quad(sp, ck0["lo"], ck0["hi"], run.seed, U0, [k for k in T.K_GRID if k <= U0.shape[1]])
    K = max(first, key=first.get)[0]
    nu_quad = []
    for ck in run.cks:
        s = T.cv_quad(sp, ck["lo"], ck["hi"], run.seed, U0, [K])
        nu_quad.append(max(s, key=s.get)[1])
    nu_bur = []
    for ck in run.cks:
        s = T.cv_bures(sp, ck["lo"], ck["hi"], run.seed)
        nu_bur.append(max(s, key=s.get))
    nu_lin, nu_lin_c = T.select_rda(sp, run)
    qc, bc = T.nu_by_class(run.cks, nu_quad), T.nu_by_class(run.cks, nu_bur)
    notes += [f"quad: K={K}, ν₀ theo task {nu_quad}", f"bures: ν₀ theo task {nu_bur}", f"co tuyến tính (LOO): ν₀ {nu_lin}"]
    for line in notes:
        T.say("[chọn]", line)

    M = T.reference_methods(sp, run)
    M.pop("ca_full")
    bures = T.BuresCov(sp, bc)
    cache = {}

    def lin_cov(t, hi):
        if t not in cache:
            cache.clear()
            cache[t] = shrink_to_shared(sp["cov"], sp["cnt"], nu_lin_c, hi)[0]
        return cache[t]

    M["quad"] = (T.Quad(sp, run, U0, K, qc), "primary")
    M["bures_qda"] = (T.QDA(sp, bures), "primary")
    M["qda_lin"] = (T.QDA(sp, lin_cov), "ablation")
    M["quad_ca"] = (T.Quad(sp, run, U0, K, qc, trained=True), "secondary")
    M["bures_ca"] = (T.CA(sp, run, T.BuresCov(sp, bc)), "secondary")
    M["ca_rda_loo"] = (T.rda_method(sp, run, nu_lin_c), "ablation")
    T.run_methods(M, "a1", "a1", sp, run, records, correct)
    pairs = [["a1:bures_qda", "a1:qda_lin"], ["a1:bures_ca", "a1:ca_rda_loo"], ["a1:quad", "a1:lda_shr0.0"],
             ["a1:quad_ca", "a1:ca_full_shr0.7"]]
    T.save_result(a.out, "B", run, records, correct, {"notes": notes, "pairs": pairs})


if __name__ == "__main__":
    main()
