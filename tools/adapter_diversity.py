"""Chẩn đoán độ khác nhau giữa các adapter A_1..A_T từ snapshot — KHÔNG huấn luyện.

    python tools/adapter_diversity.py --run_dir results/A/cub/train/seed1993 --results_root results

Với mỗi cặp task (i, j), i < j, dùng tối đa 256 ảnh test CỐ ĐỊNH (seed cố định) của task j, eval-mode, không augment,
không dropout, và tính trên đặc trưng CLS cuối f(x; A_k) (768 chiều):
  (a) CKA tuyến tính giữa f(x;A_i) và f(x;A_j);
  (b) góc chính giữa không gian hàng của down-projection A_i và A_j (trung bình 64 góc, trung bình 12 lớp, độ);
      kèm mốc 'hai không gian con ngẫu nhiên' để biết góc đo được có khác ngẫu nhiên hay không;
  (c) ||f(x;A_i) - f(x;A_j)|| / ||f(x;A_i)||, trung bình theo ảnh.
Ra: results_root/A/<dataset>/adapter_diversity/seed<seed>/{cka,angle_deg,ratio}.{npy,csv}, angle_deg_per_layer.npy,
summary.json, summary.md. Ma trận T x T: ô (i, j) với i < j có giá trị, còn lại NaN.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)


def linear_cka(X, Y):
    """CKA tuyến tính (dạng Gram, float64). X, Y: [N, d]."""
    X, Y = X.double(), Y.double()
    X, Y = X - X.mean(0, keepdim=True), Y - Y.mean(0, keepdim=True)
    Kx, Ky = X @ X.t(), Y @ Y.t()
    hsic = (Kx * Ky).sum()
    den = torch.sqrt((Kx * Kx).sum() * (Ky * Ky).sum())
    return float(hsic / den) if den > 0 else float("nan")


def row_space_basis(W):
    """Cơ sở trực chuẩn của không gian hàng của W [r, d] -> [d, r]."""
    q, _ = torch.linalg.qr(W.double().t())
    return q


def mean_principal_angle_deg(Qa, Qb):
    s = torch.linalg.svdvals(Qa.t() @ Qb).clamp(0.0, 1.0)
    return float(torch.rad2deg(torch.arccos(s)).mean())


def random_baseline_deg(d, r, draws=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(draws):
        qa = row_space_basis(torch.randn(r, d, generator=g, dtype=torch.float64))
        qb = row_space_basis(torch.randn(r, d, generator=g, dtype=torch.float64))
        vals.append(mean_principal_angle_deg(qa, qb))
    return float(np.mean(vals)), float(np.std(vals))


def save_matrix(out, name, M):
    np.save(os.path.join(out, name + ".npy"), M)
    with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i\\j"] + [f"A{j + 1}" for j in range(M.shape[1])])
        for i, row in enumerate(M):
            w.writerow([f"A{i + 1}"] + ["" if np.isnan(v) else f"{v:.6f}" for v in row])


def stats(M):
    T = M.shape[0]
    iu = [(i, j) for i in range(T) for j in range(i + 1, T)]
    vals = np.array([M[i, j] for i, j in iu])
    by_gap = {}
    for g in range(1, T):
        v = [M[i, i + g] for i in range(T - g)]
        by_gap[str(g)] = round(float(np.mean(v)), 4)
    with_a1 = [M[0, j] for j in range(1, T)]
    return {"mean_all_pairs": round(float(vals.mean()), 4) if len(vals) else None,
            "min": round(float(vals.min()), 4) if len(vals) else None,
            "max": round(float(vals.max()), 4) if len(vals) else None,
            "mean_by_gap_j_minus_i": by_gap,
            "mean_pairs_with_A1": round(float(np.mean(with_a1)), 4) if with_a1 else None}


def run(a):
    from models.qkd import Learner
    from utils.data_manager import DataManager

    dev = torch.device(a.device)
    args = json.load(open(a.config or os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = a.seed if a.seed is not None else (args["seed"][0] if isinstance(args["seed"], list) else args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None)
    args.setdefault("exp", "diversity")
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    T = dm.nb_tasks
    ck_dir = os.path.join(a.run_dir, "checkpoints")
    assert len([f for f in os.listdir(ck_dir) if f.startswith("task")]) == T, f"thiếu snapshot trong {ck_dir}"
    cks = [torch.load(os.path.join(ck_dir, f"task{t}.pt"), map_location="cpu") for t in range(T)]

    net = Learner(args)._network.eval()
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())
    depth = len(adapters[0])
    d_model, r = adapters[0][0].down.in_features, adapters[0][0].down.out_features

    cka = np.full((T, T), np.nan)
    ratio = np.full((T, T), np.nan)
    ang_l = np.full((depth, T, T), np.nan)
    n_used = []
    for j in range(T):
        lo, hi = cks[j]["lo"], cks[j]["hi"]
        ds = dm.get_dataset(np.arange(lo, hi), source="test", mode="test")          # không augment
        rng = np.random.RandomState(seed * 1000 + j)                                # 256 ảnh cố định theo (seed, task j)
        idx = np.sort(rng.choice(len(ds), size=min(a.n_images, len(ds)), replace=False))
        n_used.append(int(len(idx)))
        feats = {k: [] for k in range(j + 1)}
        with torch.no_grad():
            for _, x, _y in DataLoader(Subset(ds, idx.tolist()), batch_size=a.bs, shuffle=False, num_workers=a.workers):
                x = x.to(dev)
                for k in range(j + 1):
                    feats[k].append(net.encode(x, adapters[k]).float())
        F = {k: torch.cat(v) for k, v in feats.items()}
        for i in range(j):
            cka[i, j] = linear_cka(F[i], F[j])
            ratio[i, j] = float(((F[i] - F[j]).norm(dim=-1) / F[i].norm(dim=-1).clamp_min(1e-12)).mean())
        print(f"[task {j}] n={len(idx)} done")

    bases = [[row_space_basis(adapters[t][l].down.weight.detach().cpu()) for l in range(depth)] for t in range(T)]
    for i in range(T):
        for j in range(i + 1, T):
            for l in range(depth):
                ang_l[l, i, j] = mean_principal_angle_deg(bases[i][l], bases[j][l])
    ang = np.nanmean(ang_l, axis=0)
    ang[np.tril_indices(T)] = np.nan
    rb_mean, rb_std = random_baseline_deg(d_model, r)

    out = os.path.join(a.results_root, "A", args["dataset"], "adapter_diversity", f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    save_matrix(out, "cka", cka)
    save_matrix(out, "angle_deg", ang)
    save_matrix(out, "ratio", ratio)
    np.save(os.path.join(out, "angle_deg_per_layer.npy"), ang_l)
    summary = {
        "run_dir": a.run_dir, "dataset": args["dataset"], "seed": seed, "T": T, "n_images_per_task_j": n_used,
        "notes": ["ảnh: tập test của task j, chọn cố định theo (seed, j); eval-mode, không augment, không dropout",
                  "đặc trưng: CLS cuối f(x;A_k) sau norm cuối của ViT (768 chiều); CKA tuyến tính (Gram, float64)",
                  "góc: mean 64 góc chính của không gian hàng down.weight [64x768], rồi mean 12 lớp",
                  "ratio(i,j) = mean_n ||f_i - f_j|| / ||f_i||, tính trên ảnh task j"],
        "cka": stats(cka), "angle_deg": stats(ang), "ratio": stats(ratio),
        "angle_random_subspace_baseline_deg": {"mean": round(rb_mean, 3), "std": round(rb_std, 3), "dim": d_model, "rank": r},
    }
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# Độ khác nhau giữa adapter — {args['dataset']} seed {seed} (T={T})\n\n| số đo | trung bình mọi cặp | min | max | cặp với A1 |\n|---|---|---|---|---|\n")
        for k, nm in (("cka", "CKA (cao = giống nhau)"), ("angle_deg", "góc chính (độ)"), ("ratio", "‖f_i−f_j‖/‖f_i‖")):
            s = summary[k]
            f.write(f"| {nm} | {s['mean_all_pairs']} | {s['min']} | {s['max']} | {s['mean_pairs_with_A1']} |\n")
        f.write(f"\nMốc góc giữa hai không gian con ngẫu nhiên: {rb_mean:.2f}° ± {rb_std:.2f}°.\n")
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())
    print("output:", out)
    return summary


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_images", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
