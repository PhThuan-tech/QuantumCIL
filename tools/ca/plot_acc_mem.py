"""Tổng hợp head_sweep (mean ± std qua seed) -> bảng markdown + hình accuracy–bộ nhớ (T1).

    python tools/ca/plot_acc_mem.py --results_root results --dataset cub [--metric Alast] [--routing gate-select]

Đọc results_root/H/<dataset>/seed*/sweep.json. Ghi results_root/H/<dataset>/{summary.md, acc_vs_mem.png}.
"""
import argparse
import glob
import json
import os

import numpy as np

FAMILY = [("ca_full", "CA đầy đủ", "k", "*"), ("ca_diag", "CA chéo", "tab:gray", "s"), ("ca_shared", "cov chung", "tab:brown", "D"),
          ("lda", "LDA", "tab:red", "o"), ("ca_lr_", "hạng thấp", "tab:blue", "^"), ("ca_dlr_", "chéo+hạng thấp", "tab:cyan", "v"),
          ("ca_full_shr", "shrinkage (full→chung)", "tab:green", "P"), ("lda_shr", "LDA+shrinkage", "tab:orange", "X")]


STYLE = {"ca_full": ("CA đầy đủ", "k", "*"), "ca_diag": ("CA chéo", "tab:gray", "s"), "ca_shared": ("cov chung", "tab:brown", "D"),
         "lda": ("LDA", "tab:red", "o"), "ca_lr_": ("hạng thấp", "tab:blue", "^"), "ca_dlr_": ("chéo+hạng thấp", "tab:cyan", "v"),
         "ca_full_shr": ("shrinkage (full→chung)", "tab:green", "P"), "lda_shr": ("LDA+shrinkage", "tab:orange", "X"),
         "ca_lr_shr": ("hạng thấp+shrinkage", "tab:purple", "p"), "ridge": ("ridge/RLS dạng đóng", "tab:olive", "h")}


def fam(name):
    if name in ("ca_full", "ca_diag", "ca_shared", "lda"):
        return name
    if name.startswith("ridge"):
        return "ridge"
    if name.startswith("lda_shr"):
        return "lda_shr"
    if name.startswith("ca_full_shr"):
        return "ca_full_shr"
    if name.startswith("ca_dlr_"):
        return "ca_dlr_"
    if name.startswith("ca_lr_") and ("shr" in name or "iso" in name):
        return "ca_lr_shr"
    return "ca_lr_"


def load(root, ds):
    """Mỗi thư mục seed -> một run; gộp sweep.json và mọi sweep_shard*.json (trùng tên biến thể: bản sau thắng)."""
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "H", ds, "seed*"))):
        recs, meta = {}, None
        for f in sorted(glob.glob(os.path.join(d, "sweep*.json"))):
            j = json.load(open(f, encoding="utf-8"))
            meta = meta or j["meta"]
            for r in j["records"]:
                recs[r["variant"]] = r
        if recs:
            runs.append({"meta": meta, "records": list(recs.values())})
    assert runs, f"không thấy sweep*.json trong {root}/H/{ds}"
    return runs


def aggregate(runs, routing, metric):
    key = {"A": "A", "Alast": "A_last"}[metric]
    names = list(dict.fromkeys(r["variant"] for run in runs for r in run["records"]))
    rows = []
    for n in names:
        recs = [r for run in runs for r in run["records"] if r["variant"] == n]
        vals = [r[routing][key] for r in recs if r[routing][key] is not None]
        rows.append({"variant": n, "mem_mib": recs[0]["mem_mib"], "ratio": recs[0].get("ratio_vs_ca_full"),
                     "mean": float(np.mean(vals)) if vals else None,
                     "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--metric", default="Alast", choices=["A", "Alast"])
    ap.add_argument("--routing", default="gate-select", choices=["gate-select", "oracle"])
    a = ap.parse_args()
    runs = load(a.results_root, a.dataset)
    rows = aggregate(runs, a.routing, a.metric)
    out = os.path.join(a.results_root, "H", a.dataset)
    ref = next((r for r in rows if r["variant"] == "ca_full"), None)
    lda = next((r for r in rows if r["variant"] == "lda"), None)
    lines = [f"# head_sweep · {a.dataset} · {a.metric} · routing={a.routing} · {len(runs)} seed",
             "", "| variant | mem (MiB) | ×CA đầy đủ | acc (mean ± std) | Δ vs CA | Δ vs LDA |", "|---|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: r["mem_mib"]):
        if r["mean"] is None:
            continue
        d_ca = f"{r['mean'] - ref['mean']:+.2f}" if ref and ref["mean"] is not None else "—"
        d_lda = f"{r['mean'] - lda['mean']:+.2f}" if lda and lda["mean"] is not None else "—"
        lines.append(f"| {r['variant']} | {r['mem_mib']:.2f} | {r['ratio'] if r['ratio'] is not None else '—'} | "
                     f"{r['mean']:.2f} ± {r['std']:.2f} | {d_ca} | {d_lda} |")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as ex:
        print("[plot] bỏ qua (thiếu matplotlib):", ex)
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for f, (lab, col, mk) in STYLE.items():
        pts = sorted([(r["mem_mib"], r["mean"], r["std"]) for r in rows if r["mean"] is not None and fam(r["variant"]) == f])
        if pts:
            x, y, s = zip(*pts)
            ax.errorbar(x, y, yerr=s, label=lab, color=col, marker=mk, ms=7, lw=1, capsize=2, alpha=.9)
    ax.set_xscale("log")
    ax.set_xlabel("bộ nhớ thống kê lớp (MiB, fp32, log)")
    ax.set_ylabel({"A": "Ā (%)", "Alast": "A_last (%)"}[a.metric])
    ax.set_title(f"{a.dataset}: độ chính xác theo bộ nhớ ({a.routing}, {len(runs)} seed)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "acc_vs_mem.png"), dpi=150)
    print("[plot]", os.path.join(out, "acc_vs_mem.png"))


if __name__ == "__main__":
    main()
