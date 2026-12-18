"""Báo cáo lưu thống kê lớp ở fp16/int8 (đầu ra của `head_sweep.py --grid quant`).

    python tools/ca/quant_report.py --results_root results [--metric Alast] [--routing gate-select] [--tol 2] [--gain 0.5]

Đọc results_root/H/<ds>/seed*/sweep*.json; biến thể có hậu tố _q16 (fp16), _q8 (int8), không hậu tố = fp32.
Ra: (1) chi phí độ chính xác của lượng tử hoá (cặp theo seed, so với cùng biến thể fp32), (2) K1 tính lại theo 2 cách:
    - "cùng độ chính xác": LDA cũng lưu ở độ chính xác đó, ngưỡng ≤ tol× bộ nhớ LDA đó;
    - "LDA fp32 cố định": so với LDA fp32 dày (cách đếm cũ), chỉ biến thể được lưu thấp hơn.
Bộ nhớ là MiB dày (không nửa tam giác), int8 đã cộng 4 byte/tensor hệ số tỉ lệ.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

SFX = {"": "fp32", "_q16": "fp16", "_q8": "int8"}


def split(name):
    for s in ("_q16", "_q8"):
        if name.endswith(s):
            return name[: -len(s)], SFX[s]
    return name, "fp32"


def load(root, ds, routing, metric):
    key = {"A": "A", "Alast": "A_last"}[metric]
    R = {}                                                     # variant -> {seed: acc}, mem
    mem = {}
    for f in sorted(glob.glob(os.path.join(root, "H", ds, "seed*", "sweep*.json"))):
        J = json.load(open(f, encoding="utf-8"))
        seed = J["meta"]["seed"]
        for r in J["records"]:
            v = r[routing][key]
            if v is not None:
                R.setdefault(r["variant"], {})[seed] = v
                mem[r["variant"]] = r["mem_mib"]
    return R, mem


def ms(d):
    x = np.array(list(d.values()), float)
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--metric", default="Alast", choices=["A", "Alast"])
    ap.add_argument("--routing", default="gate-select", choices=["gate-select", "oracle"])
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ds = a.datasets.split(",") if a.datasets else sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(a.results_root, "H", "*")) if glob.glob(os.path.join(d, "seed*", "sweep*.json")))
    D = {d: load(a.results_root, d, a.routing, a.metric) for d in ds}
    out = [f"# Lưu fp16/int8 · {a.metric} · routing={a.routing} · ≤{a.tol}× LDA · ≥{a.gain} điểm", "",
           "Seed: " + ", ".join(f"{d}={len(next(iter(D[d][0].values())))}" for d in ds) + ". Bộ nhớ MiB dày (không nửa tam giác).", ""]

    # (1) chi phí lượng tử hoá, cặp theo seed
    out += ["## 1. Chi phí độ chính xác của lượng tử hoá (cùng biến thể, cùng seed; Δ = lượng tử − fp32, điểm %)", "",
            "| biến thể | " + " | ".join(f"{d}: fp32 | Δ fp16 | Δ int8" for d in ds) + " |", "|---|" + "---:|---:|---:|" * len(ds)]
    bases = sorted({split(v)[0] for d in ds for v in D[d][0]})
    for b in bases:
        cells = []
        for d in ds:
            R = D[d][0]
            if b not in R:
                cells.append(" – | – | – ")
                continue
            m, s = ms(R[b])
            row = [f"{m:.2f}±{s:.2f}"]
            for sfx in ("_q16", "_q8"):
                q = R.get(b + sfx)
                if q is None:
                    row.append("–")
                    continue
                dl = np.array([q[k] - R[b][k] for k in R[b] if k in q])
                row.append(f"{dl.mean():+.2f}±{(dl.std(ddof=1) if len(dl) > 1 else 0):.2f}")
            cells.append(" | ".join(row))
        out.append(f"| {b} | " + " | ".join(cells) + " |")
    out.append("")

    # (2) K1
    for mode in ("same_precision", "lda_fp32"):
        out += [f"## 2{'a' if mode == 'same_precision' else 'b'}. K1 — " + ("LDA lưu cùng độ chính xác với biến thể" if mode == "same_precision"
                                                                         else "so với LDA fp32 dày (cách đếm cũ)"), ""]
        for prec in ("fp32", "fp16", "int8"):
            sfx = {v: k for k, v in SFX.items()}[prec]
            ref = {}
            for d in ds:
                R, M = D[d]
                lp = prec if mode == "same_precision" else "fp32"
                lsfx = {v: k for k, v in SFX.items()}[lp]
                cand = [n for n in ("lda", "lda_shr0.3") if n + lsfx in R]
                if "lda" + lsfx not in R or not cand:
                    ref = None
                    break
                best = max(cand, key=lambda n: ms(R[n + lsfx])[0])
                ref[d] = dict(mem=M["lda" + lsfx], acc=ms(R[best + lsfx])[0], name=best + lsfx)
            if ref is None:
                out += [f"- {prec}: thiếu LDA ở độ chính xác tham chiếu", ""]
                continue
            out += [f"**{prec}** — LDA tham chiếu: " + ", ".join(f"{d} {ref[d]['name']} {ref[d]['acc']:.2f} ({ref[d]['mem']:.2f} MiB)" for d in ds), "",
                    "| biến thể | " + " | ".join(f"{d}: MiB | acc | Δ LDA" for d in ds) + " | K1 |", "|---|" + "---:|---:|---:|" * len(ds) + "---|"]
            ok_all = []
            for b in bases:
                n = b + sfx
                if b.startswith("lda") or b == "ca_full" or not all(n in D[d][0] for d in ds):
                    continue
                cells, ok = [], True
                for d in ds:
                    R, M = D[d]
                    m, s = ms(R[n])
                    g = m - ref[d]["acc"]
                    ok &= (M[n] <= a.tol * ref[d]["mem"]) and g >= a.gain
                    cells.append(f"{M[n]:.2f} | {m:.2f}±{s:.2f} | {g:+.2f}")
                out.append(f"| {n} | " + " | ".join(cells) + f" | {'✅' if ok else '❌'} |")
                if ok:
                    ok_all.append(n)
            out += ["", f"K1 đạt ({prec}): {ok_all or 'không có'}", ""]
    txt = "\n".join(out)
    print(txt)
    path = a.out or os.path.join(a.results_root, "H", f"quant_{a.routing}_{a.metric}.md")
    open(path, "w", encoding="utf-8").write(txt)
    print("[output]", path)


if __name__ == "__main__":
    main()
