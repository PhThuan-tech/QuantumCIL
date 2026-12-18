"""Tổng hợp kết quả nhóm A -> results_summary.md (luôn đủ A1..A11 + A7b; exp chưa chạy ghi '—').

    python tools/eval/summarize.py --results_root results --dataset cub [--seeds 1993,1994,1995]

Một seed: giá trị; từ 2 seed trở lên: mean ± std (std mẫu, ddof=1). Đọc results_root/A/<dataset>/<exp>/seed*/metrics.json.
Ghi results_root/A/<dataset>/results_summary.md và in bảng ra màn hình.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]
from qkd_modes import EXPS  # noqa: E402

DASH = "—"


def load(results_root, dataset, seeds=None):
    """{exp: {seed: metrics}}"""
    out = {e: {} for e in EXPS}
    for e in EXPS:
        for d in sorted(glob.glob(os.path.join(results_root, "A", dataset, e, "seed*"))):
            m = re.search(r"seed(\d+)$", d)
            f = os.path.join(d, "metrics.json")
            if not m or not os.path.exists(f):
                continue
            sd = int(m.group(1))
            if seeds is None or sd in seeds:
                out[e][sd] = json.load(open(f, encoding="utf-8"))
    return out


def ms(vals):
    """'mean ± std' (n>=2) hoặc giá trị đơn; DASH nếu rỗng/None."""
    v = [x for x in vals if x is not None]
    if not v:
        return DASH
    if len(v) == 1:
        return f"{v[0]:.2f}"
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"


def build_summary(results_root, dataset, seeds=None):
    data = load(results_root, dataset, seeds)
    all_seeds = sorted({s for e in data.values() for s in e})
    lines = [f"# Kết quả nhóm A — {dataset}", "",
             f"- Nguồn: `{os.path.join(results_root, 'A', dataset)}`  |  seed có kết quả: {all_seeds or DASH}",
             "- Ā = trung bình top-1 các giai đoạn; AB = top-1 giai đoạn cuối; forgetting theo `trainer.py` "
             "(xem `forgetting_definition` trong metrics.json); routing = routing acc trung bình các giai đoạn (%).",
             "- " + ("Nhiều seed: mean ± std (std mẫu, ddof=1)." if len(all_seeds) > 1 else "Một seed: chưa có std."),
             "- Ngưỡng tham khảo trong spec: coi là khác biệt khi |Δ| > δ = max(1.0, 2·std).", ""]
    base = [data["A1"][s]["A"] for s in sorted(data["A1"])] if data["A1"] else None
    base_ab = [data["A1"][s]["AB"] for s in sorted(data["A1"])] if data["A1"] else None
    lines += ["| exp | routing | CA | n seed | Ā | AB | forgetting | routing acc | ΔĀ vs A1 | ΔAB vs A1 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for e, spec in EXPS.items():
        r = data[e]
        if not r:
            lines.append(f"| {e} | {spec['routing']} | {spec['ca']} | 0 | {DASH} | {DASH} | {DASH} | {DASH} | {DASH} | {DASH} |")
            continue
        sd = sorted(r)
        A, AB = [r[s]["A"] for s in sd], [r[s]["AB"] for s in sd]
        dA = dAB = DASH
        if base and e != "A1" and sd == sorted(data["A1"]):          # hiệu theo cặp (cùng seed)
            dA = ms([a - b for a, b in zip(A, base)])
            dAB = ms([a - b for a, b in zip(AB, base_ab)])
        lines.append(f"| {e} | {spec['routing']} | {spec['ca']} | {len(sd)} | {ms(A)} | {ms(AB)} | "
                     f"{ms([r[s]['forgetting'] for s in sd])} | {ms([r[s].get('routing_acc_mean') for s in sd])} | {dA} | {dAB} |")
    missing = [e for e in EXPS if not data[e]]
    lines += ["", f"Chưa có kết quả: {', '.join(missing) if missing else 'không (đủ A1–A11 + A7b)'}", ""]
    chk = [(s, data["A1"][s].get("train_log_check")) for s in sorted(data["A1"])]
    if chk:
        lines += ["## Đối chiếu A1 với train.log", "", "| seed | status | max Δ top1_curve | ΔĀ | tol |", "|---|---|---|---|---|"]
        for s, c in chk:
            if c:
                lines.append(f"| {s} | {c.get('status', 'OK' if c.get('ok') else c.get('ok'))} | "
                             f"{c.get('max_abs_diff_curve')} | {c.get('abs_diff_A')} | {c.get('tol')} |")
        lines.append("")
    return "\n".join(lines)


def write_summary(results_root, dataset, seeds=None):
    txt = build_summary(results_root, dataset, seeds)
    d = os.path.join(results_root, "A", dataset)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "results_summary.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--dataset", required=True, help="tên dataset trong code: cub | cifar224 | imagenetr | imageneta")
    ap.add_argument("--seeds", default=None, help="vd 1993,1994,1995 (mặc định: mọi seed có)")
    a = ap.parse_args()
    print("->", write_summary(a.results_root, a.dataset, [int(x) for x in a.seeds.split(",")] if a.seeds else None))
