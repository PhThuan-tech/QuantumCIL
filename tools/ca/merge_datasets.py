"""Gộp kết quả head_sweep của NHIỀU dataset -> kiểm tra tiêu chí K1/K2 và điều kiện dừng (xem notes/AGENTS.md).

    python tools/ca/merge_datasets.py --results_root results [--datasets cub,cifar224] [--metric Alast] [--routing gate-select]

Đọc results_root/H/<dataset>/seed*/sweep*.json (mean ± std qua seed trong từng dataset). Ghi:
  results_root/H/cross_<routing>_<metric>.{md,json,png}
Định nghĩa dùng trong kết luận (in rõ trong file md):
  * họ LDA = `lda` và `lda_shr*` (cùng bộ nhớ C·D + D²); tham chiếu mạnh = LDA tốt nhất trong họ ở dataset đó.
  * "cùng bộ nhớ với LDA": mem ≤ --same_mem_tol × mem(LDA) của dataset đó (mặc định 1.25).
  * K1: có biến thể (không thuộc họ LDA) cùng bộ nhớ với LDA mà hơn LDA tốt nhất ≥ --k1_gain điểm (mặc định 0.5) trên MỌI dataset.
  * K2: có biến thể với bộ nhớ ≤ --k2_ratio × CA đầy đủ (mặc định 0.1) mà kém CA đầy đủ ≤ --k2_gap điểm (mặc định 0.5) trên MỌI dataset.
  * K3 (T3): có biến thể `ridge*` (nghiệm đóng) kém CA đầy đủ ≤ --k3_gap điểm (mặc định 0.5) trên MỌI dataset.
  * Điều kiện dừng: có ≥ 2 dataset và không biến thể nào (không thuộc họ LDA) cùng bộ nhớ hơn LDA tốt nhất (Δ > 0) trên ≥ 2 dataset.
Chênh lệch nằm trong std qua seed được đánh dấu "~" (không đáng tin).
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]
from plot_acc_mem import STYLE, aggregate, fam, load  # noqa: E402


def is_lda(name):
    return name == "lda" or name.startswith("lda_shr")


def analyse(root, datasets, metric, routing, same_mem_tol, k1_gain, k2_ratio, k2_gap, k3_gap=0.5):
    per = {}
    for ds in datasets:
        runs = load(root, ds)
        rows = {r["variant"]: r for r in aggregate(runs, routing, metric) if r["mean"] is not None}
        assert "lda" in rows and "ca_full" in rows, f"{ds}: thiếu lda/ca_full trong sweep (đừng dùng --only bỏ chúng)"
        lda_rows = [r for r in rows.values() if is_lda(r["variant"])]
        best_lda = max(lda_rows, key=lambda r: r["mean"])
        bt = {}
        for run in runs:
            for r in run["records"]:
                if r.get("build_seconds_last") is not None:
                    bt.setdefault(r["variant"], []).append(r["build_seconds_last"])
        build = {k: sum(v) / len(v) for k, v in bt.items()}
        per[ds] = dict(rows=rows, seeds=len(runs), lda=rows["lda"], best_lda=best_lda, ca=rows["ca_full"], build=build)
    names = [n for n in per[datasets[0]]["rows"] if all(n in per[d]["rows"] for d in datasets)]
    res = []
    for n in names:
        e = {"variant": n, "lda_family": is_lda(n), "ds": {}}
        for d in datasets:
            P, r = per[d], per[d]["rows"][n]
            e["ds"][d] = dict(mem_mib=r["mem_mib"], ratio=r["ratio"], mean=r["mean"], std=r["std"],
                              d_lda=r["mean"] - P["lda"]["mean"], d_best_lda=r["mean"] - P["best_lda"]["mean"],
                              d_ca=r["mean"] - P["ca"]["mean"],
                              same_mem=r["mem_mib"] <= same_mem_tol * P["lda"]["mem_mib"],
                              noise=abs(r["mean"] - P["best_lda"]["mean"]) <= max(r["std"], P["best_lda"]["std"]))
        res.append(e)
    cand = [e for e in res if not e["lda_family"]]
    k1 = [e["variant"] for e in cand if all(e["ds"][d]["same_mem"] and e["ds"][d]["d_best_lda"] >= k1_gain for d in datasets)]
    beat = [e["variant"] for e in cand if sum(e["ds"][d]["same_mem"] and e["ds"][d]["d_best_lda"] > 0 for d in datasets) >= 2]
    k2 = [e["variant"] for e in cand if all(e["ds"][d]["ratio"] is not None and e["ds"][d]["ratio"] <= k2_ratio
                                            and e["ds"][d]["d_ca"] >= -k2_gap for d in datasets)]
    k3 = [e["variant"] for e in res if e["variant"].startswith("ridge") and all(e["ds"][d]["d_ca"] >= -k3_gap for d in datasets)]
    return per, res, dict(K1=k1, K2=k2, K3=k3, beat_lda_on_2=beat, n_datasets=len(datasets),
                          stop=(len(datasets) >= 2 and not beat))


def report(per, res, verdict, a, datasets):
    L = [f"# So sánh {len(datasets)} dataset · {a.metric} · routing={a.routing}", "",
         "Seed mỗi dataset: " + ", ".join(f"{d}={per[d]['seeds']}" for d in datasets) +
         f". Cùng bộ nhớ với LDA: mem ≤ {a.same_mem_tol}× mem(LDA). `~` = chênh với LDA tốt nhất nằm trong std qua seed.", ""]
    L += ["## Kết luận", ""]
    if len(datasets) < 2:
        L.append(f"- ⚠️ Mới có {len(datasets)} dataset: chưa đủ để kết luận K1/K2 và điều kiện dừng (cần ≥ 2).")
    L.append(f"- **K1** (hơn LDA tốt nhất ≥ {a.k1_gain} điểm cùng bộ nhớ, trên mọi dataset): "
             + (("✅ " + ", ".join(verdict["K1"])) if verdict["K1"] else "❌ không có biến thể nào"))
    L.append(f"- **K2** (≤ {a.k2_ratio}× bộ nhớ CA đầy đủ, kém CA ≤ {a.k2_gap} điểm, trên mọi dataset): "
             + (("✅ " + ", ".join(verdict["K2"])) if verdict["K2"] else "❌ không có biến thể nào"))
    L.append(f"- **K3 / T3** (ridge/RLS dạng đóng kém CA đầy đủ ≤ {a.k3_gap} điểm, trên mọi dataset): "
             + (("✅ " + ", ".join(verdict["K3"])) if verdict["K3"] else "❌ không có biến thể ridge nào"))
    L.append("- **Điều kiện dừng** (không biến thể nào hơn LDA cùng bộ nhớ trên ≥ 2 dataset): "
             + ("🛑 **ĐÃ THOẢ → dừng hướng, viết báo cáo âm tính**" if verdict["stop"] else
                ("chưa thoả" if len(datasets) >= 2 else "chưa xét được (thiếu dataset)"))
             + (f" · biến thể hơn LDA trên ≥ 2 dataset: {', '.join(verdict['beat_lda_on_2']) or 'không có'}"))
    L += ["", "## Mốc theo dataset", "", "| dataset | CA đầy đủ (MiB) | acc CA | LDA (MiB) | acc LDA | LDA tốt nhất | acc |", "|---|---:|---:|---:|---:|---|---:|"]
    for d in datasets:
        P = per[d]
        L.append(f"| {d} | {P['ca']['mem_mib']:.1f} | {P['ca']['mean']:.2f} | {P['lda']['mem_mib']:.2f} | {P['lda']['mean']:.2f} | "
                 f"{P['best_lda']['variant']} | {P['best_lda']['mean']:.2f} |")
    bt_names = ["ca_full", "lda"] + sorted({e["variant"] for e in res if e["variant"].startswith("ridge")})
    L += ["", "## Thời gian dựng head ở giai đoạn cuối (giây, TB theo seed; CA = 30 epoch SGD, ridge/LDA = nghiệm đóng)", "",
          "| variant | " + " | ".join(datasets) + " |", "|---|" + "---:|" * len(datasets)]
    for n in bt_names:
        L.append(f"| {n} | " + " | ".join(f"{per[d]['build'][n]:.3f}" if n in per[d]["build"] else "—" for d in datasets) + " |")
    L += ["", "## Từng biến thể (Δ so với LDA tốt nhất / so với CA đầy đủ, đơn vị điểm %)", ""]
    head = "| variant | " + " | ".join(f"{d}: MiB | acc | Δ LDA* | Δ CA" for d in datasets) + " |"
    L += [head, "|---|" + "---:|" * (4 * len(datasets))]
    for e in sorted(res, key=lambda e: e["ds"][datasets[0]]["mem_mib"]):
        cells = []
        for d in datasets:
            x = e["ds"][d]
            tag = "" if e["lda_family"] else ("" if x["same_mem"] else " (>mem LDA)")
            cells.append(f"{x['mem_mib']:.2f} | {x['mean']:.2f}±{x['std']:.2f} | {x['d_best_lda']:+.2f}{'~' if x['noise'] else ''}{tag} | {x['d_ca']:+.2f}")
        L.append(f"| {e['variant']} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--datasets", default=None, help="mặc định: mọi thư mục results_root/H/<ds>/ có sweep*.json")
    ap.add_argument("--metric", default="Alast", choices=["A", "Alast"])
    ap.add_argument("--routing", default="gate-select", choices=["gate-select", "oracle"])
    ap.add_argument("--same_mem_tol", type=float, default=1.25)
    ap.add_argument("--k1_gain", type=float, default=0.5)
    ap.add_argument("--k2_ratio", type=float, default=0.1)
    ap.add_argument("--k2_gap", type=float, default=0.5)
    ap.add_argument("--k3_gap", type=float, default=0.5, help="T3: ridge dạng đóng phải kém CA đầy đủ không quá mức này")
    a = ap.parse_args()
    Hroot = os.path.join(a.results_root, "H")
    ds = a.datasets.split(",") if a.datasets else sorted(
        os.path.basename(d) for d in glob.glob(os.path.join(Hroot, "*")) if glob.glob(os.path.join(d, "seed*", "sweep*.json")))
    assert ds, f"không thấy kết quả sweep trong {Hroot}"
    per, res, verdict = analyse(a.results_root, ds, a.metric, a.routing, a.same_mem_tol, a.k1_gain, a.k2_ratio, a.k2_gap, a.k3_gap)
    stem = os.path.join(Hroot, f"cross_{a.routing}_{a.metric}")
    md = report(per, res, verdict, a, ds)
    open(stem + ".md", "w", encoding="utf-8").write(md)
    json.dump({"datasets": ds, "verdict": verdict, "args": vars(a), "variants": res}, open(stem + ".json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(md)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(ds), figsize=(6.5 * len(ds), 4.8), squeeze=False)
        for ax, d in zip(axs[0], ds):
            for f, (lab, col, mk) in STYLE.items():
                pts = sorted((e["ds"][d]["mem_mib"], e["ds"][d]["mean"], e["ds"][d]["std"]) for e in res if fam(e["variant"]) == f)
                if pts:
                    x, y, s = zip(*pts)
                    ax.errorbar(x, y, yerr=s, label=lab, color=col, marker=mk, ms=6, lw=1, capsize=2)
            ax.axvline(per[d]["lda"]["mem_mib"] * a.same_mem_tol, color="tab:red", ls=":", lw=1)
            ax.set_xscale("log"); ax.grid(alpha=.3); ax.set_title(f"{d} ({per[d]['seeds']} seed)")
            ax.set_xlabel("bộ nhớ (MiB, log)"); ax.set_ylabel({"A": "Ā (%)", "Alast": "A_last (%)"}[a.metric])
        axs[0][0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(stem + ".png", dpi=150)
        print("[plot]", stem + ".png")
    except Exception as ex:
        print("[plot] bỏ qua:", ex)
    print("[output]", stem + ".md")


if __name__ == "__main__":
    main()
