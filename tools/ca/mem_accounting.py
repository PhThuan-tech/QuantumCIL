"""Đếm lại bộ nhớ thống kê CA/LDA theo nhiều cách lưu (fp32 dày / nửa tam giác / fp16) và tính lại K1.

CHỈ tính số byte theo công thức; độ chính xác lấy từ sweep fp32 (lưu fp16 chưa đo độ chính xác — cần chạy lại trên snapshot).
Dùng:  python tools/ca/mem_accounting.py --cross <cross_gate-select_Alast.json> [--tol 1.25] [--gain 0.5]
"""
import argparse, json, re

D = 768
SCHEMES = {                     # tên: (byte/float, ma trận đối xứng lưu nửa tam giác?)
    "fp32_dense": (4, False),   # cách đếm hiện tại
    "fp32_tri": (4, True),
    "fp16_tri": (2, True),
}


def sym(tri):
    return D * (D + 1) // 2 if tri else D * D


def floats(name, C, tri):
    """Số float phải lưu (mean + biểu diễn theo lớp + phần dùng chung). Khớp ca_variants.CovModel.numel khi tri=False."""
    if name == "lda" or name.startswith("lda_shr"):
        return C * D + sym(tri)
    m = re.match(r"ca_(full|diag|shared|lr|dlr)(?:_r(\d+))?(?:_(shr|iso)([\d.]+))?$", name)
    kind, r, st, lam = m.group(1), int(m.group(2) or 0), m.group(3), m.group(4)
    per = {"full": sym(tri), "diag": D, "shared": 0, "lr": D * r + r + 1, "dlr": D * r + r + D}[kind]
    shared = sym(tri) if (kind == "shared" or st == "shr") else (1 if st == "iso" else 0)
    if kind == "full" and st:                                    # ca_full_shr*: shrink về cov chung
        shared = sym(tri)
    return C * (D + per) + shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cross", required=True)
    ap.add_argument("--tol", type=float, default=1.25)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    J = json.load(open(a.cross, encoding="utf-8"))
    ds = J["datasets"]
    V = {e["variant"]: e for e in J["variants"]}
    C = {d: round(V["ca_full"]["ds"][d]["mem_mib"] * 2 ** 20 / 4 / (D + D * D)) for d in ds}
    out = [f"# Đếm lại bộ nhớ · K1 (A_last, gate-select, ≤{a.tol}× LDA, ≥{a.gain} điểm)", "",
           f"Số lớp: {C}. Độ chính xác lấy từ sweep fp32 (**lưu fp16 chưa đo độ chính xác**). LDA cũng được tính theo cùng cách lưu.", ""]
    for sc, (bpf, tri) in SCHEMES.items():
        mib = lambda n, d: floats(n, C[d], tri) * bpf / 2 ** 20
        for n, e in [(k, v) for k, v in V.items() if not k.startswith("ridge")]:  # kiểm tra công thức với số đã đo (fp32 dày)
            if sc == "fp32_dense":
                for d in ds:
                    assert abs(mib(n, d) - e["ds"][d]["mem_mib"]) < 0.01 * max(1, e["ds"][d]["mem_mib"]) + 0.01, (n, d, mib(n, d), e["ds"][d]["mem_mib"])
        best = {d: max(v["ds"][d]["mean"] for k, v in V.items() if v["lda_family"]) for d in ds}
        lda = {d: mib("lda", d) for d in ds}
        ca = {d: V["ca_full"]["ds"][d]["mem_mib"] for d in ds}   # mốc: CA đầy đủ fp32 dày (bản gốc)
        rows = []
        for n, e in V.items():
            if e["lda_family"] or n.startswith("ridge") or n == "ca_full":
                continue
            ok = all(mib(n, d) <= a.tol * lda[d] and e["ds"][d]["mean"] - best[d] >= a.gain for d in ds)
            rows.append((n, [mib(n, d) for d in ds], [e["ds"][d]["mean"] - best[d] for d in ds], ok))
        out += [f"## {sc} · LDA = " + ", ".join(f"{d} {lda[d]:.2f} MiB" for d in ds), "",
                "| variant | " + " | ".join(f"{d}: MiB (÷CA gốc) | Δ best LDA" for d in ds) + " | K1 |", "|---|" + "---:|---:|" * len(ds) + "---|"]
        for n, m, g, ok in sorted(rows, key=lambda x: x[1][-1]):
            if m[-1] <= 4 * lda[ds[-1]] and (re.search(r"_r(2|4|8|16|32)(?!\d)", n)):
                out.append(f"| {n} | " + " | ".join(f"{m[i]:.2f} (÷{ca[d] / m[i]:.0f}) | {g[i]:+.2f}" for i, d in enumerate(ds)) + f" | {'✅' if ok else '❌'} |")
        out += ["", f"K1 đạt: {[r[0] for r in rows if r[3]] or 'không có'}", ""]
    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
