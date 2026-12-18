"""T2 — CA có phụ thuộc giả định Gauss? Chạy trên đặc trưng giai đoạn cuối đã xuất bằng
    python tools/ca/head_sweep.py --run_dir <run> --export_t2 results/T2/<ds>/seed<s>.pt --export_only --stages last

    python tools/ca/t2_gauss.py --feats results/T2/cub/seed1993.pt --out results/T2/cub [--seeds 3] [--device cuda:0]

Kịch bản (mỗi kịch bản dựng lại thống kê lớp từ đặc trưng huấn luyện đã chọn, rồi huấn luyện head bằng đúng thuật toán CA):
  full           toàn bộ mẫu huấn luyện
  fs<n>          few-shot: n mẫu/lớp (n ∈ --fewshot, mặc định 5,10,20)
  imb<ρ>         mất cân bằng: n_c = max(3, n_max·ρ^(-rank/(C-1))), thứ tự lớp ngẫu nhiên (ρ ∈ --imbalance, mặc định 10,50)
Biến thể: CA đầy đủ / hạng thấp / shrinkage / LDA (mốc), mixture K=2,3 (thành phần hạng thấp), Student-t ν ∈ {3,5,10} (cùng cov với Gauss).
"Cùng bộ nhớ quy đổi": mixture K·r so với Gauss hạng thấp r·K (ca_lr_r16 ≈ mix2_lr8, ca_lr_r24 ≈ mix3_lr8).
Ghi: out/t2_records.json, out/t2_summary.md, out/t2_diag.json (chẩn đoán độ lệch/kurtosis/đuôi theo lớp).
"""
import argparse
import json
import os
import sys
import time
import zlib
from collections import defaultdict

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]
from models.ca_dist import MixtureModel, StudentModel
from models.ca_variants import CovModel, align_head_sampler
from models.closed_form import lda_head

LR = 8


def variants():
    V = [("ca_full", dict(m="g", kind="full")),
         ("ca_lr_r8", dict(m="g", kind="lowrank", rank=8)),
         ("ca_lr_r16", dict(m="g", kind="lowrank", rank=16)),
         ("ca_lr_r24", dict(m="g", kind="lowrank", rank=24)),
         ("ca_lr_r8_shr0.5", dict(m="g", kind="lowrank", rank=8, shrink=0.5)),
         ("ca_full_shr0.5", dict(m="g", kind="full", shrink=0.5)),
         ("lda", dict(m="lda")), ("lda_shr0.3", dict(m="lda", shrink=0.3)),
         ("mix2_lr8", dict(m="mix", K=2, kind="lowrank", rank=LR)),
         ("mix3_lr8", dict(m="mix", K=3, kind="lowrank", rank=LR))]
    V += [(f"t{nu}_lr8", dict(m="t", nu=nu, kind="lowrank", rank=LR)) for nu in (3, 5, 10)]
    V += [("t5_full", dict(m="t", nu=5, kind="full"))]
    return V


def scenarios(ytr, fewshot, imbalance, C, rng):
    """-> {tên: {c: chỉ số mẫu}}"""
    by = {c: (ytr == c).nonzero(as_tuple=True)[0] for c in range(C)}
    S = {"full": by}
    for n in fewshot:
        S[f"fs{n}"] = {c: v[torch.from_numpy(rng.permutation(len(v))[:n])] for c, v in by.items() if len(v) >= 2}
    nmax = max(len(v) for v in by.values())
    for rho in imbalance:
        order = rng.permutation(C)
        sc = {}
        for r, c in enumerate(order):
            n = max(3, int(round(nmax * rho ** (-r / max(1, C - 1)))))
            v = by[int(c)]
            sc[int(c)] = v[torch.from_numpy(rng.permutation(len(v))[:min(n, len(v))])]
        S[f"imb{rho}"] = sc
    return S


def class_stats(F, idx, dev):
    D = F.shape[1]
    eye = torch.eye(D, device=dev) * 1e-3
    mean, cov, cnt, feats = {}, {}, {}, {}
    for c, i in idx.items():
        f = F[i.to(dev)]
        feats[c] = f
        mean[c], cnt[c] = f.mean(0), f.shape[0]
        cov[c] = torch.cov(f.T) + eye
    return mean, cov, cnt, feats


def build(spec, mean, cov, cnt, feats, C, seed):
    """-> (sample_fn | None, numel)"""
    m = spec["m"]
    cls = list(range(C))
    if m == "lda":
        return None, C * mean[0].shape[0] + mean[0].shape[0] ** 2
    base = lambda: CovModel(mean, cov, cnt, cls, spec["kind"], spec.get("rank", 0), spec.get("shrink", 0.0), "shared")
    if m == "g":
        b = base()
        return b.sample, b.numel()
    if m == "mix":
        b = MixtureModel(feats, spec["K"], spec["kind"], spec.get("rank", 0), seed=seed)
        return b.sample, b.numel()
    b = StudentModel(base(), spec["nu"])
    return b.sample, b.numel()


def evaluate(head, Fte, yte, dev):
    out = {}
    for r, f in Fte.items():
        pred = head(f.to(dev).float()).argmax(-1)
        out[r] = 100.0 * (pred == yte.to(dev)).float().mean().item()
    return out


def diagnostics(F, ytr, C, dev, top=8, min_n=20):
    """Độ lệch / kurtosis dư theo hướng chính và tỉ lệ điểm vượt χ²_top(0.99) (kỳ vọng 1% nếu Gauss)."""
    from scipy.stats import chi2
    thr = float(chi2.ppf(0.99, top))
    rows = []
    for c in range(C):
        f = F[ytr.to(dev) == c]
        n = f.shape[0]
        if n < min_n:
            continue
        mu = f.mean(0)
        lam, U = torch.linalg.eigh((torch.cov(f.T)).double())
        lam, U = lam[-top:].clamp_min(1e-9), U[:, -top:]
        z = ((f - mu).double() @ U) / lam.sqrt()
        k = (z ** 4).mean(0) - 3.0
        sk = (z ** 3).mean(0)
        d2 = (z ** 2).sum(1)
        rows.append(dict(c=c, n=n, kurt=float(k.mean()), kurt_abs=float(k.abs().mean()), skew_abs=float(sk.abs().mean()),
                         tail=float((d2 > thr).float().mean()), bias=-6.0 / (n + 1)))
    if not rows:
        return {}
    g = lambda key: float(np.mean([r[key] for r in rows]))
    return dict(n_classes=len(rows), mean_n=g("n"), kurt_mean=g("kurt"), kurt_mean_expected_if_gauss=g("bias"),
                kurt_abs_mean=g("kurt_abs"), skew_abs_mean=g("skew_abs"), tail_frac_vs_1pct=g("tail"),
                kurt_t_nu={str(nu): 6.0 / (nu - 4) for nu in (5, 10, 20)},
                note="kurt = kurtosis dư trung bình trên top-%d PC chuẩn hoá; Gauss: ≈ -6/(n+1) (lệch ước lượng), t(ν): 6/(ν-4)." % top)


def summarize(recs, path, meta):
    sc = []
    for r in recs:
        if r["scenario"] not in sc:
            sc.append(r["scenario"])
    names = []
    for r in recs:
        if r["variant"] not in names:
            names.append(r["variant"])
    ag = defaultdict(list)
    mem = {}
    for r in recs:
        ag[(r["scenario"], r["variant"], "gate")].append(r["gate"])
        ag[(r["scenario"], r["variant"], "oracle")].append(r["oracle"])
        mem[(r["scenario"], r["variant"])] = r["mem_mib"]
    L = [f"# T2 — {meta}", "", "Số liệu: top-1 (%) cuối, mean ± std qua seed lấy mẫu/chia tập; `Δ` = so với `ca_full` cùng kịch bản.", ""]
    for rt in ("gate", "oracle"):
        L += [f"## routing = {rt}", "", "| variant | " + " | ".join(f"{s} (MiB)" for s in sc) + " |", "|---|" + "---|" * len(sc)]
        for v in names:
            cells = []
            for s in sc:
                x = ag.get((s, v, rt))
                if not x:
                    cells.append("–")
                    continue
                ref = ag.get((s, "ca_full", rt))
                d = f" ({np.mean(x) - np.mean(ref):+.2f})" if ref and v != "ca_full" else ""
                cells.append(f"{np.mean(x):.2f}±{np.std(x):.2f}{d} [{mem[(s, v)]:.1f}]")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L))


def run(a):
    dev = torch.device(a.device)
    E = torch.load(a.feats, map_location="cpu")
    F, ytr = E["Ftr"].float().to(dev), E["ytr"]
    C, D = E["nb_cls"], F.shape[1]
    Fte, yte = {r: v.float() for r, v in E["Fte"].items()}, E["yte"]
    n_per, ca_lr, ca_ep = E["n_per"], E["ca_lr"], a.ca_epochs or E["ca_ep"]
    os.makedirs(a.out, exist_ok=True)
    fewshot = [int(x) for x in a.fewshot.split(",") if x]
    imbalance = [int(x) for x in a.imbalance.split(",") if x]
    keep = set(a.only.split(",")) if a.only else None
    skip_sc = set(a.skip_scenarios.split(",")) if a.skip_scenarios else set()
    diag = diagnostics(F, ytr, C, dev)
    json.dump(diag, open(os.path.join(a.out, "t2_diag.json"), "w", encoding="utf-8"), indent=1)
    print("[diag]", json.dumps(diag, ensure_ascii=False))
    recs, t0 = [], time.time()
    for sd in range(a.seeds):
        rng = np.random.RandomState(1000 + sd + a.seed_offset)
        for sname, idx in scenarios(ytr, fewshot, imbalance, C, rng).items():
            if sname in skip_sc or (sd > 0 and sname == "full" and a.full_one_seed):
                continue
            mean, cov, cnt, feats = class_stats(F, idx, dev)
            miss = [c for c in range(C) if c not in mean]
            if miss:                                              # lớp thiếu mẫu (< 2) -> bỏ kịch bản
                print(f"[skip] {sname}: {len(miss)} lớp thiếu mẫu")
                continue
            for name, spec in variants():
                if keep and name not in keep:
                    continue
                torch.manual_seed((sd + a.seed_offset) * 7919 + zlib.crc32(name.encode()) % 1000)
                head = nn.Linear(D, C).to(dev)
                with torch.no_grad():
                    head.weight.copy_(E["pre_W"].to(dev)), head.bias.copy_(E["pre_b"].to(dev))
                tb = time.time()
                try:
                    smp, nm = build(spec, mean, cov, cnt, feats, C, sd)
                    if smp is None:
                        lda_head(head, mean, cov, cnt, C, spec.get("shrink", 0.0))
                    else:
                        align_head_sampler(head, smp, C, dev, ca_lr, ca_ep, n_per)
                except Exception as e:                           # một biến thể hỏng không làm mất cả lượt chạy
                    print(f"[FAIL] {sname}/{name}: {type(e).__name__}: {e}")
                    continue
                with torch.no_grad():
                    acc = evaluate(head, Fte, yte, dev)
                recs.append(dict(seed=sd + a.seed_offset, scenario=sname, variant=name, mem_mib=round(nm * 4 / 2 ** 20, 3),
                                 gate=acc["gate-select"], oracle=acc["oracle"], seconds=round(time.time() - tb, 1)))
                print(f"[{time.time() - t0:5.0f}s] seed{sd} {sname:7s} {name:16s} gate {acc['gate-select']:.2f} oracle {acc['oracle']:.2f} {nm * 4 / 2 ** 20:.1f}MiB", flush=True)
                json.dump(recs, open(os.path.join(a.out, "t2_records.json"), "w"), indent=1)
    summarize(recs, os.path.join(a.out, "t2_summary.md"), f"{E.get('dataset', '?')} (seed dữ liệu {E.get('seed')}, {a.seeds} seed)")
    print("[ghi]", os.path.join(a.out, "t2_summary.md"))
    return recs


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fewshot", default="5,10,20")
    ap.add_argument("--imbalance", default="10,50")
    ap.add_argument("--seed_offset", type=int, default=0, help="cộng vào seed lấy mẫu (mỗi seed dữ liệu một offset khác nhau)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip_scenarios", default=None)
    ap.add_argument("--ca_epochs", type=int, default=None)
    ap.add_argument("--full_one_seed", action="store_true", help="kịch bản full chỉ chạy seed 0 (dữ liệu giống nhau; chỉ đổi mẫu giả)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
