"""Kiểm tra cổng định tuyến (chỉ suy luận, KHÔNG train) từ snapshot — các việc #1–#4 của HANDOFF_quantum_audit_2026-12-17.

    python tools/quantum/route_audit.py --run_dir results/A/cub/train/seed1993 --results_root results

#1  theta của mạch có đổi giữa các snapshot không (F1: theta không nhận gradient)? Đối chứng: trọng số encoder có đổi không.
#2  Đổi/bỏ mạch lúc test (anchor <- (U' U^H) anchor để giữ cùng bài toán): bỏ mạch, bỏ CNOT, theta ngẫu nhiên, unitary Haar.
    Về toán, fidelity không đổi (F2); ở đây đo % dự đoán task trùng bản gốc và độ lệch fidelity trên dữ liệu thật.
#3  Accuracy (A_last, Ā) với các kiểu route: ngẫu nhiên, luôn A_1, luôn task cuối, cổng hiện tại (gate-select), oracle.
    Head = head sau CA lưu trong snapshot (head_post, cùng head với lúc train) nên gate-select phải trùng train.log.
#4  Chẩn đoán cổng: % mẫu rơi vào ngưỡng 0.5, routing acc theo task (ngay sau khi học vs giai đoạn cuối, F4),
    ma trận nhầm lẫn, phân rã lỗi (rơi ngưỡng / tin cậy nhưng sai / sai sang task cũ hay mới), acc khi route đúng vs sai.

Ra: results_root/R/<dataset>/seed<seed>/route_audit.json + route_audit.md.
Dùng cache đặc trưng features_cache_sweep.pt của head_sweep nếu có (không thì tự trích đặc trưng test, 1 lần).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

from qkd_modes import Metrics, confusion, gate_diag, gate_fid, mix_features, onehot, task_ids  # noqa: E402
from runlog import parse_train_log  # noqa: E402
from eval_modes import check_against_log, extract  # noqa: E402
from backbone.qkd_identifier import CNOTGate  # noqa: E402

THR = 0.5


# ----------------------------------------------------------------------------- #1 theta
def theta_dict(sd, ema=False):
    pre = "ema_quantum_layers." if ema else "quantum_layers."
    return {k: v.reshape(-1)[0].item() for k, v in sd.items() if k.startswith(pre) and k.endswith(".theta")}


def audit_theta(cks):
    """So theta (mạch chính và EMA), trọng số encoder, anchor giữa snapshot của từng task và snapshot task 0."""
    sd0 = cks[0]["identifier"]
    th0, em0 = theta_dict(sd0), theta_dict(sd0, ema=True)
    W0 = sd0["encoder.feature_proj.weight"]
    rows = []
    for t, ck in enumerate(cks):
        sd = ck["identifier"]
        th, em = theta_dict(sd), theta_dict(sd, ema=True)
        d = max(abs(th[k] - th0[k]) for k in th0)
        de = max(abs(em[k] - em0[k]) for k in em0)
        dW = float((sd["encoder.feature_proj.weight"] - W0).norm() / W0.norm())
        rows.append({"task": t, "max_abs_dtheta": d, "max_abs_dtheta_ema": de, "rel_dW_encoder": dW})
    vals = np.array(list(th0.values()))
    return {"n_theta": len(th0), "theta_task0_abs_max": float(np.abs(vals).max()), "theta_task0_std": float(vals.std()),
            "note_init": "theta khởi tạo ~ N(0, 0.1^2) (randn*0.1): |theta| lớn nhất ~0.3 là dấu hiệu chưa bị tối ưu dịch đi",
            "rows": rows, "theta_unchanged": bool(max(r["max_abs_dtheta"] for r in rows) == 0.0)}


# ----------------------------------------------------------------------------- #2 đổi mạch
@torch.no_grad()
def circuit_unitary(ident, drop_cnot=False, thetas=None):
    """Ma trận U (dim x dim, complex64) của mạch: áp từng cổng lên các vector cơ sở rồi chuyển vị (hàng j = U e_j)."""
    st = torch.eye(ident.state_dim, dtype=torch.complex64)
    for layer in ident.quantum_layers:
        for gate in layer:
            if isinstance(gate, CNOTGate):
                if drop_cnot:
                    continue
            elif thetas is not None:
                gate.theta.data.fill_(thetas.pop(0))
            st = gate(st.cpu())
    return st.t().contiguous()


def theta_slots(ident):
    return sum(1 for layer in ident.quantum_layers for g in layer if not isinstance(g, CNOTGate))


def fid_circuit(ident, hq, M_state, M_anchor, T, bs=4096):
    """fid[B,T] khi query đi qua M_state, anchor đi qua M_anchor (cả hai ma trận dim x dim, tác dụng lên cột)."""
    dev = hq.device
    anc = ident.task_anchors.to(dev)
    anc = anc @ M_anchor.to(dev).t()
    anc = anc / (torch.norm(anc, dim=-1, keepdim=True) + 1e-8)
    valid = (ident.anchor_counts > 0).to(dev)[None]
    out = []
    for i in range(0, hq.shape[0], bs):
        with torch.autocast(device_type=hq.device.type, enabled=False):
            s0 = ident.encoder(hq[i:i + bs])
        s = s0 @ M_state.to(dev).t()
        s = s / (torch.norm(s, dim=-1, keepdim=True) + 1e-8)
        f = torch.abs(torch.einsum("bs,tas->bta", torch.conj(s), anc)) ** 2
        out.append(f.masked_fill(~valid, 0.0).max(-1).values[:, :T])
    return torch.cat(out)


def select(fid, T):
    sel = fid.argmax(-1)
    sel[fid.max(-1).values.clamp_min(0.1) < THR] = T - 1
    return sel


def haar(dim, seed):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(dim, dim, generator=g) + 1j * torch.randn(dim, dim, generator=g)
    q, r = torch.linalg.qr(z)
    return (q * (torch.diagonal(r) / torch.diagonal(r).abs())).to(torch.complex64)


def audit_circuit(ident, cks, hq_all, yte, T_all, dev, seeds=3):
    import copy
    res = {}
    per = {}
    for t in range(1, T_all):                                                # T=1 không có routing
        T, hi = t + 1, cks[t]["hi"]
        ident.load_state_dict(cks[t]["identifier"])
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        hq = hq_all[idx]
        U = circuit_unitary(copy.deepcopy(ident))
        I = torch.eye(ident.state_dim, dtype=torch.complex64)
        fid0, sel0 = gate_fid(ident, hq, T)                                  # đúng code gốc (QKDViT.route)
        fid_chk = fid_circuit(ident, hq, U, I, T)                            # tự dựng lại: phải trùng fid0
        variants = {"goc_tu_dung_lai": (U, I), "bo_mach": (I, U.conj().t())}
        nc = circuit_unitary(copy.deepcopy(ident), drop_cnot=True)
        variants["bo_CNOT"] = (nc, nc @ U.conj().t())
        for s in range(seeds):
            c = copy.deepcopy(ident)
            th = list((torch.rand(theta_slots(c), generator=torch.Generator().manual_seed(100 + s)) * 2 - 1) * math.pi)
            Ur = circuit_unitary(c, thetas=[float(v) for v in th])
            variants[f"theta_ngau_nhien_{s}"] = (Ur, Ur @ U.conj().t())
            Uh = haar(ident.state_dim, 200 + s)
            variants[f"Haar_{s}"] = (Uh, Uh @ U.conj().t())
        per[t] = {"tu_dung_lai_vs_QKDViT.route_max_dfid": float((fid_chk - fid0).abs().max())}
        for name, (Ms, Ma) in variants.items():
            f = fid_circuit(ident, hq, Ms, Ma, T)
            sel = select(f, T)
            per[t][name] = {"agree_pct": 100.0 * float((sel == sel0).float().mean()),
                            "max_dfid": float((f - fid0).abs().max()), "mean_dfid": float((f - fid0).abs().mean())}
    names = [k for k in per[1] if k != "tu_dung_lai_vs_QKDViT.route_max_dfid"]
    for n in names:
        a = [per[t][n]["agree_pct"] for t in per]
        res[n] = {"agree_min_pct": min(a), "agree_mean_pct": float(np.mean(a)),
                  "max_dfid_all": max(per[t][n]["max_dfid"] for t in per),
                  "agree_last_pct": per[T_all - 1][n]["agree_pct"], "max_dfid_last": per[T_all - 1][n]["max_dfid"]}
    return {"summary": res, "per_stage": per,
            "rebuild_vs_route_max_dfid": max(per[t]["tu_dung_lai_vs_QKDViT.route_max_dfid"] for t in per)}


# ----------------------------------------------------------------------------- #3, #4
def run(a):
    from models.qkd import Learner
    from utils.data_manager import DataManager

    dev = torch.device(a.device)
    args = json.load(open(a.config or os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = a.seed if a.seed is not None else (args["seed"][0] if isinstance(args["seed"], list) else args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None)
    args.setdefault("exp", "eval")
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, nb_cls = args["init_cls"], args["increment"], dm.nb_classes
    ckdir = os.path.join(a.run_dir, "checkpoints")
    T_all = len([f for f in os.listdir(ckdir) if f.startswith("task")])
    assert T_all == dm.nb_tasks, f"Thiếu snapshot: {T_all}/{dm.nb_tasks}"
    cks = [torch.load(os.path.join(ckdir, f"task{t}.pt"), map_location="cpu") for t in range(T_all)]
    q_ia = args.get("quantum_input_adapter", True)
    assert q_ia, "route_audit hiện chỉ hỗ trợ quantum_input_adapter=true"
    t0 = time.time()

    learner = Learner(args)
    net = learner._network.eval()
    ident = net.quantum_identifier

    # ---- đặc trưng test qua mọi adapter (cache của head_sweep nếu có)
    cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
    C = torch.load(cache, map_location=dev) if os.path.exists(cache) else {}
    if "Fte" not in C:
        test_ds = dm.get_dataset(np.arange(0, nb_cls), source="test", mode="test")
        C["Fte"] = []
        for ck in cks:
            ad = net.new_adapter().to(dev)
            ad.load_state_dict(ck["adapter"])
            f, y = extract(net, test_ds, ad.eval(), a.bs, a.workers, dev)
            C["Fte"].append(f)
            C["yte"] = y
    Fte, yte = C["Fte"], C["yte"]
    ytask = task_ids(yte.cpu(), init_cls, inc).to(dev)
    hq_all = Fte[0]
    print(f"[extract] {time.time() - t0:.0f}s | test N={len(yte)} T={T_all}")

    out = {"dataset": args["dataset"], "seed": seed, "T": T_all, "init_cls": init_cls, "inc": inc}

    # ---------------- #1
    out["theta"] = audit_theta(cks)
    print("[#1] theta không đổi:", out["theta"]["theta_unchanged"],
          "| max|Δθ| =", max(r["max_abs_dtheta"] for r in out["theta"]["rows"]),
          "| encoder rel ΔW cuối =", out["theta"]["rows"][-1]["rel_dW_encoder"])

    # ---------------- #2
    out["circuit"] = audit_circuit(ident, cks, hq_all, yte, T_all, dev)
    print("[#2] tự dựng lại vs QKDViT.route: max Δfid =", out["circuit"]["rebuild_vs_route_max_dfid"])
    for n, s in out["circuit"]["summary"].items():
        print(f"     {n:<22} trùng tối thiểu {s['agree_min_pct']:.3f}% | max Δfid {s['max_dfid_all']:.2e}")

    # ---------------- #3 + #4
    pre_W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    pre_b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    MODES = ["gate-select", "oracle", "task0", "last", "random"]
    NRAND = 5
    M = {m: Metrics(init_cls, inc) for m in MODES if m != "random"}
    MR = [Metrics(init_cls, inc) for _ in range(NRAND)]
    M_pre = {m: Metrics(init_cls, inc) for m in ("gate-select", "oracle", "task0")}
    stage_diag, conf, cond_acc, err_dec, fidstats = {}, {}, {}, {}, {}
    for t in range(T_all):
        ck, T, hi, lo = cks[t], t + 1, cks[t]["hi"], cks[t]["lo"]
        ident.load_state_dict(ck["identifier"])
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        y, yt = yte[idx], ytask[idx]
        Wh, bh = ck["head_post_W"].to(dev), ck["head_post_b"].to(dev)
        fid, sel_gate = gate_fid(ident, Fte[0][idx], T)
        sels = {"gate-select": sel_gate, "oracle": yt.clamp(max=T - 1),
                "task0": torch.zeros_like(yt), "last": torch.full_like(yt, T - 1)}

        def acc_of(sel, Wm, bm):
            feats = mix_features(onehot(sel, T), Fte, idx)
            return (feats @ Wm.t() + bm).argmax(-1)

        preds = {}
        for m in ("gate-select", "oracle", "task0", "last"):
            preds[m] = acc_of(sels[m], Wh, bh)
            M[m].add(preds[m].cpu().numpy(), y.cpu().numpy(), lo, 100.0 * (sels[m] == yt).float().mean().item())
        for m in M_pre:
            M_pre[m].add(acc_of(sels[m], pre_W[:hi], pre_b[:hi]).cpu().numpy(), y.cpu().numpy(), lo)
        for r in range(NRAND):
            g = torch.Generator(device="cpu").manual_seed(seed * 100 + t * 10 + r)
            sr = torch.randint(0, T, (len(idx),), generator=g).to(dev)
            pr = acc_of(sr, Wh, bh)
            MR[r].add(pr.cpu().numpy(), y.cpu().numpy(), lo, 100.0 * (sr == yt).float().mean().item())
        if t == 0:
            continue
        # chẩn đoán cổng
        gd = gate_diag(fid, yt, T, THR)
        stage_diag[t] = gd
        mx = fid.max(-1).values
        fb = mx.clamp_min(0.1) < THR
        ok = sel_gate == yt
        n = len(yt)
        err_dec[t] = {"n": n, "route_acc": 100.0 * float(ok.float().mean()),
                      "fallback_rate": 100.0 * float(fb.float().mean()),
                      "fallback_and_right": 100.0 * float((fb & ok).float().mean()),
                      "fallback_and_wrong": 100.0 * float((fb & ~ok).float().mean()),
                      "confident_wrong": 100.0 * float((~fb & ~ok).float().mean()),
                      "wrong_to_older": 100.0 * float((~ok & (sel_gate < yt)).float().mean()),
                      "wrong_to_newer": 100.0 * float((~ok & (sel_gate > yt)).float().mean()),
                      "max_fid_mean_right": float(mx[ok].mean()) if ok.any() else None,
                      "max_fid_mean_wrong": float(mx[~ok].mean()) if (~ok).any() else None}
        cp = preds["gate-select"] == y
        cond_acc[t] = {"acc_if_route_right": 100.0 * float(cp[ok].float().mean()) if ok.any() else None,
                       "acc_if_route_wrong": 100.0 * float(cp[~ok].float().mean()) if (~ok).any() else None,
                       "share_route_wrong": 100.0 * float((~ok).float().mean())}
        conf[t] = confusion(yt, sel_gate, T).tolist()
        print(f"[stage {t}] " + " ".join(f"{m}={M[m].top1[-1]:.2f}" for m in MODES if m != "random")
              + f" random={np.mean([x.top1[-1] for x in MR]):.2f}")

    sm = {m: M[m].summary() for m in M}
    rsum = [x.summary() for x in MR]
    # đối chiếu với log huấn luyện (gate-select phải trùng)
    chk = check_against_log({**sm["gate-select"], "A_exact": float(np.mean(M["gate-select"].top1))},
                            os.path.join(a.run_dir, "train.log"), a.tol)
    out["check_train_log"] = chk
    print("[check] gate-select vs train.log:", chk["status"], "| max|Δ curve| =", chk.get("max_abs_diff_curve"))

    def pack(s):
        return {"A": s["A"], "AB": s["AB"], "curve": s["top1_curve"], "routing_acc_curve": s["routing_acc_curve"]}
    out["routes"] = {m: pack(sm[m]) for m in MODES if m != "random"}
    out["routes"]["random"] = {"A": round(float(np.mean([s["A"] for s in rsum])), 2), "A_std": round(float(np.std([s["A"] for s in rsum])), 2),
                               "AB": round(float(np.mean([s["AB"] for s in rsum])), 2), "AB_std": round(float(np.std([s["AB"] for s in rsum])), 2),
                               "n_draws": NRAND, "curve": [round(float(np.mean([s["top1_curve"][i] for s in rsum])), 2) for i in range(T_all)],
                               "routing_acc_curve": [round(v, 2) if v is not None else None for v in
                                                     [float(np.mean([s["routing_acc_curve"][i] for s in rsum])) for i in range(T_all)]]}
    out["routes_pre_ca"] = {m: {"A": M_pre[m].summary()["A"], "AB": M_pre[m].summary()["AB"]} for m in M_pre}
    out["gate_diag"] = stage_diag
    out["error_decomposition"] = err_dec
    out["acc_given_route"] = cond_acc
    out["confusion_last"] = conf[T_all - 1]
    # F4: routing acc của task k ngay sau khi học (giai đoạn k) vs ở giai đoạn cuối
    last = np.array(conf[T_all - 1], float)
    rt = []
    for k in range(T_all - 1):
        c = np.array(conf[k], float) if k in conf else None
        now = 100.0 * last[k, k] / max(last[k].sum(), 1)
        rt.append({"task": k, "acc_stage_k": None if c is None else 100.0 * c[k, k] / max(c[k].sum(), 1), "acc_last": now})
    rt.append({"task": T_all - 1, "acc_stage_k": None, "acc_last": 100.0 * last[-1, -1] / max(last[-1].sum(), 1)})
    out["routing_acc_per_task"] = rt
    out["seconds"] = round(time.time() - t0, 1)
    d = os.path.join(a.results_root, "R", args["dataset"], f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "route_audit.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    md = to_markdown(out)
    open(os.path.join(d, "route_audit.md"), "w", encoding="utf-8").write(md)
    print("[output]", d)
    return out


def to_markdown(o):
    L = [f"# Audit cổng định tuyến · {o['dataset']} · seed {o['seed']} · {o['T']} task (chỉ suy luận)", ""]
    th = o["theta"]
    L += ["## #1 theta của mạch qua các snapshot", "",
          f"- {th['n_theta']} tham số theta/mạch; |theta| lớn nhất ở task 0 = {th['theta_task0_abs_max']:.4f}, độ lệch chuẩn = {th['theta_task0_std']:.4f} (khởi tạo N(0,0.1²)).",
          f"- **theta không đổi ở mọi snapshot: {th['theta_unchanged']}**", "",
          "| task | max|Δθ| (mạch) | max|Δθ| (EMA) | ‖ΔW_encoder‖/‖W‖ (đối chứng) |", "|---:|---:|---:|---:|"]
    L += [f"| {r['task']} | {r['max_abs_dtheta']:.3e} | {r['max_abs_dtheta_ema']:.3e} | {r['rel_dW_encoder']:.3e} |" for r in th["rows"]]
    c = o["circuit"]
    L += ["", "## #2 đổi/bỏ mạch lúc test (anchor ← U'·U†·anchor)", "",
          f"Tự dựng lại fidelity vs `QKDViT.route`: max Δfid = {c['rebuild_vs_route_max_dfid']:.2e} (phải ≈ 0 để phép thử hợp lệ).", "",
          "| biến thể | % dự đoán trùng bản gốc (min các giai đoạn) | trùng ở giai đoạn cuối | max Δfid |", "|---|---:|---:|---:|"]
    L += [f"| {n} | {s['agree_min_pct']:.3f} | {s['agree_last_pct']:.3f} | {s['max_dfid_all']:.2e} |" for n, s in c["summary"].items()]
    L += ["", "## #3 accuracy theo kiểu route (head sau CA trong snapshot, A_last / Ā)", "",
          "| route | A_last | Ā | routing acc trung bình |", "|---|---:|---:|---:|"]
    names = {"random": "ngẫu nhiên (TB 5 lần)", "task0": "luôn A₁ (task 0)", "last": "luôn task cuối",
             "gate-select": "cổng hiện tại (gate-select)", "oracle": "oracle (biết task)"}
    for m in ("random", "task0", "last", "gate-select", "oracle"):
        r = o["routes"][m]
        ra = [v for v in r["routing_acc_curve"][1:] if v is not None]
        extra = f" ± {r['AB_std']:.2f}" if m == "random" else ""
        L.append(f"| {names[m]} | {r['AB']:.2f}{extra} | {r['A']:.2f} | {np.mean(ra):.2f} |" if ra else f"| {names[m]} | {r['AB']:.2f} | {r['A']:.2f} | — |")
    ck = o["check_train_log"]
    L += ["", f"Đối chiếu gate-select với train.log: **{ck['status']}** (max |Δ đường cong| = {ck.get('max_abs_diff_curve')}).", "",
          "Trước CA (head_pre): " + ", ".join(f"{k} A_last {v['AB']:.2f}" for k, v in o["routes_pre_ca"].items()), ""]
    L += ["## #4 chẩn đoán cổng (giai đoạn cuối)", ""]
    e = o["error_decomposition"][max(o["error_decomposition"])]
    L += ["| chỉ số | % mẫu test |", "|---|---:|",
          f"| route đúng | {e['route_acc']:.2f} |", f"| rơi ngưỡng 0.5 (max fid < 0.5 → gán task cuối) | {e['fallback_rate']:.2f} |",
          f"| ... trong đó route đúng | {e['fallback_and_right']:.2f} |", f"| ... trong đó route sai | {e['fallback_and_wrong']:.2f} |",
          f"| tin cậy (≥ 0.5) nhưng sai | {e['confident_wrong']:.2f} |",
          f"| sai sang task cũ hơn | {e['wrong_to_older']:.2f} |", f"| sai sang task mới hơn | {e['wrong_to_newer']:.2f} |", "",
          f"max fidelity trung bình: khi route đúng {e['max_fid_mean_right']:.3f}, khi sai {e['max_fid_mean_wrong'] if e['max_fid_mean_wrong'] is None else round(e['max_fid_mean_wrong'], 3)}", ""]
    ca = o["acc_given_route"][max(o["acc_given_route"])]
    L += [f"Accuracy phân loại khi route đúng: {ca['acc_if_route_right']:.2f}%; khi route sai: "
          f"{'—' if ca['acc_if_route_wrong'] is None else format(ca['acc_if_route_wrong'], '.2f')}% (route sai chiếm {ca['share_route_wrong']:.2f}% mẫu).", "",
          "Routing acc theo task (F4: anchor cũ lỗi thời?):", "", "| task | ngay sau khi học | giai đoạn cuối |", "|---:|---:|---:|"]
    L += [f"| {r['task']} | {'—' if r['acc_stage_k'] is None else format(r['acc_stage_k'], '.2f')} | {r['acc_last']:.2f} |" for r in o["routing_acc_per_task"]]
    L += ["", "Tỉ lệ rơi ngưỡng 0.5 theo giai đoạn: " + ", ".join(f"t{t}: {d['overall']['fallback_rate'] * 100:.1f}%" for t, d in o["gate_diag"].items()), "",
          "Ma trận nhầm lẫn giai đoạn cuối (hàng = task thật, cột = task dự đoán):", "", "```"]
    L += [" ".join(f"{v:4d}" for v in row) for row in o["confusion_last"]]
    L += ["```", ""]
    return "\n".join(L)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tol", type=float, default=0.1, help="dung sai đối chiếu train.log (điểm %%)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
