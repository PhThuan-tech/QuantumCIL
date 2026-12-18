"""Tách F4 (anchor lỗi thời) khỏi các nguyên nhân khác: dựng lại anchor bằng encoder + mạch CỦA CHÍNH giai đoạn đang đánh giá.

    python tools/quantum/route_rebuild.py --run_dir results/A/cub/train/seed1993 --results_root results

Với mỗi giai đoạn t (identifier của snapshot task t, tức encoder/mạch hiện hành lúc đó):
  orig        anchor đã lưu trong snapshot (dựng lúc học từng task, encoder lúc đó; có augment + dropout)  = cổng hiện tại
  fresh_online anchor dựng lại bằng CHÍNH thuật toán của tác giả (_update_task_anchors, tối đa anchors_per_task anchor/task) trên đặc
              trưng train f(x;A_1) đi qua encoder+mạch của giai đoạn t, KHÔNG augment, KHÔNG dropout, 1 lượt dữ liệu
  fresh_centroid 1 anchor/task = trung bình trạng thái (chuẩn hoá), cùng đặc trưng
Tham chiếu (cổ điển, KHÔNG phải so sánh với cổng lượng tử; chỉ cho biết task có tách được trong không gian đặc trưng f(x;A_1) không):
  cosine      prototype trung bình đặc trưng 768-chiều của từng task (cosine)
  ridge       bộ phân loại tuyến tính task-id trên đặc trưng 768-chiều (nghiệm đóng, lambda=1)
  oracle      biết task thật
Mọi route dùng head sau CA lưu trong snapshot (head_post) nên so sánh được trực tiếp với route_audit.
Đọc: nếu fresh_* routing acc >> orig  => anchor lỗi thời (F4) là nguyên nhân chính; nếu fresh_* vẫn ~ngẫu nhiên => cổng (8 chiều)
không tách được task dù anchor mới, còn cosine/ridge cao => đặc trưng có tách được.
Ra: results_root/R/<dataset>/seed<seed>/route_rebuild.{json,md}
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)                   # gốc repo: models/, backbone/, utils/
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

from qkd_modes import Metrics, confusion, gate_diag, gate_fid, mix_features, onehot, task_ids  # noqa: E402
from eval_modes import extract  # noqa: E402
from backbone.qkd_identifier import quantum_state  # noqa: E402


def blank_like(ident):
    fr = copy.deepcopy(ident).cpu()
    fr.task_anchors.zero_()
    fr.anchor_counts.zero_()
    fr.task_active.zero_()
    fr.epoch_sample_counts.zero_()
    return fr


@torch.no_grad()
def states_of(ident, F, bs=4096):
    out = []
    for i in range(0, F.shape[0], bs):
        with torch.autocast(device_type=F.device.type, enabled=False):
            out.append(quantum_state(ident, F[i:i + bs]).cpu())
    return torch.cat(out)


def build_online(ident, F1tr, ytask_tr, T, seed):
    fr = blank_like(ident)
    g = torch.Generator().manual_seed(seed)
    for k in range(T):
        st = states_of(ident, F1tr[ytask_tr == k])
        st = st[torch.randperm(len(st), generator=g)]
        fr._update_task_anchors(st, k)
    return fr


def build_centroid(ident, F1tr, ytask_tr, T):
    fr = blank_like(ident)
    for k in range(T):
        m = states_of(ident, F1tr[ytask_tr == k]).mean(0)
        fr.task_anchors[k, 0] = m / (torch.norm(m) + 1e-8)
        fr.anchor_counts[k, 0] = 1
        fr.task_active[k] = True
    return fr


def ridge_task(Xtr, ytr_t, T, Xte, lam=1.0):
    X = torch.cat([Xtr, torch.ones(len(Xtr), 1, device=Xtr.device)], 1)
    Y = torch.nn.functional.one_hot(ytr_t, T).float()
    G = X.t() @ X
    G += lam * G.diagonal().mean() * torch.eye(G.shape[0], device=G.device) * 1e-3 + lam * torch.eye(G.shape[0], device=G.device)
    W = torch.linalg.solve(G, X.t() @ Y)
    return (torch.cat([Xte, torch.ones(len(Xte), 1, device=Xte.device)], 1) @ W).argmax(-1)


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
    assert args.get("quantum_input_adapter", True), "chỉ hỗ trợ quantum_input_adapter=true"
    t0 = time.time()
    learner = Learner(args)
    net = learner._network.eval()
    ident = net.quantum_identifier
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())

    cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
    C = torch.load(cache, map_location=dev) if os.path.exists(cache) else {}
    if "Fte" not in C:
        test_ds = dm.get_dataset(np.arange(0, nb_cls), source="test", mode="test")
        C["Fte"] = []
        for ad in adapters:
            f, y = extract(net, test_ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
            C["yte"] = y
    Fte, yte = C["Fte"], C["yte"]
    ytask = task_ids(yte.cpu(), init_cls, inc).to(dev)

    c2 = os.path.join(a.run_dir, "features_a1_train.pt")                   # f(x;A_1) của TOÀN BỘ ảnh train (không augment)
    if os.path.exists(c2):
        F1tr, ytr = [x.to(dev) for x in torch.load(c2, map_location="cpu")]
    else:
        tr = dm.get_dataset(np.arange(0, nb_cls), source="train", mode="test")
        F1tr, ytr = extract(net, tr, adapters[0], a.bs, a.workers, dev)
        torch.save((F1tr.cpu(), ytr.cpu()), c2)
    ytr_task = task_ids(ytr.cpu(), init_cls, inc).to(dev)
    print(f"[extract] {time.time() - t0:.0f}s | test N={len(yte)} train N={len(ytr)} T={T_all}")

    VAR = ["orig", "fresh_online", "fresh_centroid", "cosine", "ridge", "oracle"]
    M = {v: Metrics(init_cls, inc) for v in VAR}
    per_stage = {v: [] for v in VAR}
    fb = {"orig": [], "fresh_online": [], "fresh_centroid": []}
    conf = {}
    for t in range(T_all):
        ck, T, hi, lo = cks[t], t + 1, cks[t]["hi"], cks[t]["lo"]
        ident.load_state_dict(ck["identifier"])
        idx = (yte < hi).nonzero(as_tuple=True)[0]
        y, yt = yte[idx], ytask[idx]
        hq = Fte[0][idx]
        Wh, bh = ck["head_post_W"].to(dev), ck["head_post_b"].to(dev)
        sels = {"oracle": yt.clamp(max=T - 1)}
        fids = {}
        fids["orig"], sels["orig"] = gate_fid(ident, hq, T)
        if t > 0:
            m_tr = ytr < hi
            for name, fr in (("fresh_online", build_online(ident, F1tr[m_tr], ytr_task[m_tr], T, seed + t)),
                             ("fresh_centroid", build_centroid(ident, F1tr[m_tr], ytr_task[m_tr], T))):
                fr = fr.to(dev)
                fids[name], sels[name] = gate_fid(fr, hq, T)
            protos = torch.stack([F1tr[m_tr][ytr_task[m_tr] == k].mean(0) for k in range(T)])
            sels["cosine"] = (torch.nn.functional.normalize(hq, dim=-1) @ torch.nn.functional.normalize(protos, dim=-1).t()).argmax(-1)
            sels["ridge"] = ridge_task(F1tr[m_tr], ytr_task[m_tr], T, hq)
        else:
            for v in VAR:
                sels[v] = torch.zeros_like(yt)
        for v in VAR:
            sel = sels[v]
            feats = mix_features(onehot(sel, T), Fte, idx)
            pred = (feats @ Wh.t() + bh).argmax(-1)
            ra = 100.0 * (sel == yt).float().mean().item()
            M[v].add(pred.cpu().numpy(), y.cpu().numpy(), lo, ra)
            per_stage[v].append(ra)
        if t > 0:
            for k in fb:
                fb[k].append(100.0 * gate_diag(fids[k], yt, T)["overall"]["fallback_rate"])
        if t == T_all - 1:
            for v in ("orig", "fresh_online", "fresh_centroid", "cosine", "ridge"):
                conf[v] = confusion(yt, sels[v], T).tolist()
        print(f"[stage {t}] route acc " + " ".join(f"{v}={per_stage[v][-1]:.1f}" for v in VAR) + " | A " +
              " ".join(f"{v}={M[v].top1[-1]:.2f}" for v in VAR))

    out = {"dataset": args["dataset"], "seed": seed, "T": T_all, "route_acc_per_stage": per_stage, "fallback_per_stage": fb,
           "summary": {v: {"A_last": M[v].summary()["AB"], "A_bar": M[v].summary()["A"], "curve": M[v].summary()["top1_curve"]} for v in VAR},
           "confusion_last": conf, "seconds": round(time.time() - t0, 1)}
    last = lambda v: np.array(conf[v], float)
    out["route_acc_per_task_last"] = {v: [round(100.0 * last(v)[k, k] / max(last(v)[k].sum(), 1), 1) for k in range(T_all)] for v in conf}
    d = os.path.join(a.results_root, "R", args["dataset"], f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "route_rebuild.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(os.path.join(d, "route_rebuild.md"), "w", encoding="utf-8").write(to_markdown(out))
    print("[output]", d)
    return out


def to_markdown(o):
    V = ["orig", "fresh_online", "fresh_centroid", "cosine", "ridge", "oracle"]
    name = {"orig": "anchor đã lưu (cổng hiện tại)", "fresh_online": "anchor dựng lại (thuật toán tác giả)",
            "fresh_centroid": "anchor dựng lại (1 centroid/task)", "cosine": "[tham chiếu] cosine prototype 768-chiều",
            "ridge": "[tham chiếu] ridge task-id 768-chiều", "oracle": "oracle"}
    L = [f"# Dựng lại anchor bằng encoder hiện hành · {o['dataset']} · seed {o['seed']} · {o['T']} task", "",
         "## Routing acc (%) theo giai đoạn", "", "| giai đoạn | " + " | ".join(name[v] for v in V) + " |", "|---:" + "|---:" * len(V) + "|"]
    for t in range(o["T"]):
        L.append(f"| {t} | " + " | ".join(f"{o['route_acc_per_stage'][v][t]:.1f}" for v in V) + " |")
    L += ["", "## A_last / Ā (head sau CA trong snapshot)", "", "| route | A_last | Ā |", "|---|---:|---:|"]
    L += [f"| {name[v]} | {o['summary'][v]['A_last']:.2f} | {o['summary'][v]['A_bar']:.2f} |" for v in V]
    L += ["", "## Tỉ lệ rơi ngưỡng 0.5 (%) theo giai đoạn (giai đoạn ≥ 1)", "", "| giai đoạn | " + " | ".join(name[k] for k in o["fallback_per_stage"]) + " |",
          "|---:" + "|---:" * len(o["fallback_per_stage"]) + "|"]
    for i in range(o["T"] - 1):
        L.append(f"| {i + 1} | " + " | ".join(f"{o['fallback_per_stage'][k][i]:.1f}" for k in o["fallback_per_stage"]) + " |")
    L += ["", "## Routing acc theo task ở giai đoạn cuối (%)", "", "| route | " + " | ".join(f"t{k}" for k in range(o["T"])) + " |", "|---" + "|---:" * o["T"] + "|"]
    L += [f"| {name[v]} | " + " | ".join(f"{x:.1f}" for x in xs) + " |" for v, xs in o["route_acc_per_task_last"].items()]
    return "\n".join(L) + "\n"


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
