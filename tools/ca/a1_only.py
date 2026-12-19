"""Phép kiểm "A_1-only": thống kê lớp VÀ đặc trưng test cùng qua adapter task đầu (không định tuyến),
head dựng TUẦN TỰ đúng như pipeline. So theo cặp với pipeline hiện tại trên cùng snapshot, không train adapter.

    python tools/ca/a1_only.py --run_dir <thư mục run có checkpoints/ + config.json> --out results/A1
    python tools/ca/a1_only.py --summarize results/A1

Hai nhánh, chỉ khác adapter dùng cho đặc trưng:
  pipeline : thống kê lớp qua adapter của task chứa lớp đó; test qua adapter do cổng chọn (gate) hoặc đúng task (oracle).
  a1       : thống kê lớp và test đều qua adapter A_1.
Cả hai khởi tạo hàng head của lớp mới từ head_pre trong snapshot (head_pre được train trên đặc trưng A_t).
LDA là nghiệm đóng, không phụ thuộc khởi tạo, nên dùng để đối chiếu.

Quy tắc ghi trước khi chạy (biến thể ca_full, A_last, a1 - pipeline gate): giả thuyết được ủng hộ khi trung bình
3 seed >= +0.5 điểm ở ít nhất 2 dataset và không dataset nào <= -0.5 điểm.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path[:0] = [HERE, ROOT] + [os.path.join(TOOLS, d) for d in ("eval", "ca", "quantum")]

from head_sweep import build_grid, make_model  # noqa: E402
from qkd_modes import Metrics, gate_fid, mix_features, routing_weights, task_ids  # noqa: E402
from runlog import parse_train_log  # noqa: E402
from eval_modes import extract, _git_commit  # noqa: E402
from models.ca_variants import align_head_sampler  # noqa: E402
from models.closed_form import lda_head  # noqa: E402

VARIANTS = ("ca_full", "lda", "lda_shr0.3", "ca_shared", "ca_lr_r8_iso0.3", "ca_lr_r4_shr0.7")
MARGIN = 0.5
CACHE_TOL = 0.05       # lệch mean đặc trưng task đầu cho phép giữa cache và bản trích mới (nhiễu GPU nhỏ hơn nhiều)
LOG_TOL = 1.0          # |ca_full pipeline - train.log| (điểm) lớn hơn mức này thì coi như không tái lập


def stats(F, y, n_cls):
    eye = torch.eye(F.shape[1], device=F.device) * 1e-3
    mean, cov, cnt = {}, {}, {}
    for c in range(n_cls):
        fc = F[y == c]
        assert fc.shape[0] > 1, f"lớp {c} có {fc.shape[0]} mẫu train (sai dataset?)"
        mean[c], cnt[c], cov[c] = fc.mean(0), fc.shape[0], torch.cov(fc.T) + eye
    return mean, cov, cnt


def build_and_eval(v, st, stages, cks, n_cls, D, seed, hp, dev, init_cls, inc):
    """stages[t] = (y, {route: (feats, routing_acc)}). Trả (metrics theo route, vector đúng/sai giai đoạn cuối)."""
    mean, cov, cnt = st
    ca_lr, ca_ep, n_per = hp
    routes = list(stages[0][1])
    met = {r: Metrics(init_cls, inc) for r in routes}
    W = torch.cat([ck["head_pre_W"] for ck in cks]).to(dev)
    b = torch.cat([ck["head_pre_b"] for ck in cks]).to(dev)
    correct = {}
    for t, ck in enumerate(cks):
        lo, hi = ck["lo"], ck["hi"]
        W[lo:hi], b[lo:hi] = ck["head_pre_W"].to(dev), ck["head_pre_b"].to(dev)
        head = nn.Linear(D, n_cls).to(dev)
        with torch.no_grad():
            head.weight[:hi], head.bias[:hi] = W[:hi], b[:hi]
        torch.manual_seed(seed * 1000 + t)                   # cùng nhiễu cho hai nhánh
        if t > 0:                                            # task đầu không chạy CA/LDA (như Learner)
            if v["method"] == "lda":
                lda_head(head, mean, cov, cnt, hi, v.get("shrink", 0.0))
            else:
                align_head_sampler(head, make_model(v, mean, cov, cnt, hi).sample, hi, dev, ca_lr, ca_ep, n_per)
        with torch.no_grad():
            W[:hi], b[:hi] = head.weight[:hi].detach(), head.bias[:hi].detach()
            y, feats = stages[t]
            for r in routes:
                f, racc = feats[r]
                pred = (f @ head.weight[:hi].t() + head.bias[:hi]).argmax(-1)
                met[r].add(pred.cpu().numpy(), y.cpu().numpy(), lo, racc)
                if t == len(cks) - 1:
                    correct[r] = (pred == y).double().cpu()
    return {r: met[r].summary() for r in routes}, correct


def paired(a, b):
    d = a - b
    return round(100.0 * float(d.mean()), 3), round(100.0 * float(d.std()) / len(d) ** 0.5, 3)


def run(a):
    from models.qkd import Learner
    from utils.data_manager import DataManager

    t0 = time.time()
    dev = torch.device(a.device)
    args = json.load(open(os.path.join(a.run_dir, "config.json"), encoding="utf-8"))
    seed = args["seed"][0] if isinstance(args["seed"], list) else int(args["seed"])
    args.update(seed=seed, device=[dev], save_dir=None, num_workers=a.workers)   # save_dir=None: không ghi đè run cũ
    args.pop("checkpoint_path", None)                                            # dùng QKD_WEIGHTS của máy đang chạy
    args.setdefault("exp", "eval")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dm = DataManager(args["dataset"], args["shuffle"], seed, args["init_cls"], args["increment"], args)
    args["nb_classes"], args["nb_tasks"] = dm.nb_classes, dm.nb_tasks
    init_cls, inc, n_cls = args["init_cls"], args["increment"], dm.nb_classes
    ckdir = os.path.join(a.run_dir, "checkpoints")
    paths = [os.path.join(ckdir, f"task{t}.pt") for t in range(dm.nb_tasks)]
    assert all(os.path.exists(p) for p in paths), f"Thiếu snapshot trong {ckdir} (cần {dm.nb_tasks} task)"
    cks = [torch.load(p, map_location="cpu") for p in paths]

    learner = Learner(args)
    net = learner._network.eval()
    adapters = []
    for ck in cks:
        ad = net.new_adapter().to(dev)
        ad.load_state_dict(ck["adapter"])
        adapters.append(ad.eval())

    # ---- đặc trưng: dùng lại cache của head_sweep nếu có (chỉ đọc)
    cache = os.path.join(a.run_dir, "features_cache_sweep.pt")
    C = torch.load(cache, map_location=dev) if os.path.exists(cache) and not a.no_cache else {}
    train_sets = [dm.get_dataset(np.arange(ck["lo"], ck["hi"]), source="train", mode="test") for ck in cks]

    def train_feats(adapter_of):
        out = [extract(net, ds, adapters[adapter_of(t)], a.bs, a.workers, dev) for t, ds in enumerate(train_sets)]
        return torch.cat([f for f, _ in out]), torch.cat([y for _, y in out])

    Ftr1, ytr1 = train_feats(lambda t: 0)
    if C:       # lớp của task đầu đi qua A_1 ở cả hai nhánh: cache phải khớp đặc trưng trích mới, nếu không là cache cũ/sai
        n0 = len(train_sets[0])
        same = "Ftr" in C and C["Ftr"].shape == Ftr1.shape and torch.equal(C["ytr"], ytr1)
        gap = float((C["Ftr"][:n0].mean(0) - Ftr1[:n0].mean(0)).abs().max()) if same else float("inf")
        if gap > CACHE_TOL:
            print(f"[cache] KHÔNG khớp đặc trưng trích mới (lệch {gap:.3g}): bỏ cache, trích lại")
            C = {}
    used_cache = bool(C)
    test_ds = dm.get_dataset(np.arange(0, n_cls), source="test", mode="test")
    if "Fte" not in C:
        C["Fte"] = []
        for ad in adapters:
            f, y = extract(net, test_ds, ad, a.bs, a.workers, dev)
            C["Fte"].append(f)
            C["yte"] = y
    if "Ftr" not in C:
        C["Ftr"], C["ytr"] = train_feats(lambda t: t)
    Fte, yte = C["Fte"], C["yte"]
    D = Ftr1.shape[1]
    ytask = task_ids(yte.cpu(), init_cls, inc).to(dev)
    st = {"pipeline": stats(C["Ftr"], C["ytr"], n_cls), "a1": stats(Ftr1, ytr1, n_cls)}

    # ---- đặc trưng test theo giai đoạn (không phụ thuộc head)
    ident = net.quantum_identifier
    stages = {"pipeline": [], "a1": []}
    for t, ck in enumerate(cks):
        ident.load_state_dict(ck["identifier"])
        idx = (yte < ck["hi"]).nonzero(as_tuple=True)[0]
        y, yt = yte[idx], ytask[idx]
        assert args.get("quantum_input_adapter", True), "chỉ hỗ trợ quantum_input_adapter=true"
        fid, sel_gate = gate_fid(ident, Fte[0][idx], t + 1)
        pipe = {}
        for r in ("gate-select", "oracle"):
            W, sel = routing_weights(r, t + 1, yt, fid=fid, sel_gate=sel_gate)
            pipe[r] = (mix_features(W, Fte, idx), 100.0 * (sel == yt).float().mean().item())
        stages["pipeline"].append((y, pipe))
        stages["a1"].append((y, {"a1": (Fte[0][idx], 100.0 * (yt == 0).float().mean().item())}))
    print(f"[extract] {time.time() - t0:.0f}s | test N={len(yte)} train N={len(ytr1)} T={len(cks)} | cache cũ: {used_cache}")

    hp = (args.get("ca_lr", 0.005), a.ca_epochs or args.get("crct_epochs", 30), args["batch_size"] * 5)
    grid = {v["name"]: v for v in build_grid("full")}
    names = a.variants.split(",")
    records = {}
    for n in names:
        tv = time.time()
        res, cor = {}, {}
        for arm in ("pipeline", "a1"):
            m, c = build_and_eval(grid[n], st[arm], stages[arm], cks, n_cls, D, seed, hp, dev, init_cls, inc)
            res.update(m)
            cor.update(c)
        rec = {r: {"A": s["A"], "A_last": s["AB"], "curve": s["top1_curve"]} for r, s in res.items()}
        rec["a1_minus_gate"], rec["a1_minus_gate_se"] = paired(cor["a1"], cor["gate-select"])
        rec["a1_minus_oracle"], rec["a1_minus_oracle_se"] = paired(cor["a1"], cor["oracle"])
        records[n] = rec
        print(f"[{n:<16}] A_last gate={rec['gate-select']['A_last']} oracle={rec['oracle']['A_last']} "
              f"a1={rec['a1']['A_last']} | a1-gate {rec['a1_minus_gate']:+.2f} | {time.time() - tv:.0f}s")

    log = os.path.join(a.run_dir, "train.log")
    ref = parse_train_log(log).get("curve") if os.path.exists(log) else None
    check = {"train_log_A_last": ref[-1] if ref else None, "diff": None, "reproduced": None}
    if ref and "ca_full" in records:
        check["diff"] = round(records["ca_full"]["gate-select"]["A_last"] - ref[-1], 3)
        check["reproduced"] = abs(check["diff"]) <= LOG_TOL
        print(f"[check] ca_full pipeline so với train.log: {check['diff']:+.2f} điểm "
              f"({'khớp' if check['reproduced'] else 'LỆCH: kiểm tra dataset/trọng số'})")

    out = {"meta": {"dataset": args["dataset"], "seed": seed, "n_tasks": len(cks), "run_dir": a.run_dir,
                    "commit": _git_commit(), "torch": torch.__version__, "used_feature_cache": used_cache,
                    "ca_epochs": hp[1], "seconds": round(time.time() - t0, 1)},
           "check": check, "records": records}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"a1_{args['dataset']}_seed{seed}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[output]", path)
    return out


def summarize(folder):
    R = {}
    for f in sorted(os.listdir(folder)):
        if f.startswith("a1_") and f.endswith(".json"):
            J = json.load(open(os.path.join(folder, f), encoding="utf-8"))
            R.setdefault(J["meta"]["dataset"], {})[J["meta"]["seed"]] = J
    assert R, f"Không có a1_*.json trong {folder}"
    L = ["# Phép kiểm A_1-only (CA tuần tự, A_last %, trung bình qua seed)", "",
         "| dataset | số seed | biến thể | gate | oracle | A_1-only | A_1 − gate | A_1 − oracle |", "|---|---|---|---|---|---|---|---|"]
    verdict, bad = {}, []
    for ds, by_seed in R.items():
        ok = {s: J for s, J in by_seed.items() if J["check"]["reproduced"] is not False}
        bad += [f"{ds} seed{s} (lệch {J['check']['diff']:+.2f})" for s, J in by_seed.items() if s not in ok]
        if not ok:
            continue
        for n in next(iter(ok.values()))["records"]:
            rows = [J["records"][n] for J in ok.values()]
            m = lambda k: float(np.mean([r[k]["A_last"] for r in rows]))
            d = [r["a1_minus_gate"] for r in rows]
            o = [r["a1_minus_oracle"] for r in rows]
            L.append(f"| {ds} | {len(ok)} | {n} | {m('gate-select'):.2f} | {m('oracle'):.2f} | {m('a1'):.2f} | "
                     f"{np.mean(d):+.2f} ± {np.std(d):.2f} | {np.mean(o):+.2f} |")
            if n == "ca_full":
                verdict[ds] = (float(np.mean(d)), len(ok))
    up = [ds for ds, (d, _) in verdict.items() if d >= MARGIN]
    down = [ds for ds, (d, _) in verdict.items() if d <= -MARGIN]
    full = bool(verdict) and all(k >= 3 for _, k in verdict.values())
    text = "ủng hộ" if len(up) >= 2 and not down else "không ủng hộ"
    L += ["", f"**{'Kết luận 3 seed' if full else 'Sơ bộ, chưa đủ 3 seed'}: {text} giả thuyết.** "
          f"Đạt ≥ +{MARGIN}: {', '.join(up) or 'không có'}; ≤ −{MARGIN}: {', '.join(down) or 'không có'}."]
    if bad:
        L += ["", "Loại khỏi bảng vì không tái lập được train.log: " + "; ".join(bad)]
    L += ["", "± là độ lệch giữa các seed. LDA không phụ thuộc khởi tạo head."]
    md = "\n".join(L) + "\n"
    open(os.path.join(folder, "summary_a1.md"), "w", encoding="utf-8").write(md)
    return md


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir")
    ap.add_argument("--out", default="results/A1")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--ca_epochs", type=int, default=None, help="mặc định: crct_epochs trong config")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_cache", action="store_true", help="không dùng features_cache_sweep.pt có sẵn")
    ap.add_argument("--summarize", default=None, help="thư mục chứa a1_*.json")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    if a.summarize:
        sys.stdout.write(summarize(a.summarize))
    else:
        assert a.run_dir, "cần --run_dir"
        run(a)
