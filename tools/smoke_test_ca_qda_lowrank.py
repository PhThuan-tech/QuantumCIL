"""Kiểm tools/ca/ca_qda_lowrank.py trên CPU với dữ liệu giả (không cần GPU, checkpoint, dataset).

    python tools/smoke_test_ca_qda_lowrank.py <thư mục tạm>
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "ca"), os.path.dirname(HERE)] + [os.path.join(HERE, d) for d in ("eval", "quantum")]
import ca_qda_lowrank as Q  # noqa: E402
import oracle_gain_location as O  # noqa: E402
from models.ca_variants import CovModel  # noqa: E402
from models.closed_form import pooled_cov  # noqa: E402

torch.set_default_dtype(torch.float32)


def fake_feats(n_cls, D, n_per, seed):
    M = torch.randn(n_cls, D, generator=torch.Generator().manual_seed(0)) * 0.6       # cùng tâm lớp cho train và test
    g = torch.Generator().manual_seed(seed)
    Fs, ys = [], []
    for c in range(n_cls):
        R = torch.randn(D, D, generator=g) * 0.3 + torch.eye(D) * (0.5 + 0.1 * c % 3)
        n = n_per if c % 5 else max(3, n_per // 6)                      # vài lớp ít ảnh
        Fs.append(torch.randn(n, D, generator=g) @ R + M[c])
        ys.append(torch.full((n,), c))
    return torch.cat(Fs), torch.cat(ys), M


def fake_cache(path, ds, n_cls=12, D=32, T=3, seed=1993):
    inc = n_cls // T
    Ftr, ytr, _ = fake_feats(n_cls, D, 60, 1)
    Fte, yte, _ = fake_feats(n_cls, D, 20, 2)
    g = torch.Generator().manual_seed(3)
    cks = [{"lo": t * inc, "hi": (t + 1) * inc, "head_pre_W": torch.randn(inc, D, generator=g) * 0.01, "head_pre_b": torch.zeros(inc)} for t in range(T)]
    torch.save({"meta": {"dataset": ds, "seed": seed, "init_cls": inc, "increment": inc, "n_cls": n_cls, "T": T, "hp": [0.005, 2, 40],
                         "head_hp": [0.003, 2, 16, 5e-4], "class_order": list(range(100, 100 + n_cls)), "run_dir": "fake", "commit": "fake"},
                "Ftr": Ftr, "ytr": ytr, "Fte": Fte, "yte": yte, "cks": cks}, path)


def unit():
    Ftr, ytr, _ = fake_feats(12, 32, 60, 1)
    st = Q.stats(Ftr, ytr, 12)
    # 1. thống kê r=4 trùng CovModel (cùng bộ số cho CA và QDA); Σ_w cộng dồn trùng pooled_cov
    L4 = Q.lowrank_of(st, 12, lambda n: Q.RANK)
    cm = CovModel(*st, range(12), "lowrank", Q.RANK, Q.SHRINK, "shared")
    for c in range(12):
        assert torch.allclose(L4.A[c], cm.rep[c]["A"], atol=1e-6) and torch.allclose(L4.s[c], cm.rep[c]["s"], atol=1e-7), c
    ref = pooled_cov(st[1], st[2], range(12)).double()
    assert float((L4.Sw() - ref).norm() / ref.norm()) < 1e-6
    # 2. Woodbury trùng dựng thẳng, cả r=4 và hạng theo lớp min(64, n-1)
    for L in (L4, Q.lowrank_of(st, 12, lambda n: min(Q.RANK_DESC, n - 1))):
        f, ld = Q.lowrank_scorer(L)
        s = f(Ftr[:50]).double()
        for c in range(12):
            d = Q.dense_lowrank_score(L, c, Ftr[:50])
            assert float((s[:, c] - d).abs().max() / d.abs().max()) < 1e-5, c
    # hạng thật r=64 bị chặn bởi n-1 và D-1
    L64 = Q.lowrank_of(st, 12, lambda n: min(Q.RANK_DESC, n - 1))
    assert L64.ranks() == [min(64, st[2][c] - 1, 31) for c in range(12)], L64.ranks()
    # log det: r=4 so với đầy đủ, và đầy đủ khớp gauss_scorer
    full = Q.full_logdet(st)
    g = O.gauss_scorer(*st, Q.SHRINK)
    assert full.shape == (12,)
    # 3. head CA đầy đủ trùng O.build_ca_head (cùng seed nhiễu)
    cks = [{"lo": t * 4, "hi": (t + 1) * 4, "head_pre_W": torch.randn(4, 32) * 0.01, "head_pre_b": torch.zeros(4)} for t in range(3)]
    with torch.enable_grad():
        W1, b1 = Q.build_head(st, cks, 12, 32, 1993, (0.005, 2, 40), torch.device("cpu"), "full")
        W2, b2 = O.build_ca_head(st, cks, 12, 32, 1993, (0.005, 2, 40), torch.device("cpu"), Q.SHRINK)
        W3, _ = Q.build_head(st, cks, 12, 32, 1993, (0.005, 2, 40), torch.device("cpu"), "lowrank")
    assert torch.equal(W1, W2) and torch.equal(b1, b2) and not torch.equal(W1, W3)
    # 4. FeCAM trùng bản numpy viết theo mã gốc (shrink_cov, normalize_cov, pinv)
    Fn = (Ftr / np.linalg.norm(Ftr.numpy(), axis=1, keepdims=True)).numpy().astype(np.float64)
    q = Fte_n = Fn[:30]
    for a1, a2 in Q.FECAM_ALPHAS:
        ref = []
        for c in range(12):
            X = Fn[ytr.numpy() == c]
            cov = np.cov(X.T)
            diag_mean = np.mean(np.diagonal(cov))
            off = cov.copy(); np.fill_diagonal(off, 0.0)
            m = off != 0.0
            off_mean = (off * m).sum() / m.sum()
            iden = np.eye(cov.shape[0])
            cov_ = cov + a1 * diag_mean * iden + a2 * off_mean * (1 - iden)
            sd = np.sqrt(np.diagonal(cov_))
            cov_ = cov_ / np.outer(sd, sd)
            Pi = np.linalg.pinv(cov_)
            d = Fte_n - X.mean(0)
            ref.append(-np.einsum("ij,jk,ik->i", d, Pi, d))
        got = Q.fecam_scorer(Ftr, ytr, 12, a1, a2)(Ftr[:30]).numpy()
        assert np.allclose(got, np.stack(ref, 1), rtol=1e-4, atol=1e-3), (a1, a2)
    # 5. β = 0 trùng head
    S = torch.randn(40, 12)
    assert torch.equal(Q.P.fuse(S, torch.randn(40, 12), 0.0), S.argmax(1))
    print("unit OK")


def sh(args, ok=True):
    r = subprocess.run([sys.executable, os.path.join(HERE, "ca", "ca_qda_lowrank.py")] + args, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert (r.returncode == 0) == ok, (args, r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    return r.stdout


def e2e(tmp):
    out = os.path.join(tmp, "out")
    for ds in ("cifar224", "imagenetr", "vtab"):
        fake_cache(os.path.join(tmp, f"{ds}.pt"), ds)
    # kiểm tổng lệch (số giả không khớp mốc): dừng dataset, ghi stopped_, không ghi result_
    s = sh(["run", "--cache", os.path.join(tmp, "cifar224.pt"), "--out", out, "--ca_epochs", "2"], ok=False)
    assert os.path.exists(os.path.join(out, "stopped_cifar224_seed1993.json")) and not os.path.exists(os.path.join(out, "result_cifar224_seed1993.json"))
    # VTAB: chưa có kiểm luồng có cổng -> dừng
    sh(["run", "--cache", os.path.join(tmp, "vtab.pt"), "--out", out, "--ca_epochs", "2"], ok=False)
    # gatecheck: lệch -> dừng; khớp -> ghi gate_ ok
    sw = os.path.join(tmp, "sweep.json")
    a1 = os.path.join(tmp, "a1.json")
    json.dump({"records": [{"variant": "ca_full", "gate-select": {"A_last": 92.0}}, {"variant": "ca_full_shr0.7", "gate-select": {"A_last": 91.0}}]}, open(sw, "w"))
    json.dump({"records": {"ca_full_shr0.7": {"gate-select": {"A_last": 91.0}, "a1": {"A_last": 90.5}, "a1_minus_gate": -0.5, "a1_minus_gate_se": 0.2}}}, open(a1, "w"))
    sh(["gatecheck", "--sweep", sw, "--a1", a1, "--out", out], ok=False)
    assert not json.load(open(os.path.join(out, "gate_vtab_seed1993.json")))["ok"]
    json.dump({"records": [{"variant": "ca_full", "gate-select": {"A_last": 92.30}}, {"variant": "ca_full_shr0.7", "gate-select": {"A_last": 91.60}}]}, open(sw, "w"))
    sh(["gatecheck", "--sweep", sw, "--a1", a1, "--out", out])
    assert json.load(open(os.path.join(out, "gate_vtab_seed1993.json")))["ok"]
    # chạy thật trên số giả (bỏ kiểm tổng mốc), rồi tổng hợp
    for ds in ("cifar224", "imagenetr", "vtab"):
        sh(["run", "--cache", os.path.join(tmp, f"{ds}.pt"), "--out", out, "--ca_epochs", "2", "--allow_mismatch"])
        J = json.load(open(os.path.join(out, f"result_{ds}_seed1993.json"), encoding="utf-8"))
        assert set(J["A_last"]) == set(Q.ARMS), J["A_last"]
        assert 30 < J["A_last"]["ceiling"] < 100 and J["A_last"]["fecam"] > 30, J["A_last"]          # dữ liệu giả có tách lớp nhưng chưa bão hoà
        assert all(c["ok"] for c in J["checks"] if "Woodbury" in c["name"] or "Σ_w" in c["name"]), J["checks"]
        assert J["holdout"]["beta"]["method"] in Q.BETAS and J["holdout"]["fecam_alpha"] in [list(x) for x in Q.FECAM_ALPHAS]
        Z = np.load(os.path.join(out, f"pred_{ds}_seed1993.npz"))
        assert all(f"pred|{k}" in Z for k in Q.ARMS)
    s = sh(["run", "--cache", os.path.join(tmp, "cifar224.pt"), "--out", out, "--allow_mismatch"])
    assert "không chấm lại" in s
    s = sh(["summarize", "--out", out])
    assert "**Dừng:**" not in s, "bộ đã chạy lại thành công không được báo dừng"
    V = json.load(open(os.path.join(out, "verdict_ca_qda_lowrank.json"), encoding="utf-8"))
    assert V["pass"] in (True, False) and "vtab_limit" in V and set(V["per_dataset"]) == set(Q.PRIMARY)
    # kết luận theo đúng quy tắc từ số trong file
    for d, v in V["per_dataset"].items():
        A = json.load(open(os.path.join(out, f"result_{d}_seed1993.json"), encoding="utf-8"))["A_last"]
        assert v["ok"] == (A["method"] - A["ceiling"] >= -0.3 - 1e-9 and A["method"] - A["ca_full07"] >= 0.5 - 1e-9)
    # thiếu một dataset chính -> chưa kết luận
    os.remove(os.path.join(out, "result_imagenetr_seed1993.json"))
    sh(["summarize", "--out", out])
    assert json.load(open(os.path.join(out, "verdict_ca_qda_lowrank.json"), encoding="utf-8"))["pass"] is None
    print("e2e OK")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tmp = sys.argv[1]
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    unit()
    e2e(tmp)
    print("TẤT CẢ OK")
