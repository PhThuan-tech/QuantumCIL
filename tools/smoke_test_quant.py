"""Smoke test CPU cho lưu fp16/int8 (qdq, CovModel/lda_head có quant, head_sweep --grid quant, quant_report). Mất vài phút.
    python tools/smoke_test_quant.py [thư_mục_tạm]
"""
import json, os, sys, tempfile, types, subprocess

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from smoke_test_cpu import FakeData, fake_pretrained  # noqa: E402


def unit():
    from models.quant_store import qdq, nbytes
    from models.ca_variants import CovModel
    from models.closed_form import lda_head
    torch.manual_seed(0)
    x = torch.randn(64, 32)
    assert torch.equal(qdq(x, None), x) and qdq(x, "fp16").sub(x).abs().max() < 1e-2
    e8 = qdq(x, "int8").sub(x).abs().max()
    assert 0 < e8 <= x.abs().max() / 127 / 2 + 1e-6 and len(torch.unique(qdq(x, "int8"))) <= 255
    assert nbytes(1000, "fp16") == 2000 and nbytes(1000, "int8", 5) == 1020 and nbytes(1000, None) == 4000
    D, C = 32, 6
    mean = {c: torch.randn(D) for c in range(C)}
    cov, cnt = {}, {c: 50 for c in range(C)}
    for c in range(C):
        f = torch.randn(200, D) @ torch.randn(D, D) * 0.3 + mean[c]
        cov[c] = torch.cov(f.T) + 1e-3 * torch.eye(D)
    for kind, kw in (("full", {}), ("lowrank", dict(rank=4)), ("diag_lowrank", dict(rank=4)), ("lowrank", dict(rank=4, shrink=0.5))):
        m0 = CovModel(mean, cov, cnt, range(C), kind, **kw)
        for q in ("fp16", "int8"):
            m = CovModel(mean, cov, cnt, range(C), kind, quant=q, **kw)
            assert m.numel() == m0.numel() and m.n_qtensors() >= C
            assert (m.mean[0] - m0.mean[0]).abs().max() <= (1e-2 if q == "fp16" else 0.1)
            assert m.sample(0, 5).shape == (5, D)
    h = torch.nn.Linear(D, C)
    ref = lda_head(torch.nn.Linear(D, C), mean, cov, cnt, C).weight.clone()
    for q in ("fp16", "int8"):
        w = lda_head(torch.nn.Linear(D, C), mean, cov, cnt, C, 0.3, q).weight
        assert torch.isfinite(w).all()
    assert (lda_head(torch.nn.Linear(D, C), mean, cov, cnt, C, 0.0, "fp16").weight - ref).abs().max() < 0.1 * ref.abs().max()
    # Σ_w điều kiện xấu (phổ trị riêng 1e-3..1e2 như đặc trưng thật): int8 từng làm Σ_w mất xác định dương trên Kaggle
    D2, C2 = 128, 10
    Q, _ = torch.linalg.qr(torch.randn(D2, D2))
    S2 = (Q * torch.logspace(-3, 2, D2)) @ Q.t()
    m2 = {c: torch.randn(D2) * 3 for c in range(C2)}
    c2 = {c: S2.clone() + 1e-3 * torch.eye(D2) for c in range(C2)}
    n2 = {c: 50 for c in range(C2)}
    ref2 = lda_head(torch.nn.Linear(D2, C2), m2, c2, n2, C2).weight
    for q in ("fp16", "int8"):
        for sh in (0.0, 0.3):
            w2 = lda_head(torch.nn.Linear(D2, C2), m2, c2, n2, C2, sh, q).weight
            assert torch.isfinite(w2).all(), (q, sh)
    print("[unit] OK")


def main(work):
    unit()
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    w = os.path.join(work, "fake_vit.pth")
    fake_pretrained(w)
    os.environ["QKD_WEIGHTS"] = w
    import utils.data_manager as udm
    udm._get_idata = lambda name, args=None: FakeData()
    cfg = json.load(open(os.path.join(ROOT, "exps", "cub", "qkd.json"), encoding="utf-8"))
    cfg.update(dataset="fake", init_cls=5, increment=5, epochs=1, quantum_epochs=1, crct_epochs=1, batch_size=10,
               anchors_per_task=3, num_workers=0, device=[-1], seed=[1993], exp="smoke",
               save_dir=os.path.join(work, "results", "A", "fake", "train", "seed1993"))
    import trainer
    trainer.train(dict(cfg))
    import head_sweep
    only = "ca_full,ca_full_q8,lda,lda_q16,lda_q8,lda_shr0.3,lda_shr0.3_q16,ca_lr_r8_iso0.3,ca_lr_r8_iso0.3_q16,ca_lr_r8_iso0.3_q8"
    ns = types.SimpleNamespace(run_dir=cfg["save_dir"], config=None, results_root=os.path.join(work, "results"), grid="quant", only=only,
                               stages="all", seed=None, ca_epochs=2, device="cpu", bs=8, workers=0, no_cache=False, shard="0/1",
                               prepare_only=False, export_t2=None, export_only=False)
    rec = head_sweep.run(ns)
    R = {r["variant"]: r for r in rec}
    D, C = 768, 15
    assert len(R) == len(only.split(","))
    assert R["lda"]["mem_floats"] == R["lda_q16"]["mem_floats"] == C * D + D * D
    assert abs(R["lda_q16"]["mem_mib"] * 2 - R["lda"]["mem_mib"]) < 1e-3 and R["lda_q8"]["mem_mib"] < R["lda_q16"]["mem_mib"]
    assert abs(R["ca_full"]["ratio_vs_ca_full"] - 1) < 1e-9 and R["ca_full_q8"]["mem_mib"] < R["ca_full"]["mem_mib"] / 3.9
    assert R["ca_lr_r8_iso0.3_q8"]["quant"] == "int8" and R["ca_lr_r8_iso0.3"]["quant"] == "fp32"
    r = subprocess.run([sys.executable, os.path.join(HERE, "quant_report.py"), "--results_root", os.path.join(work, "results"), "--datasets", "fake"],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-1500:]
    assert "ca_lr_r8_iso0.3" in r.stdout and "lda_shr0.3" in r.stdout
    print("[smoke_test_quant] OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="qkd_quant_"))
