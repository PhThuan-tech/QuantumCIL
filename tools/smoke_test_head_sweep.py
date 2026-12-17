"""Smoke test CPU cho head_sweep + plot_acc_mem (dataset giả 15 lớp, 3 task, trọng số ViT ngẫu nhiên). Mất vài phút.
    python tools/smoke_test_head_sweep.py [thư_mục_tạm]
"""
import json
import os
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from smoke_test_cpu import FakeData, fake_pretrained  # noqa: E402


def main(work):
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
    mk = lambda **kw: types.SimpleNamespace(**{**dict(run_dir=cfg["save_dir"], config=None, results_root=os.path.join(work, "results"),
                                                       grid="full", only=None, stages="all", seed=None, ca_epochs=2, device="cpu",
                                                       bs=8, workers=0, no_cache=False, shard="0/1", prepare_only=False, export_t2=None, export_only=False), **kw})
    rec = head_sweep.run(mk())
    names = {r["variant"] for r in rec}
    assert len(rec) == len(head_sweep.build_grid("full")) == len(names), (len(rec), len(names))
    R = {r["variant"]: r for r in rec}
    D = 768
    C = 15
    assert R["ca_full"]["mem_floats"] == C * (D + D * D) and R["ca_diag"]["mem_floats"] == C * 2 * D
    assert R["lda"]["mem_floats"] == C * D + D * D and R["ca_shared"]["mem_floats"] == C * D + D * D
    assert R["ca_lr_r16"]["mem_floats"] == C * (D + D * 16 + 16 + 1)
    assert R["ca_dlr_r16"]["mem_floats"] == C * (D + D * 16 + 16 + D)
    assert R["ca_full_shr0.5"]["mem_floats"] == C * (D + D * D) + D * D
    assert R["ca_lr_r8_iso0.3"]["mem_floats"] == C * (D + D * 8 + 8 + 1) + 1
    assert R["ridge_l0.01"]["mem_floats"] == C * D + D * D and "ridge_nb_l0.01" in R
    assert all(R[k]["build_seconds"] >= 0 for k in R) and R["ca_full"]["build_seconds_last"] > 0
    assert abs(R["ca_full"]["ratio_vs_ca_full"] - 1) < 1e-9
    for r in rec:
        for k in ("gate-select", "oracle"):
            assert len(r[k]["curve"]) == 3 and all(0 <= v <= 100 for v in r[k]["curve"]), r
            assert r[k]["curve"][0] == rec[0][k]["curve"][0], "giai đoạn 0 không có CA: phải giống nhau mọi biến thể"
    out = os.path.join(work, "results", "H", "fake", "seed1993")
    assert os.path.exists(os.path.join(out, "sweep.json")) and os.path.exists(os.path.join(out, "sweep.csv"))
    rl = head_sweep.run(mk(stages="last", grid="core", results_root=os.path.join(work, "results_last")))
    assert all(r["gate-select"]["A"] is None and r["gate-select"]["A_last"] is not None for r in rl)
    # ---- T2: xuất đặc trưng giai đoạn cuối rồi chạy t2_gauss trên đó
    ex = os.path.join(work, "t2", "e.pt")
    assert head_sweep.run(mk(stages="last", grid="core", results_root=os.path.join(work, "results_t2"), export_t2=ex, export_only=True)) is None
    E = torch.load(ex)
    assert E["Ftr"].shape[0] == len(E["ytr"]) and set(E["Fte"]) == {"gate-select", "oracle"} and E["pre_W"].shape[0] == E["nb_cls"]
    import t2_gauss
    t2r = t2_gauss.run(t2_gauss.parse(["--feats", ex, "--out", os.path.join(work, "t2", "o"), "--seeds", "1", "--fewshot", "5", "--imbalance", "10",
                                      "--only", "ca_full,lda,mix2_lr8,t5_lr8", "--ca_epochs", "2", "--device", "cpu"]))
    assert {r["variant"] for r in t2r} == {"ca_full", "lda", "mix2_lr8", "t5_lr8"}
    # ---- song song: prepare_only + 2 shard == chạy một mạch; rồi gộp 2 dataset
    rr = os.path.join(work, "results_shard")
    assert head_sweep.run(mk(prepare_only=True, results_root=rr, stages="last", grid="core")) is None
    for k in ("0/2", "1/2"):
        head_sweep.run(mk(shard=k, results_root=rr, stages="last", grid="core"))
    import plot_acc_mem
    merged = plot_acc_mem.load(rr, "fake")[0]["records"]
    assert {r["variant"] for r in merged} == {r["variant"] for r in rl} and len(merged) == len(rl)
    one = {r["variant"]: r["gate-select"]["A_last"] for r in rl}
    assert all(abs(one[r["variant"]] - r["gate-select"]["A_last"]) < 1e-6 for r in merged), "shard phải cho đúng kết quả như chạy một mạch"
    import shutil, merge_datasets
    root2 = os.path.join(work, "results_two")
    shutil.rmtree(root2, ignore_errors=True)
    shutil.copytree(os.path.join(work, "results", "H", "fake"), os.path.join(root2, "H", "fakeA"))
    shutil.copytree(os.path.join(work, "results", "H", "fake"), os.path.join(root2, "H", "fakeB"))
    sys.argv = ["merge", "--results_root", root2]
    merge_datasets.main()
    cj = json.load(open(os.path.join(root2, "H", "cross_gate-select_Alast.json"), encoding="utf-8"))
    assert "K3" in cj["verdict"] and cj["datasets"] == ["fakeA", "fakeB"] and cj["verdict"]["n_datasets"] == 2 and "stop" in cj["verdict"]
    assert os.path.exists(os.path.join(root2, "H", "cross_gate-select_Alast.md"))
    sys.argv = ["plot", "--results_root", os.path.join(work, "results"), "--dataset", "fake"]
    plot_acc_mem.main()
    assert os.path.exists(os.path.join(work, "results", "H", "fake", "summary.md"))
    # đường dẫn thật trong Learner: ca_cov / ca_shrink / head_method chạy được qua trainer
    for over in (dict(ca_cov="lowrank", ca_rank=4, ca_shrink=0.3), dict(head_method="lda", lda_shrink=0.1),
                 dict(head_method="ridge", ridge_lambda=0.01)):
        c2 = dict(cfg, **over, save_dir=os.path.join(work, "t_" + "_".join(over)))
        trainer.train(c2)
    print("SMOKE HEAD_SWEEP OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="qkd_hs_"))
