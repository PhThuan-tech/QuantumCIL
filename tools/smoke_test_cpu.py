"""Smoke test CPU end-to-end cho nhóm A (không cần GPU / dataset / trọng số thật).

- Trọng số ViT ngẫu nhiên (đóng gói theo định dạng timm để load_pretrained đọc được), dataset giả 15 lớp (3 task x 5 lớp; repo tính top-5 nên mỗi task cần >= 5 lớp).
- Train bằng trainer.train với save_dir -> chạy tools/eval_modes.run -> kiểm tra:
    (1) đủ snapshot / file kết quả theo spec mục 9;
    (2) A1 (gate-select, CA on) khớp top-1 từng giai đoạn trong log huấn luyện;
    (3) giai đoạn 0 các chế độ route giống nhau (chưa có routing / CA).
Chạy:  python tools/smoke_test_cpu.py [thư_mục_tạm]      (mất vài phút trên CPU)
"""
import json
import os
import re
import sys
import tempfile
import types

import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def fake_pretrained(path):
    from backbone.vit_qkd import QKDViT
    net = QKDViT(num_classes=15, max_tasks=3)
    sd = {}
    for k, v in net.state_dict().items():
        if k.startswith(("head", "cur_adapter", "adapters", "quantum_")):
            continue
        m = re.match(r"(blocks\.\d+\.attn)\.q_proj\.weight", k)
        if m:
            b = m.group(1)
            for n in ("weight", "bias"):
                sd[f"{b}.qkv.{n}"] = torch.cat([net.state_dict()[f"{b}.{p}_proj.{n}"] for p in "qkv"], 0)
            continue
        if ".k_proj." in k or ".v_proj." in k or ".q_proj." in k:
            continue
        sd[k.replace(".fc1.", ".mlp.fc1.").replace(".fc2.", ".mlp.fc2.")] = v
    torch.save(sd, path)


class FakeData:
    use_path = False
    train_trsf = [transforms.ToTensor()]
    test_trsf = [transforms.ToTensor()]
    common_trsf = []
    class_order = list(range(15))

    def download_data(self):
        rng = np.random.RandomState(0)
        base = rng.randint(40, 215, size=(15, 1, 1, 3))
        mk = lambda n: np.stack([np.clip(base[c] + rng.randint(-30, 30, (224, 224, 3)), 0, 255).astype(np.uint8)
                                 for c in range(15) for _ in range(n)])
        self.train_data, self.train_targets = mk(4), np.repeat(np.arange(15), 4)
        self.test_data, self.test_targets = mk(3), np.repeat(np.arange(15), 3)


def main(work):
    os.makedirs(work, exist_ok=True)
    os.chdir(work)                                          # trainer ghi logs/ tương đối -> không đụng repo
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

    from runlog import parse_train_log
    lg = parse_train_log(os.path.join(cfg["save_dir"], "train.log"))     # bản sao log huấn luyện do Learner ghi
    curve = lg["curve"]
    print("training top1 curve:", curve, "| avg:", lg["avg"])
    assert curve and len(curve) == 3 and lg["avg"] is not None

    import eval_modes
    res = eval_modes.run(types.SimpleNamespace(
        run_dir=cfg["save_dir"], config=None, results_root=os.path.join(work, "results"), exps=None, seed=None,
        device="cpu", bs=8, workers=0, no_cache=False, strict=False))

    # ---- kiểm tra
    ck = os.path.join(cfg["save_dir"], "checkpoints")
    assert sorted(os.listdir(ck)) == ["task0.pt", "task1.pt", "task2.pt"], os.listdir(ck)
    for f in ("config.json", "run_info.json"):
        assert os.path.exists(os.path.join(cfg["save_dir"], f)), f
    a1 = res["A1"].top1
    diff = np.abs(np.array(a1) - np.array(curve))
    print("A1 curve:", a1, "| max |diff| vs train log:", diff.max())
    assert diff.max() <= 100.0 / 45 + 1e-6, "A1 lệch log huấn luyện hơn 1 mẫu test"
    s0 = {e: res[e].top1[0] for e in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A7b", "A8", "A9", "A11")}
    assert len(set(s0.values())) == 1, f"giai đoạn 0 phải giống nhau: {s0}"
    out = os.path.join(work, "results", "A", "fake", "A1", "seed1993")
    for f in ("metrics.json", "per_task_acc.csv", "config.json", "run_info.json"):
        assert os.path.exists(os.path.join(out, f)), f
    assert os.path.exists(os.path.join(out, "routing", "confusion_task2.npy"))
    assert os.path.exists(os.path.join(out, "routing", "alpha_stats.json"))
    man = json.load(open(os.path.join(work, "results", "manifest.json")))
    assert len(man) == 12, len(man)
    r5 = res["A5"].routing[-1]
    assert abs(r5 - 100.0) < 1e-6, "oracle phải đúng 100% routing"
    # A7b: luôn chọn T-1 -> routing acc giai đoạn cuối = tỉ lệ mẫu thuộc task cuối = 1/3; giai đoạn 0 = 100
    r7b = res["A7b"].routing
    assert abs(r7b[0] - 100.0) < 1e-6 and abs(r7b[-1] - 100.0 / 3) < 1e-4, r7b
    # (3) đối chiếu log: metrics.json của A1 có train_log_check, ok, độ lệch ~0
    m1 = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
    chk = m1["train_log_check"]
    print("train_log_check:", {k: chk[k] for k in ("ok", "max_abs_diff_curve", "abs_diff_A")})
    assert chk["ok"] is True, chk
    # hàm đối chiếu phải báo lệch khi log bị sửa, và báo không đối chiếu được khi thiếu log
    sm = dict(top1_curve=m1["top1_curve"], A_exact=float(np.mean(m1["top1_curve"])))
    bad = os.path.join(work, "bad.log")
    with open(bad, "w") as f:
        f.write("CNN top1 curve: %s\nAverage Accuracy (CNN): %s\n" % ([v + 0.5 for v in m1["top1_curve"]], sm["A_exact"] + 0.5))
    assert eval_modes.check_against_log(sm, bad)["status"] == "MISMATCH"                 # lệch 0.5 > tol mặc định 0.1
    assert eval_modes.check_against_log(sm, os.path.join(work, "none.log"))["status"] == "NOT_CHECKED"
    assert chk["status"] == "OK_exact", chk["status"]
    near = os.path.join(work, "near.log")                                                # lệch 0.05: trong tol 0.1, ngoài tol 0.01
    with open(near, "w") as f:
        f.write("CNN top1 curve: %s\nAverage Accuracy (CNN): %s\n" % ([v + 0.05 for v in m1["top1_curve"]], sm["A_exact"] + 0.05))
    r = eval_modes.check_against_log(sm, near, tol=0.1)
    assert r["status"] == "OK_within_tol" and r["ok"] is True and 0.04 < r["max_abs_diff_curve"] < 0.06, r
    assert eval_modes.check_against_log(sm, near, tol=0.01)["status"] == "MISMATCH"
    # (2) chẩn đoán gate
    al = json.load(open(os.path.join(out, "routing", "alpha_stats.json")))
    gd = al["task2"]["gate_diag"]
    assert {"fallback_rate", "max_fid_mean", "max_fid_p10", "max_fid_p50", "max_fid_p90"} <= set(gd["overall"]), gd
    assert set(gd["per_true_task"]) == {"0", "1", "2"}, gd
    print("gate_diag task2 overall:", gd["overall"])
    # (4) thời gian từng công đoạn
    ri = json.load(open(os.path.join(cfg["save_dir"], "run_info.json")))
    assert len(ri["task_stage_seconds"]) == 3 and {"stage1_adapter", "stage2_identifier", "stats", "ca"} <= set(ri["task_stage_seconds"][1]), ri
    assert all(k in ri for k in ("gpu", "torch", "timm", "commit", "stage_seconds_total")), ri
    print("run_info:", {k: ri[k] for k in ("gpu", "torch", "timm", "commit", "stage_seconds_total")})
    # (5) compare_two_runs: cùng run -> mã 0; log bị sửa -> mã 1
    import shutil
    import subprocess
    cmp_py = os.path.join(HERE, "compare_two_runs.py")
    assert subprocess.run([sys.executable, cmp_py, cfg["save_dir"], cfg["save_dir"]]).returncode == 0
    dd = os.path.join(work, "run_tampered")
    shutil.copytree(cfg["save_dir"], dd, dirs_exist_ok=True)
    shutil.copy(bad, os.path.join(dd, "train.log"))
    assert subprocess.run([sys.executable, cmp_py, cfg["save_dir"], dd, "--no_weights"]).returncode == 1
    # (3) results_summary.md: đủ A1..A11 + A7b; run chỉ có A1 -> exp còn lại là '—'; nhiều seed -> mean ± std
    from summarize import build_summary, write_summary
    from qkd_modes import EXPS
    sp = write_summary(os.path.join(work, "results"), "fake")
    txt = open(sp, encoding="utf-8").read()
    assert all(f"| {e} |" in txt for e in EXPS) and len(EXPS) == 12 and "A7b" in EXPS, "thiếu exp trong bảng"
    partial = os.path.join(work, "results_partial")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(os.path.join(work, "results", "A", "fake", "A1"), os.path.join(partial, "A", "fake", "A1"))
    pt = build_summary(partial, "fake")
    assert "| A5 | oracle | True | 0 | —" in pt and "Chưa có kết quả: A2" in pt, pt
    ms_root = os.path.join(work, "results_ms")
    shutil.rmtree(ms_root, ignore_errors=True)
    shutil.copytree(os.path.join(work, "results", "A"), os.path.join(ms_root, "A"))
    for e in EXPS:
        shutil.copytree(os.path.join(ms_root, "A", "fake", e, "seed1993"), os.path.join(ms_root, "A", "fake", e, "seed1994"))
    mt = build_summary(ms_root, "fake")
    assert "±" in mt and "seed có kết quả: [1993, 1994]" in mt, mt
    print("summary rows OK; multi-seed OK")
    # (4) adapter_diversity (không train)
    import adapter_diversity
    dv = adapter_diversity.run(types.SimpleNamespace(run_dir=cfg["save_dir"], config=None, results_root=os.path.join(work, "results"),
                                                     seed=None, device="cpu", n_images=256, bs=8, workers=0))
    dvo = os.path.join(work, "results", "A", "fake", "adapter_diversity", "seed1993")
    for f in ("cka.npy", "cka.csv", "angle_deg.npy", "angle_deg.csv", "ratio.npy", "ratio.csv", "angle_deg_per_layer.npy", "summary.json", "summary.md"):
        assert os.path.exists(os.path.join(dvo, f)), f
    C, A_, R_ = (np.load(os.path.join(dvo, n + ".npy")) for n in ("cka", "angle_deg", "ratio"))
    assert C.shape == A_.shape == R_.shape == (3, 3)
    iu, il = np.triu_indices(3, 1), np.tril_indices(3)
    assert np.isfinite(C[iu]).all() and np.isnan(C[il]).all() and np.isnan(A_[il]).all()
    assert (C[iu] > 0).all() and (C[iu] <= 1 + 1e-6).all() and (R_[iu] >= 0).all() and (A_[iu] > 0).all() and (A_[iu] <= 90).all()
    assert dv["n_images_per_task_j"] == [15, 15, 15] and dv["T"] == 3, dv["n_images_per_task_j"]
    dv2 = adapter_diversity.run(types.SimpleNamespace(run_dir=cfg["save_dir"], config=None, results_root=os.path.join(work, "results_dv2"),
                                                      seed=None, device="cpu", n_images=256, bs=8, workers=0))
    assert dv2["cka"] == dv["cka"] and dv2["ratio"] == dv["ratio"], "adapter_diversity không tái lập (ảnh phải cố định)"
    # (1) số task suy ra từ config + notebook hợp lệ
    from runlog import expected_tasks, N_CLASSES
    assert expected_tasks(15, 5, 5) == 3
    got = {}
    for ds in ("cub", "cifar", "inr", "ina"):
        c0 = json.load(open(os.path.join(ROOT, "exps", ds, "qkd.json"), encoding="utf-8"))
        got[ds] = expected_tasks(N_CLASSES[ds], c0["init_cls"], c0["increment"])
    print("expected_tasks theo exps/*/qkd.json:", got)
    assert got == {"cub": 10, "cifar": 10, "inr": 10, "ina": 20}, got
    import ast
    nb = json.load(open(os.path.join(HERE, "notebooks", "qkd_groupA_generic.ipynb"), encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="qkd_smoke_"))
