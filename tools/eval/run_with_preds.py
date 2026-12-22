"""Chạy trainer.py như main.py, ghi thêm dự đoán từng ảnh test ở mọi giai đoạn. KHÔNG sửa mã của model.
Bọc Learner._eval_cnn ngay lúc chạy, chỉ trong tiến trình này, để lưu (y_pred top-1, y_true) khi chấm test_loader.

    python tools/eval/run_with_preds.py --config exps/vtab/quan_adapter.json --seed 1994 --out <kq> --tag quan_vtab_seed1994 [--expect 92.34]

Ghi <out>/<tag>.npz (y|t, pred|t) và <out>/<tag>.json (A_last, Ā, Forgetting tính lại từ dự đoán theo đúng trainer.py,
kèm các số trainer.py tự in trong log để đối chiếu).
"""
import argparse
import importlib
import json
import logging
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

TOL = 0.15


class Recorder(logging.Handler):
    """Bắt các dòng trainer.py ghi (top1 curve, Average Accuracy, Forgetting) để đối chiếu."""

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def wrap(model_name, rec):
    mod = importlib.import_module(f"models.{model_name}")
    L = mod.Learner
    orig = L._eval_cnn

    def _eval_cnn(self, loader):
        y_pred, y_true = orig(self, loader)
        if loader is getattr(self, "test_loader", None):
            yp = np.asarray(y_pred)
            rec[self._cur_task] = (np.asarray(y_true).astype(np.int64), (yp[:, 0] if yp.ndim == 2 else yp).astype(np.int64))
        return y_pred, y_true
    L._eval_cnn = _eval_cnn
    return orig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exp", default="task1/align-mote/anchor/20")
    ap.add_argument("--expect", type=float, default=None, help="A_last mốc (vd quan_adapter VTAB seed 1993 = 92.34)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jpath = os.path.join(a.out, f"{a.tag}.json")
    if os.path.exists(jpath):
        print(f"[run_with_preds] {a.tag} đã có, bỏ qua")
        return
    args = json.load(open(a.config, encoding="utf-8"))
    args.update(config=a.config, exp=a.exp, seed=[a.seed], save_dir=None)       # như main.py
    rec, R = {}, Recorder()
    wrap(args["model_name"], rec)
    basic = logging.basicConfig

    def basic_then_record(*k, **kw):                 # trainer.py gọi basicConfig: để nó cài handler như thường, rồi mới gắn bộ ghi
        basic(*k, **kw)
        if R not in logging.getLogger().handlers:
            logging.getLogger().addHandler(R)
    logging.basicConfig = basic_then_record
    from trainer import train
    train(args)
    T = len(rec)
    assert T > 0, "không bắt được dự đoán nào (test_loader?)"
    from qkd_modes import Metrics
    m = Metrics(args["init_cls"], args["increment"])
    for t in range(T):
        y, p = rec[t]
        m.add(p, y, 0 if t == 0 else args["init_cls"] + (t - 1) * args["increment"])
    s = m.summary()
    logged = {}
    for line in R.lines:
        if line.startswith("CNN top1 curve:"):
            logged["curve"] = [float(x) for x in line.split("[", 1)[1].rstrip("]").replace("np.float64(", "").replace(")", "").split(",")]
        elif line.startswith("Forgetting (CNN):"):
            logged["forgetting"] = float(line.split(":")[1])
    checks = []
    if "curve" in logged:
        checks.append({"name": "A_last tính lại so với log", "expected": logged["curve"][-1], "got": s["AB"], "ok": bool(abs(s["AB"] - logged["curve"][-1]) <= 0.01)})
        checks.append({"name": "Ā tính lại so với log", "expected": round(float(np.mean(logged["curve"])), 3), "got": s["A"], "ok": bool(abs(s["A"] - np.mean(logged["curve"])) <= 0.01)})
    if "forgetting" in logged:
        checks.append({"name": "Forgetting tính lại so với log", "expected": round(logged["forgetting"], 3), "got": s["forgetting"], "ok": bool(abs(s["forgetting"] - logged["forgetting"]) <= 0.01)})
    if a.expect is not None:
        checks.append({"name": "A_last so với mốc cũ", "expected": a.expect, "got": s["AB"], "ok": bool(abs(s["AB"] - a.expect) <= TOL)})
    for c in checks:
        print(f"[check] {a.tag} {c['name']}: cần {c['expected']}, được {c['got']} -> {'khớp' if c['ok'] else 'LỆCH'}")
    np.savez_compressed(os.path.join(a.out, f"{a.tag}.npz"), **{f"y|{t}": rec[t][0].astype(np.int16) for t in range(T)},
                        **{f"pred|{t}": rec[t][1].astype(np.int16) for t in range(T)})
    json.dump({"tag": a.tag, "config": a.config, "seed": a.seed, "model": args["model_name"], "dataset": args["dataset"],
               "A_last": s["AB"], "A_avg": s["A"], "forgetting": s["forgetting"], "curve": s["top1_curve"],
               "acc_matrix_task_by_stage": s["acc_matrix_group_by_stage"], "logged": logged, "checks": checks},
              open(jpath, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"[run_with_preds] {a.tag}: A_last {s['AB']} Ā {s['A']} F {s['forgetting']}")


if __name__ == "__main__":
    main()
