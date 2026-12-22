"""Nhánh C (P2): train A_1 với loss kéo covariance các lớp lại gần nhau, so với nhánh A trên cùng seed.

    python tools/ca/track_c.py --run_dir <run> --out results/TC

Ba nhánh đặc trưng, cùng head_pre cho các task sau:
  a1_old   adapter task đầu đã lưu (hệ hiện tại, đúng không gian f(x;A_1) của nhánh A): chứa mốc
  a1_ctrl  train lại A_1 với λ=0, cùng cách lấy mẫu cân bằng lớp (tách tác dụng của cách lấy mẫu)
  a1_cov   train lại A_1 với λ* chọn bằng 3-fold trên ảnh train của task đầu (không dùng test)
Phương án chính: a1_cov + co cố định 0.7 về cov chung (ca_full_shr0.7), so với cùng head đó trên a1_old: chỉ khác đặc trưng.
Trước 19/12 head chính là ca_rda_loo; đổi sau khi nhánh A không đạt, trước khi nhánh C có số. ca_rda_loo còn lại là đối chứng.
"""
import argparse

import numpy as np
import torch

import track_common as T
from models.closed_form import lda_head
from trainer import _set_random
from utils.data_manager import DummyDataset

LAMBDAS = (0.1, 0.3, 1.0, 3.0)
CV_FOLDS = 3
HEAD_C = "ca_full_shr0.7"


def train_a1(run, lam, keep=None, workers=4):
    """Train adapter task đầu bằng đúng Learner._train_adapter, bật công tắc cov_align_lambda=lam."""
    from models.qkd import Learner

    _set_random(run.seed)
    learner = Learner(dict(run.args, cov_align_lambda=float(lam), num_workers=workers))
    learner._cur_task, learner._known_classes, learner._total_classes = 0, 0, run.init
    ds = run.dm.get_dataset(np.arange(run.init), source="train", mode="train")
    if keep is not None:
        ds = DummyDataset(ds.images[keep], ds.labels[keep], ds.trsf, ds.use_path)
    learner.train_loader = learner._balanced_loader(ds)
    learner._train_adapter()
    learner._network.eval()
    return learner


def select_lambda(run, workers):
    """Độ chính xác giữ lại (LDA co 0.1) trên các lớp task đầu; bằng nhau thì lấy λ nhỏ hơn."""
    labels = np.asarray(run.dm.get_dataset(np.arange(run.init), source="train", mode="test").labels)
    rng = np.random.default_rng(run.seed)
    fold = np.empty(len(labels), dtype=int)
    for c in range(run.init):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        fold[idx] = np.arange(len(idx)) % CV_FOLDS
    acc = {}
    for lam in LAMBDAS:
        right = 0
        for k in range(CV_FOLDS):
            keep = np.nonzero(fold != k)[0]
            learner = train_a1(run, lam, keep, workers)
            F, y = T.extract(learner._network, run.dm.get_dataset(np.arange(run.init), source="train", mode="test"),
                             learner._network.cur_adapter, run.bs, run.workers, run.dev)
            tr = torch.as_tensor(keep, device=F.device)
            te = torch.as_tensor(np.nonzero(fold == k)[0], device=F.device)
            mean, cov, cnt = T.class_stats(F[tr], y[tr], run.init)
            head = torch.nn.Linear(F.shape[1], run.init).to(F.device)
            with torch.no_grad():
                lda_head(head, mean, cov, cnt, run.init, 0.1)
                right += int((head(F[te]).argmax(1) == y[te]).sum())
        acc[lam] = 100.0 * right / len(labels)
        T.say(f"[cv] λ={lam}: {acc[lam]:.2f}")
    best = max(LAMBDAS, key=lambda l: (acc[l], -l))
    return best, acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="results/TC")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args(argv)
    run = T.Run(a.run_dir, a.device, a.workers, a.bs)
    records, correct, notes = {}, {}, []
    base_W, base_b = run.pre_W.clone(), run.pre_b.clone()

    sp = T.a1_space(run, run.adapter(0))
    T.run_methods({"ca_full": (T.CA(sp, run), "info")}, "a1_old", "a1_old", sp, run, records, correct)
    known = T.A1_CA_FULL.get(run.ds, {}).get(run.seed)
    if known is not None:
        gap = records["a1_old:ca_full"]["A_last"] - known
        notes.append(f"CA-Full trên f(x;A_1) so với lần đo A_1-only: {gap:+.2f} điểm")
        if abs(gap) > T.LOG_TOL:
            T.stop(f"CA-Full f(x;A_1) lệch lần đo trước {gap:+.2f} điểm")
    _, nu = T.select_rda(sp, run)
    M = T.reference_methods(sp, run)
    M.pop("ca_full")
    M["ca_rda_loo"] = (T.rda_method(sp, run, nu), "info")
    T.run_methods(M, "a1_old", "a1_old", sp, run, records, correct)

    lam, acc = select_lambda(run, a.workers)
    notes.append(f"λ* = {lam} (3-fold trên train task đầu: " + ", ".join(f"{k}: {v:.2f}" for k, v in acc.items()) + ")")

    for space, l, role in (("a1_ctrl", 0.0, "ablation"), ("a1_cov", lam, "primary")):
        learner = train_a1(run, l, None, a.workers)
        run.pre_W, run.pre_b = base_W.clone(), base_b.clone()          # hàng task đầu lấy từ head vừa train cùng adapter
        run.pre_W[:run.init] = learner._network.head.weight[:run.init].detach()
        run.pre_b[:run.init] = learner._network.head.bias[:run.init].detach()
        sp = T.a1_space(run, learner._network.cur_adapter)
        _, nu = T.select_rda(sp, run)
        M = {HEAD_C: (T.CA(sp, run, shrink=0.7), role),
             "ca_rda_loo": (T.rda_method(sp, run, nu), "secondary" if space == "a1_cov" else "ablation"),
             "lda_shr0.1": (T.LDA(sp, run, 0.1), "info")}
        T.run_methods(M, space, "a1_old", sp, run, records, correct)
    pairs = [["a1_cov:ca_rda_loo", "a1_ctrl:ca_rda_loo"], ["a1_cov:ca_full_shr0.7", "a1_ctrl:ca_full_shr0.7"],
             ["a1_ctrl:ca_rda_loo", "a1_old:ca_rda_loo"]]
    T.save_result(a.out, "C", run, records, correct, {"notes": notes, "pairs": pairs, "lambda_cv": acc, "lambda": lam})


if __name__ == "__main__":
    main()
