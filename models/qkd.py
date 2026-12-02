# --------------------------------------------------------------------------
# QKD (CVPR'26) - learner HYBRID: pipeline + identifier của TÁC GIẢ  +  hàm loss của PAPER
#
#  Giữ nguyên theo code tác giả (models/quan_adapter.py):
#    - 2 giai đoạn / task: (1) train adapter  (2) train identifier lượng tử bằng loss phân cụm + tách anchor,
#      identifier dùng đặc trưng f(x; A_1), anchor tự học từ mẫu (không có SVD task-embedding)
#    - định tuyến lúc test = fidelity anchor lớn nhất (ngưỡng 0.5 -> task mới nhất)
#    - Classifier Alignment (Gaussian theo lớp, 30 epoch)
#  Thêm theo paper vào giai đoạn 1 của task t >= 2 (Eq. 12, 13, 15):
#    p_i   = fidelity cao nhất giữa trạng thái lượng tử của mẫu và các anchor của task cũ i
#    alpha = softmax(p / tau)                                  (Eq. 12, tau = 1)
#    L_QKD = sum_i alpha_i * KL( softmax(z_i) || softmax(z_new) )   (Eq. 13)   z_i: logit lớp cũ của adapter cũ i
#    L_s   = ||p||_1                                           (alpha = softmax thì ||alpha||_1 = 1 là hằng số)
#    L     = CE + lambda_kd * L_QKD + lambda_s * L_s           (Eq. 15)
#  Khác code gốc (đều có công tắc, mặc định = theo paper / sửa lỗi logic):
#    - quantum_input_adapter: đặc trưng identifier lúc test là f(x;A_1) (paper Table 5); code gốc dùng backbone trơn
#    - ca_stats_task_adapter: thống kê CA tính bằng adapter đã train của task; code gốc dùng adapter mới (= identity)
#    - adapter_relu: ReLU trong adapter bật (paper Eq. 1); đặt false để quay về adapter không ReLU của code gốc
# --------------------------------------------------------------------------
import logging
import os
import numpy as np
import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.base import BaseLearner
from backbone.vit_qkd import QKDViT, load_pretrained
from backbone.qkd_identifier import quantum_state, task_fidelity


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        g = args.get
        self.bs, self.lr, self.epochs = args["batch_size"], args["init_lr"], args["epochs"]
        self.wd = g("weight_decay") or 5e-4
        self.head_lr_mult = g("head_lr_mult", 0.1)
        self.lam_kd, self.lam_s, self.tau = g("lambda_kd", 1.0), g("lambda_s", 0.05), g("tau", 1.0)
        self.quantum_epochs = g("quantum_epochs", 10)
        self.q_input_adapter = g("quantum_input_adapter", True)
        self.ca_task_adapter = g("ca_stats_task_adapter", True)
        self.infer_mode = g("infer_mode", "select")             # select (như code gốc) | fuse (trộn theo alpha)
        self.use_ca, self.ca_lr, self.ca_epochs = g("use_ca", True), g("ca_lr", 0.005), g("crct_epochs", 30)
        self.ca_method = g("ca_storage_efficient_method", "covariance")
        self.workers = g("num_workers", min(8, os.cpu_count() or 4))
        self.init_cls, self.inc, self.amp = args["init_cls"], args["increment"], g("amp_old", True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        net = QKDViT(num_classes=args["nb_classes"], max_tasks=args["nb_tasks"], adapter_dim=g("ffn_num", 64),
                     adapter_scale=g("adapter_scale", 0.1), adapter_dropout=g("adapter_dropout", 0.1),
                     adapter_relu=g("adapter_relu", True),
                     n_qubits=g("n_qubits", 3), q_layers=g("quantum_layers", 3),
                     anchors_per_task=g("anchors_per_task", 5), ema_decay=g("ema_decay", 0.99))
        w = g("checkpoint_path") or os.environ.get("QKD_WEIGHTS")
        assert w and os.path.exists(w), "Thiếu trọng số ViT: đặt biến môi trường QKD_WEIGHTS hoặc 'checkpoint_path'"
        load_pretrained(net, w)
        self._network = net.to(self._device)
        self.cls_mean, self.cls_cov, self.cls2task = {}, {}, {}

    # ------------------------------------------------------------------ helpers
    def _amp(self):
        return torch.autocast(device_type=self._device.type, dtype=torch.bfloat16,
                              enabled=self.amp and self._device.type == "cuda")

    def _task_ids(self, y):
        return torch.where(y < self.init_cls, torch.zeros_like(y), 1 + (y - self.init_cls) // self.inc)

    def _identifier_params(self):
        """Tham số identifier có requires_grad (bỏ bản EMA)."""
        ident = self._network.quantum_identifier
        return [p for n, p in ident.named_parameters() if not n.startswith("ema_")]

    def after_task(self):
        self._known_classes = self._total_classes

    # ------------------------------------------------------------------ training
    def incremental_train(self, dm):
        self._cur_task += 1
        self._total_classes = self._known_classes + dm.get_task_size(self._cur_task)
        lo, hi = self._known_classes, self._total_classes
        logging.info(f"Learning on {lo}-{hi}")
        self.data_manager = dm
        train_ds = dm.get_dataset(np.arange(lo, hi), source="train", mode="train")
        test_ds = dm.get_dataset(np.arange(0, hi), source="test", mode="test")
        self.train_loader = DataLoader(train_ds, batch_size=self.bs, shuffle=True, num_workers=self.workers)
        self.test_loader = DataLoader(test_ds, batch_size=self.bs * 2, shuffle=False, num_workers=self.workers)
        self._train()

    def _train(self):
        logging.info(f"Stage 1: Training Adapter for Task {self._cur_task}")
        self._train_adapter()
        self._network.finish_task()                              # đóng băng A_t
        logging.info(f"Stage 2: Training Quantum Task Identifier for Task {self._cur_task}")
        self._train_identifier()
        self._collect_stats()
        if self.use_ca and self._cur_task > 0:
            self._classifier_align()

    # ---- giai đoạn 1: CE (+ L_QKD + L_s cho task >= 2)
    def _train_adapter(self):
        net, t, lo, hi = self._network, self._cur_task, self._known_classes, self._total_classes
        ident = net.quantum_identifier
        for p in net.parameters():
            p.requires_grad = False
        adapter_params = list(net.cur_adapter.parameters())
        head_params = list(net.head.parameters())
        groups = [{"params": adapter_params, "lr": self.lr}, {"params": head_params, "lr": self.lr * self.head_lr_mult}]
        if t > 0:                                                # cổng lượng tử được cập nhật cùng (paper Sec 4.3)
            groups.append({"params": self._identifier_params(), "lr": self.lr})
        for gr in groups:
            for p in gr["params"]:
                p.requires_grad = True
        opt = optim.SGD(groups, momentum=0.9, weight_decay=self.wd)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.args.get("min_lr", 0))
        W0, b0 = net.head.weight.detach()[:lo].clone(), net.head.bias.detach()[:lo].clone()

        bar = tqdm(range(self.epochs))
        for epoch in bar:
            net.train()
            net.adapters.eval()                                  # adapter cũ (nguồn KD): không dropout
            agg = dict(ce=0.0, kd=0.0, ls=0.0, n=0)
            for _, x, y in self.train_loader:
                x, y = x.to(self._device), y.to(self._device).long()
                f_new = net.encode(x, net.cur_adapter)
                ce = F.cross_entropy(F.linear(f_new, net.head.weight[lo:hi], net.head.bias[lo:hi]), y - lo)
                loss, kd, ls = ce, 0.0, 0.0

                if t > 0:
                    with torch.no_grad(), self._amp():
                        olds = [net.encode(x, ad).float() for ad in net.adapters]
                    h = olds[0]                                  # h = f_ViT(x; A_1)
                    p = task_fidelity(ident, quantum_state(ident, h))[:, :t]      # p_i  [B, t]
                    alpha = torch.softmax(p / self.tau, dim=-1)                   # Eq. 12
                    Wo, bo = net.head.weight[:lo].detach(), net.head.bias[:lo].detach()
                    logq = F.log_softmax(F.linear(f_new, Wo, bo), -1)
                    for i in range(t):                                            # Eq. 13
                        pi = F.softmax(F.linear(olds[i], Wo, bo), -1)
                        kl = (pi * (pi.clamp_min(1e-8).log() - logq)).sum(-1)
                        kd = kd + (alpha[:, i] * kl).mean()
                    ls = p.sum(-1).mean()
                    loss = ce + self.lam_kd * kd + self.lam_s * ls                # Eq. 15

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():                            # giữ nguyên hàng head của lớp cũ
                    net.head.weight[:lo] = W0
                    net.head.bias[:lo] = b0
                agg["ce"] += ce.item(); agg["n"] += 1
                for k, v in (("kd", kd), ("ls", ls)):
                    agg[k] += v.item() if torch.is_tensor(v) else v
            sched.step()
            n = max(agg["n"], 1)
            bar.set_description(f"Task {t} Ep {epoch + 1}/{self.epochs} => CE {agg['ce'] / n:.3f} "
                                f"KD {agg['kd'] / n:.3f} Ls {agg['ls'] / n:.3f}")
        logging.info(bar.desc)

    # ---- giai đoạn 2: identifier lượng tử (logic của tác giả: loss phân cụm + tách anchor)
    def _train_identifier(self):
        net, t = self._network, self._cur_task
        ident = net.quantum_identifier
        for p in net.parameters():
            p.requires_grad = False
        qparams = self._identifier_params()
        for p in qparams:
            p.requires_grad = True
        ident.set_task_id(t)
        opt = optim.Adam(qparams, lr=self.lr, weight_decay=self.wd)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.quantum_epochs, eta_min=self.args.get("min_lr", 0))
        bar = tqdm(range(self.quantum_epochs), desc="Training Quantum Identifier")
        for epoch in bar:
            net.train()
            ident.reset_epoch_counts(t)
            tot, nb = 0.0, 0
            for _, x, _y in self.train_loader:
                x = x.to(self._device)
                with torch.no_grad():
                    feats = net.encode(x, net.adapters[0])       # f(x; A_1)  (forward_train_quan của code gốc)
                qstates = ident(feats, task_id=t, mode="training")   # cập nhật anchor + trạng thái có gradient
                loss = self._compute_clustering_loss(qstates)
                opt.zero_grad()
                loss.backward()
                opt.step()
                ident.update_ema()
                tot += loss.item(); nb += 1
            sched.step()
            info = ident.get_task_info().get(f"task_{t}", {"active_anchors": 0, "total_samples": 0})
            bar.set_description(f"Quantum Epoch {epoch + 1}/{self.quantum_epochs} => Loss {tot / max(nb, 1):.3f}, "
                                f"Anchors {info['active_anchors']}, Samples {info['total_samples']}")
        logging.info(bar.desc)
        ident._init_ema_params()

    def _compute_clustering_loss(self, quantum_states):
        """Nguyên văn code gốc: phương sai trong batch + đa dạng + tách khỏi anchor task cũ."""
        quantum_probs = torch.abs(quantum_states) ** 2 if torch.is_complex(quantum_states) else quantum_states
        batch_mean = torch.mean(quantum_probs, dim=0)
        variance_loss = torch.mean(torch.norm(quantum_probs - batch_mean.unsqueeze(0), dim=-1))
        pairwise = torch.cdist(quantum_probs, quantum_probs, p=2)
        mask = torch.eye(quantum_probs.size(0), device=quantum_probs.device).bool()
        min_distance = torch.min(pairwise.masked_fill(mask, float("inf")))
        diversity_loss = torch.max(torch.tensor(0.1, device=quantum_probs.device) - min_distance,
                                   torch.tensor(0.0, device=quantum_probs.device))
        return variance_loss + 0.1 * diversity_loss + 0.5 * self._compute_anchor_separation_loss(quantum_states)

    def _compute_anchor_separation_loss(self, current_quantum_states):
        """Nguyên văn code gốc."""
        if self._cur_task == 0:
            return torch.tensor(0.0, device=current_quantum_states.device)
        ident = self._network.quantum_identifier
        sep = torch.tensor(0.0, device=current_quantum_states.device)
        cur = torch.abs(current_quantum_states) ** 2 if torch.is_complex(current_quantum_states) else current_quantum_states
        for old in range(self._cur_task):
            if not ident.task_active[old]:
                continue
            for a in range(ident.anchors_per_task):
                if ident.anchor_counts[old, a] > 0:
                    anchor = ident.task_anchors[old, a]
                    anchor = torch.abs(anchor) ** 2 if torch.is_complex(anchor) else anchor
                    sims = torch.cosine_similarity(cur, anchor.unsqueeze(0).expand(cur.size(0), -1), dim=1)
                    sep = sep + torch.mean(torch.clamp(sims, min=0.0))
        return sep

    # ---- thống kê lớp cho CA
    @torch.no_grad()
    def _collect_stats(self):
        net, t, lo, hi = self._network, self._cur_task, self._known_classes, self._total_classes
        net.eval()
        ds = self.data_manager.get_dataset(np.arange(lo, hi), source="train", mode="test")
        F_, Y_ = [], []
        adapter = net.adapters[t] if self.ca_task_adapter else None     # None = hành vi code gốc (adapter mới = identity)
        for _, x, y in DataLoader(ds, batch_size=self.bs * 2, shuffle=False, num_workers=self.workers):
            F_.append(net.encode(x.to(self._device), adapter).float()); Y_.append(y.to(self._device))
        F_, Y_ = torch.cat(F_), torch.cat(Y_)
        eye = torch.eye(F_.shape[1], device=F_.device) * 1e-3
        for c in range(lo, hi):
            fc = F_[Y_ == c]
            cov = torch.cov(fc.T) + eye
            self.cls_mean[c] = fc.mean(0)
            self.cls_cov[c] = cov if self.ca_method == "covariance" else cov.diag()
            self.cls2task[c] = t

    def _classifier_align(self):
        net, hi = self._network, self._total_classes
        for p in net.parameters():
            p.requires_grad = False
        head_params = list(net.head.parameters())
        for p in head_params:
            p.requires_grad = True
        opt = optim.SGD(head_params, lr=self.ca_lr, momentum=0.9, weight_decay=5e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.ca_epochs)
        n_per, D = self.bs * 5, net.dim
        tril = {}
        for c in range(hi):
            if self.ca_method == "covariance":
                try:
                    tril[c] = torch.linalg.cholesky(self.cls_cov[c])
                except Exception:
                    tril[c] = torch.diag(self.cls_cov[c].diag().clamp_min(1e-6).sqrt())
            else:
                tril[c] = self.cls_cov[c].clamp_min(1e-6).sqrt()
        for _ in tqdm(range(self.ca_epochs), desc="Classifier alignment"):
            X, Y = [], []
            for c in range(hi):
                z = torch.randn(n_per, D, device=self._device)
                X.append(self.cls_mean[c] + (z @ tril[c].t() if tril[c].dim() == 2 else z * tril[c]))
                Y.append(torch.full((n_per,), c, device=self._device, dtype=torch.long))
            X, Y = torch.cat(X), torch.cat(Y)
            perm = torch.randperm(X.shape[0], device=self._device)
            X, Y = X[perm], Y[perm]
            for i in range(X.shape[0] // n_per):
                xb, yb = X[i * n_per:(i + 1) * n_per], Y[i * n_per:(i + 1) * n_per]
                loss = F.cross_entropy(net.head(xb)[:, :hi], yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 5.0)
                opt.step()
            sched.step()

    # ------------------------------------------------------------------ evaluation
    def _eval_cnn(self, loader):
        net = self._network
        net.eval()
        y_pred, y_true, ok, tot = [], [], 0, 0
        with torch.no_grad():
            for _, x, y in loader:
                x = x.to(self._device)
                logits, sel = net.predict(x, self.infer_mode, self.tau, self.q_input_adapter)
                logits = logits[:, :self._total_classes].float()
                y_pred.append(torch.topk(logits, k=min(self.topk, logits.shape[1]), dim=1)[1].cpu().numpy())
                y_true.append(y.numpy())
                ok += (sel.cpu() == self._task_ids(y.long())).sum().item()
                tot += len(y)
        logging.info("Routing accuracy (task id): {:.2f}".format(100 * ok / tot))
        return np.concatenate(y_pred), np.concatenate(y_true)
