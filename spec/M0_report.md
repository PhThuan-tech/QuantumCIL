# M0 — Kết quả kiểm tra V1–V7 (đọc code, chưa chạy GPU)

Nguồn: `models/qkd.py`, `backbone/vit_qkd.py`, `backbone/qkd_identifier.py`, `trainer.py`, `exps/*/qkd.json`.
Trạng thái: ✅ đúng như spec giả định · ⚠️ đúng một phần / có hệ quả cho kế hoạch · ❌ sai giả định · ⏳ cần chạy trên Kaggle để chốt.

| ID | Kết luận | Chi tiết |
|---|---|---|
| **V1** | ❌ (có hệ quả cho A2/A4/A6) | Adapter/identifier của task t **phụ thuộc CA của các task trước**. `_train_adapter` tính `L_QKD` bằng logit lớp cũ `F.linear(f, head.weight[:lo])` ([models/qkd.py](../models/qkd.py)), mà các hàng `[:lo]` đã bị CA sửa ở cuối task t−1. Identifier cũng nhận gradient từ `L_QKD` (qua α) và `L_s`. Hệ quả: "đánh giá lại bằng head trước CA" trên adapter của lần chạy CA-bật **không bằng** một lần train với `use_ca=false`. Xem mục "Xử lý A2/A4/A6" bên dưới. |
| **V2** | ✅ | Điểm snapshot hợp lý: ngay trước `_classifier_align()` trong `_train()`. Stage 2 (identifier) không đụng head, nên hàng `[lo:hi]` lúc đó chính là head sau stage 1. Đã cài: `Learner._save_snapshot`. |
| **V3** | ⚠️ | Không có hàm `print_forget`. Forgetting nằm ở [trainer.py:123-132](../trainer.py): ma trận `np_acctable[nhóm_lớp, giai_đoạn]`, `forgetting = mean_{j<T-1}(max_s acc[j,s] − acc[j,T-1])`. Nhóm lớp theo `utils.toolkit.accuracy` (nhóm đầu = `init_cls`, các nhóm sau = `increment`). `tools/qkd_modes.py::Metrics` lặp lại đúng công thức này; định nghĩa được ghi vào `metrics.json`. |
| **V4** | ⏳ | `trainer._set_random` đặt seed + `cudnn.deterministic=True`, nhưng **không** bật `use_deterministic_algorithms`, và dùng bf16 autocast cho nhánh adapter cũ + SDPA. SESSION_NOTES ghi "cùng seed tái lập đúng bit" (Kaggle). Chưa tự kiểm tra lại: cần chạy CUB hai lần cùng seed, so `top1_curve`. |
| **V5** | ⚠️ (xem dưới) | Nguồn feature của gate **nhất quán** train/test khi `quantum_input_adapter=true`: stage 1, stage 2 và test đều dùng `f(x; A_1)`. Anchor sinh trong stage 2 (`QuantumTaskIdentifier._update_task_anchors`), cập nhật từng mẫu trong cả 10 epoch. Có 4 điểm đáng nghi, **chưa kiểm chứng**, ma trận nhầm lẫn của nhóm A sẽ cho biết điểm nào đúng. |
| **V6** | ✅ | `exps/ina/qkd.json`: `init_cls=10, increment=10` ⇒ **B0-Inc10, 20 task** (khớp paper). `exps/ina/quan_adapter.json` (code gốc của tác giả) là Inc20. Chốt: nhóm A dùng Inc10. |
| **V7** | ❌ (cần thêm code, mục 12 #6) | `finish_task()` luôn tạo `new_adapter()` mặc định (down=Kaiming, up=0). Chưa có tuỳ chọn khởi tạo từ adapter i. Dễ thêm: `cur_adapter.load_state_dict(adapters[i].state_dict())`. Thuộc nhóm B, chưa làm ở M1. |

## V5 — bốn điểm đáng nghi của gate (giả thuyết, chưa kiểm chứng)

1. **Dropout lúc dựng anchor.** `_train_identifier` gọi `net.train()` rồi `net.encode(x, net.adapters[0])`. `adapters` bị chuyển về train-mode, nên dropout 0.1 của A_1 **bật** khi tạo anchor (và dữ liệu dùng transform augment). Lúc test là eval-mode, không dropout. (Stage 1 có `net.adapters.eval()` riêng, stage 2 thì không.)
2. **Anchor cũ bị "lỗi thời".** Identifier dùng chung một bộ tham số (Linear 768→8 + RY/RZ). Anchor của task cũ là vector phức lưu cứng, nhưng tham số bị cập nhật tiếp ở mọi task sau: stage 1 (SGD, lr = `init_lr`, qua `L_s` và α) và stage 2 (Adam). Fidelity giữa mẫu test và anchor cũ khi đó tính bằng tham số mới, anchor tính bằng tham số cũ.
3. **Mã hoá chỉ giữ pha.** `QuantumFeatureEncoder` biến `proj(x)·π` thành `cos + i·sin`, nên mọi biên độ bằng nhau, thông tin nằm hết ở pha. Chưa rõ có làm fidelity kém phân biệt hay không.
4. **Luật dự phòng.** `route`: nếu fidelity lớn nhất < 0.5 thì gán **task mới nhất** (T−1), không phải task 0. Giả thuyết "gate luôn chọn task 0" (R-task0) vì vậy có thể sai về hướng: nếu routing ≈ 1/t thì cột bị dồn nhiều khả năng là cột T−1 hoặc phân tán. Ma trận nhầm lẫn sẽ phân biệt.

## Xử lý A2/A4/A6 do V1

Spec 4.1 định nghĩa "CA tắt" = head trước CA ghép lại, đánh giá trên adapter của lần train CA-bật. Cách này **đã cài** (A2, A4, A6): nó đo "head chưa căn chỉnh trên đúng các adapter đó".

Nó khác với "không có CA trong toàn bộ quá trình huấn luyện". Để có cả hai, thêm **một run train phụ** (không cần sửa code, config đã có công tắc):

```
python main.py --config exps/cub/qkd.json --seed 1993 --save_dir results/A/cub/train_noca/seed1993   # với "use_ca": false trong config
python tools/eval_modes.py --run_dir results/A/cub/train_noca/seed1993 --exps A1,A5 --results_root results_noca
```

Nếu A2 (eval-only) và A1 của run `use_ca=false` gần nhau thì V1 không ảnh hưởng kết luận; nếu khác nhiều thì báo cáo cả hai.

## A9 — cách cài đặt (spec chưa nói rõ phần head)

Dùng đặc trưng `f(x; A_1)` cho mọi task. Head: tại mỗi giai đoạn t ≥ 1, khởi tạo từ head sau CA của giai đoạn t, rồi chạy lại đúng thuật toán CA (`models.qkd.align_head`, 30 epoch) với thống kê (mean, cov) của mọi lớp đã thấy, tính trên `f(x; A_1)` từ dữ liệu train. Khác biệt với A7 (task0 + head CA gốc) chỉ là head được căn chỉnh theo A_1. Cần ghi chú khi báo cáo.

## Điểm ❓ đã chốt trong M0

- ImageNet-A: **B0-Inc10** (V6).
- Giữ nguyên ❓ về S5 và đặt tên D1–D5 (thuộc nhóm B/D, chưa cần ở M1).

## Chưa làm được trong phiên này

- Đo thời gian thực/task và hạn mức GPU trên Kaggle (cần phiên Kaggle).
- V4 (chạy lặp cùng seed).
- M2 (chạy nhóm A trên CUB): cần GPU, dataset và trọng số ViT.
