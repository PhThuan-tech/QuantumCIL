# tools/

Script phân tích chạy sau khi train (`main.py`). Hầu hết đọc snapshot trong `--run_dir` và không train lại adapter. Chạy từ gốc repo.

| thư mục / file | nội dung |
|---|---|
| `eval/` | `eval_modes.py` (đánh giá nhiều chế độ routing/CA từ snapshot; các script khác dùng lại hàm trích đặc trưng), `qkd_modes.py` (logic routing, chỉ số), `runlog.py` (đọc `train.log`), `summarize.py` |
| `ca/` | Nén bộ nhớ CA: `head_sweep.py` (quét biến thể head, fp16/int8), `plot_acc_mem.py`, `merge_datasets.py` (K1/K2/K3), `quant_report.py`, `mem_accounting.py`, `t2_gauss.py`, `t4_drift.py` |
| `quantum/` | Kiểm tra cổng định tuyến: `route_audit.py` (#1–#4), `route_rebuild.py` (dựng lại anchor) |
| `notebooks/` | Notebook Kaggle: `qkd_inr_ina_lowrank` (train + sweep INR/INA), `qkd_quant_fp16`, `qkd_t4_drift`, `qkd_route_audit` |
| `make_src_zip.py` | Đóng gói mã thành `qkd_src_<commit>.zip` cho Kaggle |

Ví dụ: `python tools/ca/head_sweep.py --run_dir results/A/cub/train/seed1993 --results_root results --grid full`

Zip mã nguồn đóng gói trước khi sắp xếp lại (đường dẫn `tools/<file>.py`) không dùng được với notebook hiện tại: build lại bằng `python tools/make_src_zip.py --force`.
