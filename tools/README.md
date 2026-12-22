# tools/

Script phân tích chạy sau khi train (`main.py`). Hầu hết đọc snapshot trong `--run_dir` và không train lại adapter. Chạy từ gốc repo.

| thư mục / file | nội dung |
|---|---|
| `eval/` | `eval_modes.py` (đánh giá nhiều chế độ routing/CA từ snapshot; các script khác dùng lại hàm trích đặc trưng), `qkd_modes.py` (logic routing, chỉ số), `runlog.py` (đọc `train.log`), `summarize.py`, `run_with_preds.py` (chạy `trainer.train` như `main.py` và lưu dự đoán từng ảnh mỗi giai đoạn, không sửa mã tác giả) |
| `ca/` | Nén bộ nhớ CA: `head_sweep.py` (quét biến thể head, fp16/int8), `plot_acc_mem.py`, `merge_datasets.py` (K1/K2/K3), `quant_report.py`, `mem_accounting.py`, `t2_gauss.py`, `t4_drift.py`, `a1_gauss.py` (train A_1 qua head dạng đóng trên tác vụ giả, 4 nhánh; kiểm thử: `smoke_test_a1_gauss.py`), `patch_probe.py` (patch token và nguồn khác để xếp lại top-5, góc pha của cổng, cặp lớp dễ nhầm), `error_rescoring.py` (khoảng dư với head co 0.7, từ chối, vị trí lỗi, chấm lại top-k), `a1_only.py` (thống kê lớp và test đều qua A_1, không định tuyến, so với pipeline), `ca_qda_lowrank.py` (CA và ghép QDA chung một bộ thống kê hạng thấp, FeCAM; kiểm thử: `smoke_test_ca_qda_lowrank.py`; notebook `qkd_ca_qda_lowrank.ipynb`), `a1_stagewise.py` (bảng chính β = 1 mọi giai đoạn, bản `head_pre`, đã thay; kiểm thử: `smoke_test_a1_stagewise.py`), `final_run.py` (lần chạy cuối: P / Pfull / J1 / head_pre, học lại hàng lớp mới, mọi giai đoạn, chi phí; kiểm thử: `smoke_test_final_run.py`; notebook `qkd_final_run_A.ipynb`) |
| `quantum/` | Kiểm tra cổng định tuyến: `route_audit.py` (#1–#4), `route_rebuild.py` (dựng lại anchor), `oracle_gain_location.py` (khoảng dư khi biết đúng task nằm ở nhóm ảnh nào). `feature_map_gate.py`: ánh xạ phi tuyến cổ điển có vượt CA đầy đủ không (cổng quyết định cho hướng quantum feature map) |
| `notebooks/` | Notebook Kaggle: `qkd_track_a`, `qkd_track_b`, `qkd_track_c` (`ca/track_{a,b,c}.py` + `ca/track_common.py`: mức co chọn bỏ-một-ảnh; head bậc hai cơ sở chung và Bures; loss kéo covariance khi train A_1; A và B chạy 4 dataset, C chạy CUB và IN-A), `qkd_feature_map_gate`, `qkd_a1_only`, `qkd_ca_rda` (`head_sweep.py --grid rda` + `rda_report.py`: co về covariance chung, mức co theo số ảnh mỗi lớp), `qkd_author_baseline` (mã tác giả, IN-A 20 task), `qkd_author_parallel` (mã tác giả, CIFAR/CUB/IN-R seed 1994-95, chạy song song), `qkd_ca_oas` (`head_sweep.py --grid oas` + `oas_report.py`: mức co covariance theo từng lớp bằng OAS). Các notebook cũ (`qkd_inr_ina_lowrank`, `qkd_quant_fp16`, `qkd_t4_drift`) đã xoá ở commit `8f17715`, bản cũ còn trong git `7e24662` |
| `make_src_zip.py` | Đóng gói mã thành `qkd_src_<commit>.zip` cho Kaggle |

Ví dụ: `python tools/ca/head_sweep.py --run_dir results/A/cub/train/seed1993 --results_root results --grid full`

Zip mã nguồn đóng gói trước khi sắp xếp lại (đường dẫn `tools/<file>.py`) không dùng được với notebook hiện tại: build lại bằng `python tools/make_src_zip.py --force`.
