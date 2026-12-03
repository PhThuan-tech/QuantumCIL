# 🧪 EXPERIMENT SPEC — Quantum Relational Knowledge Management cho CIL

> Cấu trúc nhóm A–D. Chưa có code nào được viết. Mục 12 liệt kê các thay đổi code cần làm, mục 11 liệt kê các điểm cần kiểm tra trong repo trước khi chạy.
> Quy ước: 🔴 bắt buộc chốt trước khi chạy · 🟡 quan trọng · 🟢 vận hành · ❓ cần bạn xác nhận.

---

## 1. 🎯 Mục tiêu và câu hỏi nghiên cứu

| ID | Câu hỏi | Nhóm trả lời |
|---|---|---|
| **Q1** | Kết quả của QKD đến từ gate lượng tử, hay chủ yếu từ Classifier Alignment (CA) và việc có nhiều adapter? | A |
| **Q2** | Có độ đo quan hệ giữa các task (cổ điển hoặc lượng tử) dự đoán được adapter nguồn nào chuyển giao tốt nhất cho task đích không? | B |
| **Q3** | Phân bổ subspace có điều kiện theo quan hệ task có cải thiện Ā, A_B, forgetting so với không phân bổ hoặc phân bổ đều không? | C |
| **Q4** (chạy sau) | Biểu diễn lớp bằng trạng thái lượng tử có hơn prototype + covariance cổ điển không? | D |

**Bối cảnh:** log hiện có cho thấy routing accuracy của gate xấp xỉ 1/t trong khi accuracy cuối khớp paper. Giả thuyết cần kiểm chứng: CA là nguồn chính của kết quả, gate gần như không đóng góp. **Giả thuyết này chưa được kiểm chứng**, và nhóm A tồn tại để trả lời nó trước khi đầu tư vào B, C, D.

---

## 2. ⚙️ Setup chung

### 2.1 Codebase
- Chạy trên `QKD_original`, không dùng `QG_test`. Giữ nguyên hyperparameter của `exps/*/qkd.json` trừ khi thí nghiệm nói khác.

### 2.2 Dataset và setting 🔴
| Dataset | Setting | Số task | Ưu tiên | Ghi chú |
|---|---|---|---|---|
| CUB-200 | B0-Inc20 | 10 | 1 (rẻ nhất, chạy trước) | |
| CIFAR-100 | B0-Inc10 | 10 | 2 | |
| ImageNet-R | B0-Inc20 | 10 | 3 | |
| ImageNet-A | ❓ B0-Inc10 hoặc Inc20 | 20 hoặc 10 | 4 | Config tác giả là Inc20, dễ nhầm; chốt theo `exps/ina/qkd.json` rồi ghi vào manifest |

VTAB và Omni bỏ ra khỏi vòng này (ít task, ít thông tin cho B và C).

### 2.3 Seed 🔴
| Vòng | Seed | Chạy gì |
|---|---|---|
| Round 1 (sàng lọc) | 1993 | Mọi thí nghiệm |
| Round 2 (xác nhận) | 1994, 1995 | Chỉ các cấu hình qua được vòng 1 |
| Final | 1993, 1994, 1995 | Báo cáo mean ± std |

### 2.4 Chỉ số
| Chỉ số | Định nghĩa |
|---|---|
| Ā | Trung bình accuracy sau mỗi task (như paper) |
| A_B | Accuracy sau task cuối |
| Forgetting | Dùng đúng định nghĩa trong `print_forget` của code, để so được với số hiện có |
| Routing acc | Tỉ lệ mẫu test mà task được chọn đúng task thật |
| Ma trận nhầm lẫn routing | Task dự đoán × task thật, lưu sau mỗi task |
| α entropy / max α | Thống kê phân phối trọng số của gate |
| BWT | Chỉ báo cáo kèm chú thích: adapter cũ đóng băng nên BWT ≈ 0 theo thiết kế, ít thông tin |

### 2.5 Ngưỡng ý nghĩa 🟡
- δ = max(1.0 điểm, 2 × std giữa các seed). Với round 1 (một seed), tạm dùng δ = 1.0 điểm.
- Chênh lệch nhỏ hơn δ được coi là chưa kết luận.

---

## 3. 🔁 Nguyên tắc vận hành: train một lần, đánh giá nhiều chế độ

Mỗi (dataset, seed) chạy **một lần** pipeline huấn luyện đầy đủ, sau mỗi task lưu:
1. adapter của task đó,
2. identifier/gate (các tham số lượng tử và anchors),
3. head **trước khi chạy CA** (chỉ các hàng của lớp mới) và head **sau CA**,
4. thống kê CA (mean, covariance từng lớp).

Sau đó nhóm A chỉ chạy đánh giá lại với các chế độ routing và CA khác nhau. Điều này đúng nếu adapter được huấn luyện không phụ thuộc vào CA và vào hàng cũ của head (kiểm tra ở V1, mục 11). Nếu sai, nhóm A phải train riêng từng ô và kế hoạch tính toán phải tăng.

Không lưu backbone. Không lưu "best checkpoint" (vô nghĩa trong CIL). Thống kê CA nặng (covariance 768×768 mỗi lớp, cỡ vài trăm MB với 100–200 lớp): lưu dạng float16 hoặc chỉ giữ ở Kaggle working dir, không đưa vào output cuối.

---

## 4. 🅰️ NHÓM A — Gate có thực sự đóng góp không? (Q1)

### 4.1 Các chế độ đánh giá
**Routing:**
| Mã | Chế độ | Ý nghĩa |
|---|---|---|
| R-gate-select | Gate lượng tử, chọn cứng argmax | Cấu hình paper (`infer_mode=select`) |
| R-gate-fuse | Gate lượng tử, trộn mềm theo α | `infer_mode=fuse` |
| R-uniform | Trộn đều mọi adapter | **Định nghĩa của "Gate OFF"**, không có tín hiệu routing |
| R-oracle | Biết task thật, chọn cứng | Cận trên của routing |
| R-task0 | Luôn dùng adapter của task 0 | Kiểm tra giả thuyết "gate luôn chọn task 0" |
| R-cosine | Cosine giữa feature mẫu và prototype/anchor của từng task, chọn cứng | Router cổ điển đơn giản, đối chứng cho gate lượng tử |

**CA:** bật (head sau CA) hoặc tắt (head trước CA, ghép các hàng lớp mới từ từng task).

### 4.2 Ma trận thí nghiệm
| ID | Routing | CA | Mục đích |
|---|---|---|---|
| A1 | gate-select | on | Cấu hình paper, mốc tái lập |
| A2 | gate-select | off | Hiệu ứng của CA |
| A3 | uniform | on | Hiệu ứng của gate (khi CA bật) |
| A4 | uniform | off | Không gate, không CA |
| A5 | oracle | on | Cận trên routing |
| A6 | oracle | off | Cận trên routing, không CA |
| A7 | task0 | on | Kiểm tra "luôn chọn task 0" |
| A8 | cosine | on | Router cổ điển |
| A9 | **một adapter A1 cho mọi task, head từ CA** | on | Có cần adapter theo task không |
| A10 | Prototype classifier trên backbone đóng băng (SimpleCIL) | n/a | Mốc tham chiếu thấp |
| A11 | gate-fuse | on | Chế độ trộn mềm |

A9 cần pass trích feature riêng bằng adapter A1 cho mọi task, nhưng không cần train lại adapter.

### 4.3 Log bắt buộc
- Ma trận nhầm lẫn routing sau mỗi task (A1, A5, A8).
- Phân phối α: entropy trung bình, max α trung bình, theo từng task thật.
- Nếu routing acc ≈ 1/t, ma trận nhầm lẫn phân biệt hai trường hợp: dồn vào cột task 0 (gate luôn chọn task 0) hay phân tán đều (gate ngẫu nhiên). Hai trường hợp dẫn đến kết luận khác nhau về chất lượng gate.

---

## 5. 🅱️ NHÓM B — Độ đo quan hệ giữa các task có dự đoán được transfer không? (Q2)

Nhóm B có pipeline huấn luyện riêng (B0), **không phụ thuộc checkpoint của nhóm A**, để Account 2 chạy độc lập.

### 5.1 Định nghĩa Δ_{i→j} 🔴
- **Base run (B0):** train mọi adapter như bình thường (cùng seed, cùng cấu hình), lưu adapter A_i của từng task.
- **Transfer run:** với cặp (i, j), i < j, huấn luyện lại adapter của task j với **khởi tạo từ trọng số A_i** (thay vì khởi tạo mặc định), cùng dữ liệu task j, cùng số epoch, cùng seed và cùng lịch học.
- **Acc(A_j):** accuracy trong-task trên tập test của task j (phân loại giữa các lớp của task j, head của task j).
- **Δ_{i→j} = Acc(A_j khởi tạo từ A_i) − Acc(A_j khởi tạo mặc định).**

Δ > 0 nghĩa là A_i là điểm khởi đầu tốt cho task j.

### 5.2 Các bước

| Bước | Nội dung | Đầu ra |
|---|---|---|
| **B0** | Train base run, lưu adapter từng task | adapters, Acc(A_j) gốc |
| **B1** | **Đo noise floor:** huấn luyện lại adapter task j (khởi tạo mặc định) với ít nhất 3 seed khác nhau, cho một tập j đại diện | σ_noise của Acc(A_j) |
| **B2** | **Ground truth:** tính Δ_{i→j} cho mọi cặp i < j (45 cặp với 10 task) | ma trận Δ |
| **B3** | **Đánh giá các độ đo tương đồng** S(i, j) so với Δ | bảng chỉ số |

### 5.3 Các độ đo tương đồng S(i, j) 🟡
Tính **mà không dùng Δ**, chỉ dùng thông tin có sẵn khi học task j: adapter đóng băng A_i, và dữ liệu task j.

**Anchor inputs 🔴:** với cặp (i, j), anchors là một tập con cố định (ví dụ 256 ảnh) lấy từ **dữ liệu task j**. Không dùng dữ liệu task cũ (exemplar-free).

| Mã | Độ đo | Cách tính |
|---|---|---|
| S0a | Ngẫu nhiên | Đối chứng null |
| S0b | Gần nhau theo thời gian | −|i − j|, đối chứng null |
| S1 | Cosine giữa task embedding (SVD r=12) | Cổ điển |
| S2 | CKA giữa đầu ra adapter A_i và A_j trên anchors | Cổ điển |
| S3 | Góc chính (principal angles) giữa subspace của trọng số down-projection của A_i và A_j | Cổ điển |
| S4 | **Fidelity lượng tử** \|⟨ψ_i\|ψ_j⟩\|² giữa trạng thái task của identifier | Lượng tử |
| S5 | **Relational lượng tử:** \|⟨ψ_i\|U_ent\|ψ_j⟩\|², với U_ent là lớp CNOT cố định của mạch (không học) | Lượng tử, không tham số |

S5 được chọn tham số-free để không overfit với chỉ 45 cặp. ❓ Nếu bạn muốn "relational feature" khác (ví dụ vector kỳ vọng ⟨X/Y/Z⟩ rồi hồi quy), hãy định nghĩa rõ trước khi chạy; mô hình có tham số cần cross-validation theo task j.

### 5.4 Cách đánh giá B3 🟡
Chỉ có 45 cặp và các cặp cùng j không độc lập, nên **không** dùng một Pearson/AUROC gộp làm kết luận chính. Đánh giá theo từng task đích j (j = 2…T), đúng bài toán sử dụng thực tế (chọn nguồn tốt nhất cho task mới):

| Chỉ số | Định nghĩa |
|---|---|
| Top-1 hit | Nguồn xếp hạng cao nhất bởi S có trùng nguồn có Δ cao nhất không |
| Regret | Δ(nguồn tốt nhất thật) − Δ(nguồn được S chọn) |
| Spearman trong j | Tương quan hạng giữa S(·, j) và Δ(·, j) |
| Tổng hợp | Trung bình qua j; khoảng tin cậy bằng bootstrap theo j |

So với S0a (kỳ vọng top-1 hit = 1/(j−1)) và S0b. **Chỉ coi Δ có ý nghĩa nếu |Δ| lớn hơn noise floor σ_noise từ B1.** Cặp có |Δ| < 2σ_noise được đánh dấu "không phân biệt được" và không tính vào top-1 hit.

### 5.5 Chi phí 🟢
B2 cần 45 lần huấn luyện một task. Dựa trên log cũ (chạy trên GPU khác Kaggle, nên chỉ để ước lượng thứ tự): CUB ≈ 1,4 phút/task, ImageNet-R ≈ 4 phút/task, CIFAR ≈ 6 phút/task. Vì vậy chạy B trước trên **CUB**, sau đó ImageNet-R; CIFAR chỉ làm một tập con j. Cần đo lại thời gian thực tế trên GPU Kaggle trước khi chia lịch.

---

## 6. 🅲 NHÓM C — Phân bổ subspace có điều kiện (Q3)

### 6.1 Cơ chế 🔴
- **P_i:** cơ sở trực chuẩn hạng k của không gian hàng của ma trận down-projection của adapter i, **lưu ngay khi học xong task i**.
- **Loss tách subspace khi học task t:**  L_sep = Σ_{i<t} w_{it} · ‖P_iᵀ P_t‖²_F
- Chỉ tác động lên cặp (task cũ đóng băng, task đang học), không có (cũ, cũ).
- **w_{it} phụ thuộc cặp task, không phụ thuộc mẫu x.** Ý tưởng: task liên quan được phép chồng lấn (w nhỏ), task không liên quan cần trực giao (w lớn).

| ID | Trọng số w_{it} | Cần B? |
|---|---|---|
| C1 | w = 0 (không phạt, tương đương cấu hình QKD gốc của repo) | Không |
| C2 | w = 1 (phạt đều) | Không |
| C3 | w = 1 − S1_norm(i,t), cosine cổ điển | Không |
| C4 | w = 1 − S4_norm(i,t), fidelity lượng tử | Cần định nghĩa S4 (không cần kết quả B) |
| C5 | w = 1 − S*_norm(i,t), độ đo tốt nhất theo kết quả B | **Cần B xong** |

Hệ số λ_sep của L_sep: quét {0.1, 1.0} trên CUB trước, rồi cố định cho các dataset khác.

### 6.2 Chế độ đánh giá 🟡
Phải đánh giá cả `select` và `fuse` cho mỗi cấu hình. Nếu inference chỉ dùng `select`, không có nhiễu do trộn adapter nên lợi ích của việc tách subspace gần như không hiện ra. Kết luận chính của C đọc ở chế độ `fuse`; `select` là kiểm tra phụ.

Báo cáo thêm: độ chồng lấn subspace thực đo được giữa các cặp (để xác nhận L_sep có tác dụng) và Ā, A_B, forgetting.

### 6.3 Mỗi cấu hình C là một run huấn luyện riêng
Vì L_sep thay đổi adapter, không dùng lại checkpoint nhóm A. Phụ thuộc: C1 có thể lấy lại từ A1 nếu cùng seed và cùng code (kiểm tra bằng V4).

---

## 7. 🅳 NHÓM D — Biểu diễn lớp lượng tử (Q4, chạy sau)

Chỉ mô tả mức khung; ❓ cần thống nhất tên và định nghĩa D1–D5.

| Điều kiện để chạy D | Lý do |
|---|---|
| Hoàn thành A và có kết luận về vai trò của CA | Nếu CA là nguồn chính, class representation là hướng có cơ sở nhất |
| Có baseline cổ điển mạnh | Phải so với prototype + covariance kiểu RSIAT, không chỉ so với CA của QKD |

Thứ tự gợi ý: D1 = baseline cổ điển (prototype + covariance, classifier retrain) trước, các biến thể lượng tử (ma trận mật độ ρ_c, đo PGM, điểm lai cổ điển + lượng tử) sau, và mỗi biến thể lượng tử phải được so với D1 trên cùng seed. Tham số đếm: với 3 qubit, chi phí thực nằm ở thống kê cổ điển 768×768, không phải ở trạng thái lượng tử.

---

## 8. 🖥️ Phân chia tài khoản Kaggle

| Tài khoản | Nội dung | Thứ tự |
|---|---|---|
| **Account 1** | Nhóm A (train 1 lần/seed, đánh giá A1–A11) | CUB → CIFAR → ImageNet-R → ImageNet-A, seed 1993 |
| **Account 2** | Nhóm B (B0 → B1 → B2 → B3) | CUB → ImageNet-R → CIFAR (một phần) |
| **Account 3** | C1–C3 | CUB → CIFAR → ImageNet-R |
| Sau B | C4, C5 (Account 3 hoặc 2) | Khi B3 có kết quả |

🟢 Trước khi chia lịch, kiểm tra: giới hạn thời gian phiên, hạn mức giờ GPU hàng tuần, loại GPU thực tế, và đo thời gian một task trên GPU đó. Mọi ước lượng thời gian trong tài liệu này dựa trên log chạy trên GPU khác.

---

## 9. 📁 Cấu trúc output

```
results/
  <group>/<dataset>/<exp_id>/seed<S>/
    config.json          # cấu hình đầy đủ (kể cả chế độ routing, CA)
    run_info.json        # phiên bản thư viện, GPU, thời gian, commit
    metrics.json         # Ā, A_B, forgetting, BWT, theo task
    per_task_acc.csv     # accuracy sau từng task
    routing/             # ma trận nhầm lẫn theo task (npy), alpha_stats.json
    train.log
    checkpoints/         # chỉ adapter, identifier, head (trước/sau CA); không lưu backbone
manifest.json            # danh sách mọi run: id, nhóm, dataset, seed, trạng thái, đường dẫn
```

`manifest.json` mỗi run gồm: exp_id, nhóm, dataset, setting, seed, commit code, các cờ (routing mode, CA, λ_sep, w-rule), trạng thái, thời gian chạy. Một script tổng hợp (chỉ đặc tả ở đây) đọc manifest và sinh các bảng ở mục 10.

---

## 10. ⚖️ Bảng quyết định (có ngưỡng)

Ký hiệu: Ā(X) là Ā của thí nghiệm X; δ theo mục 2.5.

### 10.1 Quyết định cho Q1 (nhóm A)

| Quan sát | Diễn giải | Hành động |
|---|---|---|
| Ā(A1) − Ā(A2) ≥ δ **và** \|Ā(A1) − Ā(A3)\| < δ **và** Ā(A5) − Ā(A1) < δ | CA tạo ra kết quả; gate không đóng góp; routing không phải nút thắt | Gate lượng tử chưa được chứng minh. Ưu tiên D; B, C chỉ đáng làm nếu có lý do độc lập |
| Ā(A5) − Ā(A1) ≥ δ | Routing là nút thắt (oracle tốt hơn đáng kể) | Cải thiện routing có giá trị: B và C được ưu tiên |
| Ā(A1) − Ā(A3) ≥ δ **và** Ā(A1) − Ā(A7) ≥ δ | Gate mang tín hiệu thật so với đều và so với "luôn task 0" | Gate có giá trị; so tiếp với A8 (cosine) để xem phần "lượng tử" cụ thể có cần không |
| Ā(A8) ≥ Ā(A1) − δ | Router cổ điển đơn giản ngang gate lượng tử | Phần lượng tử của gate chưa có ưu thế |
| Ā(A9) ≥ Ā(A1) − δ | Không cần adapter theo task | Nhánh multi-adapter đáng nghi; xem lại toàn bộ hướng |
| Các điều kiện trên mâu thuẫn hoặc chênh lệch trong khoảng [δ/2, δ) | **Ô lẫn lộn** | Chạy thêm seed 1994, 1995 trước khi kết luận; không đổi hướng |

### 10.2 Quyết định cho Q2 (nhóm B)
- Một độ đo S "dùng được" nếu top-1 hit trung bình vượt rõ S0a và S0b, và regret trung bình nhỏ hơn σ_noise, **nhất quán trên ít nhất hai dataset**.
- Độ đo lượng tử (S4, S5) chỉ được coi là "thêm giá trị" nếu giảm regret so với độ đo cổ điển tốt nhất (S1–S3) vượt ngưỡng δ_reg ≈ σ_noise và nhất quán giữa các dataset. Nếu không, báo cáo kết quả âm một cách rõ ràng.
- Nếu mọi S đều không vượt S0a/S0b: Δ_{i→j} không dự đoán được bằng các độ đo này; nhóm C4/C5 không có cơ sở.

### 10.3 Quyết định cho Q3 (nhóm C)
- Chỉ báo cáo cải thiện nếu cấu hình điều kiện (C3/C4/C5) vượt C2 **và** C1 ít nhất δ ở chế độ `fuse`, trên ít nhất hai dataset, qua 3 seed.
- Nếu A cho thấy routing không quan trọng (oracle ≈ gate) và `select` là chế độ chính, kỳ vọng của C gần 0 ở `select`; điều này cần được ghi trước khi chạy để tránh diễn giải ngược.

---

## 11. 🔍 Kiểm tra trước khi chạy (đọc code, chưa viết code)

| ID | Kiểm tra | Nếu sai thì |
|---|---|---|
| V1 | Adapter/identifier được huấn luyện **không** phụ thuộc CA và hàng cũ của head (logit lớp cũ bị mask) | Nhóm A phải train riêng từng ô |
| V2 | Có thời điểm hợp lý để snapshot head **trước CA** ở mỗi task | Cần chèn lưu snapshot (mục 12) |
| V3 | Định nghĩa forgetting trong `print_forget` | Ghi lại định nghĩa chính xác vào manifest |
| V4 | Cùng seed cho kết quả lặp lại được (tính tất định) | B0 và tái dùng A1 làm C1 không còn hợp lệ; chấp nhận sai khác nhỏ |
| V5 | Nguồn feature của gate lúc train và lúc test (log cũ cho thấy train dùng A1, test không dùng adapter) và nơi anchors được sinh | Ghi rõ vào spec; có thể là nguyên nhân của routing ≈ 1/t |
| V6 | Config thực của ImageNet-A (Inc10 hay Inc20) | Chốt setting ở mục 2.2 |
| V7 | Khởi tạo adapter có thể ép từ trọng số cho trước (cho B2) | Cần thêm tùy chọn (mục 12) |

---

## 12. 🛠️ Phụ lục — Thay đổi code cần làm (liệt kê, chưa viết)

| # | Thay đổi | Phục vụ |
|---|---|---|
| 1 | Chế độ routing mới trong inference: uniform, oracle, task0, cosine | A |
| 2 | Cờ tắt CA ở lúc đánh giá (dùng head trước CA ghép lại) | A |
| 3 | Lưu snapshot head trước CA và thống kê CA mỗi task; lưu adapter, identifier mỗi task | A, B, C |
| 4 | Ghi log ma trận nhầm lẫn routing, thống kê α (entropy, max) | A |
| 5 | Pass trích feature bằng adapter A1 cho mọi task (cho A9) | A |
| 6 | Tùy chọn khởi tạo adapter task j từ trọng số adapter i | B |
| 7 | Hàm tính S1–S5 trên (adapter đóng băng A_i, dữ liệu task j) và lưu ma trận | B |
| 8 | Lưu P_i (cơ sở subspace) khi học xong task i; thêm L_sep có trọng số w_{it} và hệ số λ_sep | C |
| 9 | Ghi `metrics.json`, `manifest.json` theo mục 9 | Tất cả |
| 10 | Script tổng hợp bảng từ manifest | Tất cả |

---

## 13. 🗓️ Mốc thực hiện

| Mốc | Nội dung | Sản phẩm bàn giao |
|---|---|---|
| **M0** | Kiểm tra V1–V7; đo thời gian thực trên GPU Kaggle; chốt các điểm ❓ | Bản ghi kết quả kiểm tra; spec chốt |
| **M1** | Hoàn thành thay đổi code 1–5, 9 | Code chạy được nhóm A |
| **M2** | Nhóm A, CUB, seed 1993 (Account 1) | Bảng A1–A11 + ma trận nhầm lẫn; **quyết định Q1 sơ bộ** |
| **M3** | A trên CIFAR, ImageNet-R, ImageNet-A; B0–B2 trên CUB; C1–C3 trên CUB | Bảng nhóm A đầy đủ; ma trận Δ của CUB |
| **M4** | B3 trên CUB và ImageNet-R; C trên CIFAR | Bảng độ đo B; kết quả C sơ bộ |
| **M5** | C4, C5 (sau B3) | Kết quả C hoàn chỉnh |
| **M6** | Round 2 và final: seed 1994, 1995 cho cấu hình qua vòng 1 | Bảng mean ± std |
| **M7** | Nhóm D nếu điều kiện mục 7 thỏa | Kết quả D so với baseline cổ điển |

**Cổng quyết định:** sau M2, nếu bảng quyết định 10.1 rơi vào hàng "CA tạo ra kết quả; gate không đóng góp", dừng trước khi đầu tư M3 cho B và C và họp nhóm để đổi hướng.

---

## 14. 📦 Sản phẩm bàn giao cuối

1. Bảng nhóm A (A1–A11) mỗi dataset, kèm ma trận nhầm lẫn routing.
2. Ma trận Δ_{i→j}, noise floor, và bảng B3 (top-1 hit, regret, Spearman) cho mọi S.
3. Bảng nhóm C (C1–C5) ở cả `select` và `fuse`, kèm độ chồng lấn subspace đo được.
4. `manifest.json` và toàn bộ output theo mục 9.
5. Một trang kết luận: trả lời Q1–Q3 theo bảng quyết định, ghi rõ ô nào lẫn lộn.

---

## 15. ⚠️ Rủi ro đã biết

| Rủi ro | Giảm thiểu |
|---|---|
| CA là nguồn chính, gate không đóng góp | Nhóm A chạy đầu tiên, có cổng quyết định sau M2 |
| Δ_{i→j} nhỏ hơn nhiễu | B1 đo noise floor; cặp trong nhiễu bị loại khỏi top-1 hit |
| Chỉ 45 cặp | Đánh giá theo từng j, bootstrap theo j, không dùng một số gộp |
| Hạn mức GPU Kaggle | Đo thời gian thật ở M0; B làm CUB trước |
| Tái lập không tất định | V4; dùng nhiều seed ở round 2 |
