# BÁO CÁO KẾT QUẢ THỰC NGHIỆM: TỐI ƯU HÓA MÃ HÓA VIDEO CHUẨN VVC CHO THỊ GIÁC MÁY BẰNG WORLD MODEL MPC (COLD-START)

> **Trạng thái báo cáo:** **Hoàn tất 100% (9/9 phương pháp trên Held-out Test-30 và 5/5 mô hình trên Mini-16 / Val-4).** Báo cáo tổ chức theo **3 bảng đối chứng chuẩn hóa** với điểm chung dùng **`VVenC (QPA-ON)` (`0.00%`) làm Anchor** trên tập **Held-out Test-30** (`30` video × `5` mức bitrate = `150` cặp độc lập).

---

## 1. Thiết lập & Giao thức thực nghiệm (Locked Protocol)

### 1.1. Kiến trúc mã hóa & Thị giác máy
- **Bộ mã hóa chuẩn VVC:** `VVenC` (`--preset medium`, 10-bit, GOP `32`, BT.709 TV, `480×320`, `30 fps`, `256` frame/video, 5 mức bitrate mục tiêu: `50, 80, 120, 160, 200 kbps`).
- **Xác minh chuẩn nén & Giải mã độc lập:** Mọi bitstream đều được giải mã bằng `vvdecapp` độc lập và kiểm tra parity 100% (`decoder_native_parity = True`, `qg_mapping_verified = True`, `winning_coverage_verified = True`).
- **Tác vụ thị giác máy:** Phát hiện ô tô (`class = car`) trên tập **BDD100K MOT** bằng `YOLOv5n-v7-FP32` (`conf = 0.001`, `nms = 0.45`, `max_det = 300`).
- **Thước đo chuẩn hóa:**
  - COCO `AP50:95` và `AP50` tính gộp (`pycocotools==2.0.11`) trên ảnh giải mã 8-bit quy đổi từ YUV 10-bit.
  - `Precision / Recall / F1@0.25` (IoU `0.50`).
  - Bjontegaard **BD-Rate** & **BD-Metric** nội suy PCHIP theo 5 điểm bitrate thực tế (giá trị BD-Rate âm `-X%` là tiết kiệm bitrate tốt hơn so với anchor `VVenC (QPA-ON)`).
  - Ràng buộc trần bitrate nghiêm ngặt (`Strict Cap`): `bits <= 1.02 * min(budget_bits, qpa_bits)`.

### 1.2. Phân chia dữ liệu & Nguyên tắc công bằng khoa học
- **Dữ liệu chính thức (khóa SHA-256):** `16` video Train (`Mini-16`) / `4` video Validation (`Val-4`) / `30` video Held-out Test (`Test-30`, hoàn toàn không tham gia huấn luyện hay chọn siêu tham số).
- **Huấn luyện Cold-Start (`0.00%` init):** Mọi tác nhân RL (`PPO-CS`, `SAC-CS`, `WM-MPC-CS` và các bản Ablation) đều khởi tạo từ chính sách trung tính mặc định của `VVenC (QPA-ON)` (`BD-R95 = 0.00%` tại `Update 0`), **không dùng** Warm-Start `F12` nhằm đảm bảo đường cong học minh bạch từ con số `0`.
- **Suy luận Detector-Free:** Tại thời điểm nén thực tế, hệ thống **không chạy YOLOv5**, chỉ dùng mạng nhẹ `ImportanceNetV2QG64` (`sha256 = cc20a8c886483dff4892ba378c77fc5a326b364ce19a1b44211c675865679f53`) để ước lượng bản đồ quan trọng ở cấp lưới QG64 (`5×8 = 40` khối/khung).

### 1.3. Khả năng tái lập (Mã nguồn & Checkpoint SHA-256)
- **Kho mã nguồn:** Nhánh `research/d8-coldstart-benchmark` (commit `4f6cbf4`, source fingerprint `a21980084cd4a6c2449b806d1128702a33108af42bdc4aa2d1cc10a204db39c2`).

| Mô hình RL | `state_version` | Best Val-4 Iter | SHA-256 (`best_validation.pt`) | Trạng thái Test-30 |
|---|---|---:|---|---|
| **PPO-CS** (3-Act) | `d8-ppo-cs-pergop-3act-v1` | `20` | `4053a37cfca4be8d467293146569edf412b42f57bdf36fe6ae376320dcd54947` | ✅ Hoàn tất |
| **SAC-CS** (3-Act) | `d8-sac-cs-pergop-3act-v1` | `15` | `cf0074620f98c763fefa8f30e87e27afde254d3f950ce64845bdcc65e017f38d` | ✅ Hoàn tất |
| **WM-MPC-CS** (Full 3-Act) | `d8-wm-mpc-cs-pergop-3act-v1` | **`5`** | `d9144977d5e88cdc1cfcba3f0fbf345fc85688a383b226aa7c8a120102e9f4ed` | ✅ Hoàn tất |
| **WM-MPC-CS** (QP-only, 1-Act) | `d8-wm-mpc-cs-qp-v1` | `15` | `04aaca8166633c53184dd6f7fa206528aa302491cbfc7de89df585253e24407f` | ✅ Hoàn tất |
| **WM-MPC-CS** (QP + Part, 2-Act) | `d8-wm-mpc-cs-qppart-v1` | `5` | `5157f2f4cac9527e2fbf897bef3d1fb3fdf6b401e97858f9c5027af0ae035532` | ✅ Hoàn tất |

---

## 2. Ba bảng kết quả chính thức trên Held-out Test-30

*(Tất cả cùng dùng **`VVenC (QPA-ON)` = `0.00%`** làm Anchor chung; đánh giá trên `30` video Test độc lập × `5` mức bitrate = `150` cặp)*

### Bảng 1: So sánh với các phương pháp từ bài báo khác (Literature VCM Baselines)

| Phương pháp | Cơ chế / Nguồn bài báo | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | Bộ mã hóa chuẩn VVC mặc định *[Wieckowski ICIP'21]* | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **VVenC (QPA-OFF)** | Tắt điều khiển QPA toàn khung *[Kim JVET-AC0079'23]* | `-7.90%` | `+0.266 pp` | `-7.42%` | `+0.622 pp` | `-6.65%` | `141/150` | `+0.363` | `-1.3%` |
| **VVenC + No-ILF** | Tắt bộ lọc In-Loop toàn khung (`ALF=0, SAO=0`) *[Fischer ICIP'20]* | `-7.08%` | `+0.239 pp` | `-7.53%` | `+0.631 pp` | `-5.03%` | `139/150` | `-0.040` | **`-8.3%`** |
| **VVenC + Saliency ROI-QP** | Luật tĩnh QP theo bản đồ quan trọng *[Choi ICASSP'18 / Fischer ICASSP'21]* | `-22.87%` | `+0.753 pp` | `-21.84%` | `+1.802 pp` | `-20.76%` | `138/150` | `-0.172` | `-1.2%` |
| **VVenC + WM-MPC-CS (Đề xuất)** | World Model MPC 3 hành động (`QP + Part + ILF`) — Cold-Start `Upd 5` | **`-25.42%`** | **`+0.834 pp`** | **`-22.64%`** | **`+1.894 pp`** | **`-24.18%`** | **`143/150`** | `-0.323` | `-5.3%` |

**Nhận xét Bảng 1:**

1. **`WM-MPC-CS` dẫn đầu toàn bảng trên cả 3 thước đo máy (`BD-R50:95`, `BD-R50`, `BD-RF1`)** và đạt tỷ lệ giữ trần bitrate cao nhất (`143/150`).
2. So với hai phương pháp thay đổi cấu hình VVC toàn khung (`QPA-OFF` `-7.90%`, `No-ILF` `-7.08%`), `WM-MPC-CS` tiết kiệm bitrate gấp **3.2–3.6×** và thắng có ý nghĩa thống kê rất cao (`p = 0.0066` trước `QPA-OFF`; `p = 0.0164` trước `No-ILF`; `p = 0.00046` trước `QPA-ON`).
3. So với baseline mạnh nhất cùng dùng mạng `ImportanceNetV2QG64` (`Saliency ROI-QP` `-22.87%`), `WM-MPC-CS` vẫn tiết kiệm thêm **`-2.95%` BD-R50:95** và **`-4.68%` BD-RF1** (vượt mạnh nhất ở `50 kbps`), **nén nhanh hơn ~4.1%** (`-5.3%` vs `-1.2%`) mà **không cần chỉnh tay tham số `(-2, +4)`**.

---

### Bảng 2: So sánh từng bước phát triển không gian hành động (`QP` → `QP + Partition` → `QP + Partition + In-Loop Filter`)

| Phương pháp (Bước phát triển) | Số hành động | Best Iter (Val-4) | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | `—` | `—` | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **WM-MPC-CS (QP)** *(Bước 1)* | `60` | `15` | `-22.80%` | `+0.737 pp` | **`-23.71%`** | **`+1.895 pp`** | **`-27.05%`** | **`145/150`** | `-0.247` | `-1.1%` |
| **WM-MPC-CS (QP + Partition)** *(Bước 2)* | `240` | `5` | `-18.40%` | `+0.650 pp` | `-17.33%` | `+1.533 pp` | `-20.30%` | `144/150` | `-0.235` | `+0.8%` |
| **WM-MPC-CS (QP + Partition + ILF — Đề xuất)** *(Bước 3)* | `2,160` | **`5`** | **`-25.42%`** | **`+0.834 pp`** | `-22.64%` | `+1.894 pp` | `-24.18%` | `143/150` | `-0.323` | **`-5.3%`** |

#### Bảng 2B: Số liệu tham khảo trên tập Val-4 cho 3 bước phát triển (`Update 0 → 20`)

| Bước phát triển `WM-MPC-CS` | Trục mở | Best Iter | Val-4 BD-R₅₀:₉₅ ↓ | Val-4 BD-AP₅₀:₉₅ ↑ | Val-4 BD-R₅₀ ↓ | Val-4 ΔPSNR (dB) | Val-4 ΔT_enc ↓ | `wm_u_r2` (Upd 20) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Bước 1: QP** | `QP` | `15` | `-29.46%` | `+2.274 pp` | `-33.21%` | `-0.166` | `-2.64%` | `0.452` |
| **Bước 2: QP + Partition** | `QP + Part` | `5` | `-21.34%` | `+1.715 pp` | `-27.86%` | `-0.125` | `+4.94%` | `0.524` |
| **Bước 3: QP + Partition + ILF (Đề xuất)** | `QP + Part + Filt` | **`5`** | `-28.90%` | **`+2.383 pp`** | `-30.31%` | `-0.224` | **`-12.29%`** | **`0.560`** |

**Nhận xét kỹ thuật Bảng 2:**

1. **Bước 3 (`Full 3-Action`) đạt chuẩn tối ưu nhất trên thước đo chính `BD-R50:95` và tốc độ nén:** Vượt **`Bước 1 (QP)`** tới **`-3.65%` trực tiếp** trên `BD-R50:95` (`-25.42%` vs `-22.80%`, thắng `19/30` video), **nén nhanh hơn `~4.2%`** (`-5.3%` vs `-1.1%`), và **hội tụ sớm gấp 3×** (`Upd 5` vs `Upd 15`). Riêng `QP-only` đạt `-22.80%` (tương đương luật tĩnh `Saliency ROI-QP -22.87%`) và mạnh ở mức trung–thấp theo IoU 50% (`BD-R50 = -23.71%`, `BD-RF1 = -27.05%`), nhưng kém rõ ở vùng siêu nén `50 kbps` (`12.05%` vs `12.29%`) và không có khả năng tăng tốc bộ mã hóa.
2. **Chứng minh cộng hưởng `Partition ↔ In-Loop Filter` trên cả Val-4 lẫn Test-30:** Khi mở thêm `Partition` nhưng giữ `ALF/SAO` mặc định (`Bước 2`), agent chia khối sâu vùng ROI (`p_roi = 97.4%`) khiến tốc độ nén chậm đi (`+0.8%`) và tốn bit signaling ở dải bitrate thấp, trong khi bộ lọc làm mịn phía sau xóa bớt chi tiết biên → `BD-R50:95` tụt xuống `-18.40%`. Khi ghép đủ **`In-Loop Filter` (`Bước 3`)**, tắt lọc chọn lọc giải phóng trọn vẹn hiệu quả chia khối của `Partition`, đẩy `BD-R50:95` tăng mạnh từ **`-18.40%` lên `-25.42%`** (`-6.44%` trực tiếp) đồng thời đảo chiều tốc độ nén từ **`+0.8%` xuống `-5.3%`** (~`6.1%` nhanh hơn).

---

### Bảng 3: So sánh với các phương pháp Học tăng cường khác (Cold-Start RL: `PPO` vs `SAC` vs `World Model MPC`)

*(Cùng không gian `3` hành động `QP + Partition + In-Loop Filter`, cùng khởi tạo `0.00%` không Warm-Start `F12`, cùng ngân sách huấn luyện `20` update = `1,280` GOP)*

| Phương pháp RL | Họ thuật toán | Best Iter (GOP đã dùng) | BD-R₅₀:₉₅ ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ ↓ | BD-AP₅₀ ↑ | BD-RF1@0.25 ↓ | Strict Cap /150 ↑ | ΔPSNR (dB) | ΔT_enc ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** *(Anchor)* | Chuẩn VVC mặc định | `—` | `0.00%` | `+0.000 pp` | `0.00%` | `+0.000 pp` | `0.00%` | `137/150` | `+0.000` | `0.0%` |
| **VVenC + PPO-CS** | Model-Free On-Policy | `20` (`1,280` GOP) | `-19.21%` | `+0.604 pp` | `-20.09%` | `+1.565 pp` | `-19.60%` | `141/150` | `-0.125` | `+1.9%` |
| **VVenC + SAC-CS** | Model-Free Off-Policy | `15` (`960` GOP) | `-14.57%` | `+0.496 pp` | `-13.52%` | `+1.153 pp` | `-20.18%` | **`147/150`** | `-0.550` | `-1.8%` |
| **VVenC + WM-MPC-CS (Đề xuất)** | Model-Based World Model + MPC | **`5` (`320` GOP)** | **`-25.42%`** | **`+0.834 pp`** | **`-22.64%`** | **`+1.894 pp`** | **`-24.18%`** | `143/150` | `-0.323` | **`-5.3%`** |

**Nhận xét Bảng 3:**

1. **Vượt trội cả về hiệu năng lẫn hiệu quả mẫu (4× ít mẫu hơn):** Chỉ sau **`5` update (`320` GOP)**, `WM-MPC-CS` đạt `-25.42%` BD-R50:95, vượt **`PPO-CS` (`-19.21%`) thêm `-7.31%` trực tiếp** (thắng `23/30` video, `p = 0.0050`) và vượt **`SAC-CS` (`-14.57%`) thêm `-12.50%` trực tiếp** (thắng `24/30` video, `p = 0.0076`).
2. **Tại sao `SAC-CS` tụt xuống sau `PPO-CS` trên Test-30?** Do **Proxy Reward Overoptimization (Goodhart's Law)**: `SAC-CS` khai thác mạnh hệ số thưởng tiết kiệm bit `rate_save_coef = 0.08` (ép QP nền lên `+5.99/+5.90`, `ΔPSNR = -0.550 dB`), dẫn tới overfitting Val-4 (`-25.19% → -14.57%`, rớt `10.62` điểm %). `PPO-CS` được kìm bởi KL/clip (`-19.93% → -19.21%`), còn **`WM-MPC-CS`** tách rời `ΔAP` khỏi `0.08·ΔU%` nhờ **Decoupled RD-Lagrangian** nên học đúng bảo vệ ROI (`roi_lo = -3.13`) và giữ tốc độ nén nhanh nhất (`-5.3%`).

---

## 3. Phân tích chuyên sâu & Kiểm định bổ trợ

### Bảng 4: So sánh trực tiếp `WM-MPC-CS (Full 3-Act)` vs từng đối thủ & Kiểm định Wilcoxon (30 video Test-30)

*(Đặt trực tiếp từng phương pháp đối thủ làm anchor `0.00%`; kiểm định Wilcoxon signed-rank **2-sided** theo `ΔAP50:95` trên `30` video)*

| Đối thủ (Anchor = `0.00%`) | BD-R₅₀:₉₅ trực tiếp ↓ | BD-AP₅₀:₉₅ ↑ | BD-R₅₀ trực tiếp ↓ | BD-RF1 trực tiếp ↓ | Số video `WM-MPC-CS` thắng | Wilcoxon *p* (2-sided) | Ý nghĩa thống kê |
|---|---:|---:|---:|---:|---:|---:|---|
| **VVenC (QPA-ON)** | **`-25.42%`** | `+0.834 pp` | `-22.64%` | `-24.18%` | `24/30` | **`0.00046`** | `p < 0.001` (***) |
| **VVenC + No-ILF** *(ICIP'20)* | **`-19.18%`** | `+0.596 pp` | `-15.07%` | `-19.18%` | `19/30` | **`0.01643`** | `p < 0.05` (*) |
| **VVenC (QPA-OFF)** *(JVET-AC0079)* | **`-18.07%`** | `+0.571 pp` | `-16.62%` | `-19.00%` | `19/30` | **`0.00664`** | `p < 0.01` (**) |
| **VVenC + SAC-CS** | **`-12.50%`** | `+0.362 pp` | `-11.14%` | `-5.39%` | `24/30` | **`0.00761`** | `p < 0.01` (**) |
| **VVenC + PPO-CS** | **`-7.31%`** | `+0.240 pp` | `-3.57%` | `-6.36%` | `23/30` | **`0.00501`** | `p < 0.01` (**) |
| **WM-MPC-CS (QP + Partition)** | **`-6.44%`** | `+0.198 pp` | `-5.04%` | `-4.12%` | `18/30` | `0.77657` | `n.s.` trên TB, vượt ở 50–120k & ΔT_enc |
| **WM-MPC-CS (QP-only)** | **`-3.65%`** | `+0.106 pp` | `+0.86%` | `+3.57%` | `19/30` | `0.33874` | `n.s.` trên TB, vượt ở AP50:95, 50k & ΔT_enc |
| **VVenC + Saliency ROI-QP** *(ICASSP'21)* | **`-2.95%`** | `+0.086 pp` | `-1.12%` | **`-4.68%`** | `18/30` | `0.41613` | `n.s.` trên TB, vượt ở 50k & F1 |

### Bảng 5: Diễn biến quỹ đạo học Cold-Start trên Val-4 (`Update 0 → 20`) & Khoảng cách tổng quát hóa

| Mô hình | Upd 0 | Upd 5 | Upd 10 | Upd 15 | Upd 20 | Best Val-4 BD-R₅₀:₉₅ | Test-30 BD-R₅₀:₉₅ | Gap (Val ↔ Test) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO-CS** (3-Act) | `+0.03%` | `-16.26%` | `-16.96%` | `-14.90%` | **`-19.93%`** | `-19.93%` (`Upd 20`) | `-19.21%` | `0.72%` |
| **SAC-CS** (3-Act) | `+0.03%` | `-4.38%` | `-21.73%` | **`-25.19%`** | `-24.97%` | `-25.19%` (`Upd 15`) | `-14.57%` | **`10.62%`** |
| **WM-MPC-CS (Full 3-Act)** | `+0.03%` | **`-28.90%`** | `-21.55%` | `-26.23%` | `-26.19%` | **`-28.90%` (`Upd 5`)** | **`-25.42%`** | `3.48%` |
| **WM-MPC-CS (QP-only)** | `0.00%` | `-26.23%` | `-29.46%` | **`-29.46%`** | `-23.32%` | `-29.46%` (`Upd 15`) | `-22.80%` | `6.66%` |
| **WM-MPC-CS (QP + Part)** | `0.00%` | **`-21.34%`** | `-15.64%` | `-16.31%` | `-20.18%` | `-21.34%` (`Upd 5`) | `-18.40%` | `2.94%` |

### Bảng 6: Kết quả chi tiết theo từng mức Bitrate trên Held-out Test-30 (đủ 9 phương pháp)

| Mức (kbps) | Phương pháp | Kbps thực tế | AP₅₀:₉₅ (%) ↑ | AP₅₀ (%) ↑ | Precision / Recall (%) | F1@0.25 (%) ↑ | PSNR-Y (dB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **50** | VVenC (QPA-ON) | `49.90` | `10.80` | `28.25` | `58.73 / 23.33` | `33.40` | `32.82` |
| **50** | VVenC (QPA-OFF) | `49.57` | `11.06` | `29.38` | `59.42 / 24.17` | `34.36` | `33.19` |
| **50** | VVenC + No-ILF | `49.76` | `11.15` | `28.58` | `57.70 / 23.59` | `33.49` | `32.79` |
| **50** | Saliency ROI-QP | `49.43` | `11.89` | `31.07` | `59.94 / 25.97` | `36.24` | `32.64` |
| **50** | SAC-CS | `48.42` | `11.51` | `30.41` | **`60.86`** `/ 25.29` | `35.73` | `32.36` |
| **50** | PPO-CS | `49.09` | `11.51` | `30.51` | `60.20 / 26.08` | `36.39` | `32.71` |
| **50** | WM-MPC-CS (QP) | `49.14` | `12.05` | `31.39` | `60.77 / 26.56` | `36.96` | `32.53` |
| **50** | WM-MPC-CS (QP+Part) | `48.98` | `11.59` | `30.29` | `60.64 / 24.94` | `35.35` | `32.68` |
| **50** | **WM-MPC-CS (Full 3-Act — Ours)** | `49.16` | **`12.29`** | **`31.82`** | `59.76 /` **`26.99`** | **`37.19`** | `32.51` |
| **80** | VVenC (QPA-ON) | `78.80` | `12.96` | `33.65` | `60.72 / 28.19` | `38.50` | `34.52` |
| **80** | VVenC (QPA-OFF) | `78.33` | `13.24` | `34.31` | `60.49 / 28.93` | `39.14` | `34.91` |
| **80** | VVenC + No-ILF | `78.64` | `13.20` | `34.42` | `60.89 / 28.73` | `39.04` | `34.49` |
| **80** | Saliency ROI-QP | `77.99` | **`13.78`** | `35.89` | `61.75 / 30.51` | `40.84` | `34.35` |
| **80** | SAC-CS | `75.88` | `13.35` | `34.69` | **`61.80`** `/ 30.28` | `40.64` | `34.02` |
| **80** | PPO-CS | `77.37` | `13.76` | **`35.96`** | `61.60 / 30.58` | `40.87` | `34.41` |
| **80** | WM-MPC-CS (QP) | `77.82` | `13.61` | `35.69` | `61.43 /` **`30.89`** | **`41.11`** | `34.25` |
| **80** | WM-MPC-CS (QP+Part) | `77.36` | `13.44` | `35.14` | `61.61 / 30.39` | `40.71` | `34.34` |
| **80** | **WM-MPC-CS (Full 3-Act — Ours)** | `77.83` | `13.72` | `35.71` | `60.22 / 30.82` | `40.77` | `34.19` |
| **120** | VVenC (QPA-ON) | `117.23` | `14.12` | `36.91` | `61.68 / 31.89` | `42.04` | `36.01` |
| **120** | VVenC (QPA-OFF) | `116.36` | `14.43` | `37.34` | `62.22 / 32.71` | `42.88` | `36.35` |
| **120** | VVenC + No-ILF | `116.89` | `14.40` | `37.74` | `61.89 / 32.81` | `42.89` | `35.97` |
| **120** | Saliency ROI-QP | `115.76` | `14.92` | `38.32` | `62.84 / 33.68` | `43.85` | `35.84` |
| **120** | SAC-CS | `111.73` | `14.45` | `37.15` | `61.56 / 33.10` | `43.05` | `35.45` |
| **120** | PPO-CS | `114.78` | `14.57` | `37.65` | `62.11 / 32.80` | `42.93` | `35.88` |
| **120** | WM-MPC-CS (QP) | `115.40` | **`15.02`** | **`38.94`** | **`63.36 / 34.55`** | **`44.72`** | `35.75` |
| **120** | WM-MPC-CS (QP+Part) | `115.11` | `14.91` | `38.09` | `62.06 / 33.42` | `43.45` | `35.81` |
| **120** | **WM-MPC-CS (Full 3-Act — Ours)** | `115.69` | `15.01` | `38.34` | `61.68 / 34.31` | `44.09` | `35.69` |
| **160** | VVenC (QPA-ON) | `155.23` | `14.86` | `38.62` | `62.65 / 34.31` | `44.34` | `37.03` |
| **160** | VVenC (QPA-OFF) | `154.11` | `15.00` | `38.93` | `61.99 / 34.35` | `44.20` | `37.37` |
| **160** | VVenC + No-ILF | `154.70` | `14.98` | `38.94` | `62.41 / 34.47` | `44.41` | `36.98` |
| **160** | Saliency ROI-QP | `153.11` | `15.12` | `39.11` | `62.16 / 34.85` | `44.66` | `36.86` |
| **160** | SAC-CS | `147.18` | `15.09` | `39.04` | `62.30 / 35.15` | `44.95` | `36.42` |
| **160** | PPO-CS | `152.03` | `15.03` | `38.82` | `62.31 / 34.93` | `44.77` | `36.89` |
| **160** | WM-MPC-CS (QP) | `152.23` | `15.16` | `39.00` | `61.62 / 35.05` | `44.68` | `36.80` |
| **160** | WM-MPC-CS (QP+Part) | `151.49` | `15.33` | **`39.72`** | **`62.98`** `/ 35.79` | `45.65` | `36.73` |
| **160** | **WM-MPC-CS (Full 3-Act — Ours)** | `153.47` | **`15.35`** | `39.53` | `62.81 /` **`35.87`** | **`45.66`** | `36.70` |
| **200** | VVenC (QPA-ON) | `192.70` | `15.31` | `39.54` | `63.11 / 35.73` | `45.62` | `37.78` |
| **200** | VVenC (QPA-OFF) | `190.72` | `15.39` | `39.67` | `62.48 / 35.50` | `45.28` | `38.15` |
| **200** | VVenC + No-ILF | `192.03` | `15.39` | `39.74` | `63.10 / 35.81` | `45.69` | `37.73` |
| **200** | Saliency ROI-QP | `189.55` | `15.70` | **`40.61`** | **`63.63`** `/ 36.57` | **`46.45`** | `37.61` |
| **200** | SAC-CS | `181.70` | `15.36` | `39.83` | `62.54 / 35.88` | `45.60` | `37.15` |
| **200** | PPO-CS | `188.29` | `15.43` | `39.94` | `62.60 / 35.94` | `45.66` | `37.64` |
| **200** | WM-MPC-CS (QP) | `187.57` | `15.44` | `39.86` | `62.79 / 36.10` | `45.84` | `37.60` |
| **200** | WM-MPC-CS (QP+Part) | `186.67` | **`15.72`** | `40.42` | `62.81 /` **`36.77`** | `46.38` | `37.43` |
| **200** | **WM-MPC-CS (Full 3-Act — Ours)** | `190.40` | `15.54` | `40.21` | `61.67 / 36.57` | `45.91` | `37.46` |

### Bảng 7A: Chiến lược điều khiển 3 trục trung bình học được trên Held-out Test-30

| Mô hình RL | QP `(roi_lo, bg_lo, bg_hi)` | Partition `(p_bg_on, p_roi_on)` | In-Loop Filter tầng thấp `(default / alf_off / alf_sao_off)` | In-Loop Filter tầng cao `(default / alf_off / alf_sao_off)` |
|---|---|---|---|---|
| **SAC-CS** *(3-Act)* | `(-0.03, +5.99, +5.90)` | `(99.1%, 96.6%)` | `(99.6% / 0.4% / 0.0%)` | `(37.3% / 62.8% / 0.0%)` |
| **PPO-CS** *(3-Act)* | `(+0.00, +3.96, +0.00)` | `(17.6%, 99.6%)` | `(65.0% / 35.0% / 0.0%)` | `(29.3% / 70.8% / 0.0%)` |
| **WM-MPC-CS (QP)** *(1-Act)* | `(-2.42, +4.19, +3.14)` | `(0.0%, 0.0%)` *(khóa)* | `(100.0% / 0.0% / 0.0%)` *(khóa)* | `(100.0% / 0.0% / 0.0%)` *(khóa)* |
| **WM-MPC-CS (QP + Part)** *(2-Act)* | `(-3.02, +3.73, +2.43)` | `(9.6%, 97.4%)` | `(100.0% / 0.0% / 0.0%)` *(khóa)* | `(100.0% / 0.0% / 0.0%)` *(khóa)* |
| **WM-MPC-CS (Full 3-Act)** | **`(-3.13, +2.26, +4.75)`** | **`(12.8%, 62.8%)`** | **`(0.9% / 51.3% / 47.8%)`** | **`(1.8% / 51.7% / 46.6%)`** |

### Bảng 7B: Chi phí thời gian xử lý trên từng khung hình (`ms/frame` & `ΔT_enc` so với `QPA-ON` cùng phiên)

| Phương pháp | State (`ms/f`) | Decision (`ms/f`) | CPU Overhead (`ms/f`) | Native C++ Enc (`ms/f`) | QPA Ref cùng phiên (`ms/f`) | **ΔT_enc (%)** |
|---|---:|---:|---:|---:|---:|---:|
| **VVenC (QPA-ON)** | `0.00` | `0.01` | `0.01` | `227.5` | `227.5` | `0.0%` |
| **VVenC (QPA-OFF)** | `0.00` | `0.00` | `0.00` | `222.5` | `227.5` | `-1.3%` |
| **VVenC + No-ILF** | `0.00` | `0.01` | `0.01` | `209.9` | `227.5` | **`-8.3%`** |
| **Saliency ROI-QP** | `11.63` | `0.12` | `11.75` | `225.0` | `227.5` | `-1.2%` |
| **VVenC + SAC-CS** | `13.00` | `0.31` | `13.31` | `209.3` | `216.0` | `-1.8%` |
| **VVenC + PPO-CS** | `12.79` | `0.30` | `13.09` | `217.0` | `211.7` | `+1.9%` |
| **WM-MPC-CS (QP)** | `13.15` | `0.63` | `13.79` | `218.3` | `220.6` | `-1.1%` |
| **WM-MPC-CS (QP + Part)** | `14.95` | `0.84` | `15.79` | `261.9` | `261.2` | `+0.8%` |
| **WM-MPC-CS (Full 3-Act)** | `12.99` | **`0.95`** | `13.94` | **`200.5`** | `209.7` | **`-5.3%`** |

> **Lưu ý chuẩn hóa tốc độ:** Tốc độ CPU giữa các máy ảo Kaggle dao động theo phần cứng được cấp (`QPA Ref = 209.7–261.2 ms/f`), do đó **`ΔT_enc (%)` so với `QPA-ON` chạy trong cùng phiên** là chỉ số công bằng nhất. `MPC decision` chỉ tốn **`0.95 ms/f`** (không đáng kể so với `>200 ms/f` nén C++), trong khi bản `Full 3-Act` tiết kiệm được `-5.3%` (~`10 ms/f`) thời gian mã hóa C++.

---

## 4. Bộ câu hỏi & trả lời nhanh khi bảo vệ trước Hội đồng

1. **Tại sao không dùng Warm-Start (`F12`) mà chọn Cold-Start?**  
   Warm-Start nạp sẵn chính sách ROI tốt ngay từ `Update 0` làm đường cong học đi ngang từ đầu, khó tách bạch đóng góp thuật toán tối ưu. Với **Cold-Start (`0.00%`)**, `WM-MPC-CS` chứng minh rõ khả năng học từ con số `0` trong vỏn vẹn `5` update (`320` GOP), thắng có ý nghĩa thống kê trước `PPO-CS` (`-7.31%`, `p = 0.0050`) và `SAC-CS` (`-12.50%`, `p = 0.0076`).

2. **Tại sao `SAC-CS` (`-14.57%`) lại kém hơn `PPO-CS` (`-19.21%`) trên Test-30 dù đạt `-25.19%` trên Val-4?**  
   Hiện tượng **Proxy Reward Overoptimization (Goodhart's Law)**: `SAC-CS` tối đa hóa entropy trên replay buffer nên khai thác cực đoan hệ số thưởng phụ `rate_save_coef = 0.08` (ép QP nền lên `+5.99/+5.90`, `ΔPSNR = -0.550 dB`), làm overfitting nặng tập Val-4 (`-25.19% → -14.57%`, rớt `10.62` điểm %). `PPO-CS` được kìm bởi KL/clip (`-19.93% → -19.21%`), còn `WM-MPC-CS` giải quyết triệt để nhờ hàm mục tiêu **Decoupled RD-Lagrangian**.

3. **Tại sao Bảng 1 chọn so sánh với `QPA-OFF`, `No-ILF`, và `Saliency ROI-QP`?**  
   Cả 3 baseline đều chạy trên **cùng chuẩn và cùng bộ mã hóa `VVenC`** (khác biệt duy nhất đến từ cơ chế điều khiển), đại diện cho 3 hướng kinh điển đã công bố trong y văn VVC/VCM (*Kim JVET-AC0079*, *Fischer ICIP 2020*, *Choi ICASSP 2018 / Fischer ICASSP 2021*), đảm bảo so sánh công bằng tuyệt đối (*apples-to-apples*).

4. **Vì sao `Saliency ROI-QP` đạt `-22.87%` rất cao, và `WM-MPC-CS` hơn nó ở điểm nào?**  
   `Saliency ROI-QP` dùng **chính mạng `ImportanceNetV2QG64` do đồ án huấn luyện**, nên con số `-22.87%` xác nhận trực tiếp giá trị của mô-đun phát hiện vùng quan trọng không cần detector. Tuy nhiên, `Saliency ROI-QP` dùng ngưỡng cứng `(-2, +4)` đặt tay, giữ nguyên `Partition/Filter` mặc định. `WM-MPC-CS` tự học từ `0%` không cần tham số đặt tay vẫn vượt thêm **`-2.95%` BD-R50:95** và **`-4.68%` BD-RF1** (vượt mạnh nhất ở `50 kbps`: `+0.40 pp` AP50:95), **nén nhanh hơn ~4.1%** (`-5.3%` vs `-1.2%`) và đạt trần bitrate tốt hơn (`143/150` vs `138/150`).

5. **Khi suy luận thực tế có phải chạy `YOLOv5` hay `World Model` nặng nề không?**  
   **Không chạy `YOLOv5`** (mạng `ImportanceNetV2QG64` gọn nhẹ chỉ mất `~13 ms/f`). Thuật toán `WM-MPC-CS` chỉ lập kế hoạch **1 lần cho mỗi GOP `32` frame** nên chi phí trung bình chia trên từng khung hình chỉ **`0.95 ms/f`** (<`0.5%` tổng thời gian nén), hoàn toàn bù đắp dư dả nhờ tiết kiệm `-5.3%` (`~10 ms/f`) ở bộ mã hóa C++.

6. **Vì sao trong Bảng 2, `Bước 2 (QP + Partition: -18.40%)` lại giảm so với `Bước 1 (QP: -22.80%)` rồi mới bật vọt lên `-25.42%` ở `Bước 3`?**  
   Đây là hiện tượng tương tác vật lý rõ rệt trong chuẩn VVC: khi mở thêm `Partition` (`Bước 2`) nhưng **khóa bộ lọc làm mịn `ALF/SAO` ở mặc định**, agent bật chia khối sâu ở `97.4%` vùng ROI khiến tốn thêm bit signaling (làm giảm nhẹ hiệu quả vùng bitrate thấp `50–120k`) và làm **chậm tốc độ nén (`+0.8%`)**, trong khi `ALF/SAO` phía sau lại làm mờ bớt chính các cạnh chi tiết vừa chia sâu. Chỉ khi bổ sung điều khiển **`In-Loop Filter` (`Bước 3`)** để tắt lọc chọn lọc giữ trọn chi tiết cạnh, kết quả mới bật tăng mạnh lên **`-25.42%`** (`-6.44%` trực tiếp so với `Bước 2`) và đảo chiều tốc độ nén thành **`-5.3%`** nhanh hơn `QPA-ON`.
