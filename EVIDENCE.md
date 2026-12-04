# EVIDENCE.md — Bằng chứng lịch sử VVC_RL

## Deterministic Headroom28 — implementation 04/12/2026

Triển khai độc lập phép thử preregistered bốn Train video, hai context/video,
đủ O0–O3 với prefix và full suffix deterministic frozen D4. Trần 28 native
attempts gồm cả lỗi/uncertain; QPA phải lấy từ cache tương thích, không encode
thêm reference. Mẫu chọn bằng seed, không đọc gain cũ; đây là diagnostic phân
tầng rate50/80/120/200, không đại diện toàn bộ video/rate. Chi tiết và khóa mẫu:
`docs/HEADROOM28.md`, `docs/HEADROOM28_PLAN.json`.

19 kiểm tra tập trung đã pass. Offline O0 với checkpoint D4 thật khớp 256/256
observation/action đã lưu; metadata chỉ mở bốn QPA reference, zero full episode
verification ở giai đoạn đó. Metadata-only checkpoint/resume/recovery đã kiểm
tra với dataset/detector fixture, không phải native resume. Chưa chạy native
Headroom, thu outcome mới, full training, Validation hoặc Test. Xem
`docs/HEADROOM28_VERIFICATION.json`; không dùng các test này làm bằng chứng RD.

## D5.1 Train16–Val4 đã hoàn tất — artifact nhận 04/12/2026

SAFE kết quả gốc xác nhận đủ bốn update và Validation cả bốn checkpoint trên
Val4×5 rate. Mỗi checkpoint chọn O0 tại 640/640 context; đường cong RD giống D4,
cap20/20; update1 được chọn do hòa. Cả bốn optimizer update được nhận, P(O0)
trung bình Val cuối 67,65%. Có 31 native encode mới thuộc Train; Validation dùng
80 chứng cứ O0 equivalence. Chưa chứng minh gain RL mới hoặc adaptation; không
chạy unconditional controls/Test. Các mục implementation trước training dưới
đây là trạng thái lịch sử, không thay thế kết quả này.

## D5.1 implementation — 03/12/2026

D5.1 được triển khai độc lập theo `docs/D51_FINAL_DESIGN.md`: QPA control-variate
và residual LOO, conditional proposal bỏ baseline label với importance denominator
đúng, stateless diagonal-Fisher với Armijo và actual forward KL. Source D5/D4 và
native encoder/decoder gốc được giữ nguyên.

Kiểm tra tập trung: 19 test D5.1 và 36 regression D5 đã pass. Offline replay tại
cả bốn incumbent D5 cũ, giữ denominator q0 thực sự đã sampling, khớp thiết kế:
KL 0,043558 / 0,013116 / 0,042345 / 0,045208; cả bốn nhận bước Armijo. Đây không
phải training D5.1 nối tiếp và không chứng minh RD gain. Chín fixed01 donor đã
được đối chiếu seal và toàn bộ 256 requested maps với source cues QPA tương ứng.

Chưa chạy training/Validation D5.1, native encode mới hoặc Test30. Full native
D5.1 trên Kaggle, replay Train donor với source pixels BDD tái tạo và interrupted
Kaggle resume còn phải xác minh. Chi tiết trạng thái và artifact nằm trong
`docs/D51_VERIFICATION.json`, `docs/D51_ARTIFACT_INVENTORY.json` và
`docs/D51_IMPLEMENTATION.md`; không dùng unit test thay cho native evidence.

## 1. Trạng thái và nguồn

Tổng hợp từ bản bàn giao của Codex cũ do người dùng cung cấp ngày 02/12/2026. Các số liệu dưới đây được phiên cũ báo cáo là đã kiểm tra; lần biên soạn tài liệu này chưa truy cập trực tiếp repository, artifact, cache hoặc log gốc để xác minh độc lập. Các tên file là định danh nguồn cần tìm, không đảm bảo chúng đã có trong repository hoặc môi trường mới. Không đưa đường dẫn máy cá nhân vào repo. Không coi các nhận định lịch sử là nguyên nhân đã được chứng minh.

Protocol chung nằm trong PROBLEM.md. Các kết quả dưới đây không phải yêu cầu kiến trúc hoặc kế hoạch sửa chữa.

## 2. D4 gốc — training và validation

Commit mốc: `ad4ae62a1f21cabf0926045554c78d783213f9c8`.

- 40 PPO updates; 80 clip Train; 20.480 transitions; 16 video Train.
- 160 clip Validation qua các lần đánh giá.
- Sai số replay log-prob tối đa khoảng 4,77×10⁻⁷; value khoảng 1,91×10⁻⁶.
- Checkpoint được chọn ở update 30 (D4 best30).

| Validation best30, QPA anchor | Kết quả |
| --- | ---: |
| BD-rate mAP50:95 | −10,3168% |
| BD-mAP50:95 | +0,7895 điểm % |
| Đạt cap | 20/20 |

Nguồn được báo cáo: `TRAIN_AUDIT.json`, `VALIDATION_SELECTION_REPRODUCED.json` trong gói chẩn đoán D4.

## 3. D4 best30 — Test30 lịch sử

BD trên đường cong gộp, VVC/QPA anchor:

| Metric | BD-rate | BD-mAP |
| --- | ---: | ---: |
| mAP50 | −7,0591% | +0,5379 điểm % |
| mAP50:95 | −8,3320% | +0,2448 điểm % |

So trực tiếp D4 với fixed `(ROI=0, BG=+1)`, mAP50:95: BD-rate +0,6891%; BD-mAP −0,0272 điểm %. D4 đạt cap 139/150; VVC/QPA đạt 137/150.

Nguồn: `D4_Best30_ClosedLoop_Diagnostic_20261202/results_verified/test_reproduction_direct_BD.csv`, `test_reproduced_caps_and_streams.csv` cùng thư mục. Tái lập từ prediction/GT và cache đã lưu, không phải encode mới.

Giới hạn: chưa có bằng chứng nhiều seed; kết quả Test30 đã được xem, không dùng để chọn candidate mới. Mức chênh lệch với fixed nhỏ; không suy diễn ý nghĩa thống kê hoặc nguyên nhân từ số liệu này.

## 4. Pilot can thiệp closed-loop D4 best30

- 24 encode mới × 256 pictures = 6.144 pictures; 4 QPA cache tái sử dụng; tổng 28 trường hợp.
- 4 video Train, một context/video, 50 kbps.
- 16 can thiệp: 4 tăng AP50:95, 12 giảm; một can thiệp vừa tăng AP vừa không tăng bit.
- 28/28 trường hợp đạt cap.
- Prefix được báo cáo kiểm tra tương đương; policy tiếp tục trên state thật từng nhánh.
- Không training hoặc thay checkpoint.

Nguồn: `D4_Pilot_Analysis_1796186846726631498/AUDIT.json`, `verified_intervention_effects.csv` cùng thư mục.

Giới hạn: pilot nhỏ trên Train tại một bitrate; không xác lập generalization hay nguyên nhân thất bại của policy.

## 5. Nohistory — update 10

- 10 updates, 20 clip, 5.120 transitions.
- Báo cáo kiểm tra toàn vẹn 77.801 file; tính lại AP, reward, GAE và replay khớp báo cáo.

| Validation, QPA anchor | D4 gốc update 10 | Nohistory update 10 |
| --- | ---: | ---: |
| BD-rate mAP50:95 | −16,0526% | −16,0230% |
| BD-mAP50:95 | +1,2349 điểm % | +1,1980 điểm % |
| Đạt cap | 19/20 | 17/20 |

Nohistory chọn ROI −2 ở 5.100/5.120 quyết định; BG 0 ở toàn bộ 5.115 quyết định có BG.

Nguồn: `VVC_RL_MINI_vvc_rl_D4-nohistory_full-clip_seed20261120_0dfa0f91_stage2_SAFE.zip`, `VVC_RL_D4_NoHistory_Mini10_Audit.json`.

Giới hạn: kết quả update 10 không xác lập hiệu quả dài hạn hay kết luận phổ quát về việc có/không có history.

## 6. Factor-credit candidate

- 147/147 regression tests PASS trên bản tích hợp tạm.
- Chưa training hoặc đánh giá RD của candidate.
- Replay sáu update sau warmup trên Train D4: tổng trace covariance gradient joint chuẩn hóa tăng 31,67%; khi loại video đang đánh giá khỏi dữ liệu fit trước đó, tăng 35,50%.

Nguồn: `VVC_RL_D4_FACTOR_CREDIT_REVIEW.zip`.

Giới hạn: covariance thực nghiệm trên rollout tương quan, không phải metric bitrate–mAP, không chứng minh mAP sẽ tăng hoặc giảm.

## 7. Khoảng cách tới mục tiêu

- D4 có cải thiện so với QPA theo số liệu Test30 đã báo cáo, nhưng chưa có bằng chứng policy học được vượt fixed `(ROI=0, BG=+1)` trên mAP50:95.
- Chưa xác lập lợi ích ổn định của việc lựa chọn action theo từng context ngoài quy tắc residual gần cố định.
- Chưa đáp ứng toàn bộ cap trên Test30; QPA cũng có mẫu vượt cap.
- Chưa có bằng chứng nohistory hoặc factor-credit cải thiện hơn D4.
- Chưa có kết quả nhiều seed, hoặc xác nhận trên dữ liệu ngoài 16 Train / 4 Validation / 30 Test đã báo cáo.
- Partition, MTS và các machine task khác chưa có kết quả thuộc phạm vi hoàn thành.

## 8. Ghi chú cho session mới

H.264+RL từng được đánh giá tham chiếu bằng source tái lập bên thứ ba, không mặc định là checkpoint chính thức của tác giả paper. Không có số liệu cụ thể trong bản bàn giao này.

Xác định đúng commit/source cần tối ưu hiện tại; commit D4 ở mục 2 là mốc lịch sử, không mặc định là HEAD hiện tại. Ưu tiên kiểm chứng các bằng chứng có ảnh hưởng trực tiếp đến quyết định, không lặp audit chỉ để xác nhận lại mọi số liệu. Nếu artifact không truy cập được, ghi nhận giới hạn, yêu cầu đúng artifact thiết yếu khi cần. Không mang theo kế hoạch hoặc kết luận nhân quả của session cũ; không dùng Test30 để chọn hướng tối ưu.
