# PROBLEM.md — VVC_RL

## 1. Bài toán gốc

Nghiên cứu điều khiển encoder H.266/VVC bằng Reinforcement Learning (RL) để cải thiện quan hệ giữa bitrate và hiệu năng Object Detection. RL-RC-DoT trên H.264 là tài liệu tham khảo, không phải thiết kế bắt buộc phải sao chép.

Phạm vi tối ưu hiện tại: QP control cho Object Detection trên video. Partition, MTS và các machine task khác không thuộc mục tiêu nghiệm thu của vòng tối ưu này, trừ khi người dùng mở rộng phạm vi.

## 2. Đầu ra cần đạt

So với VVC baseline trong điều kiện đánh giá tương đương, đạt ít nhất một dạng cải thiện rate–task thực chất:

- Cùng bitrate, detection chính xác hơn.
- Cùng độ chính xác detection, bitrate thấp hơn.
- Đồng thời bitrate thấp hơn và detection chính xác hơn.

Ngoài cải thiện so với VVC gốc, mục tiêu nghiên cứu là xác lập giá trị bổ sung của RL so với các chính sách QP cố định hoặc heuristic phù hợp, và kiểm chứng khả năng ra quyết định thích ứng theo nội dung trên dữ liệu chưa thấy.

Không đánh đồng việc encoder nhận action, policy cập nhật trọng số, reward tăng, action đa dạng, test pass hoặc bitrate giảm đơn lẻ với việc đạt mục tiêu này.

## 3. Đầu vào, đầu ra và phạm vi tự do thiết kế

- Đầu vào hệ thống: video nguồn, cấu hình encoder, bitrate mục tiêu và detector cố định theo protocol so sánh.
- Đầu vào Actor: thông tin hợp lệ có sẵn tại thời điểm ra quyết định. Không sử dụng GT hoặc kết quả mã hóa tương lai chưa thể biết tại thời điểm đó.
- Đầu ra Agent: quyết định điều chỉnh QP có tác động thực sự lên mã hóa.
- Đầu ra hệ thống: bitstream VVC hợp lệ, video giải mã, bitrate thực tế, prediction detection và metrics đánh giá.
- Agent hỗ trợ quyết định mã hóa; không thay thế encoder, decoder hoặc detector.

Không mặc định D4, nohistory, factor-credit, PPO, cấu trúc mạng, số head, state, action space, decision granularity, reward, credit assignment hoặc training schedule là thiết kế bắt buộc. Có thể giữ, sửa hoặc thay đổi phương pháp trong phạm vi QP control bằng RL, nếu có lập luận và bằng chứng phù hợp. Không thay đổi đề tài hoặc bỏ RL chỉ để đạt metric; nếu phương pháp không khả thi, báo cáo bằng chứng và đề xuất lựa chọn cho người dùng.

## 4. Ràng buộc khoa học và kỹ thuật

- Action thực sự tác động vào encoder; bitstream phải hợp lệ và giải mã được bằng decoder độc lập.
- So sánh công bằng: cùng video, detector, nhãn, điều kiện encoder và protocol đánh giá; báo cáo bitrate thực tế, không chỉ bitrate mục tiêu.
- Tuân thủ bitrate cap của protocol đang dùng. Không âm thầm nới cap hoặc loại mẫu thất bại.
- Không dùng Test để chọn checkpoint, action, feature, hyperparameter hoặc cấu hình. Không dùng GT hay outcome tương lai làm input Actor.
- Không thay metric, split, điều kiện so sánh hoặc cách tổng hợp để hợp thức hóa kết quả.
- Bảo toàn source, checkpoint, baseline và artifact đã có. Ghi lại commit, cấu hình, seed và bằng chứng cần thiết để tái lập.
- Phân biệt kết quả pilot, validation và đánh giá độc lập. Kết quả âm hoặc bất lợi cũng phải được báo cáo.
- Tuân thủ phạm vi quyền chỉnh sửa, training và ngân sách theo AGENTS.md và yêu cầu từng lượt.

## 5. Protocol tham chiếu để so sánh với kết quả D4 hiện có

Các thông số này là protocol đã khóa cho các thí nghiệm D4 được báo cáo, không phải mọi thiết kế VVC_RL đều bắt buộc sử dụng mãi mãi. Khi so sánh trực tiếp với D4, giữ protocol tương đương; mọi protocol bổ sung phải được xác định trước, có lý do và được người dùng chấp thuận nếu thay đổi điều kiện nghiệm thu.

| Hạng mục | Giá trị |
| --- | --- |
| Dataset | BDD100K Driving Video |
| Train / Validation / Test lịch sử | 16 / 4 / 30 video |
| Clip | 256 pictures, 480 × 320, 30 fps |
| Bitrate mục tiêu | 50, 80, 120, 160, 200 kbps |
| Nhãn | car, ánh xạ từ `mot_labels.parquet` |
| Baseline chính | VVenC với QPA và rate control |
| Đối chứng fixed lịch sử | ROI=0, BG=+1 |
| Metrics | mAP50, mAP50:95, BD-rate, BD-mAP |
| Bitrate cap D4 | B_cap = 1.02 × min(B_target, B_QPA) |

- AP theo COCO bbox: IoU .50:.05:.95, 101 recall thresholds, maxDets=300.
- AP gộp từ prediction gộp tại mỗi bitrate, không lấy trung bình AP từng frame.
- BD dùng PCHIP trên Pareto frontier và tích phân trong miền chung. Báo cáo anchor, chiều so sánh, miền tích phân và trường hợp không có miền chung; không nhầm BD đường cong gộp với trung bình BD từng video.
- Bitrate từ số bit thực tế và thời lượng. F1 lịch sử so với source detector không đồng nhất với GT mAP.
- Quy tắc chọn checkpoint D4 trên Validation: đạt cap 20/20, BD-rate mAP50:95 âm và BD-mAP50:95 dương.

## 6. Tiêu chí nghiệm thu

### Mục tiêu cốt lõi

1. Cải thiện rate–task so với VVC/QPA, ưu tiên mAP50:95, báo cáo đầy đủ mAP50 và các operating point.
2. Đáp ứng cap và tính hợp lệ của bitstream theo protocol đã thống nhất. Báo cáo tỷ lệ đạt và mọi trường hợp vượt cap, kể cả của baseline.
3. Chứng minh giá trị của RL bằng đối chứng trực tiếp với fixed control hiện có và các đối chứng đơn giản thích hợp được chọn từ Train/Validation, không chỉ so với VVC gốc.
4. Nếu tuyên bố policy thích ứng theo nội dung, cần bằng chứng rằng sử dụng thông tin nội dung dẫn đến quyết định có lợi hơn, không chỉ action khác nhau. Thiết kế phép đối chứng phù hợp với phương pháp được chọn.
5. Đánh giá generalization và độ ổn định tương xứng với kết luận; không suy rộng từ pilot nhỏ hoặc một seed.

### Mức kỳ vọng định lượng cần khóa với người dùng

Người dùng từng nêu mức mong muốn BD-rate −10% và BD-mAP +10%. Đây là mục tiêu tham vọng được ghi nhận, chưa phải ngưỡng nghiệm thu đã định nghĩa đầy đủ. BD-mAP +10% chưa rõ là tăng tương đối hay tăng 10 điểm phần trăm; cũng cần xác định rõ metric/anchor, tập đánh giá và phép tổng hợp áp dụng cho ngưỡng này. Không tự suy diễn hoặc hạ mục tiêu. Trước khi dùng làm điều kiện đạt cuối cùng, xác nhận định nghĩa với người dùng. Trong lúc đó, báo cáo BD-mAP theo điểm phần trăm và tiến độ so với mục tiêu một cách minh bạch.

### Bảo vệ đánh giá độc lập

Test30 lịch sử đã được xem kết quả. Giữ kết quả đó làm mốc tham chiếu lịch sử; không dùng để lặp chọn hoặc sửa candidate. Nếu cần một kết luận xác nhận mới sau khi đổi phương pháp, ưu tiên holdout chưa sử dụng, được khóa trước khi đánh giá; nếu không khả thi, nêu rõ giới hạn và không tuyên bố Test30 đã xem là holdout mới hoàn toàn độc lập. Không tự đổi split hoặc thu thập dữ liệu vượt phạm vi được phép.

## 7. Cách tiếp nhận

Đọc AGENTS.md và file này trước, sau đó đối chiếu source và EVIDENCE.md với các artifact gốc có liên quan. Bằng chứng lịch sử giúp định vị khoảng cách tới mục tiêu, không quy định nguyên nhân hay giải pháp. Chọn hướng tiếp cận dựa trên khả năng đạt đầu ra, tính khoa học, chi phí và ràng buộc. Không bắt đầu bằng một vòng audit toàn repository hoặc chạy training dài chỉ vì có thể.
