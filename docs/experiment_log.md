# Nhật ký xuyên suốt khóa luận

## Tuần1–3 — tài liệu thực hiện riêng chưa có

- Mục tiêu theo đề cương: tổng quan bài toán, nghiên cứu TOA/Lévy, chọn dữ liệu và nhãn.
- Input/output thực hiện: UNKNOWN. Không suy ra việc đã hoàn thành từ kế hoạch.
- Code migration: chưa có nguồn để chuyển; bổ sung khi nhận được file gốc.

## Tuần4 — tiền xử lý

- Input: raw StudentLife CSV/JSON/TXT, có audio.
- Code gốc: notebooks/archive/week04/tuan4.ipynb; PIPELINE_VERSION week4_v2_ema_audit_fix.
- Thực nghiệm: cleaning, causal daily features, lịch sử7 ngày/nhãn7 ngày, group holdout seed42; train-only imputation/scaling.
- Output nguồn: 2.157 Stress responses sạch; 8.327 người-ngày/460 daily features;135 mẫu/38 UID;102 train/33 test;1473 raw/3040 encoded.
- Kết luận: chuẩn bị dữ liệu, chưa đánh giá model. Báo cáo có mô tả tái sử dụng sensor aggregates ở lần hoàn thiện.
- Hạn chế: sparse EMA, ít người, thiếu artifact ZIP chính thức tại workspace.
- Bước tiếp: baselines trên raw training features và fold-specific transforms.

## Tuần5 V1 — lịch sử

- Input: output Week4. Nguồn hiện có: reports/weekly/week05/BaoCao_TienDo_Tuan5.docx.
- Thực nghiệm báo cáo:26 nhánh; DT/RF/SVM/XGB và LR/SVM linear, Dummy/Persistence, ablation/learning curves.
- Kết quả được báo cáo: SVM RBF/KBest Macro-F1 .520±.146; Persistence .496±.124. Đây là số nguồn, không phải lượt migration.
- Môi trường báo cáo: sklearn1.6.1, numpy2.0.2, pandas2.3.3, xgboost3.2.0.
- Hạn chế: notebook/ZIP tương ứng thiếu; khác inner-split behavior giữa môi trường. Không gọi V1 đã được phục dựng.
- Bước tiếp: V2 đóng băng indices và environment.

## Tuần5 V2 — nguồn hiện hành

- Input:102 dòng train/30 UID; protocol5 outer ×3 inner cố định.
- Code gốc: notebook cải thiện, nhúng common/study/artifacts/prepare_input.
- Thực nghiệm:27 nhánh model +2 controls;145 main outer tasks, variants trọng số/k/scaler.
- Output nhúng ghi complete=True; không có ZIP đầy đủ tại workspace. V2 choices theo20 tổ hợp model/fold còn trong Week6.
- Kết luận: nguồn baseline kế thừa Week6; SVM được bridge kế thừa expanded_standard/weight_balanced, không tự thay bằng variant main.
- Hạn chế: phát triển sau xem kết quả, không coi outer như holdout cuối. Không có LR/SVM linear trong jobs V2.

## Tuần6 — TOA gốc

- Input: cùng dữ liệu/protocol V2; Compact58 và1473 raw groups ở V2 bridge.
- Code: TOA liên tục, decode>=.5, inner Macro-F1+penalty, cache/request budget, đối chứng Random cùng k.
- Thực nghiệm nguồn:240+220=460 tác vụ, seeds11/22/33; không ALF.
- Output: log notebook460 DONE và bảng; báo cáo tham chiếu thêm ZIP pilot/benchmarks hiện thiếu.
- Kết luận nguồn: TOA chưa vượt V2 ở cả bốn model; RF Compact cải thiện All58 nhưng chưa vượt Random cùng k. Giữ nguyên kết quả giảm điểm.
- Hạn chế: đơn vị chọn biến khác KBest, ngân sách300 có giới hạn, inherited parameters; đã xem pilot trước thiết kế mở rộng.
- Bước tiếp: chốt giả thuyết cải tiến và giao thức so sánh trước khi triển khai ALF.

## Migration local — 2026-10-05

- Được người dùng xác nhận kế hoạch trước khi sửa file.
- Giữ8 file nguồn nguyên SHA256; dataset tại chỗ; Word prompt đang mở được copy, không cưỡng ép đóng.
- Tạo src/configs/entry points và Python3.12.13 riêng; pin libraries theo V2; khởi tạo Git local, không commit/push.
- Thêm EMA train-only ở Week4; Week5 không còn fallback đọc stress_clean toàn bộ. Thêm config/data/code/protocol/environment fingerprint, atomic checkpoint/result hash, manifest thời điểm/trạng thái.
- Lượt rebuilt_v1 giữ nguyên lịch sử: đếm mẫu/nhãn/folds khớp nhưng thứ tự survey dùng WindowsPath khác Linux. Đối chiếu20 V2 choices phát hiện3 XGBoost folds lệch; báo cáo trong reproduction_check.json. Không đổi model params hoặc số tham chiếu để sửa lệch.
- Sửa bằng thứ tự path.as_posix phân biệt hoa/thường để giữ semantics Linux của notebook; chuẩn hóa LF cho feature_dtypes. Chạy lại raw vào rebuilt_v2; kết quả kiểm chứng cuối ghi riêng reproduction_check_final.json.
- Quick outputs giữ riêng theo mode; fixtures synthetic chỉ nằm trong cache kiểm thử, không dùng làm số liệu luận văn.
- Hạn chế còn lại: ZIP lịch sử và Week5 V1 notebook/Week1–3 thiếu; không thể xác nhận từng ô X với artifact gốc. Chưa chạy full baseline search/460 TOA tasks trong migration; không mở test đánh giá model.
- Tuần7 sẽ thêm implementation ALF riêng, cùng objective/folds/budget/seed/classifier/preprocessing; không copy pipeline.
