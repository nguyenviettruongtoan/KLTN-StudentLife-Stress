# Leakage audit

Trạng thái ban đầu từ đọc code và kiểm tra protocol nhúng; sẽ cập nhật sau tests. PASS code không đồng nghĩa đã tái chạy toàn pipeline.

| Kiểm tra | Nguồn cũ | Bằng chứng / việc cần làm |
|---|---|---|
| UID train/validation | PASS | 5 outer + 15 inner kiểm tra với row→UID từ predictions V2 nhúng |
| UID train/test | WARNING | Có assertion Week4; metadata gốc thiếu nên chưa đối chiếu độc lập |
| Preprocessor train-only | PASS code | Fit từng phần train trong common.transform và Compact.prepare |
| KBest inner-train | PASS code | ANOVA dùng y[a], chọn k qua inner |
| TOA chỉ inner | PASS code | Fitness nhận inner; không nhận outer |
| Không chọn mask/k/seed/params theo outer | PASS code / WARNING nghiên cứu | Báo cáo công khai đã xem pilot/V2 trước thiết kế tiếp |
| Test không được đọc trong development | FAIL fallback Week5 | prepare_input đọc stress_clean toàn bộ rồi mới lọc; thay bằng train-only input |
| Không chọn seed/fold theo score | PASS code | Inner cũ có gate đủ lớp; V2 đã đóng băng indices |
| Frozen folds tái sử dụng | PASS | Hai protocol nhúng giống nguyên văn |
| Hash thay đổi phải dừng | PASS code / WARNING artifact | Gốc có guard nhưng input không có tại local |
| Resume không nhầm protocol | WARNING | V2 bridge cũ thiếu protocol content trong fingerprint |

Week4 có quyền xử lý raw để tạo holdout và kiểm tra phân tách. Điều đó khác với việc đọc test để tune/evaluate ở Week5/6. Bản migration phải giữ ranh giới này. Không mở test để tối ưu.

## Sau migration — 2026-10-05

| Kiểm tra bản mới | Trạng thái | Minh chứng |
|---|---|---|
| UID train/validation không giao nhau | PASS | Frozen indices và metadata tái tạo; validate_folds + tests |
| UID train/test không giao nhau | PASS | Week4 bind_rebuilt kiểm tra0 UID giao; chỉ ở giai đoạn chuẩn bị dữ liệu |
| Preprocessor chỉ fit train | PASS | Test thay validation bằng outlier/category lạ không đổi training matrix/statistics |
| KBest chỉ inner-train | PASS | Thay nhãn inner-validation không đổi tập cột chọn |
| TOA fitness không nhận outer | PASS | Scope guard từ chối outer; đảo nhãn outer không đổi fitness |
| Outer không chọn mask/k/seed/params | PASS code / WARNING nghiên cứu | Runner chỉ dùng inner để chọn; lịch sử đã xem pilot/V2 được giữ công khai |
| Development không đọc test | PASS | Allowlist4 file train, thêm EMA train-only; bỏ fallback, kiểm thử chặn open |
| Không chọn seed/fold theo score | PASS | Giữ original model seed42 và search seeds11/22/33, không thử seed để nâng điểm |
| Frozen folds tái sử dụng | PASS | Byte hash outer folds khớp lịch sử; test sửa protocol phải dừng |
| Input hash thay đổi phải dừng | PASS | Kiểm tra historical hoặc binding riêng của rebuilt; test sửa dữ liệu bị từ chối |
| Checkpoint/resume | PASS | Fingerprint gồm protocol/choices/code/config/data/environment; kiểm tra artifact/result hash; task dở chạy lại |

## Giới hạn reproducibility chưa được giải quyết

- Thiếu output ZIP lịch sử, X_train_raw chính thức và notebook Week5 V1/tài liệu tuần1–3.
- Rebuilt_v1 phát hiện thứ tự survey Windows khác Linux. Rebuilt_v2 dùng thứ tự Linux; metadata/folds/dtypes khớp SHA256 gốc.
- Reproduction_check_final.json ghi18/20 lựa chọn V2 khớp; XGB fold0,3 còn khác. Guard full V2 bridge dừng, không nới tolerance/đổi params/reference để đi qua.
- Source_parity_check.json kiểm tra code gốc và migrated trên cùng input:8/8 phép so sánh của hai fold XGB cho ma trận/predictions giống nhau. Chưa có đủ bằng chứng xác định nguyên nhân khác với Kaggle.
- Không kiểm tra kết quả mô hình holdout; chưa chạy full TOA. PASS phần engineering không được diễn giải thành đã tái lập toàn bộ lịch sử.
