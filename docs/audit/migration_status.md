# Trạng thái bàn giao

Đã thực hiện migration source có sẵn: Week4 → Week5 V2 → Week6, không cài thuật toán ngoài phạm vi.

| Tiêu chí | Trạng thái |
|---|---|
| Giữ file gốc và kết quả notebook/Word | PASS —8 SHA256 nguồn giữ nguyên |
| Source chính trong src; entry points mỏng | PASS |
| Không phụ thuộc Kaggle path, chạy CPU local | PASS —Week4 và quick Week5/6 đã chạy |
| Preprocessing/nhãn/train-test gốc | PASS —counts/row identity/folds/schema được đối chiếu |
| TOA core không phụ thuộc classifier | PASS —numpy-only, parity với archive |
| Folds frozen tái dùng; test đóng | PASS |
| Leakage tests, quick mode | PASS |
| Manifest, hash, checkpoint/resume | PASS |
| Output theo tuần/mode/run | PASS |
| README, hướng dẫn thêm tuần, experiment log | PASS |
| Git local, .gitignore | PASS —không commit/push; wrapper xử lý trust riêng project |
| Tái lập toàn bộ điểm lịch sử | WARNING —18/20 V2 choices khớp;2 XGB còn khác; thiếu X/ZIP gốc |
| Week5 V1, tài liệu tuần1–3 | UNKNOWN —nguồn chưa được cung cấp |
| Full baseline search/460 task TOA chạy lại local | NOT RUN —ngoài quick verification của migration |
| Week7 ALF | NOT IMPLEMENTED —đúng phạm vi |

## Bằng chứng

- source_preservation.json: mapping/hash8 nguồn.
- reproduction_check.json: lần đầu, giữ riêng lỗi portable của thứ tự survey.
- reproduction_check_final.json: đối chiếu20 V2 choices sau sửa thứ tự.
- source_parity_check.json: original/migrated trên cùng input ở hai XGB folds còn lệch.
- verification_*.json: transcript tests/quick/resume, có cả lần lỗi TEMP đã sửa; dùng receipt thành công mới nhất cho kiểm tra cuối.
- data/processed/week04/rebuilt_v2/run_manifest.json và rebuilt_identity.json: raw hashes, runtime, counts/holdout/frozen identities.

## Việc cần dữ liệu bổ sung

Nhận output Week4 chính thức, đặc biệt X_train_raw.csv.gz; giữ bản đó riêng và chạy identity historical. Đối chiếu nguyên nhân hai XGB folds khác, không sửa tham chiếu hoặc đánh giá test để giải quyết. Nhập ZIP Week5/Week6 và notebook V1 khi có để hoàn thiện archive, không tái dựng kết quả thiếu bằng suy đoán.
