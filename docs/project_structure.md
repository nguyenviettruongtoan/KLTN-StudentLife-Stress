# Ranh giới module

`data/load.py` là cửa vào development train-only; `validation.py` kiểm tra indices/UID; `splits.py` ràng buộc output tái tạo với protocol cũ; `week04_export.py` xuất holdout ở giai đoạn chuẩn bị dữ liệu.

`features/aggregation.py` giữ cleaning/aggregation Week4 và constants nhãn; `windows.py` tạo nhãn/cửa sổ; `preprocessing.py` fit theo fold; `feature_sets.py` định nghĩa Compact và nhánh; `selection.py` KBest cột mã hóa; `grouped.py` mapping nhóm TOA.

`models/baselines.py` giữ model/domain V2; `compact.py` giữ tham số cố định Week6. Đây là hai policy thực nghiệm khác nhau. Metrics nằm ở `metrics/classification.py`.

`optimization/toa.py` nguyên core numpy, `controls.py` giữ Random cùng k. Không có sklearn hoặc ALF trong TOA core. `experiments/fitness.py` nhận dữ liệu gắn scope inner và từ chối scope outer.

`experiments/common.py` quản lý config/manifest/checkpoint; runner.py chọn luồng tuần4/5/6. Các script ở project-root experiments chỉ gọi CLI. Không đọc notebook khi chạy thí nghiệm. Tests đối chiếu source archive là ngoại lệ phục vụ kiểm chứng migration.

Ba JSON/nguồn protocol quan trọng là frozen_protocol.json, v2_fold_choices.json và rebuilt_identity của lượt dữ liệu. Không sửa các file này để làm hash guard im lặng.
