# Source inventory

Audit đầu tiên ngày 2026-10-04; triển khai được xác nhận ngày 2026-10-05.

Trước migration có 1.993 file, 3.050.429.364 byte: 3 notebook, 5 Word nguồn + 1 file tạm Word, 677 CSV, 1.276 JSON, 31 TXT. Dataset có 1.984 file. Không có ZIP/RAR/PDF/Python độc lập hoặc outputs đã giải nén.

Danh mục từng file raw: `original_file_inventory.csv`. Hash và nơi lưu nguồn: `source_preservation.json`. Chỉ số và choices nhúng được giữ nguyên trong `configs/protocols/`.

| Nguồn | Tuần/vai trò | Input | Output lịch sử | Trạng thái |
|---|---|---|---|---|
| KHDL_KLTN_12_chinh_s.docx | Đề cương 12 tuần | Yêu cầu đề tài | Mục tiêu, kế hoạch, có UI giai đoạn sau | Gốc |
| tuan4.ipynb | Week4 v2 EMA audit fix | StudentLife CSV/JSON/TXT | daily/stress, X raw/processed, metadata, 5 group folds, summary, figures | Current preprocessing |
| BaoCao_TienDo_Tuan4.docx | Week4 | Kết quả tiền xử lý | Báo cáo | Gốc; có mô tả tái sử dụng sensor aggregates ở lần hoàn thiện |
| BaoCao_TienDo_Tuan5.docx | Week5 ban đầu | Output Week4 | 26 nhánh, 130 fold rows; sklearn 1.6.1 | Historical V1; notebook/ZIP thiếu |
| studentlife-c-i-thi-n-tu-n-5.ipynb | Week5 cải thiện/V2 | 4 file train frozen + train EMA | 145 main outer tasks, trials, predictions, models, figures | Current; có output đã lưu |
| studentlife-tuan6-toa.ipynb | Week6 TOA complete | 4 file train Week4 + protocol và choices V2 nhúng | Compact58 240 tasks + V2 bridge 220 tasks | Current; log 460 DONE |
| BaoCao_TienDo_Tuan6.docx | Week6 | ZIP pilot và complete được dẫn chiếu | Báo cáo TOA; không ALF | Gốc; ZIP thực tế thiếu |
| promptVS.docx | Yêu cầu migration | Yêu cầu người dùng | Phạm vi và tiêu chí | Gốc |
| dataset/ | Raw StudentLife | EMA, sensing, app, education, survey… | Input preprocessing | Có audio; không trộn RDS |
| ~$omptVS.docx | Word lock | Word | Không có giá trị nghiên cứu | Không archive |

## Phụ thuộc và phiên bản

Week4 raw → 102 train samples/30 UID/1473 raw features → Week5 V2 → Week6 Compact58 và V2 bridge. Holdout lịch sử: 33 samples/8 UID. Các số này đọc từ output notebook, chưa tự nhận là tái chạy.

Week4 `inner_group_folds.json` trở thành **outer** folds của Week5/6. Protocol V2 nhúng thêm ba inner folds trong từng outer-train, dùng chỉ số toàn cục của bảng 102 dòng. Không tái tạo folds chỉ từ seed.

Tuần5 V1 trong báo cáo có LR/SVM linear; runner V2 hiện hành không chạy hai họ này dù common còn định nghĩa. SVM V2 được Week6 kế thừa là expanded_standard/weight_balanced, khác variant main. Không trộn điểm V1 với V2.

Tuần1–3, Week5 V1 notebook, ZIP Week4/5/6, output pilot: UNKNOWN/NOT PRESENT. Không có Week7.

## Code lặp

`common.py` (105 dòng), `study.py` (164 dòng), requirements (8 dòng), frozen_protocol (1885 dòng) nhúng giống nguyên văn giữa Week5/6. TOA core chỉ import numpy, fitness/cache đã tách ngoài core.

## Môi trường

Notebook kernel Python 3.12.13. Week4 lưu pandas 2.3.3. V2/Week6 pin numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, sklearn 1.8.0, xgboost 3.2.0, matplotlib 3.10.8, joblib 1.5.3, threadpoolctl 3.6.0. Môi trường cũ không được suy ra chỉ từ kernel version.

Máy ban đầu Python 3.14.5, numpy 2.4.4, pandas 3.0.3; thiếu sklearn/scipy/xgboost/pytest. Chưa có .git và git không trong PATH.
