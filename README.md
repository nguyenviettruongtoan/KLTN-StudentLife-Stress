# StudentLife Stress — khóa luận

Project Python thống nhất cho tiền xử lý StudentLife, baseline Machine Learning và TOA gốc. `src/studentlife_stress/` là source code chính; notebook được giữ nguyên để lưu lịch sử. Mục tiêu migration là tái lập giao thức, không nâng điểm mô hình.

## Tiến độ và nguồn

| Giai đoạn | Nội dung | Trạng thái nguồn |
|---|---|---|
| Tuần1–3 | Tìm hiểu đề tài, phương pháp, dữ liệu | Có kế hoạch trong đề cương; tài liệu thực hiện riêng UNKNOWN |
| Tuần4 | Làm sạch, aggregation, nhãn, chia theo người | Đã trích từ tuan4.ipynb |
| Tuần5 V1 | Baselines lịch sử có LR/SVM linear | Báo cáo còn; notebook và ZIP thiếu |
| Tuần5 V2 | DT/RF/SVM RBF/XGBoost, KBest, Compact, Dummy/Persistence | Code và output nhúng còn; đã migrate |
| Tuần6 | TOA, Random, Random cùng k; Compact58 và V2 bridge | Đã migrate; không ALF |
| Tuần7 trở đi | TOA-ALF, so sánh cuối, UI, luận văn | Chưa triển khai trong migration |

Dataset local nằm trong `dataset/`: 1.984 file CSV/JSON/TXT, có audio. Nhãn là quy ước nghiên cứu từ EMA Stress, không phải chẩn đoán. Pipeline giữ múi giờ America/New_York, lịch sử7 ngày và nhãn7 ngày tương lai. Nguồn lịch sử ghi 135 mẫu của38 người; train102 mẫu/30 người và holdout33 mẫu/8 người.

## Cấu trúc

```text
src/studentlife_stress/   data, features, models, metrics, optimization, experiments, utils
experiments/             ba entry point tuần4/5/6
configs/                 cấu hình; protocols/ giữ folds và choices V2 gốc
notebooks/archive/       notebook nguyên byte tuần4–6
reports/                 đề cương và Word gốc; không viết lại báo cáo
dataset/                 raw local, không commit
data/processed/week04/   dữ liệu tái tạo và manifest; không commit
outputs/                 mỗi tuần/mode/run riêng, không commit output lớn
tests/                   tests nhỏ, không chạy full TOA
docs/                    audit, methodology, experiment log
tools/                   kiểm chứng migration và quick/resume
```

Mapping và hash nguồn nằm trong `docs/audit/source_preservation.json`. `promptVS.docx` đang mở bằng Word lúc tổ chức nên được copy vào audit; bản gốc tại root giữ nguyên. Không cần di chuyển dataset lớn.

## Tạo môi trường

Dùng Python **3.12**; môi trường kiểm chứng là **3.12.13**. Không dùng trực tiếp Python3.14 có sẵn trên máy. Thư viện mô hình theo pins của V2/Week6 trong requirements.txt; requirements.lock.txt ghi toàn bộ môi trường local đã kiểm chứng.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trên máy hiện tại, `.venv` đã được tạo bằng Python riêng trong `.tools/python/`. Có thể dùng ngay `.venv\Scripts\python.exe`; không cần activate. Python/Git portable và cache trong `.tools/` không commit. Trên Linux/Kaggle dùng `python3.12 -m venv .venv` và `.venv/bin/python` với cùng cấu hình/thư viện.

Entry points tự thêm `src/` vào import path. Có thể cài package bằng `python -m pip install -e .` nếu muốn import ở notebook phân tích mới; không cần chạy lại notebook archive.

## Quick test

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Tests dùng dữ liệu tổng hợp trong thư mục tạm, không tạo kết quả luận văn. Kiểm tra nguồn còn nguyên, folds, nhãn/cửa sổ, train-only preprocessing/KBest, fitness inner-only, TOA giống source gốc, hash và resume. Quick CLI tests vẫn chạy mô hình nhỏ để kiểm tra cả luồng.

## Tuần4 — tiền xử lý

```powershell
.venv\Scripts\python.exe experiments/week04_preprocessing.py --config configs/week04_preprocessing.yaml
```

Cấu hình raw_dir trỏ tới `dataset/`; output hiện hành là `data/processed/week04/rebuilt_v2/`. Nếu cần chạy lại sau khi thay code/config, chọn thư mục mới bằng `--output`, rồi cập nhật input_dir trong config thí nghiệm. Không xóa manifest để ép resume. Week4 xử lý đủ raw nên có thể mất vài phút; không giảm người/cửa sổ trong quick mode. Các builders được test bằng fixture nhỏ.

Tại máy này dữ liệu đã được tái tạo. Lượt `rebuilt_v1` được giữ làm dấu vết phát hiện khác thứ tự file trên Windows; dùng `rebuilt_v2` để tiếp tục. Việc chuẩn hóa giữ thứ tự tên file phân biệt hoa/thường giống Linux trong notebook, không đổi nhãn hoặc mẫu.

## Tuần5 — baseline V2

```powershell
.venv\Scripts\python.exe experiments/week05_baselines.py --config configs/week05_baselines_v2.yaml --mode quick
.venv\Scripts\python.exe experiments/week05_baselines.py --config configs/week05_baselines_v2.yaml --mode full
```

Quick: một model, một outer fold, hai ứng viên KBest và các đối chứng nhỏ. Full: đúng candidate plan V2, 27 nhánh model cùng Dummy/Persistence; sensitivity variants được lưu riêng. Có checkpoint sau từng ứng viên gồm ba inner fits. Không tự thêm LR/SVM linear vào V2 vì runner nguồn không chạy hai họ này.

## Tuần6 — TOA gốc

```powershell
.venv\Scripts\python.exe experiments/week06_toa.py --config configs/week06_toa.yaml --mode quick
.venv\Scripts\python.exe experiments/week06_toa.py --config configs/week06_toa.yaml --mode full
```

Quick: DT, fold0, seed11, population4, tối đa2 vòng/12 request, cả hai nhánh. Full: bốn model, năm outer folds, ba seed, population10, tối đa20 vòng/300 request; tổng460 tác vụ. Có thể mất nhiều giờ trên CPU. Không cần GPU/Kaggle.

Giữ riêng Compact58/StandardScaler và V2 bridge/scaler theo lựa chọn cũ. V2 KBest chọn cột mã hóa; TOA chọn nhóm biến thô. Core `optimization/toa.py` chỉ phụ thuộc numpy; fitness/cache ở `experiments/fitness.py`. TOA-ALF chưa được cài.

## Output, resume và danh tính dữ liệu

Week5/6 mặc định tạo thư mục run mới có timestamp dưới `outputs/weekXX/.../quick|full/`. CLI in đường dẫn. Để resume, thêm `--output <đúng thư mục run cũ>` vào cùng lệnh. Config/data/code/protocol/môi trường phải khớp; task dở chạy lại, task hoàn tất được kiểm tra artifact và bỏ qua.

Manifest ghi Python/thư viện, config, seeds/folds, input/code hash, Git commit nếu có, thời điểm, runtime, trạng thái và từng lần tiếp tục. Git repository đã khởi tạo; chưa tạo commit hoặc push nên commit có thể null. Tuần5 có fold_metrics/OOF/trials/selected_features/model; tuần6 có results, predictions, selected_features, confusion matrix và trace trong checkpoints, cùng bảng/hình tổng hợp từng nhánh.

**Quick là debug, không phải kết quả báo cáo.** Full vẫn đánh giá development outer CV. Các ZIP lịch sử chưa có tại workspace; output cũ còn trong notebook/Word, không trộn với run mới.

Mặc định `input_identity: rebuilt`: kiểm tra hash của lượt Week4 mới và danh tính dòng/folds với nguồn V2. Để dùng ZIP Week4 gốc, giải nén riêng, đặt input_dir và `input_identity: historical` (hoặc `--identity historical`); bốn hash phải khớp protocol gốc. Tuần5 còn cần stress_train_people.csv.gz được xuất ở giai đoạn chuẩn bị dữ liệu, không tự đọc stress_clean toàn bộ.

File gzip mới có metadata nén cố định. Không tự đổi hash gốc khi gzip khác. `rebuilt_identity.json` ghi rõ file nào khớp byte, file nào không; thiếu X lịch sử nên không tuyên bố mọi giá trị đặc trưng đã được đối chiếu từng ô.

## Quy tắc giữ test đóng

Week5/6 chỉ đọc danh sách file train cho phép. Không đọc X_test/metadata_test/stress_clean hoặc bảng combined để tune. Week4 có quyền xây dựng và kiểm tra holdout từ raw. Không fit preprocessor/KBest trên toàn train trước CV; không lấy outer score để chọn mask/k/seed/params. Frozen indices dùng lại nguyên vẹn; không tạo fold mới khi hash sai. Lịch sử đã xem pilot/V2 để thiết kế bước tiếp được công khai trong methodology.

## How to add a new week

1. Thêm config kế thừa common.yaml, nêu rõ giao thức và output tuần mới.
2. Thêm entry point mỏng nếu cần; gọi module trong src.
3. Chỉ thêm module khi có logic mới. Với ALF, tạo `optimization/toa_alf.py` riêng, giữ nguyên TOA gốc.
4. Dùng cùng objective, folds, seeds, budget, classifier và preprocessing khi so sánh.
5. Output run mới được tạo khi chạy; giữ báo cáo Word/PDF mới trong reports.
6. Cập nhật experiment_log và tests liên quan; không copy toàn pipeline sang notebook tuần mới.

Chi tiết giới hạn và bằng chứng: `docs/audit/`, `docs/methodology/protocol.md`, `docs/experiment_log.md`.

## Kết quả xác minh migration và giới hạn hiện tại

- Kiểm tra source:8 file notebook/Word giữ nguyên SHA256; TOA core đối chiếu với mã nhúng gốc.
- Week4 đã chạy trên toàn raw local. Metadata train, outer-fold JSON và feature-dtypes JSON khớp chính xác hash lịch sử; gzip X chưa thể đối chiếu nội dung vì thiếu artifact gốc.
- Đối chiếu20 cấu hình V2 cố định:18 khớp inner F1, outer F1 và predictions. XGBoost fold0 và fold3 còn lệch (đánh số từ0). Không thay reference, fold, seed hoặc params để ép khớp.
- Tại hai fold này, code common.py gốc và code migration chạy trên cùng input/môi trường cho ma trận, cột được chọn và dự đoán giống nhau ở cả8 lượt inner/outer. Bằng chứng: `docs/audit/source_parity_check.json`. Nguyên nhân chênh lệch với Kaggle còn UNKNOWN; Week4 gốc ghi pandas2.3.3, local thống nhất môi trường V2/pandas2.2.3. Không quy chắc chắn mọi khác biệt cho thư viện hoặc gzip.
- **Full V2 bridge sẽ dừng khi gặp XGBoost không khớp reference**, đúng guard của notebook. Cần X_train_raw.csv.gz/ZIP Week4 chính thức để giải quyết việc tái lập lịch sử. Quick DT của cả hai nhánh chạy được. Không tắt verify_v2 để nhận một lượt lệch thành tái lập thành công.
- Chưa chạy full search tuần5 hoặc toàn460 task TOA; migration không cần tạo lại bảng điểm chỉ để thay lịch sử.

Git portable đã có trong `.tools/git`. Nếu Git báo dubious ownership do repository được tạo bởi sandbox, dùng wrapper chỉ tin cậy đường dẫn project trong lần gọi đó:

```powershell
powershell -NoProfile -File tools/git.ps1 status --short
```

Không có thay đổi safe.directory toàn máy, commit hoặc push tự động.
