# Dữ liệu

Raw nằm ở `../dataset/`, không commit. Không đổi múi giờ StudentLife thành múi giờ máy local: pipeline dùng America/New_York.

`processed/week04/rebuilt_v2/` là lần tái tạo local chuẩn hóa thứ tự đường dẫn Linux, có manifest, hash, X/metadata, stress train-only và kết quả kiểm tra holdout. Đây không phải ZIP lịch sử. `rebuilt_v1/` giữ riêng lần kiểm tra phát hiện thứ tự survey khác trên Windows, không dùng cho development hiện hành. Nếu muốn chạy lại Week4 sau khi code/config thay đổi, dùng một output directory mới.

Week5/6 chỉ đọc X_train_raw.csv.gz, metadata_train.csv, inner_group_folds.json, feature_dtypes.json; Week5 đọc thêm stress_train_people.csv.gz. Không fallback sang stress_clean.csv.gz. Các bảng daily, samples, stress_clean và mọi file test chỉ phục vụ Week4, không là input development.

`input_identity: historical` yêu cầu khớp bốn hash gốc trong frozen_protocol.json. `rebuilt` yêu cầu binding/hash của lượt Week4 tái tạo, giữ nguyên row identity/folds và ghi rõ giới hạn. Không sửa hash gốc để bỏ qua lỗi. Đặt dữ liệu lịch sử vào một thư mục riêng khi lấy được ZIP; không ghi đè rebuilt.

Dataset thô 1.984 file đã được kiểm kê trong docs/audit/original_file_inventory.csv; SHA256 từng raw file nằm trong run_manifest của Week4.
