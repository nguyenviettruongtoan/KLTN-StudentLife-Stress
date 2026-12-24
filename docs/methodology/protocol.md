# Giao thức được bảo toàn

## Week4

Mốc thứ Hai 00:00 America/New_York. X lấy [t-7 ngày,t); y lấy [t,t+7 ngày). Giữ lịch sử tối thiểu bốn ngày quan sát động (education không tự đủ điều kiện). Tương lai có tối thiểu bốn ngày Stress hợp lệ, span tối thiểu bốn ngày. Mã Stress 5,4,1,2,3 ánh xạ severity 0,1,2,3,4. Median ngày >=3 là elevated; ratio<=.2 là low, >=.5 là high, còn lại medium. Không điền nhãn, không đổi ngưỡng vì điểm số.

GroupShuffleSplit seed42, test_size=.2. Holdout gồm người khác train. Week4 được xử lý raw và transform holdout để xuất dữ liệu; không huấn luyện/chấm model test. Năm GroupKFold từ train là outer folds của tuần sau. Protocol V2 chứa ba inner folds mỗi outer-train, indices tương đối toàn bảng train 102 dòng.

## Week5 V2

Giữ 27 nhánh model + Dummy/Persistence, tổng145 tác vụ outer chính; các sensitivity variants lưu riêng. Params chọn bằng mean inner Macro-F1, hòa giữ thứ tự khai báo. KBest chọn cột sau mã hóa. Median/indicator/scaler/one-hot/variance/ANOVA chỉ fit phần train tương ứng. X_processed Week4 không dùng cho CV.

Miền tham số, thứ tự ứng viên và seed lấy mẫu 20260924 được giữ trong baseline_plan.py. LR/SVM linear có định nghĩa từ common cũ nhưng không nằm trong V2 jobs. Không phục dựng V1 chỉ từ báo cáo. Mốc V2 bridge: DT/RF/XGB expanded_kbest/main/RobustScaler; SVM expanded_standard/weight_balanced/StandardScaler.

## Week6

Compact58 dùng StandardScaler và tham số cố định của notebook. V2 bridge dùng toàn bộ1473 biến thô và parameters riêng mỗi fold. Biến thô sở hữu one-hot/indicator tương ứng; cột toàn thiếu/hằng có thể không tạo cột hiệu dụng nhưng vẫn giữ tọa độ. Mask không rỗng nhưng không có cột hữu hiệu dùng cột0 như code gốc, có cờ trong output.

TOA core giữ nguyên source nhúng: supervisor chốt đầu vòng, cập nhật thành viên tuần tự; sharing với centroid của thành viên tốt hơn; bước cá nhân +/-1% vị trí; clip; nhận cải thiện nghiêm ngặt. Centroid không tự thành thành viên. Decode>=.5; mask rỗng loss2, không fit. J=1-mean(inner Macro-F1)+.01*k/d. Cache nằm ngoài core. N10, tối đa20 vòng, budget300 request, seeds11/22/33; cache hit/centroid tính request. Random thường cùng khởi tạo; Random cùng k kế thừa k của TOA, là đối chứng có điều kiện.

Chọn mask/k xong mới chấm outer. Không chọn seed tốt nhất: trung bình seed trong fold rồi trung bình các fold. SVM dùng decision score; AUC trung bình OvR. SD giữa folds không phải CI95%. Pilot/V2 đã được xem trước thiết kế mở rộng: giữ nhận định development, không mô tả như kiểm định độc lập chưa từng quan sát.

## Những thay đổi engineering công khai

- UTF-8 và LF trên Windows; gzip mới có mtime0, không giả hash lịch sử.
- Input EMA train-only; fingerprint thêm protocol/choices và đầy đủ version; checkpoint ghi atomic, kiểm tra artifact/result.
- Cùng thuật toán cho quick/full, quick chỉ giảm kế hoạch/ngân sách và ghi debug_only.
- Chưa ALF, chưa final holdout evaluation, chưa UI. Những việc này thuộc tuần sau.
