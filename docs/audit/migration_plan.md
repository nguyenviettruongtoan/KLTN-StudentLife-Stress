# Kế hoạch migration — được xác nhận ngày 2026-10-05

Nguồn quyết định: yêu cầu trong `promptVS.docx`, audit trong cuộc trò chuyện và xác nhận của người dùng. Không thay nhãn, người train/test, frozen folds hoặc thuật toán; không triển khai ALF.

## Thứ tự

1. Kiểm kê và băm nguồn; lưu notebook/Word nguyên byte trong archive/reports. Giữ dataset tại chỗ. File tạm Word không di chuyển.
2. Tạo package `src/studentlife_stress`, entry points, cấu hình project-relative và môi trường riêng. Không push Git.
3. Week4: trích nguyên logic làm sạch, aggregation, nhãn, preprocessing; xuất train-only EMA, kiểm tra danh tính mẫu/folds. Output tái tạo là lần chạy mới, không tự nhận là artifact lịch sử.
4. Week5 V2: tách common/study/artifacts thành module; giữ danh sách ứng viên, thứ tự xử lý hòa, metrics và các nhánh. Bản V1 chỉ lưu bằng chứng báo cáo vì notebook gốc thiếu.
5. Week6: giữ TOA core và hai nhánh Compact58/V2 bridge, đơn vị chọn biến, scalers, fitness, seed, budget. Gom preprocessing và model dùng chung; fitness nằm ngoài core.
6. Test nhỏ: split, train-only preprocessing/KBest, fitness inner-only, mask/seed/budget, hash, checkpoint, quick CLI. Không chạy full TOA chỉ để có số đẹp.
7. README, methodology, experiment log, audit kết quả và giới hạn.

## Mapping nguồn

| Nguồn | Đích | Xử lý |
|---|---|---|
| tuan4.ipynb | notebooks/archive/week04/tuan4.ipynb | Nguyên byte |
| studentlife-c-i-thi-n-tu-n-5.ipynb | notebooks/archive/week05/ | Nguyên byte, current V2 |
| studentlife-tuan6-toa.ipynb | notebooks/archive/week06/ | Nguyên byte |
| BaoCao_TienDo_Tuan4.docx | reports/weekly/week04/ | Nguyên byte |
| BaoCao_TienDo_Tuan5.docx | reports/weekly/week05/ | Nguyên byte, historical V1 |
| BaoCao_TienDo_Tuan6.docx | reports/weekly/week06/ | Nguyên byte |
| KHDL_KLTN_12_chinh_s.docx | reports/proposal/ | Nguyên byte |
| promptVS.docx | docs/audit/promptVS.docx | Nguyên byte |
| dataset/ | dataset/ | Giữ tại chỗ |

## Rủi ro và nguyên tắc xử lý

- Thiếu ZIP đầu ra tuần4/5/6 và notebook tuần5 V1; thiếu tài liệu tuần1–3: UNKNOWN. Không dựng lại lịch sử từ tên file hoặc vài điểm số.
- Hash gzip có thể khác do metadata nén. Bảo toàn hash lịch sử; data tái tạo phải có manifest/hash riêng và xác minh mẫu/folds, không bỏ kiểm tra hash.
- Compact58 tuần6 dùng StandardScaler; V2 dùng RobustScaler hoặc StandardScaler theo nhánh. Không đồng nhất bằng cách đổi thực nghiệm.
- Week5 fallback từng đọc stress của mọi người trước lọc. Bản mới chỉ nhận file EMA của người train được Week4 xuất.
- Fingerprint mới bao gồm code, config, protocol, dữ liệu, môi trường; task dở chạy lại, task xong chỉ resume khi fingerprint khớp.
- Quick là smoke test, không phải kết quả báo cáo; output tách khỏi full và lịch sử.
- Nếu không có đủ bằng chứng tái tạo dữ liệu lịch sử, full historical dừng rõ lý do; không đổi folds/seed để đi tiếp.
