# Bác sĩ vườn rau

Ứng dụng web miễn phí chẩn đoán bệnh, thiếu dinh dưỡng và nhận biết sâu, dịch hại trên rau màu vườn nhà (cà chua, dưa chuột, dưa hấu, dưa lưới, cải, đậu) bằng ảnh. AI (MobileNetV3, ONNX) chạy ngay trên máy người dùng, dùng được khi không có mạng.

- `diseases.json`: thư viện bệnh. `pests.json`: thư viện sâu, dịch hại (mục có `aiOnly` chỉ dùng cho kết quả nhận ảnh). `nutrition.json`: thiếu, thừa dinh dưỡng và tình trạng phát triển. Nhãn "AI nhận ảnh" tự lấy từ `labels.json`, `pest_labels.json`.
- `plant_disease.onnx` nhận bệnh, thiếu dinh dưỡng và hỏng quả; `pest.onnx` nhận sâu, côn trùng và biết ảnh nào không có sâu (lớp `khong_co_sau`). Huấn luyện: `training/make_plant_list.py`, `training/make_pest_list.py` xếp ảnh, rồi `training/train.py`. Kết quả đo: `training/report_*.json`.
- `anh-inaturalist.txt`: người chụp và giấy phép từng ảnh iNaturalist đã dùng. Phần lớn là CC-BY-NC, nên không dùng `pest.onnx` cho mục đích thương mại.
- `config.js`: địa chỉ và khóa anon của Supabase để nhận ảnh người dùng gửi. Để trống thì ẩn phần gửi ảnh.
- `setup.sql`: chạy một lần trong Supabase SQL Editor để tạo bảng và kho ảnh (chỉ cho phép thêm).

Dữ liệu huấn luyện và giấy phép: `nguon-anh.txt`.
