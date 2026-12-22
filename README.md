# Bác sĩ vườn rau

Ứng dụng web miễn phí chẩn đoán bệnh rau màu vườn nhà (cà chua, dưa chuột, dưa hấu, dưa lưới, cải, đậu) bằng ảnh. AI (MobileNetV3, ONNX) chạy ngay trên máy người dùng, dùng được khi không có mạng.

- `config.js`: địa chỉ và khóa anon của Supabase để nhận ảnh người dùng gửi. Để trống thì ẩn phần gửi ảnh.
- `setup.sql`: chạy một lần trong Supabase SQL Editor để tạo bảng và kho ảnh (chỉ cho phép thêm).

Dữ liệu huấn luyện: PlantVillage, PlantDoc, iBean (Makerere AI Lab), Cucumber Disease Recognition Dataset và Watermelon Disease Recognition Dataset (Mendeley Data, CC BY 4.0).
