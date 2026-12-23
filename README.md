# Bác sĩ vườn rau

Ứng dụng web miễn phí chẩn đoán bệnh và nhận biết sâu, dịch hại trên rau màu vườn nhà (cà chua, dưa chuột, dưa hấu, dưa lưới, cải, đậu) bằng ảnh. AI (MobileNetV3, ONNX) chạy ngay trên máy người dùng, dùng được khi không có mạng.

- `diseases.json`: thư viện bệnh. `pests.json`: thư viện sâu, dịch hại (mục có `aiOnly` chỉ dùng cho kết quả nhận ảnh).
- `plant_disease.onnx` nhận bệnh; `pest.onnx` nhận sâu, côn trùng và biết ảnh nào không có sâu (lớp `khong_co_sau`). Huấn luyện: `training/train.py`, `training/train_pest.py`.
- `anh-inaturalist.txt`: người chụp và giấy phép từng ảnh iNaturalist đã dùng. Phần lớn là CC-BY-NC, nên không dùng `pest.onnx` cho mục đích thương mại.
- `config.js`: địa chỉ và khóa anon của Supabase để nhận ảnh người dùng gửi. Để trống thì ẩn phần gửi ảnh.
- `setup.sql`: chạy một lần trong Supabase SQL Editor để tạo bảng và kho ảnh (chỉ cho phép thêm).

Dữ liệu huấn luyện: PlantVillage, PlantDoc, iBean (Makerere AI Lab), Cucumber Disease Recognition Dataset và Watermelon Disease Recognition Dataset (Mendeley Data, CC BY 4.0). Ảnh sâu, côn trùng: iNaturalist Open Data, TomatoEbola (MIT), Comprehensive Vegetable Leaf Disease Image Collection (Mendeley rh8c5tgg5k, CC BY 4.0), A Deep Learning Dataset for Tomato Pest Leafminer Tuta absoluta (Zenodo 4305416, CC BY 4.0).
