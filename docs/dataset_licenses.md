# Quy tắc Bản quyền Dữ liệu (Dataset License Governance)

Để bảo vệ tính hợp pháp của dự án mã nguồn mở **ColonyVision-OS** (giấy phép **MIT**) và các trọng số `.onnx` phát hành công khai, mọi bộ dữ liệu huấn luyện phải được phân tách nghiêm ngặt theo nhóm giấy phép trước khi đưa vào pipeline.

## 1. Phân loại nhóm bản quyền

| Nhóm | Giấy phép | Quyền sử dụng trong ColonyVision-OS | Ví dụ tiêu biểu |
| :--- | :--- | :--- | :--- |
| **Nhóm A — Mở thương mại (Commercial-Safe)** | `CC BY 4.0`, `CC0`, `MIT`, `Apache-2.0` | **ĐƯỢC PHÉP** dùng để huấn luyện và phát hành công khai trọng số `.onnx` chính thức (kèm ghi công tác giả theo yêu cầu `CC BY 4.0`). | **Makrai Petri Dish Colony Dataset** (`CC BY 4.0`) |
| **Nhóm B — Phi thương mại (Non-Commercial)** | `CC BY-NC 4.0`, `CC BY-NC-SA`, giấy phép học thuật hạn chế | **KHÔNG ĐƯỢC** trộn vào bộ trọng số phát hành chính thức của dự án. Chỉ dùng cho thí nghiệm nghiên cứu nội bộ / đánh giá benchmark tách biệt và phải gắn hậu tố `-nc` nếu lưu riêng. | **AGAR Dataset** (giấy phép học thuật / phi thương mại), các tập dữ liệu bệnh viện có điều khoản NC |

## 2. Quy tắc bắt buộc trong quy trình phát triển
1. **Không trộn chéo (No Cross-Contamination):** Tệp cấu hình `configs/dataset_*.yaml` cho bản phát hành chính thức chỉ được trỏ tới dữ liệu thuộc **Nhóm A**.
2. **Ghi công đầy đủ (Attribution):** Khi phát hành model lên Hugging Face Hub hoặc Cloudflare R2, model card phải ghi rõ tên bộ dữ liệu nguồn, đường dẫn gốc và giấy phép `CC BY 4.0` tương ứng.
3. **Không commit dữ liệu vào Git:** Dù dữ liệu thuộc Nhóm A hay Nhóm B, tuyệt đối không đưa tệp ảnh hoặc thư mục `data/`, `datasets/` vào kho Git. Chỉ lưu cấu hình tham chiếu YAML và script chuẩn hóa `src/colonyvision/data_prep.py`.
4. **Khai báo trước khi thêm mới:** Mọi đề xuất thêm bộ dữ liệu mới phải cập nhật bảng bên dưới trong tài liệu này trước khi hợp nhất (merge).

## 3. Danh mục dữ liệu đang theo dõi

| Bộ dữ liệu | Giấy phép | Nhóm | File cấu hình | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| Makrai Colony Dataset | CC BY 4.0 | Nhóm A (Commercial-Safe) | `configs/dataset_makrai.yaml` | Bộ dữ liệu mặc định cho pipeline huấn luyện công khai |
| *(Bổ sung dữ liệu mới tại đây)* | — | — | — | Cần xác minh giấy phép trước khi thêm |
