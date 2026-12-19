# ColonyVision-OS — Mandatory Agent Rules

Mọi phiên AI agent làm việc trong kho mã nguồn **ColonyVision-OS** BẮT BUỘC phải tuân thủ tuyệt đối 5 quy tắc cứng sau:

## 1. Bảo vệ tài nguyên máy cục bộ (Lightweight Local Machine)
- **TUYỆT ĐỐI KHÔNG** cài đặt `torch`, `torchvision`, `ultralytics`, `opencv-python` bản nặng, CUDA, hay bất kỳ thư viện Deep Learning nặng nào trên máy cục bộ.
- **TUYỆT ĐỐI KHÔNG** tải dataset ảnh, tệp nén dữ liệu, hoặc trọng số mô hình (`.pt`, `.pth`, `.onnx`) về máy cục bộ.
- Mọi thư viện ML nặng và công cụ lưu trữ cloud chỉ được khai báo trong `pyproject.toml` dưới `[project.optional-dependencies]` (`ml` và `storage`) để cài trên Google Colab / Kaggle GPU.
- Trên máy cục bộ chỉ được cài các gói frontend nhẹ trong `app/` và chạy kiểm thử bằng thư viện chuẩn Python (`py_compile`, `unittest`).

## 2. Notebook chỉ là lớp điều phối mỏng (Thin Orchestrator)
- **KHÔNG** viết logic huấn luyện, tiền xử lý dữ liệu, tính CFU hay hậu xử lý trực tiếp vào cell của `notebooks/*.ipynb`.
- Mọi logic lõi phải nằm trong gói Python `src/colonyvision/` hoặc `scripts/`, đọc cấu hình từ `configs/*.yaml` và biến môi trường từ `.env`.
- Notebook chỉ gọi lệnh shell / CLI (`python -m colonyvision.train ...`, `python scripts/upload_hf.py ...`) và tuân thủ cấu trúc 4 block chuẩn (GPU & Git -> Env -> Install & Train -> Cloud Upload).

## 3. Tách sạch bản quyền dữ liệu (Strict License Hygiene)
- Mọi bộ dữ liệu mới bổ sung hoặc tham chiếu phải được phân loại rõ ràng trong `docs/dataset_licenses.md`.
- Tách biệt nghiêm ngặt giữa nhóm **mở thương mại** (`CC BY 4.0`, `CC0` — được dùng cho trọng số phát hành chính thức của ColonyVision-OS) và nhóm **phi thương mại** (`CC BY-NC` — chỉ dùng cho thử nghiệm nội bộ/học thuật, không trộn vào bộ trọng số phân phối thương mại).
- Không bao giờ commit dữ liệu ảnh hoặc tệp nhãn lớn vào Git.

## 4. Cổng kiểm duyệt Frontend (`app/`)
- Mọi thay đổi trong thư mục `app/` **BẮT BUỘC** phải vượt qua lệnh `npm run build` (0 lỗi TypeScript và Vite) trước khi báo hoàn thành cho người dùng.
- Giữ nguyên cơ chế `Mock Mode` hoạt động độc lập để có thể kiểm thử giao diện và quy trình Human-in-the-Loop mà không cần tải file `.onnx`.

## 5. Bảo vệ Workspace cục bộ (No Cloud-Synced Repos)
- **TUYỆT ĐỐI KHÔNG** lưu trữ repo Git hoặc chạy `npm install` bên trong thư mục đồng bộ đám mây (Google Drive, OneDrive, Dropbox...) để tránh hỏng chỉ mục `.git` và treo đồng bộ `node_modules`.
- Luôn làm việc trên thư mục cục bộ sạch (ví dụ `C:\dev\colonyvision-os`) và chỉ sử dụng **GitHub** làm nguồn sao lưu mã nguồn chính.
