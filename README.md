# ColonyVision-OS

Nền tảng mã nguồn mở đếm khuẩn lạc trên đĩa Petri chạy trực tiếp trên trình duyệt bằng **ONNX Runtime Web** (WebGPU / WebAssembly) với quy trình kiểm duyệt **Human-in-the-Loop**, huấn luyện mô hình **YOLO11n** trên Google Colab / Kaggle GPU.

## 1. Mục tiêu
- Cung cấp công cụ đếm khuẩn lạc miễn phí, riêng tư (ảnh không rời khỏi trình duyệt), cài đặt được như PWA và hoạt động ổn định trên máy tính lẫn điện thoại.
- Kết hợp suy luận AI tự động với chỉnh sửa thủ công trực tiếp trên ảnh (thêm điểm sót, xóa điểm nhầm, hoàn tác, lọc ngưỡng độ tin cậy) và tính toán `CFU/mL` tức thời theo quy tắc vi sinh chuẩn `30–300` (`TFTC` / `VALID` / `TNTC`).
- Tách bạch hoàn toàn môi trường phát triển cục bộ siêu nhẹ khỏi hạ tầng huấn luyện GPU và lưu trữ trọng số đám mây.

## 2. Dữ liệu & Lưu trữ
- **Kiến trúc 4 lớp:** Chi tiết xem tại [docs/architecture.md](docs/architecture.md).
  1. **GitHub:** Chỉ lưu mã nguồn, cấu hình YAML, notebook điều phối mỏng và tài liệu (chặn tuyệt đối dữ liệu ảnh & trọng số `.pt`/`.onnx`).
  2. **Hugging Face Hub & Cloudflare R2:** Lưu trữ trọng số `.onnx`, báo cáo chỉ số huấn luyện và phát hành URL công khai (`VITE_MODEL_URL`) cho trình duyệt tải trực tiếp.
  3. **Google Colab / Kaggle GPU:** Chạy `notebooks/01_train_yolo11n_onnx.ipynb` để huấn luyện `yolo11n`, xuất `best.onnx` (`opset=12`, `imgsz=640`) và đẩy thẳng lên cloud.
  4. **Vercel + Browser (ONNX Runtime Web):** Phục vụ ứng dụng web tĩnh PWA (`app/`) và thực thi suy luận ngay trên trình duyệt người dùng.
- **Bản quyền dữ liệu:** Phân tách nghiêm ngặt giữa nhóm mở thương mại (`CC BY 4.0` / `CC0`, ví dụ bộ Makrai) và nhóm phi thương mại (`CC BY-NC`). Xem quy tắc đầy đủ tại [docs/dataset_licenses.md](docs/dataset_licenses.md).

## 3. Lệnh chạy

### Chạy Web App cục bộ (chế độ Mock có sẵn, không cần GPU / model)
```bash
cd app
npm install
npm run dev
```

### Kiểm tra build Frontend
```bash
cd app
npm run build
```

### Kiểm thử lõi Python (không cần cài PyTorch)
```bash
# Kiểm tra cú pháp
python -m py_compile src/colonyvision/*.py scripts/*.py

# Chạy unit test tính CFU/mL
PYTHONPATH=src python -m unittest discover -s tests
```

### Huấn luyện trên Google Colab / Kaggle GPU
Mở [notebooks/01_train_yolo11n_onnx.ipynb](notebooks/01_train_yolo11n_onnx.ipynb), cung cấp tệp `.env` theo mẫu `.env.example` và chạy lần lượt 4 block (GPU & Git -> Env -> `pip install -e ".[ml,storage]"` & `python -m colonyvision.train --config configs/train_yolo11n.yaml` -> Upload HF Hub / R2).

## 4. Deploy
1. Đẩy tệp `best.onnx` lên Cloudflare R2 (`scripts/upload_r2.py`) hoặc Hugging Face Hub (`scripts/upload_hf.py`) và bật CORS cho domain frontend.
2. Import kho GitHub vào **Vercel** với **Root Directory** là `app`.
3. Thiết lập biến môi trường `VITE_MODEL_URL` trên Vercel trỏ tới URL công khai của tệp `.onnx` (có thể bỏ trống nếu chỉ chạy thử ở chế độ `Mock Mode` hoặc cho người dùng tự nạp file `.onnx`).
4. Tệp `app/vercel.json` đã cấu hình sẵn header `COOP`/`COEP (credentialless)` cho WebAssembly/ONNX Runtime Web và rewrite cho SPA.
