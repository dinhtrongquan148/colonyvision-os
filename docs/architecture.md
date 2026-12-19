# Kiến trúc 4 lớp — ColonyVision-OS

ColonyVision-OS được thiết kế theo mô hình **4 lớp tách biệt** nhằm giữ cho kho mã nguồn nhẹ, bảo toàn quyền riêng tư dữ liệu ảnh đĩa Petri và chạy miễn phí / chi phí cực thấp ở quy mô mở.

```mermaid
flowchart LR
    subgraph L1["Lớp 1: GitHub (Code & Config)"]
        GH["Monorepo colonyvision-os<br/>app/ • src/ • configs/ • notebooks/ • docs/"]
    end

    subgraph L3["Lớp 3: Compute (Colab / Kaggle GPU)"]
        NB["01_train_yolo11n_onnx.ipynb<br/>(4-block thin runner)"]
        TR["colonyvision.train<br/>YOLO11n → best.onnx (opset=12)"]
        NB --> TR
    end

    subgraph L2["Lớp 2: Model & Artifact Storage"]
        HF["Hugging Face Hub<br/>Weights (.onnx) + Metrics"]
        R2["Cloudflare R2 (S3 + CDN)<br/>Public best.onnx (CORS)"]
    end

    subgraph L4["Lớp 4: Edge Delivery & Browser Inference"]
        VC["Vercel Static + PWA<br/>COOP / COEP Headers"]
        BR["Trình duyệt người dùng<br/>ONNX Runtime Web (WebGPU → WASM)<br/>+ Human-in-the-Loop Canvas"]
        VC --> BR
    end

    GH -->|git clone / pull| NB
    GH -->|Auto Deploy app/| VC
    TR -->|scripts/upload_hf.py| HF
    TR -->|scripts/upload_r2.py| R2
    R2 -->|VITE_MODEL_URL (.onnx)| BR
    HF -.->|Fallback / Registry| BR
```

## Vai trò từng lớp

| Lớp | Hạ tầng | Trách nhiệm chính | Dữ liệu lưu trữ |
| :--- | :--- | :--- | :--- |
| **1. Source & Governance** | GitHub | Lưu mã nguồn frontend, lõi Python, YAML config, unit test, tài liệu bản quyền | Chỉ text/code (< 5 MB), cấm tuyệt đối ảnh & `.pt`/`.onnx` |
| **2. Artifact & Model CDN** | Hugging Face Hub + Cloudflare R2 | Lưu phiên bản trọng số `.onnx`, chỉ số đánh giá (`mAP`, `precision`, `recall`) và phân phối tệp `.onnx` tốc độ cao cho trình duyệt | File `.onnx`, JSON metrics, model card |
| **3. Training Compute** | Google Colab / Kaggle GPU (T4 16GB) | Tải dataset tạm thời, huấn luyện `yolo11n`, xuất `best.onnx` (`opset=12`, `640x640`, `simplify=True`) và đẩy lên Lớp 2 | Tạm thời trong phiên GPU (ephemeral) |
| **4. Edge Web & Inference** | Vercel + Trình duyệt (ONNX Runtime Web) | Phục vụ PWA tĩnh; suy luận 100% cục bộ trên trình duyệt (WebGPU ưu tiên, tự fallback WASM), hỗ trợ thêm/xóa điểm thủ công và xuất CSV/PNG | Ảnh đĩa Petri **không bao giờ** rời khỏi thiết bị người dùng |

## Luồng xử lý trên trình duyệt (Client-Side Pipeline)
1. Người dùng tải ảnh đĩa Petri (hoặc ảnh mẫu) vào `PetriCanvas`.
2. `MockColonyDetector` (chế độ thử nghiệm) hoặc `OnnxColonyDetector` (WebGPU/WASM) thực hiện:
   - Tiền xử lý: letterbox resize về `640x640`, chuẩn hóa RGB `[0, 1]`, tensor `NCHW float32`.
   - Suy luận: chạy phiên `onnxruntime-web`.
   - Hậu xử lý: giải mã tọa độ hộp/tâm khuẩn lạc từ output YOLO11, lọc theo ngưỡng tin cậy và áp dụng NMS (Non-Maximum Suppression).
3. Người dùng hiệu chỉnh trực tiếp (Human-in-the-Loop): click trái thêm điểm sót, click lên chấm hoặc chuột phải xóa điểm nhầm, Hoàn tác (Undo).
4. `cfu.ts` tính `CFU/mL` tức thời theo quy tắc `30–300` (`TFTC` / `VALID` / `TNTC`) và cho phép xuất báo cáo CSV hoặc ảnh `.png` đã đánh dấu.
