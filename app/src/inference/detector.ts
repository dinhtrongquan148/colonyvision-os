import * as ort from "onnxruntime-web";
import type { ColonyPoint, DetectionResult, ExecutionBackend } from "../types/colony";

export interface DetectionOptions {
  /** Minimum confidence score kept by NMS (use a low floor like 0.05 so UI slider filters live) */
  minScore?: number;
  iouThreshold?: number;
}

export interface ColonyDetector {
  readonly name: string;
  detect(image: HTMLImageElement, options?: DetectionOptions): Promise<DetectionResult>;
}

interface RawBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

/**
 * Mock detector for instant UI/UX & Human-in-the-Loop testing without a trained ONNX model.
 */
export class MockColonyDetector implements ColonyDetector {
  readonly name = "MockColonyDetector";

  async detect(image: HTMLImageElement, options?: DetectionOptions): Promise<DetectionResult> {
    const start = performance.now();
    const minScore = options?.minScore ?? 0.05;

    const width = image.naturalWidth || 800;
    const height = image.naturalHeight || 800;
    const cx = width / 2;
    const cy = height / 2;
    const maxRadius = Math.min(width, height) * 0.38;

    let seed = (width * 31 + height * 17) >>> 0;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    const points: ColonyPoint[] = [];
    const totalCandidates = 78;
    for (let i = 0; i < totalCandidates; i += 1) {
      const angle = rand() * Math.PI * 2;
      const dist = Math.sqrt(rand()) * maxRadius;
      const confidence = Number((0.2 + rand() * 0.78).toFixed(3));
      if (confidence < minScore) continue;

      points.push({
        id: `mock-${i + 1}`,
        x: cx + Math.cos(angle) * dist,
        y: cy + Math.sin(angle) * dist,
        confidence,
        radius: 6 + rand() * 6,
        source: "ai"
      });
    }

    const inferenceMs = Math.max(1, performance.now() - start);
    return {
      points,
      backend: "mock",
      inferenceMs
    };
  }
}

/**
 * Browser-native YOLO11n ONNX detector powered by ONNX Runtime Web.
 * Prefers WebGPU and automatically falls back to WebAssembly (WASM).
 */
export class OnnxColonyDetector implements ColonyDetector {
  readonly name = "OnnxColonyDetector";
  private session: ort.InferenceSession | null = null;
  private activeBackend: ExecutionBackend = "wasm";
  private loadedKey: string | null = null;
  private readonly inputSize = 640;

  async loadModel(source: string | ArrayBuffer, cacheKey: string): Promise<ExecutionBackend> {
    if (this.session && this.loadedKey === cacheKey) {
      return this.activeBackend;
    }

    // Prefer WebGPU when available, gracefully fall back to WASM
    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    const attempts: Array<{ providers: ort.InferenceSession.ExecutionProviderConfig[]; backend: ExecutionBackend }> =
      hasWebGpu
        ? [
            { providers: ["webgpu", "wasm"], backend: "webgpu" },
            { providers: ["wasm"], backend: "wasm" }
          ]
        : [{ providers: ["wasm"], backend: "wasm" }];

    let lastError: unknown = null;
    for (const attempt of attempts) {
      try {
        const sessionOptions: ort.InferenceSession.SessionOptions = {
          executionProviders: attempt.providers,
          graphOptimizationLevel: "all"
        };
        this.session =
          typeof source === "string"
            ? await ort.InferenceSession.create(source, sessionOptions)
            : await ort.InferenceSession.create(new Uint8Array(source), sessionOptions);
        this.activeBackend = attempt.backend;
        this.loadedKey = cacheKey;
        return this.activeBackend;
      } catch (err) {
        lastError = err;
      }
    }

    throw new Error(
      `Không thể khởi tạo ONNX Runtime Web session: ${
        lastError instanceof Error ? lastError.message : String(lastError)
      }`
    );
  }

  async detect(image: HTMLImageElement, options?: DetectionOptions): Promise<DetectionResult> {
    if (!this.session) {
      const envUrl = import.meta.env.VITE_MODEL_URL?.trim();
      if (!envUrl) {
        throw new Error(
          "Chưa có model ONNX. Hãy nạp file .onnx từ máy hoặc cấu hình biến VITE_MODEL_URL."
        );
      }
      await this.loadModel(envUrl, envUrl);
    }

    const session = this.session!;
    const minScore = options?.minScore ?? 0.05;
    const iouThreshold = options?.iouThreshold ?? 0.45;
    const start = performance.now();

    const { tensor, scale, padX, padY } = this.preprocess(image);
    const inputName = session.inputNames[0];
    const outputs = await session.run({ [inputName]: tensor });
    const outputTensor = outputs[session.outputNames[0]];

    const boxes = this.decodeYoloOutput(
      outputTensor.data as Float32Array,
      outputTensor.dims,
      minScore
    );
    const kept = nonMaxSuppression(boxes, iouThreshold);

    const points: ColonyPoint[] = kept.map((box, idx) => {
      const x1 = clamp((box.x1 - padX) / scale, 0, image.naturalWidth);
      const y1 = clamp((box.y1 - padY) / scale, 0, image.naturalHeight);
      const x2 = clamp((box.x2 - padX) / scale, 0, image.naturalWidth);
      const y2 = clamp((box.y2 - padY) / scale, 0, image.naturalHeight);
      return {
        id: `onnx-${idx + 1}`,
        x: (x1 + x2) / 2,
        y: (y1 + y2) / 2,
        confidence: Number(box.score.toFixed(4)),
        radius: Math.max(4, Math.min(x2 - x1, y2 - y1) / 2),
        source: "ai"
      };
    });

    return {
      points,
      backend: this.activeBackend,
      inferenceMs: Math.max(1, performance.now() - start)
    };
  }

  private preprocess(image: HTMLImageElement): {
    tensor: ort.Tensor;
    scale: number;
    padX: number;
    padY: number;
  } {
    const size = this.inputSize;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Trình duyệt không hỗ trợ Canvas 2D để tiền xử lý ảnh.");
    }

    const scale = Math.min(size / image.naturalWidth, size / image.naturalHeight);
    const newW = Math.round(image.naturalWidth * scale);
    const newH = Math.round(image.naturalHeight * scale);
    const padX = Math.floor((size - newW) / 2);
    const padY = Math.floor((size - newH) / 2);

    ctx.fillStyle = "rgb(114, 114, 114)";
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(image, padX, padY, newW, newH);

    const imageData = ctx.getImageData(0, 0, size, size).data;
    const planeSize = size * size;
    const floatData = new Float32Array(3 * planeSize);

    for (let i = 0; i < planeSize; i += 1) {
      const base = i * 4;
      floatData[i] = imageData[base] / 255.0;
      floatData[planeSize + i] = imageData[base + 1] / 255.0;
      floatData[2 * planeSize + i] = imageData[base + 2] / 255.0;
    }

    const tensor = new ort.Tensor("float32", floatData, [1, 3, size, size]);
    return { tensor, scale, padX, padY };
  }

  /**
   * Decode YOLO11 ONNX output tensor of shape [1, 4 + numClasses, numBoxes]
   * (or transposed [1, numBoxes, 4 + numClasses]).
   */
  private decodeYoloOutput(
    data: Float32Array,
    dims: readonly number[],
    minScore: number
  ): RawBox[] {
    if (dims.length !== 3) {
      throw new Error(`Định dạng output ONNX không mong đợi: [${dims.join(", ")}]`);
    }

    const d1 = dims[1];
    const d2 = dims[2];
    const channelsFirst = d1 < d2;
    const numChannels = channelsFirst ? d1 : d2;
    const numBoxes = channelsFirst ? d2 : d1;
    const numClasses = Math.max(1, numChannels - 4);

    const boxes: RawBox[] = [];
    for (let i = 0; i < numBoxes; i += 1) {
      const read = (ch: number) => (channelsFirst ? data[ch * numBoxes + i] : data[i * numChannels + ch]);

      let bestScore = 0;
      for (let c = 0; c < numClasses; c += 1) {
        const s = read(4 + c);
        if (s > bestScore) bestScore = s;
      }
      if (bestScore < minScore) continue;

      const cx = read(0);
      const cy = read(1);
      const w = read(2);
      const h = read(3);

      boxes.push({
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
        score: bestScore
      });
    }

    return boxes;
  }
}

export function nonMaxSuppression(boxes: RawBox[], iouThreshold = 0.45): RawBox[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: RawBox[] = [];

  for (const candidate of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (computeIoU(candidate, existing) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(candidate);
    }
  }
  return kept;
}

function computeIoU(a: RawBox, b: RawBox): number {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;
  if (interArea <= 0) return 0;

  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}
