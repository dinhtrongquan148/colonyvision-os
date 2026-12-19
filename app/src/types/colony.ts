export type ColonySource = "ai" | "manual";

export interface ColonyPoint {
  id: string;
  /** Center X coordinate in original image pixels */
  x: number;
  /** Center Y coordinate in original image pixels */
  y: number;
  /** Detection confidence in [0, 1] (1.0 for manual points) */
  confidence: number;
  /** Optional bounding radius in original image pixels */
  radius?: number;
  source: ColonySource;
}

export type DetectorMode = "mock" | "onnx";

export type ExecutionBackend = "mock" | "webgpu" | "wasm";

export interface DetectionResult {
  points: ColonyPoint[];
  backend: ExecutionBackend;
  inferenceMs: number;
}

export type CfuStatus = "TFTC" | "VALID" | "TNTC";

export interface CfuResult {
  count: number;
  dilutionFactor: number;
  platedVolumeMl: number;
  cfuPerMl: number;
  status: CfuStatus;
  warning: string | null;
}
