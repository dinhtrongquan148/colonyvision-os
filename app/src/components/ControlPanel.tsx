import React, { useRef } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FileSpreadsheet,
  Play,
  Upload
} from "lucide-react";
import type { CfuResult, DetectorMode, ExecutionBackend } from "../types/colony";
import { formatScientific } from "../utils/cfu";

interface ControlPanelProps {
  mode: DetectorMode;
  backend: ExecutionBackend | null;
  inferenceMs: number | null;
  isRunning: boolean;
  errorMessage: string | null;
  onnxFileName: string | null;
  hasImage: boolean;
  totalCount: number;
  aiCount: number;
  manualCount: number;
  dilutionInput: string;
  volumeInput: string;
  cfuResult: CfuResult | null;
  onModeChange: (mode: DetectorMode) => void;
  onOnnxFileSelect: (file: File) => void;
  onRunDetection: () => void;
  onDilutionChange: (value: string) => void;
  onVolumeChange: (value: string) => void;
  onExportCsv: () => void;
  onExportPng: () => void;
}

export const ControlPanel: React.FC<ControlPanelProps> = ({
  mode,
  backend,
  inferenceMs,
  isRunning,
  errorMessage,
  onnxFileName,
  hasImage,
  totalCount,
  aiCount,
  manualCount,
  dilutionInput,
  volumeInput,
  cfuResult,
  onModeChange,
  onOnnxFileSelect,
  onRunDetection,
  onDilutionChange,
  onVolumeChange,
  onExportCsv,
  onExportPng
}) => {
  const onnxInputRef = useRef<HTMLInputElement | null>(null);
  const envModelUrl = import.meta.env.VITE_MODEL_URL?.trim();

  const statusStyles =
    cfuResult?.status === "VALID"
      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
      : cfuResult?.status === "TNTC"
        ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
        : "border-amber-500/40 bg-amber-500/10 text-amber-300";

  return (
    <aside className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
      {/* Detector Mode */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Chế độ suy luận
          </h2>
          {backend && (
            <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-xs font-mono text-sky-300">
              <Cpu className="h-3 w-3" />
              {backend.toUpperCase()}
              {inferenceMs !== null ? ` • ${inferenceMs.toFixed(0)}ms` : ""}
            </span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2 rounded-xl bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => onModeChange("mock")}
            className={`rounded-lg py-2 text-sm font-semibold transition ${
              mode === "mock"
                ? "bg-sky-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Mock Mode
          </button>
          <button
            type="button"
            onClick={() => onModeChange("onnx")}
            className={`rounded-lg py-2 text-sm font-semibold transition ${
              mode === "onnx"
                ? "bg-sky-500 text-slate-950 shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            ONNX Model
          </button>
        </div>

        {mode === "onnx" && (
          <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300">
            <input
              ref={onnxInputRef}
              type="file"
              accept=".onnx"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onOnnxFileSelect(file);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => onnxInputRef.current?.click()}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-sky-500 hover:text-sky-300"
            >
              <Upload className="h-3.5 w-3.5" />
              {onnxFileName ? `Đã nạp: ${onnxFileName}` : "Nạp file .onnx thủ công"}
            </button>
            <p className="truncate text-[11px] text-slate-500">
              {envModelUrl
                ? `VITE_MODEL_URL: ${envModelUrl}`
                : "Chưa cấu hình VITE_MODEL_URL — hãy nạp file .onnx từ máy."}
            </p>
          </div>
        )}

        <button
          type="button"
          onClick={onRunDetection}
          disabled={!hasImage || isRunning}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Play className="h-4 w-4" />
          {isRunning ? "Đang phân tích trên trình duyệt..." : "Chạy đếm khuẩn lạc"}
        </button>

        {errorMessage && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {errorMessage}
          </div>
        )}
      </div>

      <hr className="border-slate-800" />

      {/* CFU Parameters */}
      <div className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Thông số tính CFU/mL
        </h2>

        <div className="grid grid-cols-2 gap-3">
          <label className="flex flex-col gap-1 text-xs text-slate-400">
            <span>Hệ số pha loãng</span>
            <input
              type="text"
              value={dilutionInput}
              onChange={(e) => onDilutionChange(e.target.value)}
              placeholder="1e-4"
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
            />
          </label>

          <label className="flex flex-col gap-1 text-xs text-slate-400">
            <span>Thể tích cấy (mL)</span>
            <input
              type="number"
              step="0.01"
              min="0.001"
              value={volumeInput}
              onChange={(e) => onVolumeChange(e.target.value)}
              placeholder="0.1"
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100 focus:border-sky-500 focus:outline-none"
            />
          </label>
        </div>
      </div>

      {/* Live Report Card */}
      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/80 p-4">
        <div className="flex items-end justify-between">
          <div>
            <p className="text-xs uppercase tracking-wide text-slate-400">Tổng số khuẩn lạc</p>
            <p className="text-4xl font-bold tracking-tight text-white">{totalCount}</p>
          </div>
          <div className="text-right text-xs text-slate-400">
            <p>
              AI: <span className="font-mono text-emerald-400">{aiCount}</span>
            </p>
            <p>
              Thủ công: <span className="font-mono text-amber-400">{manualCount}</span>
            </p>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-900/90 p-3">
          <p className="text-xs text-slate-400">Mật độ ước tính (CFU/mL)</p>
          <p className="mt-0.5 font-mono text-2xl font-bold text-sky-400">
            {cfuResult ? formatScientific(cfuResult.cfuPerMl) : "—"}
          </p>
        </div>

        {cfuResult && (
          <div className={`flex items-start gap-2 rounded-lg border p-2.5 text-xs ${statusStyles}`}>
            {cfuResult.status === "VALID" ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
            ) : (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            )}
            <div>
              <span className="font-bold">Trạng thái: {cfuResult.status}</span>
              <p className="mt-0.5 opacity-90">
                {cfuResult.warning ?? "Nằm trong khoảng đếm chuẩn 30–300 khuẩn lạc."}
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Export Actions */}
      <div className="mt-auto grid grid-cols-2 gap-2.5 pt-2">
        <button
          type="button"
          onClick={onExportCsv}
          disabled={!hasImage}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2.5 text-sm font-medium text-slate-100 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <FileSpreadsheet className="h-4 w-4 text-emerald-400" />
          Xuất CSV
        </button>

        <button
          type="button"
          onClick={onExportPng}
          disabled={!hasImage}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2.5 text-sm font-medium text-slate-100 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Download className="h-4 w-4 text-sky-400" />
          Lưu ảnh (.png)
        </button>
      </div>
    </aside>
  );
};
