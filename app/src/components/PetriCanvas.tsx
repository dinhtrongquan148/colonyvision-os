import React, { useEffect, useRef } from "react";
import { ImagePlus, RotateCcw, Sparkles, SlidersHorizontal } from "lucide-react";
import type { ColonyPoint } from "../types/colony";

interface PetriCanvasProps {
  image: HTMLImageElement | null;
  imageName: string;
  visiblePoints: ColonyPoint[];
  confidenceThreshold: number;
  canUndo: boolean;
  onConfidenceChange: (value: number) => void;
  onImageFileSelect: (file: File) => void;
  onLoadSampleImage: () => void;
  onAddPoint: (x: number, y: number) => void;
  onRemovePoint: (id: string) => void;
  onUndo: () => void;
}

export const PetriCanvas: React.FC<PetriCanvasProps> = ({
  image,
  imageName,
  visiblePoints,
  confidenceThreshold,
  canUndo,
  onConfidenceChange,
  onImageFileSelect,
  onLoadSampleImage,
  onAddPoint,
  onRemovePoint,
  onUndo
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !image) return;

    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0);

    const markerRadius = Math.max(6, Math.min(canvas.width, canvas.height) * 0.012);
    const lineWidth = Math.max(2, markerRadius * 0.28);

    for (const pt of visiblePoints) {
      const isManual = pt.source === "manual";
      const stroke = isManual ? "#fbbf24" : "#34d399";
      const fill = isManual ? "rgba(251, 191, 36, 0.24)" : "rgba(52, 211, 153, 0.24)";

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, markerRadius, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = lineWidth;
      ctx.strokeStyle = stroke;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, Math.max(2, markerRadius * 0.26), 0, Math.PI * 2);
      ctx.fillStyle = stroke;
      ctx.fill();
    }
  }, [image, visiblePoints]);

  const mapEventToImageCoords = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas || !image) return null;
    const rect = canvas.getBoundingClientRect();
    const scaleX = image.naturalWidth / rect.width;
    const scaleY = image.naturalHeight / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
      hitRadius: Math.max(12, Math.min(image.naturalWidth, image.naturalHeight) * 0.018)
    };
  };

  const findNearestPoint = (x: number, y: number, maxDist: number): ColonyPoint | null => {
    let best: ColonyPoint | null = null;
    let bestDistSq = maxDist * maxDist;
    for (const pt of visiblePoints) {
      const dx = pt.x - x;
      const dy = pt.y - y;
      const distSq = dx * dx + dy * dy;
      if (distSq <= bestDistSq) {
        bestDistSq = distSq;
        best = pt;
      }
    }
    return best;
  };

  const handleLeftClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const coords = mapEventToImageCoords(event);
    if (!coords) return;

    const hit = findNearestPoint(coords.x, coords.y, coords.hitRadius);
    if (hit) {
      onRemovePoint(hit.id);
    } else {
      onAddPoint(coords.x, coords.y);
    }
  };

  const handleRightClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    event.preventDefault();
    const coords = mapEventToImageCoords(event);
    if (!coords) return;

    const hit = findNearestPoint(coords.x, coords.y, coords.hitRadius * 1.25);
    if (hit) {
      onRemovePoint(hit.id);
    }
  };

  return (
    <section className="flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onImageFileSelect(file);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-3.5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-sky-400"
          >
            <ImagePlus className="h-4 w-4" />
            Tải ảnh đĩa Petri
          </button>

          <button
            type="button"
            onClick={onLoadSampleImage}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-700"
          >
            <Sparkles className="h-4 w-4 text-amber-400" />
            Ảnh đĩa mẫu
          </button>
        </div>

        <button
          type="button"
          onClick={onUndo}
          disabled={!canUndo}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <RotateCcw className="h-4 w-4" />
          Hoàn tác (Undo)
        </button>
      </div>

      {/* Canvas Viewport */}
      <div className="relative flex min-h-[420px] items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
        {image ? (
          <canvas
            ref={canvasRef}
            onClick={handleLeftClick}
            onContextMenu={handleRightClick}
            title="Click chuột trái vào vùng trống để thêm điểm; click lên chấm có sẵn hoặc chuột phải để xóa."
            className="max-h-[68vh] w-auto max-w-full cursor-crosshair select-none object-contain"
          />
        ) : (
          <div className="flex flex-col items-center gap-3 p-8 text-center text-slate-400">
            <p className="text-base font-medium text-slate-200">
              Chưa có ảnh đĩa Petri nào được tải
            </p>
            <p className="max-w-md text-sm">
              Tải ảnh từ máy tính của bạn hoặc nhấn <strong>Ảnh đĩa mẫu</strong> để trải nghiệm
              đếm tự động và hiệu chỉnh Human-in-the-Loop ngay trên trình duyệt.
            </p>
          </div>
        )}
      </div>

      {/* Confidence Threshold & Legend */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-1 flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs font-medium text-slate-300">
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-sky-400" />
              Ngưỡng độ tin cậy (Confidence Threshold)
            </span>
            <span className="font-mono text-sky-400">{(confidenceThreshold * 100).toFixed(0)}%</span>
          </div>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.01}
            value={confidenceThreshold}
            onChange={(e) => onConfidenceChange(Number(e.target.value))}
            className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 accent-sky-400"
          />
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300 sm:border-l sm:border-slate-800 sm:pl-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
            AI phát hiện
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
            Thêm thủ công
          </span>
          {imageName && <span className="truncate max-w-[160px] text-slate-500">{imageName}</span>}
        </div>
      </div>

      <p className="text-xs text-slate-400">
        Thao tác nhanh: <strong>Click chuột trái</strong> vào vùng trống để thêm khuẩn lạc bị sót •{" "}
        <strong>Click lên chấm có sẵn hoặc chuột phải</strong> để xóa điểm nhận nhầm.
      </p>
    </section>
  );
};
