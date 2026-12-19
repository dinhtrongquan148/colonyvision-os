import type { CfuResult, ColonyPoint } from "../types/colony";
import { formatScientific } from "./cfu";

export function exportColoniesCsv(
  points: ColonyPoint[],
  cfu: CfuResult | null,
  imageName: string
): void {
  const lines: string[] = [
    `# ColonyVision-OS Report`,
    `# Image,${JSON.stringify(imageName)}`,
    `# Total Colonies,${points.length}`,
    `# Dilution Factor,${cfu ? cfu.dilutionFactor : ""}`,
    `# Plated Volume (mL),${cfu ? cfu.platedVolumeMl : ""}`,
    `# CFU/mL,${cfu ? formatScientific(cfu.cfuPerMl) : ""}`,
    `# Status,${cfu ? cfu.status : ""}`,
    "id,x_px,y_px,confidence,source"
  ];

  for (const pt of points) {
    lines.push(
      `${pt.id},${pt.x.toFixed(1)},${pt.y.toFixed(1)},${pt.confidence.toFixed(4)},${pt.source}`
    );
  }

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `colonyvision_${sanitizeStem(imageName)}.csv`;
  anchor.click();
  URL.revokeObjectURL(url);
}

export function exportAnnotatedPng(
  image: HTMLImageElement,
  points: ColonyPoint[],
  cfu: CfuResult | null,
  imageName: string
): void {
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.drawImage(image, 0, 0);

  const markerRadius = Math.max(6, Math.min(image.naturalWidth, image.naturalHeight) * 0.011);
  const lineWidth = Math.max(2, markerRadius * 0.28);

  for (const pt of points) {
    const color = pt.source === "manual" ? "#fbbf24" : "#34d399";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, markerRadius, 0, Math.PI * 2);
    ctx.fillStyle = pt.source === "manual" ? "rgba(251, 191, 36, 0.25)" : "rgba(52, 211, 153, 0.25)";
    ctx.fill();
    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = color;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, Math.max(2, markerRadius * 0.25), 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  // Summary badge on top-left
  const summaryText = cfu
    ? `Colonies: ${points.length} | CFU/mL: ${formatScientific(cfu.cfuPerMl)} (${cfu.status})`
    : `Colonies: ${points.length}`;
  const fontSize = Math.max(16, Math.round(image.naturalWidth * 0.022));
  ctx.font = `600 ${fontSize}px ui-sans-serif, system-ui, sans-serif`;
  const textWidth = ctx.measureText(summaryText).width;
  const padX = fontSize * 0.8;
  const padY = fontSize * 0.55;

  ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
  ctx.fillRect(16, 16, textWidth + padX * 2, fontSize + padY * 2);
  ctx.fillStyle = "#f8fafc";
  ctx.fillText(summaryText, 16 + padX, 16 + padY + fontSize * 0.82);

  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `colonyvision_${sanitizeStem(imageName)}_annotated.png`;
    anchor.click();
    URL.revokeObjectURL(url);
  }, "image/png");
}

/**
 * Synthesize a lightweight Petri dish image on canvas so users can test
 * Mock Mode and Human-in-the-Loop editing immediately without an external photo.
 */
export function createSamplePetriDataUrl(size = 800): string {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2;
  const cy = size / 2;
  const dishRadius = size * 0.43;

  // Agar plate gradient
  const grad = ctx.createRadialGradient(cx - 40, cy - 40, dishRadius * 0.1, cx, cy, dishRadius);
  grad.addColorStop(0, "#f6e7c1");
  grad.addColorStop(0.85, "#e6cf99");
  grad.addColorStop(1, "#c9ae72");

  ctx.beginPath();
  ctx.arc(cx, cy, dishRadius, 0, Math.PI * 2);
  ctx.fillStyle = grad;
  ctx.fill();

  // Glass rim
  ctx.lineWidth = 10;
  ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
  ctx.stroke();

  // Draw deterministic simulated colonies on agar
  let seed = 1337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };

  for (let i = 0; i < 68; i += 1) {
    const angle = rand() * Math.PI * 2;
    const dist = Math.sqrt(rand()) * (dishRadius * 0.88);
    const x = cx + Math.cos(angle) * dist;
    const y = cy + Math.sin(angle) * dist;
    const r = 4 + rand() * 8;

    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = i % 5 === 0 ? "rgba(255, 250, 235, 0.92)" : "rgba(248, 244, 224, 0.85)";
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "rgba(180, 145, 85, 0.55)";
    ctx.stroke();
  }

  return canvas.toDataURL("image/png");
}

function sanitizeStem(fileName: string): string {
  const stem = fileName.replace(/\.[^/.]+$/, "");
  return stem.replace(/[^a-zA-Z0-9_-]+/g, "_") || "plate";
}
