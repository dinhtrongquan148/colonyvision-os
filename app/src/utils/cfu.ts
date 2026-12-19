import type { CfuResult, CfuStatus } from "../types/colony";

export const MIN_VALID_COLONIES = 30;
export const MAX_VALID_COLONIES = 300;

export function classifyColonyCount(count: number): {
  status: CfuStatus;
  warning: string | null;
} {
  if (count < MIN_VALID_COLONIES) {
    return {
      status: "TFTC",
      warning: `Quá ít khuẩn lạc (< ${MIN_VALID_COLONIES}) — độ tin cậy thống kê thấp.`
    };
  }
  if (count > MAX_VALID_COLONIES) {
    return {
      status: "TNTC",
      warning: `Quá nhiều khuẩn lạc (> ${MAX_VALID_COLONIES}) — dễ chồng lấp, nên pha loãng thêm.`
    };
  }
  return {
    status: "VALID",
    warning: null
  };
}

/**
 * Compute CFU/mL = count / (dilutionFactor * platedVolumeMl).
 * Returns null if dilutionFactor or platedVolumeMl is invalid (<= 0 or NaN).
 */
export function calculateCfu(
  count: number,
  dilutionFactor: number,
  platedVolumeMl: number
): CfuResult | null {
  if (
    !Number.isFinite(count) ||
    count < 0 ||
    !Number.isFinite(dilutionFactor) ||
    dilutionFactor <= 0 ||
    !Number.isFinite(platedVolumeMl) ||
    platedVolumeMl <= 0
  ) {
    return null;
  }

  const safeCount = Math.round(count);
  const { status, warning } = classifyColonyCount(safeCount);
  const cfuPerMl = safeCount / (dilutionFactor * platedVolumeMl);

  return {
    count: safeCount,
    dilutionFactor,
    platedVolumeMl,
    cfuPerMl,
    status,
    warning
  };
}

export function formatScientific(value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  return value.toExponential(2);
}
