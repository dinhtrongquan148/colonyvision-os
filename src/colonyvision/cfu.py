"""Standard microbiology CFU/mL calculation and 30-300 countable range rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class CfuStatus(str, Enum):
    """Countability classification based on the 30-300 colony rule."""

    TFTC = "TFTC"    # Too Few To Count (< 30)
    VALID = "VALID"  # Statistically reliable range (30 - 300)
    TNTC = "TNTC"    # Too Numerous To Count (> 300)


@dataclass(frozen=True)
class CfuResult:
    """Computed CFU/mL result with status classification and guidance."""

    count: int
    dilution_factor: float
    plated_volume_ml: float
    cfu_per_ml: float
    status: CfuStatus
    warning: str | None = None

    @property
    def scientific_notation(self) -> str:
        """Format CFU/mL in concise scientific notation (e.g., 1.25e+06)."""
        return f"{self.cfu_per_ml:.2e}"


def classify_count(
    count: int,
    *,
    min_valid: int = 30,
    max_valid: int = 300,
) -> tuple[CfuStatus, str | None]:
    """Classify colony count using the standard 30-300 countable range."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer.")
    if min_valid < 0 or max_valid <= min_valid:
        raise ValueError("Invalid countable range thresholds.")

    if count < min_valid:
        return (
            CfuStatus.TFTC,
            f"Too Few To Count (< {min_valid} colonies). Statistical uncertainty is high.",
        )
    if count > max_valid:
        return (
            CfuStatus.TNTC,
            f"Too Numerous To Count (> {max_valid} colonies). Overlapping colonies may undercount; use a higher dilution.",
        )
    return (CfuStatus.VALID, None)


def calculate_cfu(
    count: int,
    dilution_factor: float,
    plated_volume_ml: float = 0.1,
    *,
    min_valid: int = 30,
    max_valid: int = 300,
) -> CfuResult:
    """Compute CFU/mL = count / (dilution_factor * plated_volume_ml).

    Args:
        count: Number of counted colonies on the Petri dish (>= 0).
        dilution_factor: Dilution factor as a positive decimal (e.g., 1e-4 for 10^-4).
        plated_volume_ml: Plated sample volume in milliliters (e.g., 0.1 mL).
        min_valid: Lower bound of the countable range (default: 30).
        max_valid: Upper bound of the countable range (default: 300).

    Returns:
        CfuResult containing computed CFU/mL, status (TFTC/VALID/TNTC), and warning.
    """
    status, warning = classify_count(count, min_valid=min_valid, max_valid=max_valid)

    if not math.isfinite(dilution_factor) or dilution_factor <= 0:
        raise ValueError("dilution_factor must be a finite positive number (e.g., 1e-4).")
    if not math.isfinite(plated_volume_ml) or plated_volume_ml <= 0:
        raise ValueError("plated_volume_ml must be a finite positive number (e.g., 0.1).")

    cfu_per_ml = count / (dilution_factor * plated_volume_ml)
    return CfuResult(
        count=count,
        dilution_factor=dilution_factor,
        plated_volume_ml=plated_volume_ml,
        cfu_per_ml=cfu_per_ml,
        status=status,
        warning=warning,
    )
