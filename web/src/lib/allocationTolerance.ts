/**
 * Single tolerance (percentage points) for "allocation targets must sum to 100%".
 * Mirrors backend ALLOCATION_SUM_TOLERANCE_PCT in tools/portfolio/domain/constants.py —
 * the UI must not accept a total the API will reject (or the reverse).
 */
export const ALLOCATION_SUM_TOLERANCE = 0.01

// Absorbs binary float noise from summing user-entered decimals (e.g. 33.33 + 33.33 + 33.34).
const FLOAT_NOISE = 1e-9

export function isAllocationSum100(totalPercent: number): boolean {
  return Math.abs(totalPercent - 100) <= ALLOCATION_SUM_TOLERANCE + FLOAT_NOISE
}
