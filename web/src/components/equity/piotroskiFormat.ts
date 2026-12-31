import type { PiotroskiBreakdownDTO } from '../../api/types'

const PROFITABILITY = ['roa_positive', 'cfo_positive', 'delta_roa_positive', 'accrual_quality'] as const
const LEVERAGE_LIQUIDITY = ['delta_leverage_improved', 'delta_liquidity_improved', 'no_share_dilution'] as const
const OPERATING_EFFICIENCY = ['delta_gross_margin_improved', 'delta_asset_turnover_improved'] as const
const PIOTROSKI_CRITERIA = [...PROFITABILITY, ...LEVERAGE_LIQUIDITY, ...OPERATING_EFFICIENCY] as const

/**
 * "7 / 9", or "6 / 6 (partial)" when only some criteria had data.
 * A criterion that could not be tested is null; scoring it out of 9 would read as failures.
 */
export function formatPiotroskiScore(piotroski: PiotroskiBreakdownDTO | null | undefined): string {
  if (piotroski?.f_score == null) return 'N/A'
  const tested = PIOTROSKI_CRITERIA.filter((k) => piotroski[k] != null).length
  return tested > 0 && tested < 9 ? `${piotroski.f_score} / ${tested} (partial)` : `${piotroski.f_score} / 9`
}

/** Points of one group. The analysis stores the nine criteria but not the sums. */
export function piotroskiGroupPoints(
  piotroski: PiotroskiBreakdownDTO | null | undefined,
  group: 'profitability' | 'leverage_liquidity' | 'operating_efficiency',
): number {
  const keys = group === 'profitability' ? PROFITABILITY : group === 'leverage_liquidity' ? LEVERAGE_LIQUIDITY : OPERATING_EFFICIENCY
  return keys.filter((k) => piotroski?.[k] === true).length
}
