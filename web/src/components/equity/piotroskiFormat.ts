const PROFITABILITY = ['roa_positive', 'cfo_positive', 'delta_roa_positive', 'accrual_quality'] as const
const LEVERAGE_LIQUIDITY = ['delta_leverage_improved', 'delta_liquidity_improved', 'no_share_dilution'] as const
const OPERATING_EFFICIENCY = ['delta_gross_margin_improved', 'delta_asset_turnover_improved'] as const
const PIOTROSKI_CRITERIA = [...PROFITABILITY, ...LEVERAGE_LIQUIDITY, ...OPERATING_EFFICIENCY] as const

/**
 * "7 / 9", or "6 / 6 (partial)" when only some criteria had data.
 * A criterion that could not be tested is null in the sidecar; scoring it out of 9 would read as failures.
 */
export function formatPiotroskiScore(piotroski: Record<string, unknown> | null | undefined): string {
  const score = piotroski?.f_score
  if (typeof score !== 'number') return 'N/A'
  const present = PIOTROSKI_CRITERIA.filter((k) => k in (piotroski ?? {}))
  const tested = present.length
    ? present.filter((k) => piotroski?.[k] !== null && piotroski?.[k] !== undefined).length
    : 9
  return tested > 0 && tested < 9 ? `${score} / ${tested} (partial)` : `${score} / 9`
}

/**
 * Sub-score points. The sidecar stores the nine criteria but not the sums (they are Python properties),
 * so count passed criteria; fall back to an explicit points field when an older payload carries one.
 */
export function piotroskiGroupPoints(
  piotroski: Record<string, unknown> | null | undefined,
  group: 'profitability' | 'leverage_liquidity' | 'operating_efficiency',
): number {
  const keys = group === 'profitability' ? PROFITABILITY : group === 'leverage_liquidity' ? LEVERAGE_LIQUIDITY : OPERATING_EFFICIENCY
  if (piotroski && keys.some((k) => k in piotroski)) {
    return keys.filter((k) => piotroski[k] === true).length
  }
  const explicit = piotroski?.[`${group}_points`]
  return typeof explicit === 'number' ? explicit : 0
}
