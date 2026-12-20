import type { ReverseDCFResultDTO } from '../../../api/types'

export interface ReverseDcfProps extends Partial<ReverseDCFResultDTO> {
  shares_outstanding?: number | null
  current_stock_price?: number | null
  terminal_growth_pct?: number | null
  beta?: number | null
}

export interface PiotroskiProps {
  f_score?: number | null
  status?: string
  profitability_points?: number
  leverage_liquidity_points?: number
  operating_efficiency_points?: number
  exclusion_reason?: string | null
}

export interface CapitalQualityProps {
  roic_pct?: number | null
  fcf_margin_pct?: number | null
  fcf_yield_pct?: number | null
  ocf_to_net_income?: number | null
  solvency_score?: number | null
}

export interface SectorKpisProps {
  sector?: string
  sector_name?: string
  sector_health_score?: number | null
  status?: string
  kpis?: Array<{
    name: string
    value: number | null
    unit?: string
    benchmark?: string
    benchmark_status?: string
    definition?: string
    period_basis?: string
  }>
}

export function formatLargeNum(val?: number | null, prefix = '$'): string {
  if (val == null || isNaN(val)) return 'N/A'
  const abs = Math.abs(val)
  if (abs >= 1e12) return `${prefix}${(val / 1e12).toFixed(2)}T`
  if (abs >= 1e9) return `${prefix}${(val / 1e9).toFixed(2)}B`
  if (abs >= 1e6) return `${prefix}${(val / 1e6).toFixed(2)}M`
  return `${prefix}${val.toLocaleString()}`
}
