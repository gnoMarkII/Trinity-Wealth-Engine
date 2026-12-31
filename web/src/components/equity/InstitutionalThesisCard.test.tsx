import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { InstitutionalThesisCard } from './InstitutionalThesisCard'
import type { DeterministicScorecardDTO, InsiderConvictionDTO, PiotroskiBreakdownDTO, ReverseDCFResultDTO, TacticalSetupDTO, ThesisFalsifierDTO } from '../../api/types'
import { parts } from '../../test/parts'

describe('InstitutionalThesisCard', () => {
  const mockScorecard = parts<DeterministicScorecardDTO>({
    core_conviction_score: 8.2,
    execution_readiness_score: 7.5,
    action_stance: 'ACCUMULATE_NOW' as const,
    fundamental_quality_score: 88,
    guidance_expectation_score: 78,
    valuation_margin_score: 80,
    coverage_pct: 100,
    applicable_pillars_count: 4,
  })

  const mockPiotroski = parts<PiotroskiBreakdownDTO>({
    f_score: 8,
    roa_positive: true, cfo_positive: true, delta_roa_positive: true, accrual_quality: true,
    delta_leverage_improved: true, delta_liquidity_improved: false, no_share_dilution: true,
    delta_gross_margin_improved: true, delta_asset_turnover_improved: true,
    is_eligible: true,
    status: 'available',
  })

  const mockReverseDcf = parts<ReverseDCFResultDTO>({
    target_price_12m: 95.5,
    upside_12m_pct: 19.4,
    intrinsic_value_today: 85.0,
    market_implied_growth_pct: 7.5,
    solver_status: 'converged',
    status: 'available',
    is_eligible: true,
  })

  const mockTactical = parts<TacticalSetupDTO>({
    price_stage: 'STAGE_2_MARKUP',
    current_price: 80.0,
    buy_zone_min: 76.0,
    buy_zone_max: 82.0,
    invalidation_stop_loss: 72.0,
    tactical_target_price: 98.0,
    tactical_risk_reward_ratio: 2.25,
    status: 'available',
  })

  const mockInsider = parts<InsiderConvictionDTO>({
    status: 'bullish_cluster',
    data_status: 'available',
    open_market_p_count_90d: 3,
    c_suite_p_count: 2,
  })

  const mockFalsifiers = parts<ThesisFalsifierDTO[]>([
    {
      falsifier_id: 'TEST_MARGIN_FLOOR',
      metric_name: 'Operating Margin',
      condition: 'EBIT margin falls below 25.5%',
      threshold_value: 25.5,
      source_ref: 'json-pointer:///fixed_parameters/base_ebit_margin_pct',
      narrative_explanation: 'Operating margin breakdown falsifier',
    },
  ])

  it('renders Action Stance and Dual Scores correctly', () => {
    render(
      <InstitutionalThesisCard
        scorecard={mockScorecard}
        piotroski={mockPiotroski}
        reverseDcf={mockReverseDcf}
        tactical={mockTactical}
        insider={mockInsider}
        falsifiers={mockFalsifiers}
      />
    )

    expect(screen.getByText('ACCUMULATE NOW')).toBeInTheDocument()
    expect(screen.getByText('8.2')).toBeInTheDocument()
    expect(screen.getByText('7.5')).toBeInTheDocument()
    expect(screen.getByText('8 / 9')).toBeInTheDocument()
    expect(screen.getByText(/Prof: 4\/4 \| Lev: 2\/3 \| Eff: 2\/2/)).toBeInTheDocument()
    expect(screen.getByText('$95.5')).toBeInTheDocument()
    expect(screen.getByText('+19.4%')).toBeInTheDocument()
    expect(screen.getByText('$76 - $82')).toBeInTheDocument()
    expect(screen.getByText(/bullish cluster/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Operating Margin/i).length).toBeGreaterThanOrEqual(1)
  })

  it('uses the listing currency symbol for a Thai stock', () => {
    render(
      <InstitutionalThesisCard
        scorecard={mockScorecard}
        reverseDcf={mockReverseDcf}
        tactical={mockTactical}
        currencySymbol="฿"
      />
    )
    expect(screen.getByText('฿95.5')).toBeInTheDocument()
    expect(screen.getByText('฿76 - ฿82')).toBeInTheDocument()
    expect(screen.getByText('฿72')).toBeInTheDocument()
    expect(screen.queryByText('$95.5')).not.toBeInTheDocument()
  })

  it('scores a partial Piotroski out of the criteria that were tested', () => {
    const partial: PiotroskiBreakdownDTO = {
      ...mockPiotroski,
      f_score: 6,
      roa_positive: true, cfo_positive: true, delta_roa_positive: true, accrual_quality: true,
      delta_leverage_improved: null, delta_liquidity_improved: null, no_share_dilution: true,
      delta_gross_margin_improved: true, delta_asset_turnover_improved: null,
    }
    render(<InstitutionalThesisCard scorecard={mockScorecard} piotroski={partial} />)
    expect(screen.getByText('6 / 6 (partial)')).toBeInTheDocument()
  })

  it('counts Piotroski sub-scores from the stored criteria when the sums are absent', () => {
    const stored = parts<PiotroskiBreakdownDTO>({
      f_score: 4, is_eligible: true, status: 'available',
      roa_positive: true, cfo_positive: true, delta_roa_positive: false, accrual_quality: false,
      delta_leverage_improved: true, delta_liquidity_improved: false, no_share_dilution: true,
      delta_gross_margin_improved: false, delta_asset_turnover_improved: false,
    })
    render(<InstitutionalThesisCard scorecard={mockScorecard} piotroski={stored} />)
    expect(screen.getByText('4 / 9')).toBeInTheDocument()
    expect(screen.getByText('Prof: 2/4 | Lev: 2/3 | Eff: 0/2')).toBeInTheDocument()
  })

  it('renders null if scorecard is missing', () => {
    const { container } = render(<InstitutionalThesisCard scorecard={null} />)
    expect(container.firstChild).toBeNull()
  })
})
