import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import Macro from './Macro'
import { api } from '../api/client'

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return {
    ...actual,
    api: {
      getMacroDashboard: vi.fn(),
      getMacroIndicatorSeries: vi.fn().mockResolvedValue({
        indicator_id: 'cpi',
        label: 'US CPI YoY',
        unit: '%',
        range: '3m',
        points: [
          { observed_at: '2026-07-01', value: 2.9 },
          { observed_at: '2026-09-01', value: 2.6 },
        ],
      }),
      createKanbanCard: vi.fn(),
      dispatchJob: vi.fn(),
      getTreasuryYieldCurve: vi.fn().mockResolvedValue({
        observation_date: '2026-09-26',
        yields: [
          { maturity: '2 Yr', yield_percent: 4.15 },
          { maturity: '10 Yr', yield_percent: 4.25 },
        ],
        spread_10y_2y_bps: 10,
        fetched_at: 1727337600,
        source: 'US Treasury',
        unit: '%',
        is_stale: false,
      }),
      getFinancialStress: vi.fn().mockResolvedValue({
        as_of_date: '2026-09-24',
        published_at: '2026-09-26',
        fsi_value: -1.25,
        regime: 'Below Average Stress',
        categories: [
          { label: 'Credit', value: -0.4 },
          { label: 'Equity Valuation', value: -0.2 },
        ],
        trend_90d: [],
        source: 'OFR',
        data_lag_days: 2,
        is_stale: false,
      }),
      getMetalsCot: vi.fn().mockResolvedValue(null),
      getGlobalPolicyRates: vi.fn().mockResolvedValue({
        as_of_date: '2026-09-26',
        rates: [
          { country: 'US', rate_value: 5.25, rate_type: 'Fed Funds' },
          { country: 'TH', rate_value: 2.5, rate_type: 'BOT Repo' },
        ],
        spreads_vs_bot_repo: { US: 275 },
      }),
      getCommodityVolatility: vi.fn().mockResolvedValue([]),
      getTreasuryAuctionDemand: vi.fn().mockResolvedValue(null),
      getNationalDebt: vi.fn().mockResolvedValue([]),
      getCryptoMacroLiquidity: vi.fn().mockResolvedValue(null),
      getThaiInvestorFlow: vi.fn().mockResolvedValue({
        market: 'SET',
        as_of: '2026-09-26',
        total_value: 45000000000,
        investors: [
          { investor_type: 'Foreign Investors', buy_value: 20000000000, sell_value: 22000000000, net_value: -2000000000 },
        ],
        source: 'Settrade',
        is_stale: false,
      }),
      getThaiRetailGold: vi.fn().mockResolvedValue({
        source: 'GTA Thailand',
        bar: { buy: 41000, sell: 41100 },
        ornament: { buy: 40200, sell: 41600 },
        announced_at: '2026-09-26',
        revision: 1,
        is_stale: false,
      }),
      getThaiMarketValuation: vi.fn().mockResolvedValue({
        market: 'SET',
        pe_ratio: 16.5,
        pbv_ratio: 1.4,
        dividend_yield: 3.2,
        source: 'Settrade',
        is_stale: false,
      }),
      getThaiMarketBreadth: vi.fn().mockResolvedValue({
        market: 'SET',
        gainers: 250,
        losers: 200,
        unchanged: 150,
        source: 'Settrade',
        is_stale: false,
      }),
      getThaiYieldCurve: vi.fn().mockResolvedValue(null),
      getThaiPublicDebt: vi.fn().mockResolvedValue(null),
      getThaiHardData: vi.fn().mockResolvedValue({
        as_of_date: '2026-10-05',
        verified_count: 1,
        total_count: 4,
        is_hard_data_complete: false,
        data_gaps: ['TH_REAL_GDP'],
        records: [
          {
            series_id: 'TH_CPI_YOY',
            indicator_name: 'Thailand Headline CPI YoY',
            thai_label: 'เงินเฟ้อทั่วไปไทย (Headline CPI YoY)',
            value: 2.51,
            prev: 2.82,
            unit: '% YoY',
            frequency: 'Monthly',
            period: '2026-10',
            observed_at: '2026-10-31',
            source_authority: 'BIS SDMX (WS_LONG_CPI)',
            sync_mode: 'keyless_auto',
            status: 'verified',
            is_verified: true,
            cutoff_days: 75,
            gap_reason: '',
            editable: true,
          },
        ],
      }),
      syncThaiHardData: vi.fn().mockResolvedValue({
        as_of_date: '2026-10-05',
        verified_count: 1,
        total_count: 4,
        is_hard_data_complete: false,
        data_gaps: ['TH_REAL_GDP'],
        records: [],
      }),
      recordThaiHardData: vi.fn(),
    },
  }
})

const mockMacroDashboard = {
  overall_regime: 'Goldilocks',
  time_horizon: '12m',
  conviction_level: 'High',
  conviction_rationale: 'Growth is robust while inflation continues to moderate.',
  quant_narrative_alignment: 'Aligned',
  key_assumptions: ['Fed rate cuts expected'],
  regime_probabilities: { Goldilocks: 0.6, Reflation: 0.2, Stagflation: 0.1, Recession: 0.1 },
  warnings: [],
  asset_allocation: [],
  pair_trades: [],
  risk_scenarios: [],
  dashboard_indicators: [
    { indicator_id: 'cpi', label: 'US CPI YoY', display_value: '2.60%', observed_at: '2026-09-30', series_key: 'CPIAUCSL' },
  ],
  evaluated_at: '2026-08-08',
}

describe('Macro Page - Dual Track Cockpit (v5)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
  })

  it('defaults to Easy Mode, renders provenance badges & Macro Vitals, and triggers analysis update', async () => {
    vi.mocked(api.getMacroDashboard).mockResolvedValue(mockMacroDashboard as any)
    vi.mocked(api.createKanbanCard).mockResolvedValue({
      created: true,
      card: {
        card_id: 'macro-card-1',
        title: 'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Analysis)',
        prompt: 'p',
        column_name: 'backlog',
        job_id: null,
        flow: 'manager',
        scope: 'both',
        display_seq: 1,
        discord_notify: true,
        is_verified: true,
        created_at: 1,
        updated_at: 1,
      },
    })
    vi.mocked(api.dispatchJob).mockResolvedValue({
      job_id: 'job-macro-1',
      status: 'running',
      card_id: 'macro-card-1',
      error_message: null,
      current_node: null,
      interrupt_payload: null,
      log_count: 0,
      created_at: 1,
      updated_at: 1,
    })

    render(
      <MemoryRouter>
        <Macro />
      </MemoryRouter>
    )

    expect(screen.getByText('Macro Cockpit (ห้องควบคุมภาวะเศรษฐกิจมหภาค)')).toBeInTheDocument()
    expect(screen.getAllByText('ข้อมูลจากผู้ให้บริการ')[0]).toBeInTheDocument()
    expect(screen.getAllByText('ระบบคำนวณ')[0]).toBeInTheDocument()
    expect(screen.getAllByText('AI วิเคราะห์')[0]).toBeInTheDocument()

    // Global Easy Mode is selected by default
    const easyBtn = screen.getByRole('button', { name: /โหมดอ่านง่าย/i })
    const proBtn = screen.getByRole('button', { name: /โหมดเจาะลึก/i })
    expect(easyBtn).toHaveAttribute('aria-pressed', 'true')
    expect(proBtn).toHaveAttribute('aria-pressed', 'false')

    // Default tab is AI Analysis with Macro Vitals Strip
    await waitFor(() => {
      expect(screen.getAllByText(/Goldilocks/i)[0]).toBeInTheDocument()
      expect(screen.getByText(/ตัวเลขหัวใจเศรษฐกิจ \(Macro Vitals\)/)).toBeInTheDocument()
      expect(screen.getByText(/คำแนะนำจัดสรรสัดส่วนสินทรัพย์/)).toBeInTheDocument()
    })

    // Lazy Tab Loading check: US deep & Thai endpoints NOT fetched while still on AI tab!
    expect(api.getFinancialStress).not.toHaveBeenCalled()
    expect(api.getThaiInvestorFlow).not.toHaveBeenCalled()

    // Toggle to Pro Mode persists in localStorage
    await userEvent.click(proBtn)
    expect(window.localStorage.getItem('macro_view_mode')).toBe('pro')

    // Trigger AI analysis job
    const updateBtn = screen.getByRole('button', { name: /อัปเดตบทวิเคราะห์/ })
    await userEvent.click(updateBtn)

    await waitFor(() => {
      expect(api.createKanbanCard).toHaveBeenCalledWith(
        'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Analysis)',
        'manager',
        'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Intelligence & Regime Analysis) ล่าสุดพร้อมประเมิน Asset Allocation',
        'both'
      )
      expect(api.dispatchJob).toHaveBeenCalledWith(
        'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Intelligence & Regime Analysis) ล่าสุดพร้อมประเมิน Asset Allocation',
        'macro-card-1',
        'manager',
        'both',
        true
      )
      expect(
        screen.getByText('ส่งคำขอวิเคราะห์ภาวะเศรษฐกิจมหภาคเข้า Request Approve แล้ว — กรุณากดยอมรับใน Kanban ก่อนเริ่มรัน')
      ).toBeInTheDocument()
    })
  })

  it('switches across tabs with lazy fetching, auto-compacts AiBriefingCard on Tabs 2-4, and omits deleted ThaiMarketRadarCard', async () => {
    vi.mocked(api.getMacroDashboard).mockResolvedValue(mockMacroDashboard as any)

    render(
      <MemoryRouter>
        <Macro />
      </MemoryRouter>
    )

    // Switch to US tab -> triggers US lazy fetch + auto-compacts AI briefing bar
    await userEvent.click(screen.getByRole('button', { name: /สหรัฐอเมริกา \(US\)/i }))

    await waitFor(() => {
      expect(api.getFinancialStress).toHaveBeenCalledTimes(1)
      expect(screen.getByLabelText('แถบสรุปภาวะเศรษฐกิจแบบย่อ')).toBeInTheDocument()
      expect(screen.getByText('US Treasury Yield Curve (Cross-Section)')).toBeInTheDocument()
      expect(screen.getByText('US Financial Stress Index (OFR FSI)')).toBeInTheDocument()
    })

    // Switch to Thailand tab -> triggers TH lazy fetch + Keyless Hard Data panel (NO legacy ThaiMarketRadarCard!)
    await userEvent.click(screen.getByRole('button', { name: /ประเทศไทย \(TH\)/i }))

    await waitFor(() => {
      expect(api.getThaiInvestorFlow).toHaveBeenCalledTimes(1)
      expect(api.getThaiHardData).toHaveBeenCalledTimes(1)
      expect(screen.getByText(/ตัวชี้วัดเศรษฐกิจจริงของไทย \(Thailand Hard Data\)/)).toBeInTheDocument()
      expect(screen.getByText(/SET 4-Investor Flow/i)).toBeInTheDocument()
      expect(screen.getByText(/SET Market Breadth/i)).toBeInTheDocument()
      expect(screen.queryByText('Thailand Market Radar & Stance')).not.toBeInTheDocument()
      expect(screen.queryByText('TERMINAL V2')).not.toBeInTheDocument()
    })

    // Switch to Cross-Border tab
    await userEvent.click(screen.getByRole('button', { name: /ความเชื่อมโยง US–TH/i }))

    await waitFor(() => {
      expect(screen.getByText(/Fed Funds vs BoT 1D Repo/i)).toBeInTheDocument()
      expect(screen.getByText(/US 10Y Yield vs Foreign SET Flow/i)).toBeInTheDocument()
    })
  })

  it('isolates AI failure so market observables remain visible on US fallback tab', async () => {
    vi.mocked(api.getMacroDashboard).mockRejectedValue(new Error('Strategy snapshot not found'))

    render(
      <MemoryRouter>
        <Macro />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByText('US Treasury Yield Curve (Cross-Section)')).toBeInTheDocument()
      expect(screen.getByText('US Financial Stress Index (OFR FSI)')).toBeInTheDocument()
    })
  })

  it('defaults font scale to comfortable (112%) and supports A+/A-/reset with localStorage persistence', async () => {
    vi.mocked(api.getMacroDashboard).mockResolvedValue(mockMacroDashboard as any)

    render(
      <MemoryRouter>
        <Macro />
      </MemoryRouter>
    )

    const scalable = screen.getByTestId('macro-scalable-region')
    const decBtn = screen.getByRole('button', { name: 'ลดขนาดตัวอักษร' })
    const incBtn = screen.getByRole('button', { name: 'ขยายขนาดตัวอักษร' })

    // Default = comfortable (112%)
    expect(scalable).toHaveAttribute('data-font-scale', 'comfortable')
    expect(screen.getByText('112%')).toBeInTheDocument()

    // Step up to large (124%) -> xl (134%, disabled)
    await userEvent.click(incBtn)
    expect(scalable).toHaveAttribute('data-font-scale', 'large')
    expect(screen.getByText('124%')).toBeInTheDocument()
    expect(window.localStorage.getItem('macro_font_scale')).toBe('large')

    await userEvent.click(incBtn)
    expect(scalable).toHaveAttribute('data-font-scale', 'xl')
    expect(screen.getByText('134%')).toBeInTheDocument()
    expect(incBtn).toBeDisabled()

    // Click center readout to reset back to recommended comfortable (112%)
    await userEvent.click(screen.getByText('134%'))
    expect(scalable).toHaveAttribute('data-font-scale', 'comfortable')
    expect(screen.getByText('112%')).toBeInTheDocument()

    // Step down to normal (100%) -> compact (92%, disabled)
    await userEvent.click(decBtn)
    expect(scalable).toHaveAttribute('data-font-scale', 'normal')
    expect(screen.getByText('100%')).toBeInTheDocument()

    await userEvent.click(decBtn)
    expect(scalable).toHaveAttribute('data-font-scale', 'compact')
    expect(screen.getByText('92%')).toBeInTheDocument()
    expect(decBtn).toBeDisabled()
    expect(window.localStorage.getItem('macro_font_scale')).toBe('compact')
  })
})
