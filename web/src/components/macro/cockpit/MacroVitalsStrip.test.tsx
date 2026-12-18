import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { MacroVitalsStrip } from './MacroVitalsStrip'
import { api } from '../../../api/client'
import type { MacroDashboardDTO, TreasuryYieldCurveDTO } from '../../../api/types'

const mockAiData: MacroDashboardDTO = {
  evaluated_at: '2026-10-05',
  overall_regime: 'Reflation',
  dashboard_indicators: [
    { indicator_id: 'cpi', label: 'US CPI (YoY)', display_value: '2.75%', observed_at: '2026-09-30', series_key: 'CPIAUCSL' },
    { indicator_id: 'gdp', label: 'US Real GDP YoY', display_value: '2.40%', observed_at: '2026-09-30', series_key: 'GDPC1' },
    { indicator_id: 'vix', label: 'VIX Fear Index', display_value: '17.8', observed_at: '2026-10-05', series_key: '^VIX' },
    { indicator_id: 'fx', label: 'USD/THB', display_value: '34.25', observed_at: '2026-10-05', series_key: 'THB=X' },
    { indicator_id: 'hy', label: 'US High Yield Bond Spread', display_value: '3.20%', observed_at: '2026-10-04', series_key: 'BAMLH0A0HYM2' },
    { indicator_id: 'tips', label: 'US 10Y Real Yield (TIPS)', display_value: '2.05%', observed_at: '2026-10-04', series_key: 'DFII10' },
    { indicator_id: 'erp', label: 'S&P 500 Equity Risk Premium', display_value: '0.35%', observed_at: '2026-10-04', series_key: 'OBS_ERP_GSPC' },
  ],
} as unknown as MacroDashboardDTO

const mockYieldCurve: TreasuryYieldCurveDTO = {
  observation_date: '2026-10-05',
  yields: [
    { maturity: '2 Yr', yield_percent: 4.1 },
    { maturity: '10 Yr', yield_percent: 4.45 },
  ],
  spread_10y_2y_bps: 35,
  fetched_at: 1727337600,
  source: 'US Treasury',
  unit: '%',
  is_stale: false,
}

const mockPolicyRates = {
  as_of_date: '2026-10-05',
  rates: [
    {
      country: 'US',
      rate_value: 4.75,
      rate_type: 'Fed Funds',
      effective_date: '2026-09-18',
      currency: 'USD',
      central_bank: 'Federal Reserve',
    },
    {
      country: 'TH',
      rate_value: 2.25,
      rate_type: 'BOT Repo',
      effective_date: '2026-08-21',
      currency: 'THB',
      central_bank: 'Bank of Thailand',
    },
  ],
  spreads_vs_bot_repo: { US: 250 },
}

describe('MacroVitalsStrip', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('renders 6 Core Vitals in Easy Mode and 9 Vitals (including Pro institutional metrics) in Pro Mode', () => {
    const { rerender } = render(
      <MacroVitalsStrip
        aiData={mockAiData}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="easy"
      />
    )

    expect(screen.getByText('สรุป 6 ตัวหลัก')).toBeInTheDocument()
    expect(screen.getByText('เงินเฟ้อสหรัฐฯ (US CPI YoY)')).toBeInTheDocument()
    expect(screen.getByText('การเติบโตสหรัฐฯ (US Real GDP)')).toBeInTheDocument()
    expect(screen.getByText('ดอกเบี้ยนโยบาย (Fed / กนง.)')).toBeInTheDocument()
    expect(screen.getByText('US 10Y Bond Yield')).toBeInTheDocument()
    expect(screen.getByText('ดัชนีความกลัวโลก (VIX)')).toBeInTheDocument()
    expect(screen.getByText('ค่าเงินบาท (USD/THB)')).toBeInTheDocument()
    expect(screen.queryByText('ส่วนต่างหุ้นกู้เสี่ยงสูง (HY OAS)')).not.toBeInTheDocument()

    // Pro Mode unlocks 3 institutional vitals
    rerender(
      <MacroVitalsStrip
        aiData={mockAiData}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="pro"
      />
    )
    expect(screen.getByText('แสดง 9 ตัว (รวม Pro)')).toBeInTheDocument()
    expect(screen.getByText('ส่วนต่างหุ้นกู้เสี่ยงสูง (HY OAS)')).toBeInTheDocument()
    expect(screen.getByText('ดอกเบี้ยแท้จริง 10 ปี (TIPS Real Yield)')).toBeInTheDocument()
    expect(screen.getByText('ส่วนชดเชยความเสี่ยงหุ้นสหรัฐฯ (ERP)')).toBeInTheDocument()
  })

  it('expands card on click to lazily fetch historical sparkline + period delta and switches 3m/1y range', async () => {
    const getSeriesSpy = vi.spyOn(api, 'getMacroIndicatorSeries').mockImplementation(async (id, range) => ({
      indicator_id: id,
      label: 'US CPI (YoY)',
      unit: '%',
      range: range || '3m',
      points:
        range === '1y'
          ? [
              { observed_at: '2025-10-01', value: 3.4 },
              { observed_at: '2026-09-30', value: 2.75 },
            ]
          : [
              { observed_at: '2026-07-01', value: 3.0 },
              { observed_at: '2026-09-30', value: 2.75 },
            ],
    } as any))

    const user = userEvent.setup()
    render(
      <MacroVitalsStrip
        aiData={mockAiData}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="easy"
      />
    )

    // Before click: zero series fetches
    expect(getSeriesSpy).not.toHaveBeenCalled()

    // Click CPI card
    const cpiBtn = screen.getByRole('button', { name: /เงินเฟ้อสหรัฐฯ \(US CPI YoY\)/i })
    await user.click(cpiBtn)

    await waitFor(() => {
      expect(getSeriesSpy).toHaveBeenCalledWith('cpi', '3m')
      expect(screen.getByText('มันคืออะไร:')).toBeInTheDocument()
      expect(screen.getByText('วิธีดู:')).toBeInTheDocument()
      expect(screen.getByText('กระทบเงินเรายังไง:')).toBeInTheDocument()
      expect(screen.getByRole('img', { name: /กราฟแนวโน้ม US CPI/ })).toBeInTheDocument()
      expect(screen.getByText(/↓ -0\.25 %/)).toBeInTheDocument()
    })

    // Switch sparkline range to 1 ปี
    await user.click(screen.getByRole('button', { name: '1 ปี' }))
    await waitFor(() => {
      expect(getSeriesSpy).toHaveBeenCalledWith('cpi', '1y')
      expect(screen.getByText(/↓ -0\.65 %/)).toBeInTheDocument()
    })
  })

  it('safely renders live US 10Y and Fed/BoT cards even when aiData is null', () => {
    render(
      <MacroVitalsStrip
        aiData={null}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="easy"
      />
    )
    expect(screen.getByText('ดอกเบี้ยนโยบาย (Fed / กนง.)')).toBeInTheDocument()
    expect(screen.getByText('4.75% / 2.25%')).toBeInTheDocument()
    expect(screen.getByText('US 10Y Bond Yield')).toBeInTheDocument()
    expect(screen.getByText('4.45%')).toBeInTheDocument()
  })

  it('resolves Pro Institutional Vitals (HY OAS, TIPS, S&P 500 ERP) from observable_registry when absent from dashboard_indicators', () => {
    const registryOnlyAiData = {
      evaluated_at: '2026-12-01T21:34:35',
      overall_regime: 'Reflation',
      dashboard_indicators: [
        { indicator_id: 'obs_dfii10', label: '10-Year Real Yield (TIPS)', display_value: '2.79 %', observed_at: '2026-11-27', series_key: 'DFII10' },
      ],
      observable_registry: {
        obs_country_macro_snapshot_bamlh0a0hym2_20261201: {
          observable_id: 'obs_country_macro_snapshot_bamlh0a0hym2_20261201',
          canonical_name: 'High Yield Bond Spread',
          value: '3.68 % pts',
          observed_at: '2026-11-27',
          is_valid: true,
        },
        obs_erp_gspc: {
          observable_id: 'obs_erp_gspc',
          canonical_name: 'S&P 500 Equity Risk Premium',
          value: '-0.12',
          observed_at: '2026-12-01',
          is_valid: true,
        },
      },
    } as unknown as MacroDashboardDTO

    render(
      <MacroVitalsStrip
        aiData={registryOnlyAiData}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="pro"
      />
    )

    expect(screen.getByText('ส่วนต่างหุ้นกู้เสี่ยงสูง (HY OAS)')).toBeInTheDocument()
    expect(screen.getByText('3.68%')).toBeInTheDocument()
    expect(screen.getByText('ดอกเบี้ยแท้จริง 10 ปี (TIPS Real Yield)')).toBeInTheDocument()
    expect(screen.getByText('2.79%')).toBeInTheDocument()
    expect(screen.getByText('ส่วนชดเชยความเสี่ยงหุ้นสหรัฐฯ (ERP)')).toBeInTheDocument()
    expect(screen.getByText('-0.12%')).toBeInTheDocument()
  })

  it('never confuses Euro Area CPI with US inflation and prefers US Core PCE (PCEPILFE) when US CPI is absent', () => {
    const euroFirstAiData = {
      evaluated_at: '2026-12-01T21:34:35',
      overall_regime: 'Reflation',
      dashboard_indicators: [
        {
          indicator_id: 'obs_country_macro_snapshot_cp0000ez19m086nest_20261201',
          label: 'Euro Area CPI (YoY %) (`CP0000EZ19M086NEST`)',
          display_value: '4.01 % YoY',
          observed_at: '2026-10-01',
          series_key: 'obs_country_macro_snapshot_cp0000ez19m086nest',
        },
        {
          indicator_id: 'obs_country_macro_snapshot_pcepi_20261201',
          label: 'PCE Inflation (YoY %) (`PCEPI`)',
          display_value: '3.84 % YoY',
          observed_at: '2026-10-01',
          series_key: 'obs_country_macro_snapshot_pcepi',
        },
        {
          indicator_id: 'obs_country_macro_snapshot_pcepilfe_20261201',
          label: 'Core PCE Inflation (YoY %) (`PCEPILFE`)',
          display_value: '3.26 % YoY',
          observed_at: '2026-10-01',
          series_key: 'obs_country_macro_snapshot_pcepilfe',
        },
      ],
    } as unknown as MacroDashboardDTO

    render(
      <MacroVitalsStrip
        aiData={euroFirstAiData}
        yieldCurve={mockYieldCurve}
        globalPolicyRates={mockPolicyRates}
        viewMode="easy"
      />
    )

    expect(screen.getByText('เงินเฟ้อพื้นฐานสหรัฐฯ (Core PCE)')).toBeInTheDocument()
    expect(screen.getByText('3.26%')).toBeInTheDocument()
    expect(screen.queryByText('4.01%')).not.toBeInTheDocument()
    expect(screen.queryByText('3.84%')).not.toBeInTheDocument()
  })

  it('shows explicit fallback badges on Policy Rates and US 10Y cards when live feeds are unavailable', () => {
    const snapshotOnlyAiData = {
      evaluated_at: '2026-12-01',
      overall_regime: 'Reflation',
      dashboard_indicators: [
        { indicator_id: 'fed', label: 'Fed Funds Rate (FEDFUNDS)', display_value: '3.88 %', observed_at: '2026-10-01', series_key: 'FEDFUNDS' },
        { indicator_id: 'tnx', label: '10-Year Treasury Yield (^TNX)', display_value: '5.00%', observed_at: '2026-12-01', series_key: '^TNX' },
      ],
    } as unknown as MacroDashboardDTO

    render(
      <MacroVitalsStrip
        aiData={snapshotOnlyAiData}
        yieldCurve={null}
        globalPolicyRates={null}
        viewMode="easy"
      />
    )

    expect(screen.getAllByText('อ้างอิงรายงาน')).toHaveLength(2)
  })

  it('flags a stale report indicator as overdue with its reason and never shows the report date as the data date', async () => {
    vi.spyOn(api, 'getMacroIndicatorSeries').mockRejectedValue(new Error('no series'))
    const staleAiData = {
      evaluated_at: '2026-12-13T16:02:29',
      overall_regime: 'Reflation',
      dashboard_indicators: [
        {
          indicator_id: 'vix',
          label: 'VIX Fear Index',
          display_value: '23.25',
          observed_at: '2026-11-20',
          series_key: '^VIX',
          is_valid: false,
          status: 'stale',
          stale_reason: 'Exceeded indicator-specific stale cutoff (23 days > 7 days)',
        },
        { indicator_id: 'fx', label: 'USD/THB', display_value: '34.07', observed_at: '', series_key: 'THB=X' },
      ],
    } as unknown as MacroDashboardDTO

    render(<MacroVitalsStrip aiData={staleAiData} yieldCurve={null} globalPolicyRates={null} viewMode="easy" />)

    expect(screen.getByText('เกินรอบ')).toBeInTheDocument()
    expect(screen.getByText('ไม่ทราบวันที่ข้อมูล')).toBeInTheDocument()
    expect(screen.queryByText(/As of 2026-12-13/)).not.toBeInTheDocument()

    await userEvent.click(screen.getByText('เกินรอบ').closest('button') as HTMLElement)
    expect(await screen.findByText(/23 days > 7 days/)).toBeInTheDocument()
  })

  it('does not flag fresh indicators', () => {
    render(<MacroVitalsStrip aiData={mockAiData} yieldCurve={mockYieldCurve} globalPolicyRates={mockPolicyRates} viewMode="pro" />)
    expect(screen.queryByText('เกินรอบ')).not.toBeInTheDocument()
  })
})
