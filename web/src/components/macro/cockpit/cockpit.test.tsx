import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi } from 'vitest'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import { MacroRegionTabs } from './MacroRegionTabs'
import { YieldCurveChart } from './YieldCurveChart'
import { OfrStressBar } from './OfrStressBar'
import { DivergingFlowBar } from './DivergingFlowBar'
import { BreadthStackedBar } from './BreadthStackedBar'
import { FedBotRatePair } from './FedBotRatePair'
import { ThailandMacroSection } from './ThailandMacroSection'
import type { ThaiHardDataSnapshotDTO } from '../../../api/types'

describe('Macro Cockpit Components', () => {
  it('renders SourceProvenanceBadge for all 4 origins', () => {
    const { rerender } = render(
      <SourceProvenanceBadge origin="provider" sourceName="Settrade" observedAt="2026-09-26" />
    )
    expect(screen.getByText('ข้อมูลจากผู้ให้บริการ')).toBeInTheDocument()
    expect(screen.getByText(/Settrade/)).toBeInTheDocument()
    expect(screen.getByText('2026-09-26')).toBeInTheDocument()

    rerender(<SourceProvenanceBadge origin="deterministic" sourceName="Python Math" />)
    expect(screen.getByText('ระบบคำนวณ')).toBeInTheDocument()

    rerender(<SourceProvenanceBadge origin="ai" evaluatedAt="2026-09-27" />)
    expect(screen.getByText('AI วิเคราะห์')).toBeInTheDocument()
    expect(screen.getByText('2026-09-27')).toBeInTheDocument()

    rerender(<SourceProvenanceBadge origin="external" sourceName="TradingView" />)
    expect(screen.getByText('กราฟภายนอก')).toBeInTheDocument()
  })

  it('handles MacroRegionTabs tab switching with plain-Thai labels', async () => {
    const onChange = vi.fn()
    render(<MacroRegionTabs activeTab="us" onChange={onChange} />)

    const aiBtn = screen.getByRole('button', { name: /สรุปแผนลงทุนวันนี้ \(AI\)/i })
    await userEvent.click(aiBtn)
    expect(onChange).toHaveBeenCalledWith('ai')

    const thBtn = screen.getByRole('button', { name: /ประเทศไทย \(TH\)/i })
    await userEvent.click(thBtn)
    expect(onChange).toHaveBeenCalledWith('th')

    const crossBtn = screen.getByRole('button', { name: /ความเชื่อมโยง US–TH/i })
    await userEvent.click(crossBtn)
    expect(onChange).toHaveBeenCalledWith('cross-border')
  })

  it('renders YieldCurveChart with dual % + bps spread for normal and inverted curves', () => {
    const normalData = {
      observation_date: '2026-09-26',
      yields: [
        { maturity: '2 Yr', yield_percent: 4.1 },
        { maturity: '10 Yr', yield_percent: 4.3 },
      ],
      spread_10y_2y_bps: 20,
      fetched_at: 1727337600,
      source: 'US Treasury',
      unit: '%',
      is_stale: false,
    }

    const { rerender } = render(<YieldCurveChart data={normalData} />)
    expect(screen.getByText('US Treasury Yield Curve (Cross-Section)')).toBeInTheDocument()
    expect(screen.getByText('NORMAL (ชันปกติ)')).toBeInTheDocument()
    expect(screen.getByText('+0.20% (+20 bps)')).toBeInTheDocument()

    const invertedData = {
      ...normalData,
      spread_10y_2y_bps: -45,
    }
    rerender(<YieldCurveChart data={invertedData} />)
    expect(screen.getByText('INVERTED (กลับหัว)')).toBeInTheDocument()
    expect(screen.getByText('−0.45% (−45 bps)')).toBeInTheDocument()
  })

  it('reads out any point of the yield curve by pointer or arrow keys', () => {
    render(
      <YieldCurveChart
        data={{
          observation_date: '2026-09-26',
          yields: [
            { maturity: '3 Mo', yield_percent: 4.5 },
            { maturity: '2 Yr', yield_percent: 4.1 },
            { maturity: '10 Yr', yield_percent: 4.3 },
            { maturity: '30 Yr', yield_percent: 4.7 },
          ],
          spread_10y_2y_bps: 20,
          fetched_at: 1727337600,
          source: 'US Treasury',
          unit: '%',
          is_stale: false,
        }}
      />,
    )
    const curve = screen.getByRole('slider', { name: /Yield Curve Chart/ })
    expect(curve).toHaveAttribute('aria-valuetext', '10 ปี 4.30%')
    expect(screen.getByText(/สูงกว่า 2 ปี\s*0\.20 จุด/)).toBeInTheDocument()
    fireEvent.keyDown(curve, { key: 'ArrowRight' })
    fireEvent.keyDown(curve, { key: 'ArrowRight' })
    expect(curve).toHaveAttribute('aria-valuetext', '30 ปี 4.70%')

    curve.getBoundingClientRect = () => ({ left: 0, width: 640 }) as DOMRect
    fireEvent.pointerDown(curve, { clientX: 130 })
    expect(curve).toHaveAttribute('aria-valuetext', '3 เดือน 4.50%')
    expect(screen.getByText(/ขยับตามดอกเบี้ยนโยบาย/)).toBeInTheDocument()
  })

  it('renders OfrStressBar with plain-Thai sigma translation and zero dev jargon', () => {
    render(
      <OfrStressBar
        fsiValue={-1.5}
        asOfDate="2026-09-24"
        regime="Below Average Stress"
        categories={[
          { label: 'Credit', value: -0.8 },
          { label: 'Funding', value: 0.3 },
        ]}
      />
    )
    expect(screen.getByText('US Financial Stress Index (OFR FSI)')).toBeInTheDocument()
    expect(screen.getByText('-1.50')).toBeInTheDocument()
    expect(screen.getByText('Credit')).toBeInTheDocument()
    expect(screen.getByText('Funding')).toBeInTheDocument()
    expect(screen.getByText('+0.30 σ')).toBeInTheDocument()
    expect(screen.getByText(/ผ่อนคลายกว่าค่าเฉลี่ย/)).toBeInTheDocument()
  })

  it('renders DivergingFlowBar with plain-Thai foreign flow verdict and zero dev jargon', () => {
    const flowData = {
      market: 'SET',
      as_of: '2026-09-26',
      total_value: 40000000000,
      investors: [
        { investor_type: 'Foreign Investors', buy_value: 15000000000, sell_value: 18000000000, net_value: -3000000000 },
        { investor_type: 'Retail Investors', buy_value: 12000000000, sell_value: 10000000000, net_value: 2000000000 },
      ],
      source: 'Settrade',
      is_stale: false,
    }

    render(<DivergingFlowBar flow={flowData} />)
    expect(screen.getByText('SET 4-Investor Flow (กระแสเงิน 4 กลุ่ม)')).toBeInTheDocument()
    expect(screen.getByText('Foreign Investors')).toBeInTheDocument()
    expect(screen.getByText('-3,000.0 ล้านบาท')).toBeInTheDocument()
    expect(screen.getByText('+2,000.0 ล้านบาท')).toBeInTheDocument()
    expect(screen.getByText(/ต่างชาติขายสุทธิ -3,000\.0 ล้านบาท/)).toBeInTheDocument()
  })

  it('renders BreadthStackedBar with plain-Thai breadth explanation', () => {
    const breadthData = {
      market: 'SET',
      as_of: '2026-09-26',
      gainers: 300,
      losers: 150,
      unchanged: 50,
      source: 'Settrade',
      is_stale: false,
    }

    render(<BreadthStackedBar breadth={breadthData} />)
    expect(screen.getByText('SET Market Breadth (ความกว้างตลาด)')).toBeInTheDocument()
    expect(screen.getByText('2.00x')).toBeInTheDocument()
    expect(screen.getByText('Bullish Breadth')).toBeInTheDocument()
    expect(screen.getByText(/หุ้นขึ้นมากกว่าหุ้นลง/)).toBeInTheDocument()
    expect(screen.getByText('300')).toBeInTheDocument()
    expect(screen.getByText('150')).toBeInTheDocument()
  })

  it('renders FedBotRatePair with dual % + bps spread and no PYTHON MATH jargon', () => {
    const ratesData = {
      as_of_date: '2026-09-26',
      rates: [
        { country: 'US', rate_value: 5.25, rate_type: 'Fed Funds Target Range' },
        { country: 'TH', rate_value: 2.25, rate_type: 'BOT 1-Day Repo' },
      ],
      spreads_vs_bot_repo: { US: 300 },
    }

    render(<FedBotRatePair ratesData={ratesData} />)
    expect(screen.getByText('Fed Funds vs BoT 1D Repo (Policy Rate Spread)')).toBeInTheDocument()
    expect(screen.getByText('5.25%')).toBeInTheDocument()
    expect(screen.getByText('2.25%')).toBeInTheDocument()
    expect(screen.getByText('+3.00% (+300 bps)')).toBeInTheDocument()
    expect(screen.queryByText('PYTHON MATH')).not.toBeInTheDocument()
  })

  it('renders ThailandMacroSection with Keyless Hard Data cards, sync CTA, Fiscal Health, and ThaiBMA dual spread', async () => {
    const onSync = vi.fn()
    const mockHardData: ThaiHardDataSnapshotDTO = {
      as_of_date: '2026-10-05',
      verified_count: 2,
      total_count: 2,
      is_hard_data_complete: true,
      data_gaps: [],
      records: [
        {
          series_id: 'TH_REAL_GDP',
          indicator_name: 'Thailand Real GDP YoY',
          thai_label: 'Real GDP ไทย (% YoY)',
          value: 2.4,
          prev: 2.3,
          unit: '% YoY',
          frequency: 'Quarterly',
          period: '2026-Q3',
          observed_at: '2026-09-30',
          source_authority: 'สศช. (NESDC)',
          sync_mode: 'official_manual',
          status: 'verified',
          is_verified: true,
          cutoff_days: 150,
          gap_reason: '',
          editable: true,
        },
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
    }

    const mockAiData: any = {
      evaluated_at: '2026-10-03T10:00:00Z',
      overall_regime: 'Reflation',
      regional_assessments: {
        Thailand: {
          state: 'Reflation',
          confidence: 0.85,
          fiscal_health: {
            debt_to_gdp_pct: 63.85,
            public_debt_million_thb: 11850000,
            statutory_limit_pct: 70.0,
            status: 'within_ceiling',
          },
          thai_yield_curve: {
            yield_2y: 2.15,
            yield_10y: 2.55,
            spread_10y_2y_bps: 40,
          },
        },
      },
    }

    render(
      <ThailandMacroSection
        flow={null}
        gold={null}
        valuation={null}
        breadth={null}
        thaiHardData={mockHardData}
        onSyncHardData={onSync}
        aiData={mockAiData}
      />
    )

    // Keyless Hard Data cards
    expect(screen.getByText(/ตัวชี้วัดเศรษฐกิจจริงของไทย \(Thailand Hard Data\)/)).toBeInTheDocument()
    expect(screen.getByText(/ข้อมูลหลักครบ \(GDP \+ CPI สด\)/)).toBeInTheDocument()
    expect(screen.getByText('2.40%')).toBeInTheDocument()
    expect(screen.getByText('2.51%')).toBeInTheDocument()

    // Trigger Keyless Auto-Sync
    await userEvent.click(screen.getByRole('button', { name: /ซิงก์อัตโนมัติ \(Keyless\)/i }))
    expect(onSync).toHaveBeenCalledTimes(1)

    // Fiscal Health & ThaiBMA Yield Curve (dual spread, no dev jargon)
    expect(screen.getByText(/ความยั่งยืนทางการคลังและหนี้สาธารณะ \(MOF\)/)).toBeInTheDocument()
    expect(screen.getByText('63.85%')).toBeInTheDocument()
    expect(screen.getByText('11.85 ลล.')).toBeInTheDocument()
    expect(screen.getByText('+0.40% (+40 bps)')).toBeInTheDocument()
    expect(screen.queryByText(/ไม่ใช้ Badge เกณฑ์สมมติ/)).not.toBeInTheDocument()
    expect(screen.queryByText(/AI วิเคราะห์สภาวะตลาดทุนและค่าเงินบาท/)).not.toBeInTheDocument()
  })
})
