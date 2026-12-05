import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi } from 'vitest'
import { AiBriefingCard } from './AiBriefingCard'
import type { MacroDashboardDTO, TreasuryYieldCurveDTO } from '../../../api/types'

describe('AiBriefingCard', () => {
  const mockAiData: MacroDashboardDTO = {
    evaluated_at: new Date(Date.now() - 3600000).toISOString(),
    overall_regime: 'Stagflation',
    time_horizon: '3-6 Months',
    conviction_level: 'High',
    conviction_rationale:
      'เงินเฟ้อภาคบริการยังคงทรงตัวในระดับสูง ขณะที่ตลาดแรงงานเริ่มมีสัญญาณชะลอตัวอย่างเห็นได้ชัด',
    quant_narrative_alignment: 'Aligned (90%)',
    focus_themes: ['Yield Curve Steepener', 'Defensive Quality', 'Energy Squeeze'],
    asset_allocation: [
      {
        asset_class: 'US Short Treasuries',
        region: 'US',
        stance: 'Overweight',
        confidence: 'high',
        rationale: 'ผลตอบแทนหน้าตั๋วยังสูงและปลอดความเสี่ยง',
        warnings: [],
      },
      {
        asset_class: 'High-Beta Equities',
        region: 'Global',
        stance: 'Underweight',
        confidence: 'medium',
        rationale: 'ความเสี่ยง valuation ตึงตัว',
        warnings: [],
      },
    ],
    pair_trades: [],
    risk_scenarios: [
      {
        tail_risk: 'Oil Supply Shock',
        trigger_to_activate: 'WTI > $95 หรือ US 10Y > 5.0%',
        mitigation_strategy: 'ลดหุ้นเติบโตและถือทองคำ/เงินสดเพิ่ม',
      },
    ],
    warnings: [
      { code: 'W01', message: 'จับตาราคาน้ำมันดิบ WTI ที่อาจดีดตัวทะลุ $85' },
    ],
    dashboard_indicators: [
      {
        indicator_id: 'vix',
        label: 'VIX Fear Index',
        display_value: '18.5',
        series_key: '^VIX',
      },
    ],
    report_references: [],
    evaluated_sources: [],
    source_files: [],
  } as unknown as MacroDashboardDTO

  const mockYieldCurve: TreasuryYieldCurveDTO = {
    observation_date: '2026-10-05',
    yields: [
      { maturity: '2 Yr', yield_percent: 4.05 },
      { maturity: '10 Yr', yield_percent: 4.35 },
    ],
    spread_10y_2y_bps: 30,
    fetched_at: 1727337600,
    source: 'US Treasury',
    unit: '%',
    is_stale: false,
  }

  it('renders loading skeleton when aiLoading is true', () => {
    const { container } = render(<AiBriefingCard aiData={null} aiLoading={true} />)
    expect(container.querySelector('.animate-pulse')).toBeInTheDocument()
  })

  it('renders invitation card when aiData is null', async () => {
    const onUpdate = vi.fn()
    render(<AiBriefingCard aiData={null} onUpdateMacro={onUpdate} />)
    expect(screen.getByText(/AI Executive Briefing/)).toBeInTheDocument()
    expect(screen.getByText(/ยังไม่มีรายงานบทวิเคราะห์/)).toBeInTheDocument()

    const btn = screen.getByRole('button', { name: /เริ่มวิเคราะห์ภาวะเศรษฐกิจ/i })
    await userEvent.click(btn)
    expect(onUpdate).toHaveBeenCalledTimes(1)
  })

  it('renders full executive briefing with dynamic invalidation trigger bound to risk_scenarios & live metrics', async () => {
    const onUpdate = vi.fn()

    render(
      <AiBriefingCard
        aiData={mockAiData}
        yieldCurve={mockYieldCurve}
        onUpdateMacro={onUpdate}
      />
    )

    // Regime and Conviction
    expect(screen.getByText(/สภาวะเศรษฐกิจหลัก: Stagflation/)).toBeInTheDocument()
    expect(screen.getByText(/Conviction: High/i)).toBeInTheDocument()
    expect(screen.getByText(/กรอบเวลา: 3-6 Months/)).toBeInTheDocument()

    // Themes & Rationale
    expect(screen.getByText(/#Yield Curve Steepener/)).toBeInTheDocument()
    expect(screen.getByText(/#Defensive Quality/)).toBeInTheDocument()
    expect(screen.getByText(/เงินเฟ้อภาคบริการยังคงทรงตัวในระดับสูง/)).toBeInTheDocument()

    // Regime Weather & Rule of Thumb
    expect(screen.getByText(/สภาพอากาศเศรษฐกิจ: พายุเศรษฐกิจ \(Stagflation\)/)).toBeInTheDocument()
    expect(screen.getByText(/สูตรจำสำหรับเงินของคุณ:/)).toBeInTheDocument()

    // Dynamic Invalidation Trigger linked to risk_scenarios[0] & live 10Y / VIX
    expect(screen.getByText(/Oil Supply Shock: WTI > \$95 หรือ US 10Y > 5\.0%/)).toBeInTheDocument()
    expect(screen.getByText(/ยังอยู่ในกรอบปลอดภัย \(10Y = 4\.35% \| VIX = 18\.5\)/)).toBeInTheDocument()

    // Update button
    const updateBtn = screen.getByRole('button', { name: /อัปเดตบทวิเคราะห์/i })
    await userEvent.click(updateBtn)
    expect(onUpdate).toHaveBeenCalledTimes(1)
  })

  it('auto-compacts to 1-row bar on Tabs 2-4 and supports local expand without losing navigation CTA', async () => {
    const onNavigate = vi.fn()
    render(
      <AiBriefingCard
        aiData={mockAiData}
        yieldCurve={mockYieldCurve}
        compact={true}
        onNavigateToAiTab={onNavigate}
      />
    )

    // Compact 1-row state: core thesis is hidden
    expect(screen.getByLabelText('แถบสรุปภาวะเศรษฐกิจแบบย่อ')).toBeInTheDocument()
    expect(screen.getByText(/สภาพอากาศ: พายุเศรษฐกิจ \(Stagflation\)/)).toBeInTheDocument()
    expect(screen.queryByText(/เงินเฟ้อภาคบริการยังคงทรงตัวในระดับสูง/)).not.toBeInTheDocument()

    // Local expand
    await userEvent.click(screen.getByRole('button', { name: /ขยายดูสรุปเต็ม/i }))
    expect(screen.getByText(/เงินเฟ้อภาคบริการยังคงทรงตัวในระดับสูง/)).toBeInTheDocument()

    // Return-to-AI-tab link is available when expanded from compact mode
    await userEvent.click(screen.getByRole('button', { name: /กลับไปดูแผนจัดเงิน 100 บาทในแท็บสรุป/i }))
    expect(onNavigate).toHaveBeenCalledTimes(1)

    // Collapse back to 1-row bar
    await userEvent.click(screen.getByRole('button', { name: /ย่อกลับเป็นแถบ 1 บรรทัด/i }))
    expect(screen.getByLabelText('แถบสรุปภาวะเศรษฐกิจแบบย่อ')).toBeInTheDocument()
  })
})
