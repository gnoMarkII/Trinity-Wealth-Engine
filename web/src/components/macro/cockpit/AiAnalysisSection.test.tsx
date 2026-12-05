import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi } from 'vitest'
import { AiAnalysisSection } from './AiAnalysisSection'
import type { MacroDashboardDTO } from '../../../api/types'

describe('AiAnalysisSection', () => {
  const mockAiData: MacroDashboardDTO = {
    evaluated_at: '2026-10-02T15:30:00Z',
    overall_regime: 'Reflation',
    time_horizon: '3-6 Months',
    conviction_level: 'High',
    divergence_note: 'Fed มีแนวโน้มคงดอกเบี้ยระดับสูงนานกว่า ขณะที่ BoT เผชิญแรงกดดันเงินเฟ้อต่ำ',
    regime_probabilities: {
      Reflation: 0.55,
      Goldilocks: 0.25,
      Stagflation: 0.15,
      Deflation: 0.05,
    },
    regime_evidence: [
      {
        dimension: 'Growth',
        signal: 'Expanding Moderately',
        confidence: 'High',
        evidence: 'GDPNow คาดการณ์โต 2.8% ในไตรมาสล่าสุด',
      },
      {
        dimension: 'Inflation',
        signal: 'Sticky Service Inflation',
        confidence: 'Medium',
        evidence: 'Core PCE อยู่ที่ 2.7% YoY',
      },
    ],
    sector_analysis: {
      analysis_status: 'available',
      as_of_date: '2026-10-02',
      summary_th: 'กลุ่มพลังงาน (XLE) และการเงิน (XLF) นำตลาดในโหมด Reflation',
      resolved_metrics: ['XLE: Leading', 'XLF: Improving'],
      watch_conditions: ['จับตาส่วนต่าง 10Y-2Y หากกลับมาชันขึ้น'],
      snapshot_id: 'snap-sec-001',
    },
    thailand_market_stance: {
      investor_flow: { foreign_net_mb: -3386.63 },
      market_breadth: { advance_decline_ratio: 1.08, sentiment: 'neutral' },
      valuation: { pe_ratio: 16.0 },
      physical_gold: { bar_sell_thb: 67850 },
      policy_spread_bps: 275.0,
      rationale: 'ตลาดหุ้นไทยอยู่ในโซนสะสมเชิงคุณค่า ขณะที่เงินบาทมีแรงกดดันจากส่วนต่างดอกเบี้ย',
    },
    asset_allocation: [
      {
        asset_class: 'US Equities (S&P 500)',
        region: 'US',
        stance: 'Overweight',
        confidence: 'high',
        rationale: 'กำไรบริษัทจดทะเบียนเติบโตแข็งแกร่ง',
        warnings: [],
      },
      {
        asset_class: 'Long-Term Treasuries (TLT)',
        region: 'US',
        stance: 'Underweight',
        confidence: 'medium',
        rationale: 'แรงกดดันจากการออกพันธบัตรใหม่จำนวนมาก',
        warnings: [],
      },
      {
        asset_class: 'Thai Equities (SET)',
        region: 'Thailand',
        stance: 'Neutral',
        confidence: 'medium',
        rationale: 'Valuation น่าสนใจแต่รอดูทิศทาง Fund Flow',
        warnings: [],
      },
      {
        asset_class: 'USD/THB (FX)',
        region: 'Thailand',
        stance: 'Overweight',
        confidence: 'high',
        rationale: 'เงินบาทมีแนวโน้มอ่อนค่าเมื่อเทียบดอลลาร์จากส่วนต่างดอกเบี้ย',
        supporting_data: ['US-TH Spread = 275 bps', 'Foreign Net Flow = -3,386.63 MB'],
        warnings: [],
      },
    ],
    pair_trades: [
      {
        long_leg: 'Energy (XLE)',
        short_leg: 'Utilities (XLU)',
        thesis: 'ผลตอบแทนความสัมพันธ์ตามวงจรเศรษฐกิจฟื้นตัว',
        catalyst: 'ราคาน้ำมันดิบยืนเหนือ $80',
        confidence: 'high',
      },
    ],
    risk_scenarios: [
      {
        tail_risk: 'Geopolitical Supply Shock',
        mitigation_strategy: 'เพิ่มสัดส่วนทองคำและน้ำมัน',
        trigger_to_activate: 'WTI > $95',
      },
    ],
    key_assumptions: ['Fed เริ่มลดดอกเบี้ยแบบค่อยเป็นค่อยไป'],
    warnings: [],
    dashboard_indicators: [
      { indicator_id: 'cpi', label: 'US CPI (YoY)', display_value: '2.60%', observed_at: '2026-09-30', series_key: 'CPIAUCSL' },
      { indicator_id: 'vix', label: 'VIX Fear Index', display_value: '17.2', observed_at: '2026-10-02', series_key: '^VIX' },
    ],
    report_references: [
      {
        reference_id: 'ref-1',
        kind: 'news',
        title: 'ธปท. เตรียมมาตรการช่วยลูกหนี้น้ำท่วม',
        url: 'https://prachachat.net/finance/news-1',
        publisher: 'ประชาชาติธุรกิจ',
        age_hours: 4,
        summary: 'ธนาคารแห่งประเทศไทยหารือสมาคมธนาคารไทยพักหนี้ 3 เดือน',
        thumbnail_url: '',
        is_stale: false,
        related_observable_ids: [],
      },
    ],
    evaluated_sources: [],
    source_files: [],
  } as unknown as MacroDashboardDTO

  it('renders Easy Mode cleanly with MacroVitalsStrip, unified Asset Stance, stance-synced explainers, and Local Expand accordions', async () => {
    const onCompare = vi.fn()
    render(<AiAnalysisSection aiData={mockAiData} viewMode="easy" onComparePortfolio={onCompare} />)

    // Macro Vitals Strip + Unified Asset Stance Header
    expect(screen.getByText(/ตัวเลขหัวใจเศรษฐกิจ \(Macro Vitals\)/)).toBeInTheDocument()
    expect(screen.getByText(/คำแนะนำจัดสรรสัดส่วนสินทรัพย์/)).toBeInTheDocument()

    // Action Bridge CTA
    await userEvent.click(screen.getByRole('button', { name: /เทียบสัดส่วนนี้กับพอร์ตของฉัน/i }))
    expect(onCompare).toHaveBeenCalledTimes(1)

    // Unified Asset Allocations (rendered ONCE — no duplicate Thai/FX cards)
    expect(screen.getAllByText('US Equities (S&P 500)')).toHaveLength(1)
    expect(screen.getAllByText('Thai Equities (SET)')).toHaveLength(1)
    expect(screen.getAllByText('USD/THB (FX)')).toHaveLength(1)

    // Dynamic Stance-Synced Explainer: US Equities is Overweight -> positive subtitle, NEVER contradictory warning!
    expect(screen.getByText(/สภาพแวดล้อมเอื้อต่อหุ้นสหรัฐฯ/)).toBeInTheDocument()
    expect(screen.queryByText(/ระมัดระวัง\/ลดน้ำหนักหุ้นสหรัฐฯ/)).not.toBeInTheDocument()

    // Deep Evidence & Pro Strategy are collapsed by default in Easy Mode
    expect(screen.queryByText('Expanding Moderately')).not.toBeInTheDocument()
    expect(screen.queryByText('Geopolitical Supply Shock')).not.toBeInTheDocument()

    // Clicking Local Expand opens ONLY that section
    await userEvent.click(screen.getByRole('button', { name: /เหตุผลประกอบเชิงลึก/i }))
    expect(screen.getByText('Expanding Moderately')).toBeInTheDocument()
    expect(screen.getByText(/GDPNow คาดการณ์โต 2\.8%/)).toBeInTheDocument()
    expect(screen.queryByText('Geopolitical Supply Shock')).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /กลยุทธ์ขั้นสูง & ความเสี่ยงหางแถว/i }))
    expect(screen.getAllByText(/Energy \(XLE\)/).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('Geopolitical Supply Shock')).toBeInTheDocument()
    expect(screen.getByText(/WTI > \$95/)).toBeInTheDocument()
  })

  it('auto-opens 5D Evidence, AI Sector Rotation, Pair Trades, and Divergence Note in Pro Mode', () => {
    render(<AiAnalysisSection aiData={mockAiData} viewMode="pro" />)

    // 5D Evidence & Sector AI Panel visible immediately in Pro Mode (with plain-Thai labels)
    expect(screen.getByText(/การเติบโตเศรษฐกิจ/)).toBeInTheDocument()
    expect(screen.getByText(/\(Growth\)/)).toBeInTheDocument()
    expect(screen.getByText(/กลุ่มพลังงาน \(XLE\) และการเงิน \(XLF\) นำตลาดในโหมด Reflation/)).toBeInTheDocument()
    expect(screen.getByText(/XLE: Leading/)).toBeInTheDocument()

    // Concise Thailand Summary + References
    expect(screen.getByText(/บทสรุปมุมมองตลาดทุนไทย \(AI Thailand Summary\)/)).toBeInTheDocument()
    expect(screen.getByText(/ตลาดหุ้นไทยอยู่ในโซนสะสมเชิงคุณค่า/)).toBeInTheDocument()
    expect(screen.getByText(/ธปท\. เตรียมมาตรการช่วยลูกหนี้น้ำท่วม/)).toBeInTheDocument()
    expect(screen.getByText('ประชาชาติธุรกิจ')).toBeInTheDocument()

    // Divergence Note (renamed accurately to Quant vs Narrative Note)
    expect(screen.getByText(/ความสอดคล้องของตัวเลขกับข่าวสาร \(Quant vs Narrative Note\)/)).toBeInTheDocument()
    expect(screen.getByText(/Fed มีแนวโน้มคงดอกเบี้ยระดับสูงนานกว่า/)).toBeInTheDocument()
    // Plain-Thai helper for non-short investors on Pair Trades
    expect(screen.getByText(/สำหรับคนไม่เล่น Short:/)).toBeInTheDocument()
  })

  it('adds plain-Thai Put Option explanation on Tail Risk scenarios', () => {
    const dataWithPutOption = {
      ...mockAiData,
      risk_scenarios: [
        {
          tail_risk: 'เงินเฟ้อเร่งตัวเกินคาด',
          mitigation_strategy: 'Put Option Protection',
          trigger_to_activate: 'VIX Index > 25.0',
        },
      ],
    } as unknown as MacroDashboardDTO

    render(<AiAnalysisSection aiData={dataWithPutOption} viewMode="pro" />)
    expect(screen.getByText(/การซื้อ Put Option คือการซื้อ "ประกันขาลง" ให้พอร์ต/)).toBeInTheDocument()
    expect(screen.getByText(/จุดเตือนเริ่มใช้แผน \(Trigger\):/)).toBeInTheDocument()
  })

  it('filters asset allocations by both Region and Stance', async () => {
    render(<AiAnalysisSection aiData={mockAiData} viewMode="easy" />)

    // Filter to Thailand & FX only
    await userEvent.click(screen.getByRole('button', { name: 'ไทย & ค่าเงิน' }))
    expect(screen.getByText('Thai Equities (SET)')).toBeInTheDocument()
    expect(screen.getByText('USD/THB (FX)')).toBeInTheDocument()
    expect(screen.queryByText('US Equities (S&P 500)')).not.toBeInTheDocument()

    // Also filter to Overweight -> only USD/THB remains
    await userEvent.click(screen.getByRole('button', { name: 'Overweight' }))
    expect(screen.getByText('USD/THB (FX)')).toBeInTheDocument()
    expect(screen.queryByText('Thai Equities (SET)')).not.toBeInTheDocument()
  })

  it('synthesizes Thai market stance narrative dynamically with dual bps/% when rationale is null', () => {
    const dataWithoutRationale: MacroDashboardDTO = {
      ...mockAiData,
      thailand_market_stance: {
        investor_flow: { foreign_net_mb: -850.5 },
        market_breadth: { advance_decline_ratio: 1.68, sentiment: 'bullish' },
        valuation: { pe_ratio: 15.64, dividend_yield: 4.05 },
        policy_spread_bps: 262.5,
        rationale: null,
      },
    }

    render(<AiAnalysisSection aiData={dataWithoutRationale} viewMode="easy" />)

    expect(screen.getByText(/SET Index ซื้อขายที่ระดับ P\/E 15\.64 เท่า/)).toBeInTheDocument()
    expect(screen.getByText(/ปันผล 4\.05%/)).toBeInTheDocument()
    expect(screen.getByText(/ต่างชาติขายสุทธิ -850\.5 ลบ\./)).toBeInTheDocument()
    expect(screen.getByText(/\+2\.625% \(\+262\.5 bps\)/)).toBeInTheDocument()
  })
})
