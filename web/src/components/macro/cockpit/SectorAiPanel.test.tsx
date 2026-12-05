import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi } from 'vitest'
import { SectorAiPanel } from './SectorAiPanel'

describe('SectorAiPanel', () => {
  it('formats typed WatchCondition and ResolvedMetricClaim objects into plain Thai instead of bare numbers', async () => {
    const onNavUs = vi.fn()
    render(
      <SectorAiPanel
        viewMode="easy"
        onNavigateToUsTab={onNavUs}
        sectorAnalysis={{
          analysis_status: 'available',
          as_of_date: '2026-11-30',
          snapshot_id: 'sr_2a5c25de',
          summary_th: 'กลุ่ม Healthcare และ Utilities ยังนำตลาด ขณะที่ Tech (XLK) เริ่มฟื้นตัว',
          resolved_metrics: [
            {
              ticker: 'XLK',
              metric_ref: 'XLK.quadrant',
              categorical_value: 'Lagging',
              unit: 'category',
              horizon: 'current_weekly',
            },
            {
              ticker: 'XLV',
              metric_ref: 'XLV.1M_excess_pp',
              numeric_value: 2.45,
              unit: 'percentage_points',
              horizon: '1M',
            },
          ],
          watch_conditions: [
            {
              metric_ref: 'XLK.relative_momentum',
              operator: 'crosses_above',
              future_threshold: 100,
              unit: 'index',
              horizon: 'current_weekly',
              reason: 'หากโมเมนตัมของกลุ่มเทคโนโลยีตัดขึ้นเหนือเส้น 100 จะยืนยันการกลับตัวเข้าโซนกำลังฟื้นตัว',
            },
            {
              metric_ref: 'XLV.relative_trend',
              operator: 'crosses_below',
              future_threshold: 98,
              unit: 'index',
              horizon: 'current_weekly',
              reason: 'หากแนวโน้มกลุ่มการแพทย์หลุดต่ำกว่า 98 จะบ่งชี้ว่ากลุ่ม Defensive เสียความเป็นผู้นำตลาด',
            },
          ],
        }}
      />
    )

    // Plain-Thai Watch Conditions with full sector, metric, operator, threshold & reason (NOT bare "100" / "98"!)
    expect(screen.getByText(/เทคโนโลยี \(XLK\) · โมเมนตัมเทียบตลาด \(RS-Momentum\) ตัดขึ้นเหนือ 100 จุด/)).toBeInTheDocument()
    expect(screen.getByText(/หากโมเมนตัมของกลุ่มเทคโนโลยีตัดขึ้นเหนือเส้น 100/)).toBeInTheDocument()
    expect(screen.getByText(/การแพทย์ \(XLV\) · แนวโน้มเทียบตลาด \(RS-Ratio\) ตัดลงต่ำกว่า 98 จุด/)).toBeInTheDocument()
    expect(screen.getByText(/หากแนวโน้มกลุ่มการแพทย์หลุดต่ำกว่า 98/)).toBeInTheDocument()

    // Resolved metrics rendered in Thai
    expect(screen.getByText(/เทคโนโลยี \(XLK\) · โซนกลุ่มหุ้น: ยังซบเซา \(Lagging\)/)).toBeInTheDocument()
    expect(screen.getByText(/การแพทย์ \(XLV\) · ผลตอบแทนเทียบ S&P 500 \(1 เดือน\): \+2\.45 pp/)).toBeInTheDocument()

    // Cryptic snapshot hash hidden in Easy Mode
    expect(screen.queryByText(/sr_2a5c25de/)).not.toBeInTheDocument()

    // Clickable link jumps to US tab
    await userEvent.click(screen.getByRole('button', { name: /เปิดดูกราฟแผนที่ 11 กลุ่มในแท็บสหรัฐอเมริกา/i }))
    expect(onNavUs).toHaveBeenCalledTimes(1)
  })
})
