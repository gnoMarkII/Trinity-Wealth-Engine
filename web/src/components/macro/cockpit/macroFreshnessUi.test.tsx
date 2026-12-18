import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ThailandMacroSection } from './ThailandMacroSection'
import { CrossBorderSection } from './CrossBorderSection'
import MacroReferenceDrawer from '../../MacroReferenceDrawer'
import type { MacroDashboardDTO } from '../../../api/types'

const thaiAiData = {
  evaluated_at: '2026-12-13T16:02:29',
  regional_assessments: {
    Thailand: { economic_state: 'Stagflation', coverage: 0.67, data_gaps: ['Thailand Monetary (ธปท. Policy Rate / Yield Curve)'] },
  },
} as any

function renderThai(lastSyncedAt: string | null) {
  return render(
    <ThailandMacroSection
      flow={null}
      breadth={null}
      valuation={null}
      gold={null}
      aiData={thaiAiData}
      thaiHardData={{ records: [], last_synced_at: lastSyncedAt, is_hard_data_complete: false } as any}
    />
  )
}

describe('Macro freshness UI', () => {
  it('dates the Thai regime badge and warns when hard data was synced after the evaluation', () => {
    renderThai('2026-12-18T21:11:32')
    const badge = screen.getByTestId('thai-regime-badge')
    expect(badge).toHaveTextContent('สถานะเศรษฐกิจไทย: Stagflation')
    expect(badge).toHaveTextContent('ประเมิน 2026-12-13')
    expect(badge.className).toContain('amber')
    expect(screen.getByText(/มาจากรายงานก่อนซิงก์ข้อมูลไทยรอบล่าสุด/)).toBeInTheDocument()
    expect(screen.getByText(/ข้อมูลที่ขาดในการให้คะแนน:/)).toBeInTheDocument()
  })

  it('keeps the Thai regime badge green when no newer sync exists', () => {
    renderThai('2026-12-12T09:00:00')
    expect(screen.getByTestId('thai-regime-badge').className).toContain('emerald')
    expect(screen.queryByText(/มาจากรายงานก่อนซิงก์ข้อมูลไทยรอบล่าสุด/)).not.toBeInTheDocument()
  })

  it('never feeds a stale report indicator into the cross-border figures', () => {
    render(
      <CrossBorderSection
        globalPolicyRates={null}
        yieldCurve={null}
        flow={null}
        aiData={
          {
            dashboard_indicators: [
              { indicator_id: 'fx', label: 'USD/THB', display_value: '31.00', series_key: 'THB=X', is_valid: false, status: 'stale' },
            ],
          } as any
        }
      />
    )
    expect(screen.queryByText('31.00 ฿')).not.toBeInTheDocument()
  })

  it('opens the reference drawer on the registry filtered to stale observables', () => {
    const data = {
      evaluated_at: '2026-12-13',
      overall_regime: 'Reflation',
      time_horizon: '',
      key_assumptions: [],
      regime_probabilities: {},
      regime_evidence: [],
      warnings: [],
      observable_registry: {
        obs_fresh: { observable_id: 'obs_fresh', canonical_name: 'Fresh Series', status: 'verified', is_valid: true, value: 1 },
        obs_old: {
          observable_id: 'obs_old',
          canonical_name: 'Old Series',
          status: 'stale',
          is_valid: false,
          value: 2,
          stale_reason: 'Observation exceeds 90-day freshness window (104 days)',
        },
      },
    } as unknown as MacroDashboardDTO
    render(<MacroReferenceDrawer data={data} isOpen onClose={() => {}} initialView="stale" />)
    expect(screen.getByText('Old Series')).toBeInTheDocument()
    expect(screen.queryByText('Fresh Series')).not.toBeInTheDocument()
  })
})
