import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import { StructuredThesisCard } from './StructuredThesisCard'
import type { RuleReadingDTO, ThesisClaimDTO } from '../../api/types'

const mockClaim: ThesisClaimDTO = {
  claim_id: 'TH-NVDA-v1',
  ticker: 'NVDA',
  version: 1,
  prior_claim_id: null,
  as_of_utc: '2026-11-01T00:00:00Z',
  claim_statement: 'NVDA maintains >70% gross margins through Blackwell GPU ramp.',
  falsifiers: [
    {
      falsifier_id: 'FAL-MARGIN',
      metric_name: 'gross_margin',
      operator: '<',
      threshold_value: '70.0',
      unit: 'PERCENT',
      period_basis: 'QUARTERLY',
      invalidation_impact: 'BREAKS_BUY_CASE',
      narrative_explanation: 'Margin below 70% breaks core pricing power premise.',
    },
  ],
  linked_catalysts: [
    {
      catalyst_id: 'CAT-Q3',
      event_name: 'Q3 Earnings Call',
      expected_date_str: '2026-11-20',
      confidence_window_days: 5,
      source_locator: 'SEC 8-K',
      status: 'PENDING',
    },
  ],
  status: 'ACTIVE',
  evidence_tier: 'DOCUMENTED',
  author_role: 'HUMAN_PM',
  checksum_sha256: 'a1b2c3d4e5f6789012345678',
}

const reading: RuleReadingDTO = {
  falsifier_id: 'FAL-MARGIN',
  metric_name: 'gross_margin',
  state: 'ok',
  value: '74.82',
  unit: 'PERCENT',
  period: '2027-Q3',
  period_end: '2026-10-25',
  source: 'งบการเงิน',
  note: '',
  can_enter: false,
}

describe('StructuredThesisCard Component', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.spyOn(api, 'getThesisReadings').mockResolvedValue([])
  })

  it('renders thesis statement, falsifiers, and catalysts correctly', () => {
    render(<StructuredThesisCard ticker="NVDA" initialClaim={mockClaim} />)

    // Header & Evidence Tier
    expect(screen.getByText('Institutional Investment Thesis (v1)')).toBeInTheDocument()
    expect(screen.getByText('DOCUMENTED')).toBeInTheDocument()
    expect(screen.getByText('ACTIVE')).toBeInTheDocument()

    // Core Statement
    expect(
      screen.getByText('NVDA maintains >70% gross margins through Blackwell GPU ramp.')
    ).toBeInTheDocument()

    // Falsifier Floor Bounds
    expect(screen.getByText('gross_margin')).toBeInTheDocument()
    expect(screen.getByText('BREAKS BUY CASE')).toBeInTheDocument()
    expect(screen.getByText('Floor: < 70.0 PERCENT (QUARTERLY)')).toBeInTheDocument()
    expect(
      screen.getByText('Margin below 70% breaks core pricing power premise.')
    ).toBeInTheDocument()

    // Catalyst Timeline
    expect(screen.getByText('Q3 Earnings Call')).toBeInTheDocument()
    expect(screen.getByText('2026-11-20')).toBeInTheDocument()
    expect(screen.getByText('Source: SEC 8-K')).toBeInTheDocument()
  })

  it('renders loading state when initialClaim is null', () => {
    render(<StructuredThesisCard ticker="NVDA" initialClaim={null} />)
    expect(screen.getByTestId('structured-thesis-card-loading')).toBeInTheDocument()
  })

  it('shows what each rule was checked against', async () => {
    vi.mocked(api.getThesisReadings).mockResolvedValue([reading])
    render(<StructuredThesisCard ticker="NVDA" initialClaim={mockClaim} />)
    expect(await screen.findByText('ผ่าน')).toBeInTheDocument()
    expect(screen.getByText('ล่าสุด 74.82%')).toBeInTheDocument()
    expect(screen.getByText('งวด 2027-Q3 (จบ 2026-10-25)')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'กรอกตัวเลขไตรมาสใหม่' })).not.toBeInTheDocument()
  })

  it('saves a company figure in billions and shows the new result', async () => {
    const user = userEvent.setup()
    const empty: RuleReadingDTO = {
      ...reading, state: 'unchecked', value: null, unit: 'USD', period: null, period_end: null, source: null, can_enter: true,
    }
    const save = vi.spyOn(api, 'enterThesisFigure').mockRejectedValueOnce(new Error('บันทึกไม่ได้')).mockResolvedValue([
      { ...empty, state: 'ok', value: '107600000000', source: 'กรอกเอง', source_url: 'https://example.com/q3' },
    ])
    vi.mocked(api.getThesisReadings).mockResolvedValue([empty])
    render(<StructuredThesisCard ticker="NVDA" initialClaim={mockClaim} />)

    await user.click(await screen.findByRole('button', { name: 'กรอกตัวเลขไตรมาสใหม่' }))
    await user.type(screen.getByLabelText('ค่า (พันล้าน USD)'), '107.6')
    await user.type(screen.getByLabelText('งวด'), 'FY27 Q3')
    await user.type(screen.getByLabelText('วันจบงวด'), '2026-10-25')
    await user.type(screen.getByLabelText('ลิงก์แหล่งที่มา'), 'https://example.com/q3')
    await user.click(screen.getByRole('button', { name: 'บันทึก' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('บันทึกไม่ได้')
    await user.click(screen.getByRole('button', { name: 'บันทึก' }))

    expect(await screen.findByText('ล่าสุด 107.6 พันล้าน USD')).toBeInTheDocument()
    expect(save).toHaveBeenLastCalledWith('NVDA', {
      metric_name: 'gross_margin', value: '107.6', in_billions: true,
      period: 'FY27 Q3', period_end: '2026-10-25', source_url: 'https://example.com/q3',
    })
    expect(screen.getByRole('link', { name: 'กรอกเอง' })).toHaveAttribute('href', 'https://example.com/q3')
  })

  it('says when the calendar has moved the results day', async () => {
    const moved = { ...mockClaim.linked_catalysts[0]!, expected_date_str: '2026-12-02', moved_from_str: '2026-11-20' }
    const { rerender } = render(<StructuredThesisCard ticker="NVDA" initialClaim={mockClaim} />)
    expect(await screen.findByText('2026-11-20')).toBeInTheDocument()
    expect(screen.queryByText(/เลื่อนจาก/)).not.toBeInTheDocument()
    rerender(<StructuredThesisCard key="moved" ticker="NVDA" initialClaim={{ ...mockClaim, linked_catalysts: [moved] }} />)
    expect(await screen.findByText('2026-12-02')).toBeInTheDocument()
    expect(screen.getByText(/เลื่อนจาก/)).toHaveTextContent('เลื่อนจาก 2026-11-20')
  })
})
