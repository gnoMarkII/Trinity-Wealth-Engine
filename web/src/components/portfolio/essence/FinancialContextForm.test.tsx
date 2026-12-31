import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { FinancialContextDTO } from '../../../api/types'
import FinancialContextForm from './FinancialContextForm'

const context = (extra: Partial<FinancialContextDTO> = {}): FinancialContextDTO => ({
  snapshot_id: 'fc-1',
  portfolio_id: 'demo',
  horizon_years: '10',
  target_use_amount: '900000',
  unknown_fields: ['emergency_reserves', 'obligations', 'withdrawal_plan'],
  as_of: '2027-01-01',
  source: 'auto_synced_from_goals',
  readiness_issues: [{ code: 'UNKNOWN_OBLIGATIONS', severity: 'blocking', message: 'ภาระผูกพันยังไม่ทราบจำนวน' }],
  is_ready_for_numeric_policy: false,
  ...extra,
} as FinancialContextDTO)

function show(financialContext: FinancialContextDTO | null, saved: Partial<FinancialContextDTO> = {}) {
  const onSave = vi.fn().mockResolvedValue(context(saved))
  const onProceed = vi.fn()
  render(
    <FinancialContextForm
      financialContext={financialContext}
      portfolioId="demo"
      onSave={onSave}
      onProceedToDraft={onProceed}
      loading={false}
    />,
  )
  return { onSave, onProceed }
}

describe('FinancialContextForm', () => {
  it('says that a figure is missing instead of showing zero, and opens the fields', () => {
    show(context())
    expect(screen.getByText('ยังไม่ระบุ')).toBeInTheDocument()
    expect(screen.getByText('ยังไม่ระบุแผนถอนเงิน')).toBeInTheDocument()
    expect(screen.queryByText('ไม่มีเงินสำรองในพอร์ตนี้')).not.toBeInTheDocument()
    expect(screen.getByLabelText(/ภาระผูกพันต่อเดือน/)).toHaveValue('')
  })

  it('sends blanks as unknown and does not draft while something needed is missing', async () => {
    const { onSave, onProceed } = show(context())
    fireEvent.click(screen.getByRole('button', { name: 'บันทึกแล้วร่างแกนหลักครบ 8 หัวข้อ' }))
    await waitFor(() => expect(onSave).toHaveBeenCalled())
    expect(onSave.mock.lastCall?.[0]).toMatchObject({
      emergency_reserves_amount: null,
      emergency_reserves_months: null,
      obligations_monthly: null,
      withdrawal_frequency: null,
      experience_description: null,
      unknown_fields: ['emergency_reserves', 'obligations', 'withdrawal_plan'],
    })
    expect(onProceed).not.toHaveBeenCalled()
  })

  it('takes a typed zero as none and goes on once everything needed is there', async () => {
    const { onSave, onProceed } = show(context(), { is_ready_for_numeric_policy: true })
    fireEvent.change(screen.getByLabelText(/จำนวนเงินสำรองฉุกเฉิน/), { target: { value: '0' } })
    fireEvent.change(screen.getByLabelText(/ภาระผูกพันต่อเดือน/), { target: { value: '0' } })
    expect(screen.getByText('ไม่มีเงินสำรองในพอร์ตนี้')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'บันทึกแล้วร่างแกนหลักครบ 8 หัวข้อ' }))
    await waitFor(() => expect(onProceed).toHaveBeenCalled())
    expect(onSave.mock.lastCall?.[0]).toMatchObject({
      emergency_reserves_amount: '0',
      obligations_monthly: '0',
      unknown_fields: ['withdrawal_plan'],
    })
  })

  it('keeps the fields closed when nothing needed is missing', () => {
    show(context({ readiness_issues: [], is_ready_for_numeric_policy: true, unknown_fields: [] }))
    expect(screen.getByText(/ข้อมูลที่จำเป็นครบแล้ว/)).toBeInTheDocument()
    expect(screen.queryByLabelText(/ภาระผูกพันต่อเดือน/)).not.toBeInTheDocument()
  })

  it('does not call a context that could not be loaded ready', () => {
    show(null)
    expect(screen.queryByText(/ข้อมูลที่จำเป็นครบแล้ว/)).not.toBeInTheDocument()
    expect(screen.getByText('ยังโหลดบริบททางการเงินของพอร์ตนี้ไม่ได้')).toBeInTheDocument()
  })
})
