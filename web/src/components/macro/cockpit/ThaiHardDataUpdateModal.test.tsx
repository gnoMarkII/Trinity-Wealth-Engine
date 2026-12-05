import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ThaiHardDataUpdateModal } from './ThaiHardDataUpdateModal'
import { api } from '../../../api/client'
import type { ThaiHardDataSnapshotDTO } from '../../../api/types'

const mockSavedSnapshot: ThaiHardDataSnapshotDTO = {
  as_of_date: '2026-10-05',
  verified_count: 1,
  total_count: 4,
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
  ],
}

describe('ThaiHardDataUpdateModal', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('submits quick 10-second numeric form and invokes onSaved + onClose', async () => {
    const recordSpy = vi.spyOn(api, 'recordThaiHardData').mockResolvedValue(mockSavedSnapshot)
    const onSaved = vi.fn()
    const onClose = vi.fn()
    const user = userEvent.setup()

    render(
      <ThaiHardDataUpdateModal
        isOpen={true}
        onClose={onClose}
        records={[]}
        initialSeriesId="TH_REAL_GDP"
        onSaved={onSaved}
      />
    )

    await user.type(screen.getByLabelText(/ค่าล่าสุด/i), '2.4')
    await user.type(screen.getByLabelText(/งวดก่อนหน้า/i), '2.3')
    await user.type(screen.getByLabelText(/งวดข้อมูล/i), '2026-Q3')

    await user.click(screen.getByRole('button', { name: /บันทึกตัวเลขทางการ/i }))

    await waitFor(() => {
      expect(recordSpy).toHaveBeenCalledWith({
        series_id: 'TH_REAL_GDP',
        value: 2.4,
        prev: 2.3,
        period: '2026-Q3',
        source_authority: 'สำนักงานสภาพัฒนาการเศรษฐกิจและสังคมแห่งชาติ (สศช. / NESDC)',
      })
      expect(onSaved).toHaveBeenCalledWith(mockSavedSnapshot)
      expect(onClose).toHaveBeenCalledTimes(1)
    })
  })

  it('switches to official CSV paste mode and submits csv_text', async () => {
    const recordSpy = vi.spyOn(api, 'recordThaiHardData').mockResolvedValue(mockSavedSnapshot)
    const onSaved = vi.fn()
    const onClose = vi.fn()
    const user = userEvent.setup()

    render(
      <ThaiHardDataUpdateModal
        isOpen={true}
        onClose={onClose}
        records={[]}
        initialSeriesId="TH_CORE_CPI_YOY"
        onSaved={onSaved}
      />
    )

    await user.click(screen.getByRole('button', { name: /วาง CSV ทางการ/i }))
    await user.type(screen.getByLabelText(/วางข้อความ CSV/i), 'period,value\n2026-10,0.82')
    await user.click(screen.getByRole('button', { name: /บันทึกตัวเลขทางการ/i }))

    await waitFor(() => {
      expect(recordSpy).toHaveBeenCalledWith({
        series_id: 'TH_CORE_CPI_YOY',
        csv_text: 'period,value\n2026-10,0.82',
        source_authority: 'สำนักงานนโยบายและยุทธศาสตร์การค้า กระทรวงพาณิชย์ (สนค. / MOC)',
      })
      expect(onSaved).toHaveBeenCalledWith(mockSavedSnapshot)
    })
  })

  it('shows inline validation error when numeric input is missing without calling API', async () => {
    const recordSpy = vi.spyOn(api, 'recordThaiHardData')
    const user = userEvent.setup()

    render(
      <ThaiHardDataUpdateModal
        isOpen={true}
        onClose={vi.fn()}
        records={[]}
        onSaved={vi.fn()}
      />
    )

    await user.click(screen.getByRole('button', { name: /บันทึกตัวเลขทางการ/i }))
    expect(screen.getByRole('alert')).toHaveTextContent(/กรุณากรอกค่าตัวเลขที่ถูกต้อง/)
    expect(recordSpy).not.toHaveBeenCalled()
  })
})
