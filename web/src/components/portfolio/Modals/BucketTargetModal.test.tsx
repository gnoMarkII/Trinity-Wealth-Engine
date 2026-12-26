import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import BucketTargetModal from './BucketTargetModal'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: {
    upsertAllocationTargets: vi.fn(),
  },
  ApiError: class ApiError extends Error {},
}))

describe('BucketTargetModal', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.resetAllMocks()
  })

  it('auto-assigns a unique color when adding a new bucket', async () => {
    const initialTargets = [
      { bucket_id: 'b1', name: 'Bucket 1', target_percent: 50, color: '#3B82F6' },
      { bucket_id: 'b2', name: 'Bucket 2', target_percent: 50, color: '#8B5CF6' },
    ]

    render(
      <BucketTargetModal
        portfolioId="default"
        initialTargets={initialTargets}
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    // Click "+ เพิ่ม Bucket ใหม่"
    const addBtn = screen.getByText('+ เพิ่ม Bucket ใหม่')
    fireEvent.click(addBtn)

    // A 3rd color input should exist and its value should not be #3B82F6 or #8B5CF6
    const colorPickers = screen.getAllByTitle('เลือกสี') as HTMLInputElement[]
    expect(colorPickers).toHaveLength(3)

    const colors = colorPickers.map((p) => p.value.toUpperCase())
    expect(colors[2]).not.toBe('#3B82F6')
    expect(colors[2]).not.toBe('#8B5CF6')
  })

  it('randomizes row color when clicking row 🎲 button', async () => {
    const initialTargets = [
      { bucket_id: 'b1', name: 'Bucket 1', target_percent: 100, color: '#3B82F6' },
    ]

    render(
      <BucketTargetModal
        portfolioId="default"
        initialTargets={initialTargets}
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    const initialPicker = screen.getByTitle('เลือกสี') as HTMLInputElement
    const initialColor = initialPicker.value

    const rowDiceBtn = screen.getByTitle('สุ่มสีใหม่สำหรับ Bucket นี้')
    fireEvent.click(rowDiceBtn)

    const updatedPicker = screen.getByTitle('เลือกสี') as HTMLInputElement
    expect(updatedPicker.value).not.toBe(initialColor)
  })

  it('randomizes all bucket colors when clicking 🎨 สุ่มสีทั้งหมด', async () => {
    const initialTargets = [
      { bucket_id: 'b1', name: 'Bucket 1', target_percent: 50, color: '#3B82F6' },
      { bucket_id: 'b2', name: 'Bucket 2', target_percent: 50, color: '#3B82F6' },
    ]

    render(
      <BucketTargetModal
        portfolioId="default"
        initialTargets={initialTargets}
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    const randomizeAllBtn = screen.getByText('🎨 สุ่มสีทั้งหมด')
    fireEvent.click(randomizeAllBtn)

    const colorPickers = screen.getAllByTitle('เลือกสี') as HTMLInputElement[]
    expect(colorPickers[0]!.value.toUpperCase()).not.toBe(colorPickers[1]!.value.toUpperCase())
  })

  describe('removing and adding', () => {
    const plan = [
      { bucket_id: 'b1', name: 'หลัก', target_percent: 60, color: '#3B82F6' },
      { bucket_id: 'b2', name: 'เสริม', target_percent: 40, color: '#8B5CF6' },
    ]
    const holdings = [{ symbol: 'AAPL', bucket_id: 'b2' }, { symbol: 'MSFT', bucket_id: 'b2' }] as any
    const show = () =>
      render(
        <BucketTargetModal portfolioId="default" initialTargets={plan} holdings={holdings} onClose={vi.fn()} onSuccess={vi.fn()} />
      )
    const removeSecond = () => {
      fireEvent.click(screen.getByRole('button', { name: 'ลบ Bucket เสริม' }))
      fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '100' } })
    }
    const save = () => fireEvent.click(screen.getByRole('button', { name: 'บันทึกสัดส่วนเป้าหมาย' }))

    it('warns before emptying a bucket and sends nothing when refused', () => {
      const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
      show()
      removeSecond()
      save()
      expect(confirm).toHaveBeenCalledWith(expect.stringContaining('เสริม: 2 รายการ'))
      expect(api.upsertAllocationTargets).not.toHaveBeenCalled()
    })

    it('saves after the warning is accepted, and does not warn for a new name', async () => {
      const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true)
      vi.mocked(api.upsertAllocationTargets).mockResolvedValue({} as any)
      show()
      fireEvent.change(screen.getByDisplayValue('เสริม'), { target: { value: 'เติบโต' } })
      save()
      expect(confirm).not.toHaveBeenCalled()
      expect(vi.mocked(api.upsertAllocationTargets).mock.calls[0]![0].targets.map((t) => [t.bucket_id, t.name])).toEqual([
        ['b1', 'หลัก'],
        ['b2', 'เติบโต'],
      ])
    })

    it('shows no ID and gives each new bucket its own', () => {
      vi.spyOn(Date, 'now').mockReturnValue(1000)
      vi.mocked(api.upsertAllocationTargets).mockResolvedValue({} as any)
      show()
      expect(screen.queryByDisplayValue('b1')).not.toBeInTheDocument()
      fireEvent.click(screen.getByText('+ เพิ่ม Bucket ใหม่'))
      fireEvent.click(screen.getByText('+ เพิ่ม Bucket ใหม่'))
      screen.getAllByPlaceholderText('ชื่อ Bucket').slice(2).forEach((el, i) => fireEvent.change(el, { target: { value: `ใหม่ ${i}` } }))
      save()
      const ids = vi.mocked(api.upsertAllocationTargets).mock.calls[0]![0].targets.map((t) => t.bucket_id)
      expect(ids).toEqual(['b1', 'b2', 'bucket_1000', 'bucket_1001'])
    })

    it('refuses two buckets with the same name', () => {
      show()
      fireEvent.change(screen.getByDisplayValue('เสริม'), { target: { value: 'หลัก' } })
      save()
      expect(screen.getByText(/มากกว่าหนึ่งอัน/)).toBeInTheDocument()
      expect(api.upsertAllocationTargets).not.toHaveBeenCalled()
    })
  })
})
