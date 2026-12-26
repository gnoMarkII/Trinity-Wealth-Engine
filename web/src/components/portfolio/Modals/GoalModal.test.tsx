import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import GoalModal from './GoalModal'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: { getActualPortfolioState: vi.fn(), upsertGoal: vi.fn() },
}))

const plan = (...ids: string[]) =>
  ({ allocation_targets: ids.map((id) => ({ bucket_id: id, name: `ชื่อ ${id}`, target_percent: 10 })) }) as any
const portfolios = [
  { id: 'default', name: 'หลัก', is_default: true },
  { id: 'second', name: 'สำรอง', is_default: false },
] as any
const goal = {
  name: 'โต', goal_type: 'bucket_target', target_amount_thb: 1000, portfolio_id: 'default', bucket_id: 'core',
} as any

const bucketSelect = () => screen.getByLabelText('Bucket ที่ต้องการติดตาม') as HTMLSelectElement
const show = (initialGoal: any = goal) =>
  render(<GoalModal initialGoal={initialGoal} portfolios={portfolios} onClose={vi.fn()} onSuccess={vi.fn()} />)
const save = () => fireEvent.submit(bucketSelect().closest('form')!)

describe('GoalModal bucket choice', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getActualPortfolioState).mockImplementation(async (_r, _f, pid) =>
      pid === 'second' ? plan('safe') : plan('core', 'growth')
    )
    vi.mocked(api.upsertGoal).mockResolvedValue({ goals: [] } as any)
  })

  it('saves the bucket picked by name', async () => {
    show()
    await screen.findByRole('option', { name: 'ชื่อ growth' })
    expect(bucketSelect().value).toBe('core')
    fireEvent.change(bucketSelect(), { target: { value: 'growth' } })
    save()
    await waitFor(() => expect(api.upsertGoal).toHaveBeenCalledWith('โต', expect.objectContaining({ bucket_id: 'growth' })))
  })

  it('offers the buckets of the portfolio chosen in the form', async () => {
    show()
    await screen.findByRole('option', { name: 'ชื่อ core' })
    fireEvent.change(screen.getByDisplayValue('หลัก (หลัก)'), { target: { value: 'second' } })
    await screen.findByRole('option', { name: 'ชื่อ safe' })
    expect(screen.queryByRole('option', { name: 'ชื่อ core' })).not.toBeInTheDocument()
    save()
    expect(await screen.findByText(/กรุณาเลือก Bucket ที่ต้องการติดตาม/)).toBeInTheDocument()
    expect(api.upsertGoal).not.toHaveBeenCalled()
  })

  it('asks again when the saved bucket is gone', async () => {
    show({ ...goal, bucket_id: 'old' })
    expect(await screen.findByText(/ถูกลบแล้ว กรุณาเลือกใหม่/)).toBeInTheDocument()
    save()
    expect(api.upsertGoal).not.toHaveBeenCalled()
  })

  it('does not save while the buckets cannot be read', async () => {
    vi.mocked(api.getActualPortfolioState).mockRejectedValue(new Error('down'))
    show()
    await screen.findByRole('option', { name: 'โหลดรายการ Bucket ไม่สำเร็จ' })
    save()
    expect(await screen.findByText(/จึงยังบันทึกไม่ได้/)).toBeInTheDocument()
    expect(api.upsertGoal).not.toHaveBeenCalled()
  })

  it('reads no buckets for other kinds of goal', () => {
    show({ ...goal, goal_type: 'nav_target', bucket_id: null })
    expect(api.getActualPortfolioState).not.toHaveBeenCalled()
  })
})
