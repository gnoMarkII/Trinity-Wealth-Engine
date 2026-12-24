import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { BucketSimulationDTO } from '../../api/types'
import BucketShareSimulator from './BucketShareSimulator'

const bucket = (bucket_id: string, name: string, target_percent: number, actual_value_thb: number) => ({
  bucket_id, name, target_percent, actual_value_thb, actual_percent: 0, variance: 0, color: null,
})
const buckets = [bucket('a', 'หุ้น', 50, 800), bucket('b', 'เงินสด', 50, 200)]
const answer: BucketSimulationDTO = {
  total_thb: 1000,
  left_out_thb: 0,
  moved_thb: 300,
  pvd: 'none',
  buckets: [
    { bucket_id: 'a', share_pct: 50, value_thb: 500, change_thb: -300 },
    { bucket_id: 'b', share_pct: 50, value_thb: 500, change_thb: 300 },
  ],
}

describe('BucketShareSimulator', () => {
  const simulate = vi.spyOn(api, 'simulateBucketShares')
  beforeEach(() => {
    simulate.mockReset().mockResolvedValue(answer)
  })
  const show = () => {
    render(<BucketShareSimulator portfolioId="p1" buckets={buckets} colorOf={() => '#000'} />)
    fireEvent.click(screen.getByRole('button', { name: /ลองปรับสัดส่วน/ }))
  }

  it('starts from today and asks nothing until a share is moved', () => {
    show()
    expect(screen.getByRole('slider', { name: 'สัดส่วน หุ้น' })).toHaveAttribute('aria-valuetext', '80.0%')
    expect(simulate).not.toHaveBeenCalled()
  })

  it('moves the other shares along and asks once for a whole drag', async () => {
    show()
    const slider = screen.getByRole('slider', { name: 'สัดส่วน หุ้น' })
    for (const value of ['70', '60', '50']) fireEvent.change(slider, { target: { value } })
    expect(screen.getByRole('slider', { name: 'สัดส่วน เงินสด' })).toHaveAttribute('aria-valuetext', '50.0%')
    expect(await screen.findByText('ขายออก')).toBeInTheDocument()
    expect(screen.getByText('ซื้อเพิ่ม')).toBeInTheDocument()
    expect(simulate).toHaveBeenCalledTimes(1)
    expect(simulate).toHaveBeenCalledWith({ shares: [{ bucket_id: 'a', share_pct: 50 }, { bucket_id: 'b', share_pct: 50 }] }, 'p1')
  })

  it('brings the others back when a slider is dragged to the end and back', () => {
    const three = [...buckets, bucket('c', 'ทอง', 0, 1000)]
    render(<BucketShareSimulator portfolioId="p1" buckets={three} colorOf={() => '#000'} />)
    fireEvent.click(screen.getByRole('button', { name: /ลองปรับสัดส่วน/ }))
    const share = (name: string) => screen.getByRole('slider', { name: `สัดส่วน ${name}` })
    for (const value of ['70', '99', '100', '50']) fireEvent.change(share('ทอง'), { target: { value } })
    expect(share('หุ้น')).toHaveAttribute('aria-valuetext', '40.0%')
    expect(share('เงินสด')).toHaveAttribute('aria-valuetext', '10.0%')
  })

  it('speaks of switching for provident funds, and warns when they are only a part', async () => {
    simulate.mockResolvedValue({ ...answer, pvd: 'only' })
    show()
    fireEvent.click(screen.getByRole('button', { name: 'ปรับให้ตรงเป้าหมาย' }))
    expect(await screen.findByText('สับเปลี่ยนออก')).toBeInTheDocument()
    simulate.mockResolvedValue({ ...answer, pvd: 'mixed', left_out_thb: 50 })
    fireEvent.change(screen.getByRole('slider', { name: 'สัดส่วน หุ้น' }), { target: { value: '40' } })
    expect(await screen.findByText(/สับเปลี่ยนได้ภายในกองทุนเท่านั้น/)).toBeInTheDocument()
    expect(screen.getByText(/ยังไม่ได้จัดกลุ่ม/)).toBeInTheDocument()
  })

  it('says so when the calculation fails, and returns to today', async () => {
    simulate.mockRejectedValue(new Error('down'))
    show()
    fireEvent.click(screen.getByRole('button', { name: 'ปรับให้ตรงเป้าหมาย' }))
    expect(await screen.findByText(/คำนวณไม่สำเร็จ/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'กลับไปสัดส่วนวันนี้' }))
    await waitFor(() => expect(screen.queryByText(/คำนวณไม่สำเร็จ/)).not.toBeInTheDocument())
    expect(screen.getByRole('slider', { name: 'สัดส่วน หุ้น' })).toHaveAttribute('aria-valuetext', '80.0%')
  })
})
