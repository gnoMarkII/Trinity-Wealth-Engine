import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { ActualHoldingDTO } from '../../../api/types'
import { api } from '../../../api/client'
import HoldingCorrectionModal from './HoldingCorrectionModal'

vi.mock('../../../api/client', () => ({
  api: { editHolding: vi.fn() },
}))

describe('HoldingCorrectionModal', () => {
  it('renders PVD as read-only and does not expose correction fields', () => {
    const holding = {
      symbol: 'SINSA_FI', asset_type: 'PVD', units: 12, market_value_thb: 120,
      pvd_valuation: { as_of_date: '2026-06-30' },
    } as ActualHoldingDTO

    render(
      <HoldingCorrectionModal
        portfolioId="pvd-test"
        holding={holding}
        targets={[]}
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    expect(screen.getByText('ข้อมูล PVD แบบอ่านอย่างเดียว')).toBeInTheDocument()
    expect(screen.getByText('2026-06-30')).toBeInTheDocument()
    expect(screen.queryByLabelText(/จำนวนหน่วย/)).not.toBeInTheDocument()
    expect(api.editHolding).not.toHaveBeenCalled()
  })

  it('clearing a set withholding rate sends a reset back to the currency default', async () => {
    vi.mocked(api.editHolding).mockResolvedValue({} as any)
    const holding = {
      symbol: 'AAPL', asset_type: 'Stock', units: 10, avg_cost_usd: 150, market_value_thb: 50000,
      dividend_withholding_rate: 0.3,
    } as ActualHoldingDTO

    render(
      <HoldingCorrectionModal portfolioId="default" holding={holding} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()} />
    )

    const input = screen.getByLabelText('ภาษีหัก ณ ที่จ่ายปันผล (%)') as HTMLInputElement
    expect(input.value).toBe('30')
    fireEvent.change(input, { target: { value: '' } })
    fireEvent.submit(input.closest('form')!)

    await waitFor(() => {
      expect(api.editHolding).toHaveBeenCalledWith(
        'AAPL',
        expect.objectContaining({ dividend_withholding_rate: null, reset_dividend_withholding_rate: true }),
        'default',
      )
    })
  })

  it('sends a market override for listed holdings and a reset back to automatic', async () => {
    vi.mocked(api.editHolding).mockReset().mockResolvedValue({} as any)
    const holding = {
      symbol: 'ZZZ', asset_type: 'Stock', units: 10, avg_cost_thb: 5, market_value_thb: 50,
    } as ActualHoldingDTO
    const { unmount } = render(
      <HoldingCorrectionModal portfolioId="default" holding={holding} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()} />
    )
    const select = screen.getByLabelText('ตลาดที่จดทะเบียน') as HTMLSelectElement
    expect(select.value).toBe('')
    fireEvent.change(select, { target: { value: 'US' } })
    fireEvent.submit(select.closest('form')!)
    await waitFor(() => {
      expect(api.editHolding).toHaveBeenCalledWith(
        'ZZZ', expect.objectContaining({ market: 'US', reset_market: false }), 'default',
      )
    })
    unmount()

    vi.mocked(api.editHolding).mockClear()
    render(
      <HoldingCorrectionModal
        portfolioId="default" holding={{ ...holding, market: 'US' }} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()}
      />
    )
    const select2 = screen.getByLabelText('ตลาดที่จดทะเบียน') as HTMLSelectElement
    expect(select2.value).toBe('US')
    fireEvent.change(select2, { target: { value: '' } })
    fireEvent.submit(select2.closest('form')!)
    await waitFor(() => {
      expect(api.editHolding).toHaveBeenCalledWith(
        'ZZZ', expect.objectContaining({ market: null, reset_market: true }), 'default',
      )
    })
  })

  it('hides the market selector for funds', () => {
    const fund = {
      symbol: 'SCBS&P500E', asset_type: 'Fund', units: 10, avg_cost_thb: 5, market_value_thb: 50,
    } as ActualHoldingDTO
    render(<HoldingCorrectionModal portfolioId="default" holding={fund} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()} />)
    expect(screen.queryByLabelText('ตลาดที่จดทะเบียน')).not.toBeInTheDocument()
  })

  it('resuming dividend sync sends the flag and no hand-set total', async () => {
    vi.mocked(api.editHolding).mockReset().mockResolvedValue({} as any)
    const holding = {
      symbol: 'PTT', asset_type: 'Stock', units: 100, avg_cost_thb: 33, market_value_thb: 3400,
      accumulated_dividend_thb: 5000, dividend_source: 'manual',
    } as ActualHoldingDTO
    render(<HoldingCorrectionModal portfolioId="default" holding={holding} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()} />)
    const box = screen.getByLabelText(/กลับไปใช้ยอดจาก sync/) as HTMLInputElement
    fireEvent.click(box)
    expect((screen.getByLabelText('เงินปันผลสะสม (THB)') as HTMLInputElement).disabled).toBe(true)
    fireEvent.submit(box.closest('form')!)
    await waitFor(() => {
      expect(api.editHolding).toHaveBeenCalledWith(
        'PTT', expect.objectContaining({ resume_dividend_sync: true, accumulated_dividend_thb: null }), 'default',
      )
    })
  })

  it('offers resuming sync only in manual dividend mode', () => {
    const holding = {
      symbol: 'PTT', asset_type: 'Stock', units: 100, avg_cost_thb: 33, market_value_thb: 3400, dividend_source: 'synced',
    } as ActualHoldingDTO
    render(<HoldingCorrectionModal portfolioId="default" holding={holding} targets={[]} onClose={vi.fn()} onSuccess={vi.fn()} />)
    expect(screen.queryByLabelText(/กลับไปใช้ยอดจาก sync/)).not.toBeInTheDocument()
  })
})
