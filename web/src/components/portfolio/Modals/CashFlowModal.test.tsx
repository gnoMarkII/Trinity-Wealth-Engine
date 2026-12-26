import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../../api/client'
import type { ActualHoldingDTO, CashFlowItemDTO } from '../../../api/types'
import { todayLocalDateString } from '../../../utils/formatters'
import CashFlowModal from './CashFlowModal'

vi.mock('../../../api/client', () => ({
  api: { manageCashFlow: vi.fn(), listCashFlows: vi.fn(), undoCashFlow: vi.fn() },
}))

const holdings = [
  { symbol: 'CASH_THB', asset_type: 'Cash', units: 5000 },
  { symbol: 'CASH_USD', asset_type: 'Cash', units: 20 },
] as ActualHoldingDTO[]

const entry = (over: Partial<CashFlowItemDTO>): CashFlowItemDTO => ({
  event_id: 'e1', action: 'deposit', amount: 500, currency: 'THB', date: '2026-12-01', notes: '', can_undo: true, ...over,
})

const show = () => {
  const onSuccess = vi.fn()
  const onClose = vi.fn()
  render(<CashFlowModal selectedPortfolioId="default" holdings={holdings} onClose={onClose} onSuccess={onSuccess} />)
  return { onSuccess, onClose }
}

beforeEach(() => {
  vi.resetAllMocks()
  vi.mocked(api.listCashFlows).mockResolvedValue([])
})

describe('CashFlowModal', () => {
  it('shows the cash there is and refuses to withdraw more, in the chosen currency', async () => {
    show()
    await screen.findByText(/ยังไม่มีรายการ/)
    expect(screen.getByText('฿5,000.00 THB')).toBeInTheDocument()
    expect(screen.getByText('$20.00 USD')).toBeInTheDocument()

    fireEvent.change(document.querySelector('input[type="number"]')!, { target: { value: '100' } })
    fireEvent.click(screen.getByRole('button', { name: /ถอนเงินออก/ }))
    const submit = screen.getByRole('button', { name: /ยืนยันการถอนเงิน/ })
    expect(submit).toBeEnabled()
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'USD' } })
    expect(screen.getByRole('alert')).toHaveTextContent('มากกว่าเงินสด USD ที่มี')
    expect(submit).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: /ฝากเงินเข้าพอร์ต/ }))
    expect(screen.getByRole('button', { name: /ยืนยันการฝากเงิน/ })).toBeEnabled()
  })

  it('does not offer a day after today', async () => {
    show()
    await screen.findByText(/ยังไม่มีรายการ/)
    expect(document.querySelector('input[type="date"]')).toHaveAttribute('max', todayLocalDateString())
  })

  it('undoes a mistaken entry after a second press, keeps the form open and reloads the list', async () => {
    vi.mocked(api.listCashFlows)
      .mockResolvedValueOnce([entry({ notes: 'โบนัส' })])
      .mockResolvedValueOnce([
        entry({ event_id: 'e2', action: 'withdraw', reverses_event_id: 'e1', can_undo: false }),
        entry({ notes: 'โบนัส', can_undo: false }),
      ])
    const newState = { holdings: [] } as any
    vi.mocked(api.undoCashFlow).mockResolvedValue(newState)
    const { onSuccess, onClose } = show()

    expect(await screen.findByText('+฿500.00')).toBeInTheDocument()
    const list = screen.getByRole('region', { name: 'ฝาก/ถอนล่าสุด' })
    fireEvent.click(list.querySelector('button')!)
    expect(api.undoCashFlow).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'ยืนยัน' }))

    expect(await screen.findByText('ยกเลิกแล้ว')).toBeInTheDocument()
    expect(api.undoCashFlow).toHaveBeenCalledWith('e1', 'default')
    expect(onSuccess).toHaveBeenCalledWith(newState)
    expect(onClose).not.toHaveBeenCalled()
    expect(list.querySelectorAll('li')).toHaveLength(1) // the cancelling entry is not a row of its own
    expect(list.querySelector('button')).toBeNull()
  })

  it('says why an entry could not be undone', async () => {
    vi.mocked(api.listCashFlows).mockResolvedValue([entry({})])
    vi.mocked(api.undoCashFlow).mockRejectedValue(new Error('เงินสด THB ไม่พอ'))
    show()
    await screen.findByText('+฿500.00')
    fireEvent.click(screen.getByRole('region', { name: 'ฝาก/ถอนล่าสุด' }).querySelector('button')!)
    fireEvent.click(screen.getByRole('button', { name: 'ยืนยัน' }))
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('เงินสด THB ไม่พอ'))
  })
})
