import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../../api/client'
import type { ActualHoldingDTO, ActualPortfolioStateDTO, CashFlowItemDTO } from '../../../api/types'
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
  event_id: 'e1', action: 'deposit', amount: 500, currency: 'THB', date: '2026-12-01', notes: '', history_only: false, can_undo: true, with_trade: false, ...over,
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

  it('keeps an old withdrawal on record without asking for the cash, then waits for the next one', async () => {
    vi.mocked(api.manageCashFlow).mockResolvedValue({} as ActualPortfolioStateDTO)
    const { onSuccess, onClose } = show()
    await screen.findByText(/ยังไม่มีรายการ/)
    const amount = document.querySelector<HTMLInputElement>('input[type="number"]')!
    fireEvent.click(screen.getByRole('button', { name: /ถอนเงินออก/ }))
    fireEvent.change(amount, { target: { value: '9000' } })
    fireEvent.change(document.querySelector('input[type="date"]')!, { target: { value: '2025-03-01' } })
    expect(screen.getByText(/ระบบจะหักเงินสดที่มีอยู่ตอนนี้ด้วย/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /ยืนยันการถอนเงิน/ })).toBeDisabled()

    fireEvent.click(screen.getByRole('checkbox', { name: /รายการเก่า/ }))
    expect(screen.queryByText(/ระบบจะหักเงินสด/)).not.toBeInTheDocument()
    vi.mocked(api.listCashFlows).mockResolvedValue([entry({ action: 'withdraw', date: '2025-03-01', history_only: true })])
    fireEvent.click(screen.getByRole('button', { name: 'บันทึกรายการถอนเก่า' }))

    expect(await screen.findByText('1 มี.ค. 2025 · รายการเก่า')).toBeInTheDocument()
    expect(api.manageCashFlow).toHaveBeenCalledWith(
      expect.objectContaining({ action: 'withdraw', amount: 9000, date: '2025-03-01', history_only: true }), 'default',
    )
    expect(onSuccess).toHaveBeenCalledOnce()
    expect(onClose).not.toHaveBeenCalled()
    expect(amount).toHaveValue(null)
  })

  it('does not carry the rate of one old deposit over to the next', async () => {
    vi.mocked(api.manageCashFlow).mockResolvedValue({} as ActualPortfolioStateDTO)
    show()
    await screen.findByText(/ยังไม่มีรายการ/)
    fireEvent.change(screen.getByRole('combobox'), { target: { value: 'USD' } })
    fireEvent.click(screen.getByRole('checkbox', { name: /รายการเก่า/ }))
    const [amount, rate] = [screen.getByPlaceholderText('0.00'), screen.getByPlaceholderText('e.g. 34.50')]
    fireEvent.change(amount, { target: { value: '10' } })
    fireEvent.change(rate, { target: { value: '34' } })
    fireEvent.click(screen.getByRole('button', { name: 'บันทึกรายการฝากเก่า' }))
    await waitFor(() => expect(rate).toHaveValue(null))
    fireEvent.change(amount, { target: { value: '20' } })
    fireEvent.click(screen.getByRole('button', { name: 'บันทึกรายการฝากเก่า' }))
    await waitFor(() => expect(api.manageCashFlow).toHaveBeenCalledTimes(2))
    expect(vi.mocked(api.manageCashFlow).mock.calls.map(([sent]) => sent.exchange_rate)).toEqual([34, null])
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

  it('sends the deposit of cooperative shares to its trade instead of offering to undo it', async () => {
    vi.mocked(api.listCashFlows).mockResolvedValue([entry({ history_only: true, can_undo: false, with_trade: true })])
    show()
    expect(await screen.findByText('แก้ที่รายการซื้อ')).toBeInTheDocument()
    expect(screen.getByText('+฿500.00')).not.toHaveClass('line-through')
    expect(screen.queryByText('ยกเลิกแล้ว')).not.toBeInTheDocument()
  })
})
