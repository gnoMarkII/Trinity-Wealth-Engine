import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../../api/client'
import IncomeModal from './IncomeModal'

vi.mock('../../../api/client', () => ({
  api: { recordIncome: vi.fn(), editIncome: vi.fn(), getTransactions: vi.fn() },
}))

const trade = (transaction_id: string, symbol: string, action: string, related_transaction_id: string | null = null) =>
  ({ transaction_id, symbol, action, related_transaction_id })

beforeEach(() => {
  vi.mocked(api.getTransactions).mockResolvedValue({ transactions: [] } as any)
})

describe('IncomeModal', () => {
  it('offers stocks since sold, but not a trade that was voided', async () => {
    vi.mocked(api.recordIncome).mockReset().mockResolvedValue({} as any)
    vi.mocked(api.getTransactions).mockResolvedValue({
      transactions: [
        trade('1', 'PTT', 'BUY'), trade('2', 'PG', 'BUY'), trade('3', 'PG', 'SELL'),
        trade('4', 'KO', 'BUY'), trade('5', 'KO', 'VOID_BUY', '4'),
      ],
    } as any)
    render(<IncomeModal holdingsSymbols={['PTT']} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />)

    const sold = await screen.findByRole('group', { name: 'ขายไปแล้ว' })
    expect(within(sold).getAllByRole('option').map((o) => o.textContent)).toEqual(['PG'])
    fireEvent.change(screen.getByLabelText('หุ้นที่จ่ายปันผล'), { target: { value: 'PG' } })
    fireEvent.change(document.querySelector('input[type="number"]')!, { target: { value: '50' } })
    fireEvent.submit(document.querySelector('form')!)
    await waitFor(() => {
      expect(api.recordIncome).toHaveBeenCalledWith(expect.objectContaining({ source_symbol: 'PG' }), 'default')
    })
  })

  it('requires the paying stock for a dividend and sends it', async () => {
    vi.mocked(api.recordIncome).mockReset().mockResolvedValue({} as any)
    render(
      <IncomeModal holdingsSymbols={['PTT', 'AAPL']} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />
    )
    fireEvent.change(document.querySelector('input[type="number"]')!, { target: { value: '1790' } })
    const form = document.querySelector('form')!
    fireEvent.submit(form)
    expect(await screen.findByText('เงินปันผลต้องระบุหุ้นที่จ่าย')).toBeInTheDocument()
    expect(api.recordIncome).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText('หุ้นที่จ่ายปันผล'), { target: { value: 'PTT' } })
    fireEvent.submit(form)
    await waitFor(() => {
      expect(api.recordIncome).toHaveBeenCalledWith(
        expect.objectContaining({ income_type: 'Dividend', amount_thb: 1790, source_symbol: 'PTT' }),
        'default',
      )
    })
  })
})

describe('IncomeModal edit mode', () => {
  it('locks type and stock and sends only amount, date and notes', async () => {
    vi.mocked(api.recordIncome).mockClear()
    vi.mocked(api.editIncome).mockResolvedValue({} as any)
    const record = {
      income_id: 'inc_a', income_type: 'Dividend' as const, amount_thb: 1000, date: '2026-09-20', source_symbol: 'PTT', notes: '',
    }
    render(
      <IncomeModal holdingsSymbols={['AAPL']} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} editRecord={record} />
    )
    const stock = screen.getByLabelText('หุ้นที่จ่ายปันผล') as HTMLSelectElement
    expect(stock.disabled).toBe(true)
    expect(stock.value).toBe('PTT') // kept even when no longer held
    fireEvent.change(document.querySelector('input[type="number"]')!, { target: { value: '1790' } })
    fireEvent.submit(document.querySelector('form')!)
    await waitFor(() => {
      expect(api.editIncome).toHaveBeenCalledWith('inc_a', { amount_thb: 1790, date: '2026-09-20', notes: '' }, 'default')
    })
    expect(api.recordIncome).not.toHaveBeenCalled()
  })
})
