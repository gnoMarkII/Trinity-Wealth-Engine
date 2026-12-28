import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import TradeModal from './TradeModal'
import { todayLocalDateString } from '../../../utils/formatters'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: {
    executeTrade: vi.fn(),
    manageCashFlow: vi.fn(),
    getFxRate: vi.fn().mockResolvedValue({ date: '2026-08-15', currency_pair: 'USDTHB', rate: 36.5, source: 'live' }),
  },
  ApiError: class ApiError extends Error {},
}))

describe('TradeModal', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getFxRate).mockResolvedValue({ date: '2026-08-15', currency_pair: 'USDTHB', rate: 36.5, source: 'live' })
  })

  it('renders cash balance badge correctly', () => {
    const holdings = [
      { symbol: 'CASH_USD', asset_type: 'Cash', units: 100, avg_cost_usd: 1, avg_cost_thb: null, bucket_id: null },
      { symbol: 'CASH_THB', asset_type: 'Cash', units: 5000, avg_cost_usd: null, avg_cost_thb: 1, bucket_id: null },
    ]

    render(
      <TradeModal
        targets={[]}
        holdings={holdings as any}
        selectedPortfolioId="default"
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    expect(screen.getByText('💵')).toBeInTheDocument()
    expect(screen.getByText('$100.00 USD')).toBeInTheDocument()
    expect(screen.getByText('฿5,000.00 THB')).toBeInTheDocument()
  })

  it('renders quick top-up button on Insufficient cash balance error and handles top-up & auto-buy', async () => {
    const holdings = [
      { symbol: 'CASH_USD', asset_type: 'Cash', units: 0, avg_cost_usd: 1, avg_cost_thb: null, bucket_id: null },
    ]

    vi.mocked(api.executeTrade).mockRejectedValueOnce(
      new Error('Insufficient cash balance — มี 0.00 USD ต้องใช้ 300.00 USD')
    )
    vi.mocked(api.manageCashFlow).mockResolvedValue({} as any)
    vi.mocked(api.executeTrade).mockResolvedValueOnce({} as any)

    const onSuccess = vi.fn()
    const onClose = vi.fn()

    render(
      <TradeModal
        targets={[]}
        holdings={holdings as any}
        selectedPortfolioId="default"
        onClose={onClose}
        onSuccess={onSuccess}
      />
    )

    // Fill trade form for buying PG
    fireEvent.change(screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA'), { target: { value: 'PG' } })
    const numberInputs = screen.getAllByPlaceholderText('0.00') as HTMLInputElement[]
    fireEvent.change(numberInputs[0]!, { target: { value: '2.1338612' } })
    fireEvent.change(numberInputs[1]!, { target: { value: '140.59' } })

    const selects = screen.getAllByRole('combobox') as HTMLSelectElement[]
    // 3rd select is Currency (THB/USD)
    fireEvent.change(selects[2]!, { target: { value: 'USD' } })

    // Click Buy button
    const buyBtn = screen.getByRole('button', { name: /ยืนยันการซื้อ/i })
    fireEvent.click(buyBtn)

    // Wait for error banner and quick top-up button
    await waitFor(() => {
      expect(screen.getByText(/Insufficient cash balance/i)).toBeInTheDocument()
    })

    const topupBtn = screen.getByRole('button', { name: /เติมเงินสดเพิ่ม.*USD & ยืนยันการซื้อทันที/i })
    expect(topupBtn).toBeInTheDocument()

    // Click quick top-up button
    fireEvent.click(topupBtn)

    await waitFor(() => {
      expect(api.manageCashFlow).toHaveBeenCalledWith(
        expect.objectContaining({
          action: 'deposit',
          currency: 'USD',
        }),
        'default'
      )
      expect(api.executeTrade).toHaveBeenCalledTimes(2)
      expect(onSuccess).toHaveBeenCalled()
      expect(onClose).toHaveBeenCalled()
    })
  })

  it('renders quick top-up button with real backend error format: Insufficient cash in CASH_USD', async () => {
    const holdings = [
      { symbol: 'CASH_USD', asset_type: 'Cash', units: 0, avg_cost_usd: 1, avg_cost_thb: null, bucket_id: null },
    ]

    vi.mocked(api.executeTrade).mockRejectedValueOnce(
      new Error('Insufficient cash in CASH_USD (required: 300.00, available: 0.00)')
    )
    vi.mocked(api.manageCashFlow).mockResolvedValue({} as any)
    vi.mocked(api.executeTrade).mockResolvedValueOnce({} as any)

    render(
      <TradeModal
        targets={[]}
        holdings={holdings as any}
        selectedPortfolioId="default"
        onClose={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    fireEvent.change(screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA'), { target: { value: 'NVDA' } })
    const numberInputs = screen.getAllByPlaceholderText('0.00') as HTMLInputElement[]
    fireEvent.change(numberInputs[0]!, { target: { value: '2' } })
    fireEvent.change(numberInputs[1]!, { target: { value: '150' } })

    const selects = screen.getAllByRole('combobox') as HTMLSelectElement[]
    fireEvent.change(selects[2]!, { target: { value: 'USD' } })

    const buyBtn = screen.getByRole('button', { name: /ยืนยันการซื้อ/i })
    fireEvent.click(buyBtn)

    await waitFor(() => {
      expect(screen.getByText(/Insufficient cash in CASH_USD/i)).toBeInTheDocument()
    })

    const topupBtn = screen.getByRole('button', { name: /เติมเงินสดเพิ่ม.*USD & ยืนยันการซื้อทันที/i })
    expect(topupBtn).toBeInTheDocument()
  })

  it('does not pre-fill a fallback FX rate and asks for manual entry', async () => {
    vi.mocked(api.getFxRate).mockResolvedValue({ date: '2026-08-15', currency_pair: 'USDTHB', rate: 36.5, source: 'fallback' })
    render(
      <TradeModal targets={[]} holdings={[]} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />
    )

    const selects = screen.getAllByRole('combobox') as HTMLSelectElement[]
    fireEvent.change(selects[2]!, { target: { value: 'USD' } })
    fireEvent.click(screen.getByRole('button', { name: /ดึงเรท/ }))

    await waitFor(() => {
      expect(screen.getByText(/ดึงเรทจริงไม่ได้/)).toBeInTheDocument()
    })
    expect((screen.getByPlaceholderText('e.g. 34.50') as HTMLInputElement).value).toBe('')
  })

  it('pre-fills a live FX rate', async () => {
    render(
      <TradeModal targets={[]} holdings={[]} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />
    )

    const selects = screen.getAllByRole('combobox') as HTMLSelectElement[]
    fireEvent.change(selects[2]!, { target: { value: 'USD' } })
    fireEvent.click(screen.getByRole('button', { name: /ดึงเรท/ }))

    await waitFor(() => {
      expect((screen.getByPlaceholderText('e.g. 34.50') as HTMLInputElement).value).toBe('36.5000')
    })
  })

  const cash = [{ symbol: 'CASH_USD', asset_type: 'Cash', units: 100 }, { symbol: 'CASH_THB', asset_type: 'Cash', units: 0 }]
  const aapl = { symbol: 'AAPL', asset_type: 'Stock', units: 1, avg_cost_usd: 200, bucket_id: 'b_growth' }
  const targets = [{ bucket_id: 'b_growth', name: 'Growth', target_percent: 60 }, { bucket_id: 'b_gold', name: 'Gold', target_percent: 5 }]
  const open = (holdings: unknown[], onSuccess = vi.fn()) => {
    render(<TradeModal targets={targets as any} holdings={holdings as any} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={onSuccess} />)
    return onSuccess
  }
  const fill = (symbol: string, units: string, price: string) => {
    fireEvent.change(screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA'), { target: { value: symbol } })
    const [unitsInput, priceInput] = screen.getAllByPlaceholderText('0.00')
    fireEvent.change(unitsInput!, { target: { value: units } })
    fireEvent.change(priceInput!, { target: { value: price } })
  }

  it('does not deposit again when the buy fails after the top-up', async () => {
    vi.mocked(api.executeTrade)
      .mockRejectedValueOnce(new Error('Insufficient cash in CASH_USD (required: 300.00, available: 100.00)'))
      .mockRejectedValueOnce(new Error('ดึงอัตรา USDTHB จากตลาดไม่สำเร็จ'))
      .mockResolvedValueOnce({} as any)
    const funded = { holdings: [{ symbol: 'CASH_USD', asset_type: 'Cash', units: 300 }] }
    vi.mocked(api.manageCashFlow).mockResolvedValue(funded as any)
    const onSuccess = open([...cash, aapl])

    fill('AAPL', '2', '150')
    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการซื้อ \(BUY\)/ }))
    fireEvent.click(await screen.findByRole('button', { name: /เติมเงินสดเพิ่ม 200\.00 USD/ }))

    expect(await screen.findByText(/ฝากเงินเข้าพอร์ตแล้ว แต่ยังซื้อไม่สำเร็จ/)).toBeInTheDocument()
    expect(onSuccess).toHaveBeenCalledWith(funded)
    expect(screen.getByText('$300.00 USD')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการซื้อ \(BUY\)/ }))
    await waitFor(() => expect(api.executeTrade).toHaveBeenCalledTimes(3))
    expect(api.manageCashFlow).toHaveBeenCalledTimes(1)
  })

  it('tops up only what is missing when the page shows old cash', async () => {
    vi.mocked(api.executeTrade)
      .mockRejectedValueOnce(new Error('Insufficient cash in CASH_USD (required: 1,300.00, available: 1,250.00)'))
      .mockResolvedValueOnce({} as any)
    vi.mocked(api.manageCashFlow).mockResolvedValue({} as any)
    open([{ symbol: 'CASH_USD', asset_type: 'Cash', units: 5000 }, aapl])

    fill('AAPL', '10', '130')
    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการซื้อ \(BUY\)/ }))
    fireEvent.click(await screen.findByRole('button', { name: /เติมเงินสดเพิ่ม 50\.00 USD/ }))
    await waitFor(() => {
      expect(api.manageCashFlow).toHaveBeenCalledWith(expect.objectContaining({ amount: 50, currency: 'USD' }), 'default')
    })
  })

  it('keeps the type, currency and bucket of an asset already held', () => {
    open([...cash, aapl])
    fill('aapl', '1', '1')
    for (const [label, value] of [['ประเภทสินทรัพย์', 'Stock'], ['สกุลเงิน', 'USD'], ['กลุ่มกลยุทธ์', 'b_growth']]) {
      expect(screen.getByLabelText(label!)).toHaveValue(value)
      expect(screen.getByLabelText(label!)).toBeDisabled()
    }
    expect(screen.queryByText(/b_growth/)).not.toBeInTheDocument()
  })

  it('picks the usual currency for the kind of asset until one is chosen', () => {
    open([...cash, aapl])
    const type = screen.getByLabelText('ประเภทสินทรัพย์')
    const currency = screen.getByLabelText('สกุลเงิน')
    expect(currency).toHaveValue('USD') // the stocks held are in USD
    fireEvent.change(type, { target: { value: 'Fund' } })
    expect(currency).toHaveValue('THB')
    fireEvent.change(currency, { target: { value: 'USD' } })
    fireEvent.change(type, { target: { value: 'Stock' } })
    fireEvent.change(type, { target: { value: 'Fund' } })
    expect(currency).toHaveValue('USD')
  })

  it('records gold under the symbol its price is looked up by', async () => {
    vi.mocked(api.executeTrade).mockResolvedValue({} as any)
    open(cash)
    fireEvent.change(screen.getByLabelText('ประเภทสินทรัพย์'), { target: { value: 'Gold' } })
    fill((screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA') as HTMLInputElement).value, '1', '3600')
    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการซื้อ \(BUY\)/ }))
    await waitFor(() => {
      expect(api.executeTrade).toHaveBeenCalledWith(
        expect.objectContaining({ symbol: 'GOLD-99.99', asset_type: 'Gold', currency: 'USD' }), 'default')
    })
  })

  it('drops the gold symbol when gold is no longer the type', () => {
    open(cash)
    const type = screen.getByLabelText('ประเภทสินทรัพย์')
    fireEvent.change(type, { target: { value: 'Gold' } })
    expect(screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA')).toHaveValue('GOLD-99.99')
    fireEvent.change(type, { target: { value: 'Stock' } })
    expect(screen.getByPlaceholderText('e.g. AAPL, PTT, NVDA')).toHaveValue('')
  })

  it('shows the units held when selling and does not send a sale of more', () => {
    open([...cash, { ...aapl, units: 2.12345678 }])
    fireEvent.click(screen.getByRole('button', { name: 'ขาย (SELL)' }))
    const submit = screen.getByRole('button', { name: /ยืนยันการขาย/ })

    fill('AAPL', '2.12345678', '150')
    expect(screen.getByText('มีอยู่ 2.12345678 หน่วย')).toBeInTheDocument()
    expect(submit).toBeEnabled()

    fill('AAPL', '3', '150')
    expect(screen.getByRole('alert')).toHaveTextContent('กรอกขายเกินที่มี')
    expect(submit).toBeDisabled()

    fill('TSLA', '1', '150')
    expect(screen.getByRole('alert')).toHaveTextContent('ไม่มี TSLA ในพอร์ตนี้')
    expect(submit).toBeDisabled()
  })

  it('reads the cash left only from a message about cash', async () => {
    vi.mocked(api.executeTrade).mockRejectedValueOnce(new Error('Insufficient units (requested: 5, available: 2)'))
    open([...cash, { ...aapl, units: 5 }])
    fireEvent.click(screen.getByRole('button', { name: 'ขาย (SELL)' }))
    fill('AAPL', '5', '150')
    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการขาย/ }))

    expect(await screen.findByText(/available: 2/)).toBeInTheDocument()
    expect(screen.getByText('$100.00 USD')).toBeInTheDocument()
  })

  it('does not offer a day after today', () => {
    render(<TradeModal targets={[]} holdings={[]} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />)
    expect(document.querySelector('input[type="date"]')).toHaveAttribute('max', todayLocalDateString())
  })

  const showForCoop = (holdings: unknown[] = []) => {
    vi.mocked(api.executeTrade).mockResolvedValue({} as any)
    render(<TradeModal targets={[]} holdings={holdings as any} selectedPortfolioId="default" onClose={vi.fn()} onSuccess={vi.fn()} />)
    fireEvent.change(screen.getByPlaceholderText(/AAPL, PTT/), { target: { value: 'coop_demo' } })
  }

  it('fixes cooperative shares to baht, suggests 10 baht each and can leave cash alone', async () => {
    showForCoop()
    fireEvent.change(screen.getByLabelText('สกุลเงิน'), { target: { value: 'USD' } })
    fireEvent.change(screen.getByLabelText('ประเภทสินทรัพย์'), { target: { value: 'Coop' } })
    expect(screen.getByLabelText('สกุลเงิน')).toHaveValue('THB')
    expect(screen.getByLabelText('สกุลเงิน')).toBeDisabled()

    const [units, price] = screen.getAllByPlaceholderText('0.00')
    expect(price).toHaveValue(10)
    fireEvent.change(units!, { target: { value: '150' } })
    fireEvent.click(screen.getByRole('checkbox', { name: 'หักจากเงินเดือน / ยอดยกมา' }))
    fireEvent.click(screen.getByRole('button', { name: /ยืนยันการซื้อ/ }))
    await waitFor(() => expect(api.executeTrade).toHaveBeenCalledTimes(1))
    expect(vi.mocked(api.executeTrade).mock.calls[0]![0]).toMatchObject({
      symbol: 'COOP_DEMO', asset_type: 'Coop', units: 150, price: 10, currency: 'THB', paid_outside_cash: true,
    })
  })

  it('offers to leave cash alone only when buying cooperative shares', () => {
    showForCoop([{ symbol: 'COOP_DEMO', asset_type: 'Coop', units: 100, avg_cost_thb: 10 }])
    expect(screen.getByRole('checkbox')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ขาย (SELL)' }))
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ซื้อ (BUY)' }))
    fireEvent.change(screen.getByPlaceholderText(/AAPL, PTT/), { target: { value: 'AAA' } })
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
  })
})
