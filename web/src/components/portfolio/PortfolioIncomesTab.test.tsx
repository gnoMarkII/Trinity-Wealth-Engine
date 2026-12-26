import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import PortfolioIncomesTab from './PortfolioIncomesTab'
import { api } from '../../api/client'
import type { ActualPortfolioStateDTO } from '../../api/types'

vi.mock('../../api/client', () => ({
  api: {
    syncDividends: vi.fn(),
    getActualPortfolioState: vi.fn(),
    deleteIncome: vi.fn(),
    confirmDividend: vi.fn(),
    getFundPerformance: vi.fn(),
    getTransactions: vi.fn(),
  },
}))

describe('PortfolioIncomesTab', () => {
  const soldRound = { symbol: 'PG', ex_date: '2026-07-24', pay_date: '2026-08-14', dps: 1.06, currency: 'USD', units_held: 2.13,
    status: 'received' as const, gross_native: 2.4, net_native: 2.04, gross_thb: 78.6, tax_rate: 0.15, net_thb: 66.82, fx_rate: 32.7 }
  const mockState: ActualPortfolioStateDTO = {
    last_updated: '2026-08-15T10:00:00',
    fx_rates: { USDTHB: 36.5 },
    summary: {
      total_value_thb: 250000.0,
      total_cost_basis_thb: 200000.0,
      total_unrealized_profit: 50000.0,
      passive_income_ytd: 12000.0,
      total_accumulated_dividend: 15450.0,
    },
    allocation_targets: [],
    holdings: [
      {
        symbol: 'AAPL',
        asset_type: 'Stock',
        units: 10.0,
        bucket_id: null,
        avg_cost_usd: 150.0,
        avg_cost_thb: 5475.0,
        current_price_usd: 180.0,
        current_price_thb: 6570.0,
        market_value_thb: 65700.0,
        unrealized_pnl_percent: 20.0,
        unrealized_pnl_value: 10950.0,
        market_cap_tier: 'Mega',
        yield_on_cost: null,
        company_name: 'Apple Inc.',
        pe_ratio: 28.5,
        eps: 6.3,
        payout_ratio: 0.15,
        market_cap_value: null,
        dividend_per_share: 0.96,
        dividend_yield: 0.53,
        accumulated_dividend_thb: 3450.0,
        accumulated_dividend_native: 94.52,
        upcoming_dividend_thb: 87.6,
        upcoming_dividend_native: 2.4,
        dividend_rounds: [
          {
            symbol: 'AAPL',
            ex_date: '2026-08-01',
            pay_date: '2099-08-20',
            dps: 0.24,
            currency: 'USD',
            units_held: 10.0,
            status: 'upcoming',
            gross_native: 2.4,
            net_native: 2.04,
            gross_thb: 87.6,
            tax_rate: 0.15,
            net_thb: 74.46,
            fx_rate: 36.5,
          },
          {
            symbol: 'AAPL',
            ex_date: '2026-05-10',
            pay_date: '2026-05-25',
            dps: 0.24,
            currency: 'USD',
            units_held: 10.0,
            status: 'received',
            gross_native: 2.4,
            net_native: 2.04,
            gross_thb: 87.6,
            tax_rate: 0.15,
            net_thb: 74.46,
            fx_rate: 36.5,
          },
        ],
        dividend_source: 'synced',
        fundamentals_updated_at: null,
      },
      {
        symbol: 'PTT',
        asset_type: 'Stock',
        units: 1000.0,
        bucket_id: null,
        avg_cost_usd: null,
        avg_cost_thb: 35.0,
        current_price_usd: null,
        current_price_thb: 36.0,
        market_value_thb: 36000.0,
        unrealized_pnl_percent: 2.85,
        unrealized_pnl_value: 1000.0,
        market_cap_tier: 'Large',
        yield_on_cost: null,
        company_name: 'PTT Public Company',
        pe_ratio: 10.2,
        eps: 3.5,
        payout_ratio: 0.55,
        market_cap_value: null,
        dividend_per_share: 2.0,
        dividend_yield: 5.5,
        accumulated_dividend_thb: 8500.0,
        accumulated_dividend_native: 8500.0,
        dividend_rounds: [
          {
            symbol: 'PTT',
            ex_date: '2026-03-01',
            pay_date: '2026-03-20',
            dps: 2.0,
            currency: 'THB',
            units_held: 1000.0,
            status: 'received',
            gross_native: 2000.0,
            net_native: 1800.0,
            gross_thb: 2000.0,
            tax_rate: 0.1,
            net_thb: 1800.0,
            fx_rate: 1.0,
          },
        ],
        dividend_source: 'manual',
        fundamentals_updated_at: null,
      },
      {
        symbol: 'CASH_THB',
        asset_type: 'Cash',
        units: 50000.0,
        bucket_id: null,
        avg_cost_usd: null,
        avg_cost_thb: 1.0,
        current_price_usd: null,
        current_price_thb: 1.0,
        market_value_thb: 50000.0,
        unrealized_pnl_percent: null,
        unrealized_pnl_value: null,
        market_cap_tier: null,
        yield_on_cost: null,
        company_name: null,
        pe_ratio: null,
        eps: null,
        payout_ratio: null,
        market_cap_value: null,
        dividend_per_share: null,
        dividend_yield: null,
        accumulated_dividend_thb: null,
        dividend_source: null,
        fundamentals_updated_at: null,
      },
    ],
    price_refresh_info: null,
  }

  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('renders KPI summary cards and holdings table correctly with native USD', () => {
    render(
      <PortfolioIncomesTab
        state={mockState}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )

    // Check KPIs
    expect(screen.getByText('เงินปันผลสะสมทั้งหมด (Total Accumulated)')).toBeInTheDocument()
    // Once in this tab; the income of this year is on the card above the tabs.
    expect(screen.getByText('฿15,450.00')).toBeInTheDocument()
    expect(screen.queryByText('฿12,000.00')).not.toBeInTheDocument()

    // Check Holdings (Cash excluded from table)
    expect(screen.getByText('AAPL')).toBeInTheDocument()
    expect(screen.getByText('PTT')).toBeInTheDocument()
    expect(screen.queryByText('CASH_THB')).not.toBeInTheDocument()

    // Check USD native rendering ($94.52 with (฿3,450.00))
    expect(screen.getByText('$94.52')).toBeInTheDocument()
    expect(screen.getByText('(฿3,450.00)')).toBeInTheDocument()

    // Check badges
    expect(screen.getByText('Synced')).toBeInTheDocument()
    expect(screen.getByText('Manual')).toBeInTheDocument()
  })

  it('switches between Received and Upcoming sub-tabs', () => {
    render(
      <PortfolioIncomesTab
        state={mockState}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )

    // Initially in Received tab
    expect(screen.getByText('ได้รับสุทธิ')).toBeInTheDocument()

    // Switch to Upcoming tab
    const upcomingTabBtn = screen.getByRole('button', { name: /รอรับเงิน \(Upcoming\)/ })
    fireEvent.click(upcomingTabBtn)

    // Check Upcoming UI elements
    expect(screen.getByText('เงินปันผลที่รอรับทั้งหมด (Total Upcoming)')).toBeInTheDocument()
    expect(screen.getByText('วันจ่ายเงิน')).toBeInTheDocument()
    expect(screen.getByText('20 ส.ค. 2099')).toBeInTheDocument()
  })

  it('handles dividend sync click and updates state', async () => {
    const mockOnSuccess = vi.fn()
    const syncResponse = {
      synced_symbols: 1,
      total_rounds: 2,
      total_received_rounds: 1,
      total_upcoming_rounds: 1,
      total_dividend_thb: 3450.0,
      total_upcoming_thb: 74.46,
      skipped_manual: ['PTT'],
      details: {
        AAPL: [
          {
            symbol: 'AAPL',
            ex_date: '2026-08-01',
            pay_date: '2099-08-20',
            dps: 0.24,
            currency: 'USD',
            units_held: 10.0,
            status: 'upcoming' as const,
            gross_native: 2.4,
            net_native: 2.04,
            gross_thb: 87.6,
            tax_rate: 0.15,
            net_thb: 74.46,
            fx_rate: 36.5,
          },
        ],
      },
    }

    vi.mocked(api.syncDividends).mockResolvedValue(syncResponse)
    vi.mocked(api.getActualPortfolioState).mockResolvedValue(mockState)

    render(
      <PortfolioIncomesTab
        state={mockState}
        selectedPortfolioId="default"
        onSuccess={mockOnSuccess}
      />
    )

    const syncBtn = screen.getByText('ซิงค์เงินปันผลอัตโนมัติ')
    fireEvent.click(syncBtn)

    await waitFor(() => {
      expect(api.syncDividends).toHaveBeenCalledWith('default')
      expect(api.getActualPortfolioState).toHaveBeenCalledWith(false, false, 'default')
      expect(mockOnSuccess).toHaveBeenCalledWith(mockState)
    })

    // Check banner details
    expect(screen.getByText(/ซิงค์สำเร็จ 1 สินทรัพย์ รวม 2 รอบการจ่าย/)).toBeInTheDocument()
    expect(screen.getByText(/ข้าม PTT เนื่องจากเคยถูกแก้ไขแบบกำหนดเอง/)).toBeInTheDocument()
  })

  it('filters holdings list via search input and source buttons', () => {
    render(
      <PortfolioIncomesTab
        state={mockState}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )

    // Search for AAPL
    const searchInput = screen.getByPlaceholderText('🔍 ค้นหาสัญลักษณ์หุ้น...')
    fireEvent.change(searchInput, { target: { value: 'AAPL' } })

    expect(screen.getByText('AAPL')).toBeInTheDocument()
    expect(screen.queryByText('PTT')).not.toBeInTheDocument()

    // Filter by Manual
    fireEvent.change(searchInput, { target: { value: '' } })
    const manualFilterBtn = screen.getByText('✏️ Manual')
    fireEvent.click(manualFilterBtn)

    expect(screen.queryByText('AAPL')).not.toBeInTheDocument()
    expect(screen.getByText('PTT')).toBeInTheDocument()
  })

  it('opens and closes detailed dividend rounds modal with status badges and native metrics', async () => {
    render(
      <PortfolioIncomesTab
        state={mockState}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )

    // Click "🔍 ดู 2 รอบ" on AAPL
    const viewBtn = screen.getByText('🔍 ดู 2 รอบ')
    fireEvent.click(viewBtn)

    // Check modal open
    expect(screen.getByText('รายละเอียดรอบเงินปันผล: AAPL')).toBeInTheDocument()
    expect(screen.getByText('1 ส.ค. 2026')).toBeInTheDocument()
    expect(screen.getByText('10 พ.ค. 2026')).toBeInTheDocument()
    expect(screen.getByText('⏳ รอจ่าย')).toBeInTheDocument()
    expect(screen.getByText('✅ ได้รับแล้ว')).toBeInTheDocument()

    // Close modal
    fireEvent.click(screen.getByText('ปิด'))
    expect(screen.queryByText('รายละเอียดรอบเงินปันผล: AAPL')).not.toBeInTheDocument()
  })

  it('lists recorded income and deletes an entry after confirmation', async () => {
    const withRecords: ActualPortfolioStateDTO = {
      ...mockState,
      income_records: [
        { income_id: 'inc_a', income_type: 'Dividend', amount_thb: 1790, date: '2026-09-20', source_symbol: 'PTT', notes: '' },
        { income_id: 'inc_b', income_type: 'Interest', amount_thb: 250, date: '2026-10-01', source_symbol: null, notes: 'ออมทรัพย์' },
      ],
    }
    const fresh = { ...mockState, income_records: withRecords.income_records!.slice(1) }
    vi.mocked(api.deleteIncome).mockResolvedValue(fresh)
    const onSuccess = vi.fn()
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true)

    render(<PortfolioIncomesTab state={withRecords} selectedPortfolioId="default" onSuccess={onSuccess} />)
    expect(screen.getByText('รายได้ที่บันทึกแล้ว (2 รายการ)')).toBeInTheDocument()

    const del = screen.getByLabelText('ลบรายได้ 20 ก.ย. 2026 PTT')
    fireEvent.click(del) // cancelled
    expect(api.deleteIncome).not.toHaveBeenCalled()

    fireEvent.click(del)
    await waitFor(() => expect(api.deleteIncome).toHaveBeenCalledWith('inc_a', 'default'))
    await waitFor(() => expect(onSuccess).toHaveBeenCalledWith(fresh))
    confirmSpy.mockRestore()
  })

  it('lists dividends of shares since sold and opens their rounds', () => {
    render(
      <PortfolioIncomesTab
        state={{ ...mockState, closed_dividend_rounds: [soldRound, { ...soldRound, ex_date: '2026-04-24', net_thb: 64.15 }] }}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )
    expect(screen.getByRole('heading', { name: /หุ้นที่ขายไปแล้ว ฿130\.97/ })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /PG ฿130\.97 · 2 รอบ/ }))
    expect(within(screen.getByRole('dialog')).getByText('24 ก.ค. 2026')).toBeInTheDocument()
  })

  it('says which symbols could not be looked up during a sync', async () => {
    vi.mocked(api.syncDividends).mockResolvedValue({
      synced_symbols: 1, total_rounds: 1, total_dividend_thb: 10, skipped_manual: [], fetch_failed: ['PG'], details: {},
    })
    vi.mocked(api.getActualPortfolioState).mockResolvedValue(mockState)
    render(<PortfolioIncomesTab state={mockState} selectedPortfolioId="default" onSuccess={vi.fn()} />)
    fireEvent.click(screen.getAllByRole('button', { name: /ซิงค์/ })[0]!)
    expect(await screen.findByText(/ดึงข้อมูล PG ไม่ได้ จึงคงยอดปันผลเดิมไว้/)).toBeInTheDocument()
  })

  it('shows the error when a delete is refused', async () => {
    vi.mocked(api.deleteIncome).mockRejectedValue(new Error('เงินสด THB ไม่พอสำหรับหักคืนรายได้นี้'))
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true)
    render(
      <PortfolioIncomesTab
        state={{ ...mockState, income_records: [{ income_id: 'inc_c', income_type: 'Rental', amount_thb: 3000, date: '2026-11-01' }] }}
        selectedPortfolioId="default"
        onSuccess={vi.fn()}
      />
    )
    fireEvent.click(screen.getByLabelText('ลบรายได้ 1 พ.ย. 2026 Rental'))
    expect(await screen.findByRole('alert')).toHaveTextContent('เงินสด THB ไม่พอ')
    confirmSpy.mockRestore()
  })

  it('does not call assets without a dividend feed "not synced"', async () => {
    vi.mocked(api.getFundPerformance).mockImplementation(async (symbol) =>
      ({ dividend_policy: symbol === 'FUND-A' ? 'NON_PAYING' : null }) as any)
    const base = mockState.holdings[0]!
    const other = (symbol: string, asset_type: string) => ({ ...base, symbol, asset_type, dividend_source: null, dividend_rounds: [], accumulated_dividend_thb: null })
    const holdings = [base, other('NEW', 'Stock'), other('FUND-A', 'Fund'), other('FUND-B', 'Fund'), other('GOLD-99.99', 'Gold')]
    render(<PortfolioIncomesTab state={{ ...mockState, holdings }} selectedPortfolioId="default" onSuccess={vi.fn()} />)

    const label = (symbol: string) => within(screen.getByText(symbol).closest('tr')!)
    // What never pays is folded under the table until asked for; what needs an action is not
    const fold = await screen.findByRole('button', { name: /สินทรัพย์ที่ไม่จ่ายปันผล \(2\)/ })
    expect(screen.queryByText('FUND-A')).not.toBeInTheDocument()
    fireEvent.click(fold)
    expect(label('FUND-A').getByText('ไม่จ่ายปันผล')).toBeInTheDocument()
    expect(label('FUND-B').getByText('บันทึกเอง')).toBeInTheDocument()
    expect(label('GOLD-99.99').getByText('ไม่จ่ายปันผล')).toBeInTheDocument()
    expect(label('NEW').getByText('ยังไม่ซิงค์')).toBeInTheDocument()
    expect(screen.getByText('/ 2 หุ้น')).toBeInTheDocument()
    expect(screen.getByText('1 ยังไม่ซิงค์')).toBeInTheDocument()

    fireEvent.click(fold)
    fireEvent.change(screen.getByPlaceholderText('🔍 ค้นหาสัญลักษณ์หุ้น...'), { target: { value: 'gold' } })
    expect(screen.getByText('GOLD-99.99')).toBeInTheDocument() // a search looks inside the fold
  })

  it('lists the best payers first', () => {
    const holdings = [
      { ...mockState.holdings[0]!, symbol: 'LOW', accumulated_dividend_thb: 5 },
      { ...mockState.holdings[0]!, symbol: 'HIGH', accumulated_dividend_thb: 900 },
    ]
    render(<PortfolioIncomesTab state={{ ...mockState, holdings }} selectedPortfolioId="default" onSuccess={vi.fn()} />)
    const low = screen.getByText('LOW')
    expect(screen.getByText('HIGH').compareDocumentPosition(low) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  describe('a dividend past its pay date', () => {
    const due = { ...mockState, closed_dividend_rounds: [{ ...soldRound, status: 'upcoming' as const }] }

    it('asks whether the money arrived and records the amount that did', async () => {
      const fresh = { ...mockState }
      vi.mocked(api.confirmDividend).mockRejectedValueOnce(new Error('ยังไม่ถึงวันจ่าย')).mockResolvedValue(fresh)
      const onSuccess = vi.fn()
      render(<PortfolioIncomesTab state={due} selectedPortfolioId="p1" onSuccess={onSuccess} />)
      const strip = within(screen.getByRole('region', { name: 'ปันผลที่ถึงวันจ่ายแล้ว' }))
      expect(strip.queryByText('AAPL')).not.toBeInTheDocument() // not due yet
      const arrived = strip.getByRole('button', { name: 'เงินเข้าแล้ว PG' })

      fireEvent.click(arrived)
      expect(api.confirmDividend).toHaveBeenCalledWith({ symbol: 'PG', ex_date: '2026-07-24', amount: null, already_in_cash: false }, 'p1')
      expect(await strip.findByRole('alert')).toHaveTextContent('ยังไม่ถึงวันจ่าย')
      expect(onSuccess).not.toHaveBeenCalled()

      const amount = strip.getByLabelText('ยอดที่ได้รับจาก PG')
      expect(amount).toHaveValue(2.04)
      fireEvent.change(amount, { target: { value: '' } })
      expect(arrived).toBeDisabled()
      fireEvent.change(amount, { target: { value: '2.01' } })
      fireEvent.click(strip.getByRole('button', { name: 'ยอดเงินสดรวม PG ไว้แล้ว' }))
      await waitFor(() => expect(onSuccess).toHaveBeenCalledWith(fresh))
      expect(api.confirmDividend).toHaveBeenLastCalledWith({ symbol: 'PG', ex_date: '2026-07-24', amount: 2.01, already_in_cash: true }, 'p1')
    })

    it('is not the next payout, and there is no strip when nothing is due', () => {
      const { rerender } = render(<PortfolioIncomesTab state={due} selectedPortfolioId="p1" onSuccess={vi.fn()} />)
      fireEvent.click(screen.getByRole('button', { name: /รอรับเงิน \(Upcoming\)/ }))
      expect(screen.getByText('รอยืนยัน')).toBeInTheDocument()
      expect(screen.getByText('20 ส.ค. 2099 (AAPL)')).toBeInTheDocument()
      rerender(<PortfolioIncomesTab state={mockState} selectedPortfolioId="p1" onSuccess={vi.fn()} />)
      expect(screen.queryByRole('region', { name: 'ปันผลที่ถึงวันจ่ายแล้ว' })).not.toBeInTheDocument()
    })

    it('can be undone but not edited once confirmed', () => {
      const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(false)
      const rec = { income_id: 'i1', income_type: 'Dividend' as const, amount_thb: 66.82, date: '2026-08-14', source_symbol: 'PG', cash_currency: 'USD' as const, cash_amount: 0 }
      render(<PortfolioIncomesTab state={{ ...mockState, income_records: [rec] }} selectedPortfolioId="p1" onSuccess={vi.fn()} />)
      expect(screen.queryByLabelText('แก้ไขรายได้ 14 ส.ค. 2026 PG')).not.toBeInTheDocument()
      fireEvent.click(screen.getByLabelText('ลบรายได้ 14 ส.ค. 2026 PG'))
      expect(confirmSpy).toHaveBeenCalledWith(expect.stringContaining('เงินสดไม่เปลี่ยน'))
      confirmSpy.mockRestore()
    })
  })
})
