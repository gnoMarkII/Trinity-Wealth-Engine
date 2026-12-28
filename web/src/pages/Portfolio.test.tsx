import { act, render, screen, waitFor, fireEvent } from '@testing-library/react'
import { describe, expect, it, vi, beforeAll, beforeEach } from 'vitest'
import { MemoryRouter, Route, Routes, useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import Portfolio from './Portfolio'
import { api } from '../api/client'

function CurrentQuery() {
  const [searchParams] = useSearchParams()
  return <output data-testid="current-query">{searchParams.toString()}</output>
}

function RouteHistoryControls() {
  const navigate = useNavigate()
  return (
    <div>
      <button type="button" onClick={() => navigate(-1)}>Route back</button>
      <button type="button" onClick={() => navigate(1)}>Route forward</button>
    </div>
  )
}

vi.mock('../api/client', () => ({
  api: {
    getTransactions: vi.fn(),
    getActualPortfolioState: vi.fn(),
    getActualBucketAllocations: vi.fn(),
    getActualWatchlist: vi.fn(),
    getPortfolioCalendar: vi.fn(),
    getEconomicCalendar: vi.fn(),
    getActualGoals: vi.fn(),
    getActualPerformance: vi.fn(),
    getYearlyReport: vi.fn(),
    refreshYearlyReport: vi.fn(),
    getActualJournal: vi.fn(),
    listPortfolios: vi.fn(),
    removeHolding: vi.fn(),
    syncDividends: vi.fn(),
  },
}))

describe('Portfolio Page', () => {
  // The page loads its tabs on demand; on a busy machine that alone can outlast a query's one-second wait
  beforeAll(async () => {
    await Promise.all(Object.values(import.meta.glob([
      '../components/portfolio/*Tab.tsx',
      '../components/portfolio/Modals/*Modal.tsx',
      '../components/portfolio/essence/InvestorPrinciplesTab.tsx',
      '../components/portfolio/pvd/PvdAllocationStudio.tsx',
    ])).map((load) => load()))
  }, 60_000)

  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.listPortfolios).mockResolvedValue([
      { id: 'default', name: 'พอร์ตลงทุนหลัก', is_default: true, created_at: '2026-07-16T10:00:00Z' },
    ])
    vi.mocked(api.getActualPortfolioState).mockResolvedValue({
      last_updated: '2026-07-16T10:00:00Z',
      fx_rates: { USD: 35.0 },
      summary: {
        total_value_thb: 1000000,
        total_cost_basis_thb: 900000,
        total_unrealized_profit: 100000,
        passive_income_ytd: 20000,
      },
      allocation_targets: [
        { bucket_id: 'CORE', name: 'Core Equities', target_percent: 60, color: null },
      ],
      holdings: [
        {
          symbol: 'AAPL',
          asset_type: 'US_STOCK',
          units: 10,
          bucket_id: 'CORE',
          avg_cost_usd: 150,
          avg_cost_thb: 5250,
          current_price_usd: 180,
          current_price_thb: 6300,
          market_value_thb: 63000,
          unrealized_pnl_percent: 20,
          unrealized_pnl_value: 10500,
          market_cap_tier: 'Mega',
          yield_on_cost: 1.5,
          company_name: 'Apple Inc.',
          pe_ratio: 28.5,
          eps: 6.31,
          payout_ratio: 15,
          market_cap_value: 2800000000000,
          dividend_per_share: 0.96,
          dividend_yield: 0.53,
          accumulated_dividend_thb: null,
          fundamentals_updated_at: 1721123456,
        },
      ],
      price_refresh_info: null,
    })

    vi.mocked(api.getActualBucketAllocations).mockResolvedValue({
      warning: null,
      summaries: [
        {
          bucket_id: 'CORE',
          name: 'Core Equities',
          target_percent: 60,
          actual_value_thb: 60000,
          actual_percent: 60,
          variance: 0,
          color: null,
        },
      ],
    })

    vi.mocked(api.getPortfolioCalendar).mockResolvedValue({ generated_at: '', events: [], tickers_fetched: 0, tickers_failed: [] })
    vi.mocked(api.getEconomicCalendar).mockResolvedValue({ generated_at: '', events: [], sources: [] })
    vi.mocked(api.getActualWatchlist).mockResolvedValue({
      last_updated: null,
      items: [],
    })

    vi.mocked(api.getActualGoals).mockResolvedValue({
      n_goals: 0,
      goals: [],
      generated_at: null,
    })

    vi.mocked(api.getActualPerformance).mockResolvedValue([])
    vi.mocked(api.getActualJournal).mockResolvedValue([])
    vi.mocked(api.getTransactions).mockResolvedValue({
      portfolio_id: 'default',
      transactions: [],
      summary: { total_buy_count: 0, total_sell_count: 0, total_buy_thb: 0, total_sell_thb: 0, total_realized_pnl_thb: 0 },
    })
  })

  it.each([
    ['watchlist&portfolio_id=growth', '/screener?tab=watchlist&portfolio=growth'],
    ['calendar&portfolio_id=growth', '/digest?tab=calendar&portfolio=growth'],
    ['calendar', '/digest?tab=calendar&portfolio=default'],
  ])('sends the old address ?tab=%s to its new page', (query, target) => {
    const Address = () => {
      const { pathname, search } = useLocation()
      return <output>{pathname + search}</output>
    }
    render(
      <MemoryRouter initialEntries={[`/portfolio?tab=${query}`]}>
        <Routes>
          <Route path="/portfolio" element={<Portfolio />} />
          <Route path="*" element={<Address />} />
        </Routes>
      </MemoryRouter>
    )
    expect(screen.getByText(target)).toBeInTheDocument()
    expect(api.getActualPortfolioState).not.toHaveBeenCalled()
  })

  it('renders Actual Portfolio Hub title and fetches initial data', async () => {
    render(
      <MemoryRouter>
        <Portfolio />
      </MemoryRouter>
    )

    expect(screen.getByText('Actual Portfolio Hub')).toBeInTheDocument()

    await waitFor(() => {
      expect(api.getActualPortfolioState).toHaveBeenCalledWith(false, false, 'default')
      expect(api.getActualBucketAllocations).toHaveBeenCalled()
    })

    expect(await screen.findByText(/Total Portfolio NAV/i)).toBeInTheDocument()
    expect((await screen.findAllByText('Core Equities')).length).toBeGreaterThanOrEqual(1)
  })


  it('switches to Holdings tab when tab control is clicked', async () => {
    render(
      <MemoryRouter>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(api.getActualPortfolioState).toHaveBeenCalled()
    })

    const holdingsTabBtn = screen.getByRole('button', { name: /Holdings/i })
    fireEvent.click(holdingsTabBtn)

    // The tab's code is loaded on the first click, which can take over a second on a busy machine.
    const company = await screen.findByText('Apple Inc.', undefined, { timeout: 4000 })
    expect(company.closest('tr')).toHaveTextContent('AAPL')
  })

  it('infers the PVD transaction view from a holdings symbol in the URL', async () => {
    render(
      <MemoryRouter initialEntries={['/?tab=transactions&symbol=PVD_SINSA_GTO']}>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getTransactions).toHaveBeenCalledWith('default'))
    expect(screen.getByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tab', { name: 'สินทรัพย์' })).toHaveAttribute('aria-selected', 'false')
  })

  it('lets an explicit tx_view override symbol-based inference', async () => {
    render(
      <MemoryRouter initialEntries={['/?tab=transactions&tx_view=assets&symbol=PVD_SINSA_GTO']}>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getTransactions).toHaveBeenCalledWith('default'))
    expect(screen.getByRole('tab', { name: 'สินทรัพย์' })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'false')
  })

  it('clears a conflicting URL symbol when a user changes the transaction view', async () => {
    render(
      <MemoryRouter initialEntries={['/?tab=transactions&symbol=PVD_SINSA_GTO']}>
        <Portfolio />
        <CurrentQuery />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getTransactions).toHaveBeenCalledWith('default'))
    fireEvent.click(screen.getByRole('tab', { name: 'สินทรัพย์' }))
    await waitFor(() => {
      expect(screen.getByRole('tab', { name: 'สินทรัพย์' })).toHaveAttribute('aria-selected', 'true')
      expect(screen.getByTestId('current-query')).toHaveTextContent('tx_view=assets')
      expect(screen.getByTestId('current-query')).not.toHaveTextContent('symbol=')
    })
  })

  it('opens the asset view with a symbol filter from Holdings', async () => {
    render(
      <MemoryRouter initialEntries={['/?tab=overview']}>
        <Portfolio />
        <CurrentQuery />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: /Holdings/i }))
    const transactionButton = await screen.findByTitle('ดูประวัติ Transactions ของ AAPL')
    fireEvent.click(transactionButton)

    await waitFor(() => {
      expect(screen.getByRole('tab', { name: 'สินทรัพย์' })).toHaveAttribute('aria-selected', 'true')
      expect(screen.getByTestId('current-query')).toHaveTextContent('tx_view=assets')
      expect(screen.getByTestId('current-query')).toHaveTextContent('symbol=AAPL')
    })
    expect(api.getTransactions).toHaveBeenCalledWith('default')
  })

  it('opens the PVD statements workflow from Summary while preserving the portfolio URL', async () => {
    vi.mocked(api.getActualPortfolioState).mockResolvedValue({
      last_updated: '2026-10-14T16:34:48Z', fx_rates: {},
      summary: { total_value_thb: 1200, total_cost_basis_thb: 1000, total_unrealized_profit: 200, passive_income_ytd: 0 },
      allocation_targets: [],
      holdings: [{
        symbol: 'SINSA_FI', asset_type: 'PVD', units: 120, status: 'active', archived_at: null,
        bucket_id: 'retirement_pvd', avg_cost_usd: null, avg_cost_thb: 8.33,
        current_price_usd: null, current_price_thb: 10, market_value_thb: 1200,
        unrealized_pnl_percent: 20, unrealized_pnl_value: 200,
        market_cap_tier: null, yield_on_cost: null, company_name: 'Fixed Income',
        pe_ratio: null, eps: null, payout_ratio: null, market_cap_value: null,
        dividend_per_share: null, dividend_yield: null, accumulated_dividend_thb: null,
        fundamentals_updated_at: null,
        pvd_valuation: {
          payload_version: 1, fund_code: 'SINSA_FI', sub_fund_code: 'SINSA_FI',
          units: '120', statement_nav: '10', statement_market_value: '1200',
          reconciliation_adjustment: '0', cost_basis: '1000', as_of_date: '2026-06-30',
          statement_fingerprint: 'synthetic', archive_id: 'synthetic',
        },
      }],
      pvd_statements: [], price_refresh_info: { SINSA_FI: 'Statement NAV 10.00 THB (2026-06-30)' },
    })
    render(
      <MemoryRouter initialEntries={['/?portfolio_id=port-pvd&tab=overview&symbol=AAPL']}>
        <Portfolio />
        <CurrentQuery />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalledWith(false, false, 'port-pvd'))
    // The tab itself opens there too, as the asset table of such a portfolio is empty
    await screen.findByRole('button', { name: 'ดู/อัปเดต Statement PVD' })
    fireEvent.click(screen.getByRole('button', { name: /^Transactions/ }))
    expect(await screen.findByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'true')
    fireEvent.click(screen.getByRole('button', { name: /Holdings/ }))
    fireEvent.click(await screen.findByRole('button', { name: 'ดู/อัปเดต Statement PVD' }))

    await waitFor(() => {
      expect(screen.getByTestId('current-query')).toHaveTextContent('portfolio_id=port-pvd')
      expect(screen.getByTestId('current-query')).toHaveTextContent('tab=transactions')
      expect(screen.getByTestId('current-query')).toHaveTextContent('tx_view=pvd')
      expect(screen.getByTestId('current-query')).not.toHaveTextContent('symbol=')
      expect(screen.getByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'true')
    })
  })

  it('ignores an old holding mutation response after switching portfolios', async () => {
    vi.mocked(api.listPortfolios).mockResolvedValue([
      { id: 'default', name: 'พอร์ตลงทุนหลัก', is_default: true, created_at: '2026-07-16T10:00:00Z' },
      { id: 'port-a', name: 'Portfolio A', is_default: false, created_at: '2026-07-16T10:00:00Z' },
      { id: 'port-b', name: 'Portfolio B', is_default: false, created_at: '2026-07-16T10:00:00Z' },
    ])
    const oldState = {
      last_updated: '2026-07-16T10:00:00Z', fx_rates: {},
      summary: { total_value_thb: 1000000, total_cost_basis_thb: 900000, total_unrealized_profit: 100000, passive_income_ytd: 0 },
      allocation_targets: [],
      holdings: [{
        symbol: 'OLD_ASSET', asset_type: 'Stock', units: 1, bucket_id: null,
        avg_cost_usd: null, avg_cost_thb: 10, current_price_usd: null, current_price_thb: 10,
        market_value_thb: 10, unrealized_pnl_percent: 0, unrealized_pnl_value: 0,
        market_cap_tier: null, yield_on_cost: null, company_name: 'Old portfolio asset',
        pe_ratio: null, eps: null, payout_ratio: null, market_cap_value: null,
        dividend_per_share: null, dividend_yield: null, accumulated_dividend_thb: null,
        fundamentals_updated_at: null,
      }],
      price_refresh_info: null,
    }
    const newState = {
      ...oldState,
      summary: { total_value_thb: 200000, total_cost_basis_thb: 180000, total_unrealized_profit: 20000, passive_income_ytd: 0 },
      holdings: [{ ...oldState.holdings[0], symbol: 'NEW_ASSET', company_name: 'New portfolio asset' }],
    }
    vi.mocked(api.getActualPortfolioState).mockImplementation(async (_refresh, _force, portfolioId) =>
      portfolioId === 'port-b' ? newState as any : oldState as any
    )
    let resolveRemove!: (state: any) => void
    const pendingRemove = new Promise<any>((resolve) => { resolveRemove = resolve })
    vi.mocked(api.removeHolding).mockReturnValue(pendingRemove)
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(true)

    render(
      <MemoryRouter initialEntries={['/?portfolio_id=port-a&tab=holdings']}>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalledWith(false, false, 'port-a'))
    fireEvent.click(await screen.findByTitle('ลบ Holding ออกจากพอร์ต'))
    await waitFor(() => expect(api.removeHolding).toHaveBeenCalledWith('OLD_ASSET', 'port-a'))
    fireEvent.change(screen.getAllByRole('combobox')[0]!, { target: { value: 'port-b' } })
    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalledWith(false, false, 'port-b'))
    expect(await screen.findByText('NEW_ASSET')).toBeInTheDocument()

    resolveRemove(oldState as any)
    await waitFor(() => expect(screen.getByText('฿200,000.00')).toBeInTheDocument())
    expect(screen.getByText('NEW_ASSET')).toBeInTheDocument()
    expect(screen.queryByText('OLD_ASSET')).not.toBeInTheDocument()
    confirmSpy.mockRestore()
  })

  it('restores the selected transaction subtab with browser back and forward navigation', async () => {
    render(
      <MemoryRouter initialEntries={['/?tab=transactions&tx_view=assets']}>
        <Portfolio />
        <RouteHistoryControls />
      </MemoryRouter>
    )

    await waitFor(() => expect(api.getTransactions).toHaveBeenCalledWith('default'))
    fireEvent.click(screen.getByRole('tab', { name: 'PVD' }))
    await waitFor(() => expect(screen.getByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'true'))

    fireEvent.click(screen.getByRole('button', { name: 'Route back' }))
    await waitFor(() => expect(screen.getByRole('tab', { name: 'สินทรัพย์' })).toHaveAttribute('aria-selected', 'true'))
    fireEvent.click(screen.getByRole('button', { name: 'Route forward' }))
    await waitFor(() => expect(screen.getByRole('tab', { name: 'PVD' })).toHaveAttribute('aria-selected', 'true'))
  })

  it('shows every goal in one line until its details are opened', async () => {
    vi.mocked(api.getActualGoals).mockResolvedValue({
      n_goals: 1,
      goals: [
        {
          name: 'Retirement Fund',
          target_amount_thb: 5000000,
          goal_type: 'nav_target',
          current_amount_thb: 1000000,
          progress_pct: 20,
          deadline: '2035-12-31',
          deadline_days_left: 3500,
          notes: 'Test goal',
        },
      ],
      generated_at: '2026-07-16T10:00:00Z',
    })

    render(
      <MemoryRouter>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByText('Retirement Fund')).toBeInTheDocument()
      expect(screen.getByText('20%')).toBeInTheDocument()
    })
    expect(screen.queryByRole('button', { name: /เพิ่มเป้าหมาย/ })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ดูรายละเอียดเป้าหมาย' }))
    expect(await screen.findByRole('button', { name: /เพิ่มเป้าหมาย/ })).toBeInTheDocument()
  })

  it('opens the first tab when the link names a tab that does not exist', async () => {
    render(
      <MemoryRouter initialEntries={['/portfolio?tab=buckets']}>
        <Portfolio />
      </MemoryRouter>
    )
    expect(await screen.findByRole('button', { name: 'Strategy Buckets' })).toHaveAttribute('aria-pressed', 'true')
    expect(await screen.findByText('Strategy Buckets Breakdown')).toBeInTheDocument()
  })

  it('renders reset portfolio button on principles tab and opens reset modal when clicked', async () => {
    render(
      <MemoryRouter initialEntries={['/portfolio?tab=principles&portfolio_id=default']}>
        <Portfolio />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /ล้างพอร์ต/i })).toBeInTheDocument()
    })

    const resetBtn = screen.getByRole('button', { name: /ล้างพอร์ต/i })
    fireEvent.click(resetBtn)

    await waitFor(() => {
      expect(screen.getByText(/ยืนยันการล้างข้อมูลพอร์ต/i)).toBeInTheDocument()
    })
  })

  it('asks for the results of the chosen portfolio once their tab is open', async () => {
    vi.mocked(api.getYearlyReport).mockResolvedValue({
      refreshing: false,
      problem: { reason: 'no_trades', symbols: [] },
      late_navs: [], not_counted: [],
      years: [],
    })
    render(
      <MemoryRouter initialEntries={['/portfolio?portfolio_id=growth']}>
        <Portfolio />
      </MemoryRouter>
    )
    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalled())
    expect(api.getYearlyReport).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'ผลงาน' }))

    expect(await screen.findByText(/ยังไม่มีรายการซื้อขาย จึงยังไม่มี/)).toBeInTheDocument()
    expect(api.getYearlyReport).toHaveBeenCalledWith('growth')
  })

  it.each(['yearly', 'analytics'])('opens the results from an old link to the %s tab', async (tab) => {
    vi.mocked(api.getYearlyReport).mockResolvedValue({ refreshing: false, late_navs: [], not_counted: [], years: [] })
    render(
      <MemoryRouter initialEntries={[`/portfolio?tab=${tab}&portfolio_id=growth`]}>
        <Portfolio />
      </MemoryRouter>
    )
    expect(await screen.findByRole('region', { name: 'ผลงาน' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ผลงาน' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('waits for market price refresh to finish before refetching goals so goal NAV never zeroes or goes stale', async () => {
    const initialState = {
      last_updated: '2026-12-05T11:00:00',
      base_currency: 'THB',
      summary: {
        total_value_thb: 600000,
        total_cost_basis_thb: 600000,
        total_unrealized_profit: 0,
        total_realized_profit_ytd: 0,
        passive_income_ytd: 0,
      },
      fx_rates: { USDTHB: 33.8 },
      holdings: [],
      allocation_targets: [],
    }
    const refreshedState = {
      ...initialState,
      last_updated: '2026-12-05T11:21:13',
      summary: { ...initialState.summary, total_value_thb: 628245.67 },
    }

    let resolveRefresh!: (val: typeof refreshedState) => void
    const refreshDeferred = new Promise<typeof refreshedState>((resolve) => {
      resolveRefresh = resolve
    })

    vi.mocked(api.getActualPortfolioState).mockImplementation((refreshPrices) =>
      refreshPrices ? (refreshDeferred as any) : Promise.resolve(initialState as any)
    )
    vi.mocked(api.getActualGoals)
      .mockResolvedValueOnce({
        n_goals: 1,
        goals: [
          {
            name: 'พอร์ตลงทุนเอง',
            target_amount_thb: 10000000,
            goal_type: 'nav_target',
            current_amount_thb: 600000,
            progress_pct: 6.0,
            deadline: '2036-12-31',
            deadline_days_left: 3678,
            notes: '',
          },
        ],
        generated_at: '2026-12-05T11:00:00Z',
      })
      .mockResolvedValueOnce({
        n_goals: 1,
        goals: [
          {
            name: 'พอร์ตลงทุนเอง',
            target_amount_thb: 10000000,
            goal_type: 'nav_target',
            current_amount_thb: 628245.67,
            progress_pct: 6.28,
            deadline: '2036-12-31',
            deadline_days_left: 3678,
            notes: '',
          },
        ],
        generated_at: '2026-12-05T11:21:14Z',
      })

    render(
      <MemoryRouter>
        <Portfolio />
      </MemoryRouter>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'ดูรายละเอียดเป้าหมาย' }))
    await waitFor(() => expect(screen.getAllByText('฿600,000.00').length).toBeGreaterThanOrEqual(2))
    expect(api.getActualGoals).toHaveBeenCalledTimes(1)

    const refreshBtn = screen.getByRole('button', { name: /อัปเดตราคาตลาด & Snapshot วันนี้/i })
    fireEvent.click(refreshBtn)

    await waitFor(() => expect(api.getActualPortfolioState).toHaveBeenCalledWith(true, true, 'default'))
    // Goals MUST NOT fire while refresh_prices=true is still running
    expect(api.getActualGoals).toHaveBeenCalledTimes(1)

    vi.mocked(api.getActualPortfolioState).mockResolvedValue(refreshedState as any)
    resolveRefresh(refreshedState)

    await waitFor(() => expect(api.getActualGoals).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.getAllByText('฿628,245.67').length).toBeGreaterThanOrEqual(2))
  })

  it.each(['works', 'fails', 'is overtaken'])('brings in dividends after the prices are on the page, when the lookup %s', async (outcome) => {
    const first = await api.getActualPortfolioState(false, false, 'default')
    const withNav = (nav: number) => ({ ...first, summary: { ...first.summary, total_value_thb: nav } })
    let finish = () => {}
    vi.mocked(api.syncDividends).mockImplementationOnce(() => new Promise((resolve, reject) => {
      finish = () => (outcome === 'fails' ? reject(new Error('no answer')) : resolve({} as never))
    }))
    vi.mocked(api.getActualPortfolioState).mockImplementation(async (refresh) => withNav(refresh ? 222222 : 111111))
    render(<MemoryRouter><Portfolio /></MemoryRouter>)
    await screen.findAllByTitle('฿111,111.00')

    const button = screen.getByRole('button', { name: /อัปเดตราคาตลาด & Snapshot วันนี้/ })
    fireEvent.click(button)
    await screen.findAllByTitle('฿222,222.00')
    await waitFor(() => expect(api.syncDividends).toHaveBeenCalledWith('default'))
    await waitFor(() => expect(button).toBeEnabled()) // not held up by the lookup

    vi.mocked(api.getActualPortfolioState).mockImplementation(async (refresh) => withNav(refresh ? 444444 : 333333))
    if (outcome === 'is overtaken') {
      vi.mocked(api.syncDividends).mockImplementationOnce(() => new Promise(() => {}))
      fireEvent.click(button)
      await screen.findAllByTitle('฿444,444.00')
    }
    await act(async () => { finish() })
    const shown = { works: '฿333,333.00', fails: '฿222,222.00', 'is overtaken': '฿444,444.00' }[outcome]!
    expect((await screen.findAllByTitle(shown)).length).toBeGreaterThan(0)
    expect(screen.queryByText('no answer')).not.toBeInTheDocument()
  })

  it('shows จัดสรร PVD tab only for portfolios with PVD holdings/statements and redirects non-PVD tab=pvd', async () => {
    const { unmount } = render(
      <MemoryRouter initialEntries={['/?tab=pvd&portfolio_id=default']}>
        <Portfolio />
        <CurrentQuery />
      </MemoryRouter>
    )

    // Non-PVD portfolio hides จัดสรร PVD tab and redirects tab=pvd -> overview
    await waitFor(() => expect(screen.queryByRole('button', { name: /จัดสรร PVD/i })).not.toBeInTheDocument())
    await waitFor(() => expect(screen.getByTestId('current-query')).toHaveTextContent('tab=overview'))
    unmount()

    // PVD portfolio reveals จัดสรร PVD tab
    vi.mocked(api.getActualPortfolioState).mockResolvedValueOnce({
      last_updated: '2026-12-06T10:00:00Z',
      fx_rates: { USD: 35.0 },
      summary: { total_value_thb: 500000, total_cost_basis_thb: 450000, total_unrealized_profit: 50000, passive_income_ytd: 0 },
      allocation_targets: [],
      holdings: [
        {
          symbol: 'PVD_SINSA_GLOB',
          asset_type: 'PVD',
          units: 10000,
          bucket_id: 'retirement_pvd',
          avg_cost_usd: null,
          avg_cost_thb: 45,
          current_price_usd: null,
          current_price_thb: 50,
          market_value_thb: 500000,
          unrealized_pnl_percent: 11.1,
          unrealized_pnl_value: 50000,
          market_cap_tier: null,
          yield_on_cost: null,
          company_name: 'B-GLOBAL',
          pe_ratio: null,
          eps: null,
          payout_ratio: null,
          market_cap_value: null,
          dividend_per_share: null,
          dividend_yield: null,
          accumulated_dividend_thb: null,
          fundamentals_updated_at: null,
        },
      ],
      price_refresh_info: null,
      pvd_statements: [],
    })

    render(
      <MemoryRouter initialEntries={['/?portfolio_id=port_pvd&tab=incomes']}>
        <Portfolio />
        <CurrentQuery />
      </MemoryRouter>
    )

    expect(await screen.findByRole('button', { name: /จัดสรร PVD/i })).toBeInTheDocument()
    // Provident funds pay no dividend: no tab, card or button for one, and a link to the tab goes to the first
    await waitFor(() => expect(screen.getByTestId('current-query')).toHaveTextContent('tab=overview'))
    expect(screen.queryByRole('button', { name: /Dividends/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /ปันผล\/รายรับ/ })).not.toBeInTheDocument()
    expect(screen.queryByText('Passive Income YTD')).not.toBeInTheDocument()
  })

  it('counts dividends waiting to be confirmed on the Dividends tab, whichever tab is open', async () => {
    const base = await api.getActualPortfolioState(false, false, 'default')
    const round = (symbol: string, pay_date: string) => ({
      symbol, ex_date: '2026-01-05', pay_date, dps: 1, currency: 'USD', units_held: 1, status: 'upcoming' as const,
      gross_native: 1, net_native: 0.85, gross_thb: 35, tax_rate: 0.15, net_thb: 29.75, fx_rate: 35,
    })
    vi.mocked(api.getActualPortfolioState).mockResolvedValue({
      ...base, closed_dividend_rounds: [round('AAA', '2026-01-20'), round('BBB', '2026-01-21'), round('CCC', '2099-01-20')],
    })
    render(<MemoryRouter initialEntries={['/?tab=overview']}><Portfolio /></MemoryRouter>)
    expect(await screen.findByRole('button', { name: /Dividends\s*2\s*รายการรอยืนยันเงินเข้า/ })).toBeInTheDocument()
    expect(screen.getByText('Passive Income YTD')).toBeInTheDocument()
  })
})

