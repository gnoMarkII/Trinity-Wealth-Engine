import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import Funds from './Funds'

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return {
    ...actual,
    api: {
      ...actual.api,
      getActualPortfolioState: vi.fn(),
      getActualWatchlist: vi.fn(),
      searchFunds: vi.fn(),
      getFundPerformance: vi.fn(),
      getFundConstituents: vi.fn(),
      compareFunds: vi.fn(),
    },
  }
})

const mockPerf = {
  symbol: 'KT70/30-NT',
  name_th: 'กรุงไทย 70/30',
  resolved_proxy_symbol: null,
  resolution_source: 'EXACT' as const,
  latest_nav: 12.3456,
  latest_nav_date: '2026-12-18',
  daily_percent_change: 0.5,
  currency: 'THB',
  currency_source: 'DEFAULT' as const,
  timeframe: '3Y' as const,
  effective_start_date: '2024-01-02',
  effective_end_date: '2026-12-18',
  observations: 250,
  data_quality: 'FULL' as const,
  is_stale: false,
  fetched_at: '2026-12-18T12:00:00Z',
  return_basis: 'NAV_PRICE_ONLY' as const,
  dividend_data_quality: 'UNAVAILABLE' as const,
  dividend_policy: 'NON_PAYING' as const,
  caveat_message_th: null,
  is_held_in_portfolio: true,
  portfolio_weight_pct: 10.0,
  returns: {
    return_1m_pct: 1.0,
    return_3m_pct: 2.0,
    return_6m_pct: 3.0,
    return_ytd_pct: 6.0,
    return_1y_pct: 8.0,
    cagr_3y_pct: 5.5,
    cagr_5y_pct: null,
    since_inception_cagr_pct: 5.2,
  },
  risk: {
    annualized_vol_pct: 9.0,
    max_drawdown_pct: -7.5,
    max_drawdown_peak_date: '2025-02-01',
    max_drawdown_trough_date: '2025-04-01',
    recovery_days: 45,
    sharpe_proxy: 0.39,
    risk_free_rate_pct: 2.0,
  },
  nav_series: [
    { date: '2026-01-02', nav: 11.5, drawdown_pct: 0.0 },
    { date: '2026-12-18', nav: 12.3456, drawdown_pct: 0.0 },
  ],
}

const mockCompare = {
  timeframe: '3Y' as const,
  correlation_window: '3Y' as const,
  aligned_start_date: '2024-01-02',
  aligned_end_date: '2026-12-18',
  currency_warning_th: null,
  funds: [
    {
      symbol: 'B-GLOBAL',
      status: 'OK' as const,
      name_th: 'บัวหลวงโกลบอล',
      currency: 'THB',
      is_stale: false,
      dividend_policy: 'NON_PAYING' as const,
      return_basis: 'TOTAL_RETURN' as const,
      dividend_data_quality: 'COMPLETE' as const,
      data_quality: 'FULL' as const,
      returns: { return_ytd_pct: 12.0, return_1y_pct: 15.0, cagr_3y_pct: 10.0, cagr_5y_pct: 8.0 },
      risk: { annualized_vol_pct: 14.0, max_drawdown_pct: -12.0, sharpe_proxy: 0.57, risk_free_rate_pct: 2.0 },
    },
    {
      symbol: 'K-CHANGE-A(A)',
      status: 'OK' as const,
      name_th: 'เค พอสซิทีฟ เชนจ์',
      currency: 'THB',
      is_stale: false,
      dividend_policy: 'NON_PAYING' as const,
      return_basis: 'TOTAL_RETURN' as const,
      dividend_data_quality: 'COMPLETE' as const,
      data_quality: 'FULL' as const,
      returns: { return_ytd_pct: 9.0, return_1y_pct: 11.0, cagr_3y_pct: 7.0, cagr_5y_pct: 6.0 },
      risk: { annualized_vol_pct: 18.0, max_drawdown_pct: -20.0, sharpe_proxy: 0.28, risk_free_rate_pct: 2.0 },
    },
  ],
  normalized_series: [
    { date: '2024-01-02', values: { 'B-GLOBAL': 100.0, 'K-CHANGE-A(A)': 100.0 } },
    { date: '2026-12-18', values: { 'B-GLOBAL': 133.1, 'K-CHANGE-A(A)': 122.5 } },
  ],
  correlations: [
    { symbol_a: 'B-GLOBAL', symbol_b: 'K-CHANGE-A(A)', correlation: 0.84, common_weeks: 120, warning_th: null },
  ],
  overlapping_holdings: [
    {
      name: 'Microsoft',
      ticker: 'MSFT',
      weights_by_symbol: { 'B-GLOBAL': 6.5, 'K-CHANGE-A(A)': 4.0 },
      overlap_weight_pct: 4.0,
    },
  ],
}

describe('Funds Workspace Page', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.getActualPortfolioState).mockResolvedValue({
      holdings: [{ symbol: 'KT70/30-NT', company_name: 'กรุงไทย 70/30', asset_type: 'Fund' }],
    } as never)
    vi.mocked(api.getActualWatchlist).mockResolvedValue({ items: [] } as never)
    vi.mocked(api.getFundPerformance).mockResolvedValue(mockPerf)
    vi.mocked(api.getFundConstituents).mockResolvedValue({
      fund_id: 'F1',
      symbol: 'KT70/30-NT',
      as_of_date: '2026-12-01',
      top_holdings: [{ ticker: 'MSFT', name: 'Microsoft Corp', percent: 5.5, asset_type: 'EQUITY' }],
      sector_breakdown: [{ sector_name_th: 'เทคโนโลยี', sector_name_en: 'Information Technology', percent: 25.0 }],
      asset_allocation: { equity: 70, bond: 30 },
    } as never)
    vi.mocked(api.compareFunds).mockResolvedValue(mockCompare)
  })

  it('loads single fund with slash symbol via splat route and forwards portfolio_id', async () => {
    render(
      <MemoryRouter initialEntries={['/funds/KT70/30-NT?portfolio=pvd_1']}>
        <Routes>
          <Route path="/funds/*" element={<Funds />} />
        </Routes>
      </MemoryRouter>,
    )

    await waitFor(() => {
      expect(api.getFundPerformance).toHaveBeenCalledWith('KT70/30-NT', '3Y', 'pvd_1', false, false)
      expect(api.getFundConstituents).toHaveBeenCalledWith('KT70/30-NT', 'pvd_1')
    })

    // The request going out does not mean its answer is on screen yet
    expect(await screen.findByRole('heading', { name: 'KT70/30-NT' })).toBeInTheDocument()
    expect(await screen.findByText('Microsoft Corp')).toBeInTheDocument()
  })

  it('renders compare mode with Base-100 chart, weekly correlation, and overlap from ?compare= param', async () => {
    render(
      <MemoryRouter initialEntries={['/funds?portfolio=p1&compare=B-GLOBAL,K-CHANGE-A(A)']}>
        <Routes>
          <Route path="/funds" element={<Funds />} />
          <Route path="/funds/*" element={<Funds />} />
        </Routes>
      </MemoryRouter>,
    )

    await waitFor(() => {
      expect(api.compareFunds).toHaveBeenCalledWith({
        symbols: ['B-GLOBAL', 'K-CHANGE-A(A)'],
        timeframe: '3Y',
        portfolio_id: 'p1',
      })
    })

    expect(await screen.findByRole('img', { name: /กราฟเปรียบเทียบ Base-100 ช่วง 3Y/ })).toBeInTheDocument()
    expect(screen.getAllByText('0.84')).toHaveLength(2)
    expect(screen.getByText('Microsoft')).toBeInTheDocument()
  })

  it('prefills Hermes prompt on /manager without auto-submitting', async () => {
    render(
      <MemoryRouter initialEntries={['/funds/KT70%2F30-NT']}>
        <Routes>
          <Route path="/funds/*" element={<Funds />} />
          <Route path="/manager" element={<div data-testid="manager-route">Manager</div>} />
        </Routes>
      </MemoryRouter>,
    )

    await waitFor(() => expect(screen.getByRole('heading', { name: 'KT70/30-NT' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /ถาม Hermes วิเคราะห์/ }))
    await waitFor(() => expect(screen.getByTestId('manager-route')).toBeInTheDocument())
  })

  it('toggles master fund overlay and hides curve when FX is unavailable', async () => {
    vi.mocked(api.getFundConstituents).mockResolvedValue({
      fund_id: 'F1',
      symbol: 'SCBS&P500E',
      as_of_date: '2026-12-01',
      master_fund_ticker: 'IVV',
      has_master_price: true,
      master_fund_name: 'iShares Core S&P 500 ETF',
      top_holdings: [],
      sector_breakdown: [],
      asset_allocation: {},
    } as never)
    let benchCalls = 0
    vi.mocked(api.getFundPerformance).mockImplementation(
      async (_sym, _tf, _pid, _force, includeBenchmark) => {
        if (!includeBenchmark) {
          return { ...mockPerf, symbol: 'SCBS&P500E' }
        }
        benchCalls += 1
        if (benchCalls === 1) {
          return {
            ...mockPerf,
            symbol: 'SCBS&P500E',
            benchmark_overlay: {
              master_ticker: 'IVV',
              status: 'AVAILABLE',
              target_currency: 'THB',
              fx_converted: true,
              price_basis: 'DIVIDEND_ADJUSTED_CLOSE',
              aligned_start_date: '2026-01-02',
              aligned_end_date: '2026-12-18',
              fund_window_return_pct: 7.35,
              benchmark_window_return_pct: 8.5,
              tracking_difference_pct: -1.15,
              note_th: 'เทียบกับ IVV แปลงเป็น THB ด้วย FX รายวัน',
              aligned_series: [
                { date: '2026-01-02', fund_base100: 100.0, benchmark_base100: 100.0 },
                { date: '2026-12-18', fund_base100: 107.35, benchmark_base100: 108.5 },
              ],
            },
          }
        }
        return {
          ...mockPerf,
          symbol: 'SCBS&P500E',
          benchmark_overlay: {
            master_ticker: 'IVV',
            status: 'UNAVAILABLE_NO_FX',
            target_currency: 'THB',
            fx_converted: false,
            price_basis: 'DIVIDEND_ADJUSTED_CLOSE',
            note_th: 'ซ่อนเส้นเทียบกองแม่เนื่องจากไม่มีข้อมูลอัตราแลกเปลี่ยน USD/THB รายวัน',
            aligned_series: [],
          },
        }
      },
    )

    render(
      <MemoryRouter initialEntries={['/funds/SCBS%26P500E']}>
        <Routes>
          <Route path="/funds/*" element={<Funds />} />
        </Routes>
      </MemoryRouter>,
    )

    const toggleBtn = await screen.findByRole('button', { name: /เทียบกองแม่ \(IVV\)/ })
    fireEvent.click(toggleBtn)

    await waitFor(() => {
      expect(screen.getByText(/Tracking Difference vs IVV/)).toBeInTheDocument()
      expect(screen.getByText('-1.15%')).toBeInTheDocument()
      expect(screen.getByRole('img', { name: /กราฟเปรียบเทียบ Base-100 ช่วง 3Y/ })).toBeInTheDocument()
    })

    // Re-toggle off and on to verify UNAVAILABLE_NO_FX hides curve and displays notice
    fireEvent.click(toggleBtn)
    fireEvent.click(toggleBtn)
    await waitFor(() => {
      expect(screen.getByText(/ไม่มีข้อมูลอัตราแลกเปลี่ยน USD\/THB รายวัน/)).toBeInTheDocument()
      expect(screen.queryByRole('img', { name: /กราฟเปรียบเทียบ Base-100 ช่วง 3Y/ })).not.toBeInTheDocument()
    })
  })

  it('focuses compare picker when clicking + เทียบกองทุน and adds second fund via quick suggestion', async () => {
    vi.mocked(api.getActualPortfolioState).mockResolvedValue({
      holdings: [
        { symbol: 'SCBS&P500E', company_name: 'SCB S&P500', asset_type: 'Fund' },
        { symbol: 'B-GLOBAL', company_name: 'Bualuang Global', asset_type: 'Fund' },
      ],
    } as never)

    render(
      <MemoryRouter initialEntries={['/funds/SCBS%26P500E']}>
        <Routes>
          <Route path="/funds" element={<Funds />} />
          <Route path="/funds/*" element={<Funds />} />
        </Routes>
      </MemoryRouter>,
    )

    await waitFor(() => expect(screen.getByRole('heading', { name: 'SCBS&P500E' })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: '+ เทียบกองทุน' }))

    const compareInput = screen.getByLabelText('ค้นหากองทุนเพื่อเพิ่มเปรียบเทียบ')
    await waitFor(() => expect(compareInput).toHaveFocus())

    fireEvent.click(await screen.findByRole('button', { name: '+ B-GLOBAL' }))
    await waitFor(() => {
      expect(api.compareFunds).toHaveBeenCalledWith({
        symbols: ['SCBS&P500E', 'B-GLOBAL'],
        timeframe: '3Y',
        portfolio_id: 'default',
      })
    })
  })
})
