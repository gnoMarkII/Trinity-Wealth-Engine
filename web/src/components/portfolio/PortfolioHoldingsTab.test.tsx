import { render, screen, fireEvent, within, waitFor } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import PortfolioHoldingsTab from './PortfolioHoldingsTab'
import { api } from '../../api/client'

vi.mock('../../api/client', () => ({
  api: {
    getFundConstituents: vi.fn(),
    getPvdMenu: vi.fn(),
    savePvdMenu: vi.fn(),
    searchPvdProxyFunds: vi.fn(),
    batchRemoveHoldings: vi.fn(),
    removeHolding: vi.fn(),
    getPositionReview: vi.fn(),
  },
}))

describe('PortfolioHoldingsTab', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })
  const holdings = [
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
    {
      symbol: 'MSFT',
      asset_type: 'US_STOCK',
      units: 5,
      bucket_id: 'DIV',
      avg_cost_usd: 300,
      avg_cost_thb: 10500,
      current_price_usd: 400,
      current_price_thb: 14000,
      market_value_thb: 70000,
      unrealized_pnl_percent: 33.33,
      unrealized_pnl_value: 17500,
      market_cap_tier: 'Mega',
      yield_on_cost: 1.0,
      company_name: 'Microsoft Corp.',
      pe_ratio: 35.0,
      eps: 11.42,
      payout_ratio: 25,
      market_cap_value: 3000000000000,
      dividend_per_share: 3.0,
      dividend_yield: 0.75,
      accumulated_dividend_thb: null,
      fundamentals_updated_at: 1721123456,
    },
  ]

  it('labels a holding without a current price instead of showing a 0 market value', () => {
    const unpriced = [
      {
        ...holdings[0]!,
        symbol: 'NOPX',
        company_name: 'No Price Co.',
        current_price_usd: null,
        current_price_thb: null,
        market_value_thb: 0,
        valuation_status: 'MISSING_PRICE' as const,
      },
    ]
    render(<PortfolioHoldingsTab portfolioId="default" holdings={unpriced} selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getByTitle('ไม่มีราคาปัจจุบัน จึงยังไม่ถูกนับใน NAV')).toHaveTextContent('ไม่มีราคา')
  })

  it('shows a baht fund in baht although the API also sends its USD price', () => {
    const fund = { ...holdings[0]!, symbol: 'SCBGVALUE(E)', asset_type: 'Fund', avg_cost_usd: null, avg_cost_thb: 18.3,
      current_price_usd: 0.556, current_price_thb: 18.31, market_cap_value: null, eps: null }
    render(<PortfolioHoldingsTab portfolioId="default" holdings={[fund]} selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getByText('฿18.31')).toBeInTheDocument()
    expect(screen.getByText('THB')).toBeInTheDocument()
    expect(screen.queryByText('$0.56')).not.toBeInTheDocument()
  })

  it('renders all holdings with 2-line stacked grid details', () => {
    render(<PortfolioHoldingsTab portfolioId="default" holdings={holdings} selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getByText('AAPL')).toBeInTheDocument()
    expect(screen.getByText('Apple Inc.')).toBeInTheDocument()
    expect(screen.getByText('MSFT')).toBeInTheDocument()
    expect(screen.getByText('Microsoft Corp.')).toBeInTheDocument()
  })

  it('filters holdings by selectedBucket and shows clear banner', () => {
    const onClearMock = vi.fn()
    render(<PortfolioHoldingsTab portfolioId="default" holdings={holdings} selectedBucket="CORE" onClearBucketFilter={onClearMock} />)

    expect(screen.getByText('AAPL')).toBeInTheDocument()
    expect(screen.queryByText('MSFT')).not.toBeInTheDocument()

    const clearBtn = screen.getByRole('button', { name: /ล้างตัวกรอง/i })
    fireEvent.click(clearBtn)
    expect(onClearMock).toHaveBeenCalledTimes(1)
  })

  it('allows row selection and displays floating action bar placeholder', () => {
    render(<PortfolioHoldingsTab portfolioId="default" holdings={holdings} selectedBucket={null} onClearBucketFilter={vi.fn()} />)

    const checkboxes = screen.getAllByRole('checkbox')
    // First checkbox is select all, next 2 are rows
    expect(checkboxes.length).toBe(3)

    if (checkboxes[1]) fireEvent.click(checkboxes[1]) // Select AAPL
    expect(screen.getByText('1 Selected')).toBeInTheDocument()
    expect(screen.getByText(/เปลี่ยน Bucket/i)).toBeInTheDocument()
    expect(screen.getByText(/ลบที่เลือก/i)).toBeInTheDocument()

    const cancelBtn = screen.getByRole('button', { name: 'ยกเลิก' })
    fireEvent.click(cancelBtn)
    expect(screen.queryByText('1 Selected')).not.toBeInTheDocument()
  })

  it('expands trading journal row when journal count button is clicked', () => {
    const journalRows = [
      { timestamp: '2026-07-16 10:00:00', content: '**[BUY] AAPL** ซื้อเพิ่มที่แนวรับ 180 USD' },
    ]
    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={holdings}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        journalRows={journalRows}
        onSuccessJournal={vi.fn()}
      />
    )

    const journalBtns = screen.getAllByTitle('ดู/เขียน Trading Journal สำหรับหุ้นนี้')
    expect(journalBtns.length).toBe(2)
    if (journalBtns[1]) fireEvent.click(journalBtns[1])

    expect(screen.getByText(/บันทึกของ AAPL/i)).toBeInTheDocument()
    expect(screen.getByText(/ซื้อเพิ่มที่แนวรับ 180 USD/i)).toBeInTheDocument()
  })

  it('renders unassigned banner when holdings have missing bucket_id and handles filter toggle', () => {
    const unassignedHoldingsList = [
      ...holdings,
      {
        symbol: 'NVDA',
        asset_type: 'US_STOCK',
        units: 2,
        bucket_id: null,
        avg_cost_usd: 120,
        avg_cost_thb: 4200,
        current_price_usd: 130,
        current_price_thb: 4550,
        market_value_thb: 9100,
        unrealized_pnl_percent: 8.33,
        unrealized_pnl_value: 700,
        market_cap_tier: 'Mega',
        yield_on_cost: 0.1,
        company_name: 'NVIDIA Corp.',
        pe_ratio: 45.0,
        eps: 2.8,
        payout_ratio: 5,
        market_cap_value: 3000000000000,
        dividend_per_share: 0.16,
        dividend_yield: 0.12,
        accumulated_dividend_thb: null,
        fundamentals_updated_at: 1721123456,
      },
    ]

    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={unassignedHoldingsList}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
      />
    )

    expect(screen.getByText(/พบสินทรัพย์ที่ยังไม่ได้จัดหมวดหมู่ \(Unassigned\)/i)).toBeInTheDocument()
    expect(screen.getByText(/1 รายการ/i)).toBeInTheDocument()
    expect(screen.getByText(/จัดเข้า Bucket \(1\)/i)).toBeInTheDocument()

    // Test filter toggle
    const toggleBtn = screen.getByRole('button', { name: /กรองเฉพาะ Unassigned/i })
    fireEvent.click(toggleBtn)

    expect(screen.getByText('NVDA')).toBeInTheDocument()
    expect(screen.queryByText('AAPL')).not.toBeInTheDocument()
    expect(screen.queryByText('MSFT')).not.toBeInTheDocument()
  })

  it('displays policy compatibility warning when holding asset_type is not in eligible_assets', () => {
    const policy = {
      purpose_buckets: [
        {
          bucket_id: 'CORE',
          name: 'Core Equities',
          eligible_assets: ['BOND', 'GOLD'], // AAPL is US_STOCK, so it should trigger ineligible warning
          target_percent: 60,
        },
      ],
    }

    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={holdings}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        targets={[{ bucket_id: 'CORE', name: 'Core Equities', target_percent: 60, color: '#3B82F6' }]}
        allocationPolicy={policy}
      />
    )

    expect(screen.getByText(/⚠️ นอกเกณฑ์แนะนำ/i)).toBeInTheDocument()
  })

  it('shows PVD NAV and statement date while excluding synthetic returns and mutation actions', () => {
    const pvdHolding = {
      ...holdings[0]!,
      symbol: 'SINSA_FI',
      asset_type: 'PVD',
      bucket_id: 'retirement_pvd',
      units: 123.4567,
      avg_cost_thb: 8.5,
      current_price_thb: 10.25,
      market_value_thb: 1265.43,
      unrealized_pnl_percent: 23.38,
      unrealized_pnl_value: 240.12,
      pvd_valuation: {
        payload_version: 1,
        fund_code: 'SINSA_FI',
        sub_fund_code: 'SINSA_FI',
        units: '123.4567',
        statement_nav: '10.25',
        statement_market_value: '1265.43',
        reconciliation_adjustment: '0.00',
        cost_basis: '1025.31',
        as_of_date: '2026-06-30',
        statement_fingerprint: 'synthetic',
        archive_id: 'synthetic',
      },
    }
    render(
      <PortfolioHoldingsTab
        portfolioId="pvd-test"
        holdings={[holdings[0]!, pvdHolding]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        onSuccess={vi.fn()}
        onViewTransactions={vi.fn()}
      />
    )

    expect(screen.getByText('Statement มียอดเงินต้นรวม จึงยังแสดงต้นทุนและผลตอบแทนจริงรายกองไม่ได้')).toBeInTheDocument()
    expect(screen.getByTitle('ไม่มีต้นทุนซื้อจริงรายกองจาก Statement')).toHaveTextContent('—')
    expect(screen.getByText('30 มิ.ย. 2026')).toBeInTheDocument()
    expect(screen.getByText('ดูผลประโยชน์รวมตาม Statement')).toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: 'Select SINSA_FI' })).not.toBeDisabled()
    expect(screen.getByRole('button', { name: 'Statement' })).toHaveAttribute('title', 'ดูประวัติ Statement ของ SINSA_FI')
    expect(screen.getAllByTitle('แก้ไข / ปรับปรุงข้อมูล')).toHaveLength(1)
    expect(screen.getAllByTitle('ลบ Holding ออกจากพอร์ต')).toHaveLength(1)

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all holdings' }))
    expect(screen.getByText('2 Selected')).toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: 'Select SINSA_FI' })).toBeChecked()
  })

  it('includes unassigned PVD in the Unassigned batch shortcut', () => {
    const pvdUnassigned = { ...holdings[0]!, symbol: 'SINSA_FI', asset_type: 'PVD', bucket_id: null }
    const regularUnassigned = { ...holdings[0]!, bucket_id: null }
    render(
      <PortfolioHoldingsTab
        portfolioId="mixed-test"
        holdings={[regularUnassigned, pvdUnassigned]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        onSuccess={vi.fn()}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /จัดเข้า Bucket \(2\)/i }))
    const dialog = screen.getByRole('dialog')
    expect(within(dialog).getByText(/AAPL/)).toBeInTheDocument()
    expect(within(dialog).getByText(/SINSA_FI/)).toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: 'Select SINSA_FI' })).not.toBeDisabled()
  })

  it('closes a batch modal and clears selection when a selected holding is removed', () => {
    const onSuccess = vi.fn()
    const regularHolding = { ...holdings[0]!, symbol: 'ASSET_TO_REMOVE' }
    const { rerender } = render(
      <PortfolioHoldingsTab
        portfolioId="scope-test"
        holdings={[regularHolding]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        onSuccess={onSuccess}
      />
    )

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select ASSET_TO_REMOVE' }))
    fireEvent.click(screen.getByRole('button', { name: /เปลี่ยน Bucket \(1\)/i }))
    expect(screen.getByRole('dialog')).toBeInTheDocument()

    rerender(
      <PortfolioHoldingsTab
        portfolioId="scope-test"
        holdings={[]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        onSuccess={onSuccess}
      />
    )

    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent(/ยกเลิกการเลือกแล้ว/)
    expect(screen.queryByText('1 Selected')).not.toBeInTheDocument()
  })

  it('renders skeleton shimmer when loading is true and holdings are empty', () => {
    const { container } = render(
      <PortfolioHoldingsTab
        portfolioId="loading-test"
        holdings={[]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        loading={true}
      />
    )
    expect(container.querySelectorAll('.animate-pulse').length).toBeGreaterThanOrEqual(1)
    expect(screen.queryByText(/ยังไม่มีสินทรัพย์ในพอร์ตการลงทุน/i)).not.toBeInTheDocument()
  })

  it('renders Look-Through button for Fund holdings and expands constituent drawer on click', async () => {
    const fundHolding = {
      ...holdings[0]!,
      symbol: 'SCBS&P500E',
      asset_type: 'Fund',
      company_name: 'SCB S&P 500 Index Fund',
      market_value_thb: 200000,
    }
    const mockConstituents = {
      fund_id: 'scbsp500e',
      symbol: 'SCBS&P500E',
      as_of_date: '2026-09-30',
      master_fund_name: 'iShares Core S&P 500 ETF',
      master_fund_ticker: 'IVV',
      top_holdings: [
        { ticker: 'AAPL', name: 'Apple Inc.', percent: 7.2 },
        { ticker: 'MSFT', name: 'Microsoft Corp.', percent: 6.5 },
      ],
      sector_breakdown: [
        { sector_name_en: 'Information Technology', sector_name_th: 'เทคโนโลยี', percent: 32.5 },
      ],
      asset_allocation: { Equity: 99.1, Cash: 0.9 },
    }
    vi.mocked(api.getFundConstituents).mockResolvedValue(mockConstituents)

    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={[fundHolding]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
      />
    )

    // Button should be visible
    const lookThroughBtn = screen.getByRole('button', { name: /ส่องไส้ในกองทุน/i })
    expect(lookThroughBtn).toBeInTheDocument()

    // Click to open drawer
    fireEvent.click(lookThroughBtn)

    expect(api.getFundConstituents).toHaveBeenCalledWith('SCBS&P500E', 'default')

    await waitFor(() => {
      expect(screen.getByText(/Glass-Box Look-Through: ไส้ในกองทุน \[SCBS&P500E\]/i)).toBeInTheDocument()
    })

    expect(screen.getByText('iShares Core S&P 500 ETF')).toBeInTheDocument()
    expect(screen.getByText('Apple Inc.')).toBeInTheDocument()
    expect(screen.getByText('7.20%')).toBeInTheDocument()

    // Close button
    const closeBtn = screen.getByRole('button', { name: /✕ ปิด/i })
    fireEvent.click(closeBtn)

    expect(screen.queryByText(/Glass-Box Look-Through: ไส้ในกองทุน \[SCBS&P500E\]/i)).not.toBeInTheDocument()
  })

  it('opens the look-through drawer from the one button in the fund row and closes via Escape key', async () => {
    const fundHolding = {
      ...holdings[0]!,
      symbol: 'SCBS&P500E',
      asset_type: 'Fund',
      company_name: 'SCB S&P 500 Index Fund',
      market_value_thb: 200000,
    }

    const mockConstituents = {
      fund_id: 'scbsp500e',
      symbol: 'SCBS&P500E',
      as_of_date: '2026-09-30',
      master_fund_name: 'iShares Core S&P 500 ETF',
      master_fund_ticker: 'IVV',
      top_holdings: [
        { ticker: 'AAPL', name: 'Apple Inc.', percent: 7.2 },
        { ticker: 'MSFT', name: 'Microsoft Corp.', percent: 6.8 },
      ],
      sector_breakdown: [
        { sector_name_en: 'Information Technology', sector_name_th: 'เทคโนโลยี', percent: 31.5 },
      ],
      asset_allocation: { Equity: 99.1, Cash: 0.9 },
    }
    vi.mocked(api.getFundConstituents).mockResolvedValue(mockConstituents)

    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={[fundHolding]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /ส่องไส้ใน/ }))

    await waitFor(() => {
      expect(screen.getByRole('dialog')).toBeInTheDocument()
      expect(screen.getByText(/Glass-Box Look-Through: ไส้ในกองทุน \[SCBS&P500E\]/i)).toBeInTheDocument()
    })

    // Non-PVD fund does not show PVD Proxy Mapping editor
    expect(screen.queryByText(/Proxy Mapping:/i)).not.toBeInTheDocument()
    expect(api.getPvdMenu).not.toHaveBeenCalled()

    // Press Escape to dismiss drawer via useFocusTrap
    fireEvent.keyDown(window, { key: 'Escape' })

    await waitFor(() => {
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    })
  })

  it('opens PositionReviewModal when review action button is clicked for non-PVD holding', async () => {
    vi.mocked(api.getPositionReview).mockResolvedValue({
      ticker: 'AAPL',
      company_name: 'Apple Inc.',
      current_price: 180.0,
      as_of_date: '2026-08-03',
      action_stance: 'HOLD',
      action_stance_reason: 'Thesis remains intact.',
      holding_summary: {
        is_held: true,
        units: 10,
        avg_cost: 150.0,
        unrealized_pnl_pct: 20.0,
        current_weight_pct: 47.37,
        bucket_id: 'CORE',
        entry_date: '2025-05-01',
        added_direction: 'single_entry',
      },
      decompositions: [],
      then_vs_now: {
        is_held: true,
        period_label: 'since_entry',
        then_date: '2025-05-01',
        now_date: '2026-08-03',
        then_price: 150.0,
        now_price: 180.0,
        then_pe: 25.0,
        now_pe: 28.5,
        then_growth_pct: 10.0,
        now_growth_pct: 12.0,
        what_was_true_then: 'Core compounder.',
        what_is_true_now: 'Margin expansion steady.',
        thesis_reflection_question: 'Would you initiate AAPL today?',
      },
      triggers: [],
      honest_gaps: [],
    })

    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={holdings}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
      />
    )

    const reviewBtn = screen.getByTitle('ดู Position Review ของ AAPL')
    fireEvent.click(reviewBtn)

    await waitFor(() => {
      expect(api.getPositionReview).toHaveBeenCalledWith('AAPL', 'US', 'default')
      expect(screen.getByText('AAPL Position Review')).toBeInTheDocument()
    })
  })

  it('allows editing PVD proxy mapping inside Look-Through Drawer, saves pvd_plan_config, and reloads constituents', async () => {
    const pvdHolding = {
      ...holdings[0]!,
      symbol: 'PVD_SINSA_NEW',
      asset_type: 'PVD',
      company_name: 'แผนหุ้นอาเซียน',
      market_value_thb: 120000,
    }
    const onPvdMenuUpdated = vi.fn()

    vi.mocked(api.getPvdMenu).mockResolvedValue({
      schema_version: 1,
      plan_name: 'BBLAM SINSA',
      funds: [
        {
          fund_code: 'PVD_SINSA_NEW',
          display_name: 'แผนหุ้นอาเซียน',
          proxy_symbol: 'OLD-PROXY',
          asset_class: 'EQUITY_GLOBAL',
          region: 'Global',
          fx_hedged: 'unknown',
          selection_mode: 'include',
          min_weight_pct: 0,
          max_weight_pct: 100,
        },
      ],
    })
    vi.mocked(api.searchPvdProxyFunds).mockResolvedValue([
      {
        symbol: 'B-ASEAN',
        name: 'บัวหลวง หุ้นอาเซียน',
        fund_id: 'F_BASEAN',
        inferred_asset_class: 'EQUITY_ASIA_EM',
        inferred_region: 'Asia',
        inferred_fx_hedged: 'hedged',
        inferred_equity_ratio: null,
      },
    ])
    vi.mocked(api.savePvdMenu).mockImplementation(async (cfg) => cfg)
    vi.mocked(api.getFundConstituents)
      .mockResolvedValueOnce({
        fund_id: 'F_OLD',
        symbol: 'OLD-PROXY',
        as_of_date: '2026-11-30',
        master_fund_name: 'Old Master Fund',
        master_fund_ticker: 'OLD',
        top_holdings: [{ ticker: 'OLDT', name: 'Old Co', percent: 5.0 }],
        sector_breakdown: [],
        asset_allocation: { equity: 100 },
      })
      .mockResolvedValueOnce({
        fund_id: 'F_BASEAN',
        symbol: 'B-ASEAN',
        as_of_date: '2026-12-01',
        master_fund_name: 'Bualuang ASEAN Equity',
        master_fund_ticker: 'B-ASEAN',
        top_holdings: [{ ticker: 'SE', name: 'Sea Limited', percent: 8.5 }],
        sector_breakdown: [],
        asset_allocation: { equity: 98.2 },
      })

    render(
      <PortfolioHoldingsTab
        portfolioId="port_pvd"
        holdings={[pvdHolding]}
        selectedBucket={null}
        onClearBucketFilter={vi.fn()}
        onPvdMenuUpdated={onPvdMenuUpdated}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /ส่องไส้ใน/ }))

    await waitFor(() => {
      expect(api.getPvdMenu).toHaveBeenCalledWith('port_pvd')
      expect(api.getFundConstituents).toHaveBeenCalledWith('OLD-PROXY', 'port_pvd')
      expect(screen.getByText('OLD-PROXY')).toBeInTheDocument()
      expect(screen.getByText('Old Co')).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: 'แก้ Mapping' }))

    const proxyInput = screen.getByLabelText('Proxy Finnomena PVD_SINSA_NEW')
    fireEvent.change(proxyInput, { target: { value: 'ASEAN' } })

    await waitFor(() => {
      expect(api.searchPvdProxyFunds).toHaveBeenCalledWith('ASEAN', 12)
      expect(screen.getByText(/บัวหลวง หุ้นอาเซียน/)).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: /B-ASEAN/i }))
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก Mapping' }))

    await waitFor(() => {
      expect(api.savePvdMenu).toHaveBeenCalledTimes(1)
      expect(api.getFundConstituents).toHaveBeenCalledWith('B-ASEAN', 'port_pvd', true)
      expect(screen.getByText('Sea Limited')).toBeInTheDocument()
      expect(onPvdMenuUpdated).toHaveBeenCalledTimes(1)
    })

    const savedPayload = vi.mocked(api.savePvdMenu).mock.calls[0]?.[0]
    expect(savedPayload?.funds?.[0]?.proxy_symbol).toBe('B-ASEAN')
    expect(savedPayload?.funds?.[0]?.asset_class).toBe('EQUITY_ASIA_EM')
  })

  it('offers the company review for stocks only, and no trade or edit button on cash', () => {
    const kinds = [['V', 'Stock'], ['TLWORLDHD', 'Fund'], ['GOLD-99.99', 'Gold'], ['CASH_THB', 'Cash']] as const
    const rows = kinds.map(([symbol, asset_type]) => ({ ...holdings[0]!, symbol, asset_type }))
    render(<PortfolioHoldingsTab portfolioId="default" holdings={rows} selectedBucket={null} onClearBucketFilter={vi.fn()} onViewTransactions={vi.fn()} />)

    expect(screen.getAllByTitle(/^ดู Position Review/).map((b) => b.title)).toEqual(['ดู Position Review ของ V'])
    expect(screen.getAllByTitle('แก้ไข / ปรับปรุงข้อมูล')).toHaveLength(3)
    expect(screen.getAllByTitle(/^ดูประวัติ Transactions/)).toHaveLength(3)
    expect(screen.queryByTitle('ดูประวัติ Transactions ของ CASH_THB')).not.toBeInTheDocument()
  })

  it('says that deleting erases the trades, and never offers to delete cash', () => {
    const confirmSpy = vi.spyOn(window, 'confirm').mockReturnValue(false)
    const cash = { ...holdings[0]!, symbol: 'CASH_USD', asset_type: 'Cash' }
    render(<PortfolioHoldingsTab portfolioId="default" holdings={[...holdings, cash]} selectedBucket={null} onClearBucketFilter={vi.fn()} onSuccess={vi.fn()} />)

    const deleteButtons = screen.getAllByTitle('ลบ Holding ออกจากพอร์ต')
    expect(deleteButtons).toHaveLength(2)
    fireEvent.click(deleteButtons[0]!)
    expect(confirmSpy).toHaveBeenLastCalledWith(expect.stringMatching(/ลบ MSFT[^]*ประวัติซื้อขายและปันผลทั้งหมด[^]*เงินสดจะถูกปรับกลับ[^]*ย้อนกลับไม่ได้/))

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all holdings' }))
    fireEvent.click(screen.getByText(/ลบที่เลือก/))
    expect(confirmSpy).toHaveBeenLastCalledWith(expect.stringContaining('ลบ MSFT, AAPL ออกจากพอร์ต?'))

    fireEvent.click(screen.getByRole('button', { name: 'ยกเลิก' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select CASH_USD' }))
    confirmSpy.mockClear()
    fireEvent.click(screen.getByText(/ลบที่เลือก/))
    expect(confirmSpy).not.toHaveBeenCalled()
    expect(screen.getByRole('status')).toHaveTextContent('ลบเงินสดไม่ได้')
    confirmSpy.mockRestore()
  })

  it('shows 0% for a company that pays no dividend and no company figures for a fund', () => {
    const nflx = { ...holdings[0]!, symbol: 'NFLX', dividend_yield: 0, yield_on_cost: 0, dividend_per_share: 0 }
    const fund = { ...holdings[0]!, symbol: 'FUND', asset_type: 'Fund', pe_ratio: null, eps: null, dividend_yield: null,
      yield_on_cost: null, market_cap_value: null }
    render(<PortfolioHoldingsTab portfolioId="default" holdings={[nflx, fund]} selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getAllByText('0.00%')).toHaveLength(2)
    expect(within(screen.getByText('FUND').closest('tr')!).queryByText('N/A')).not.toBeInTheDocument()
  })

  it('folds positions with nothing left and keeps them out of "select all" while hidden', () => {
    const emptied = { ...holdings[1]!, symbol: 'GONE', units: 0, market_value_thb: 0 }
    render(<PortfolioHoldingsTab holdings={[...holdings, emptied]} targets={[]} portfolioId="default" selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getByText(`Portfolio Holdings (${holdings.length})`)).toBeInTheDocument()
    expect(screen.queryByText('GONE')).not.toBeInTheDocument()

    const fold = screen.getByRole('button', { name: /รายการที่ไม่มียอดคงเหลือ \(1\)/ })
    const all = screen.getByLabelText('Select all holdings')
    fireEvent.click(all)
    fireEvent.click(fold)
    expect(screen.getByLabelText('Select GONE')).not.toBeChecked()
    expect(screen.getByLabelText('Select AAPL')).toBeChecked()

    fireEvent.click(screen.getByLabelText('Select GONE'))
    fireEvent.click(fold)
    fireEvent.click(fold)
    expect(screen.getByLabelText('Select GONE')).not.toBeChecked()
  })

  it('has no company column when no holding has company figures', () => {
    const fund = { ...holdings[0]!, asset_type: 'Fund', pe_ratio: null, eps: null, dividend_yield: null, yield_on_cost: null, market_cap_value: null }
    const { rerender } = render(<PortfolioHoldingsTab holdings={[fund]} targets={[]} portfolioId="default" selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.queryByText('ข้อมูลบริษัท')).not.toBeInTheDocument()
    rerender(<PortfolioHoldingsTab holdings={[fund, holdings[1]!]} targets={[]} portfolioId="default" selectedBucket={null} onClearBucketFilter={vi.fn()} />)
    expect(screen.getByText('ข้อมูลบริษัท')).toBeInTheDocument()
  })

  it('names the bucket being filtered instead of its internal code', () => {
    const targets = [{ bucket_id: 'CORE', name: 'แกนหลัก', target_percent: 50 }]
    render(<PortfolioHoldingsTab portfolioId="default" holdings={holdings} selectedBucket="CORE" targets={targets as any} onClearBucketFilter={vi.fn()} />)
    expect(screen.queryByText('CORE')).not.toBeInTheDocument()
    expect(screen.getAllByText('แกนหลัก').length).toBeGreaterThan(0)
  })

  it('counts and lists a holding whose bucket is no longer in the plan as unassigned', () => {
    const cash = { ...holdings[0]!, symbol: 'CASH_THB', asset_type: 'Cash', bucket_id: 'cash' }
    render(
      <PortfolioHoldingsTab
        portfolioId="default"
        holdings={[holdings[0]!, cash]}
        targets={[{ bucket_id: holdings[0]!.bucket_id!, name: 'แกน', target_percent: 100, color: null }]}
        selectedBucket="unassigned"
        onClearBucketFilter={vi.fn()}
        onSuccess={vi.fn()}
      />
    )
    expect(screen.getByText('CASH_THB')).toBeInTheDocument()
    expect(screen.queryByText(holdings[0]!.symbol)).not.toBeInTheDocument()

    fireEvent.click(screen.getByTitle('คลิกเพื่อกำหนด Bucket ให้กับสินทรัพย์นี้'))
    expect(screen.getByLabelText('เลือก Bucket เป้าหมาย')).toBeInTheDocument()
  })
})
