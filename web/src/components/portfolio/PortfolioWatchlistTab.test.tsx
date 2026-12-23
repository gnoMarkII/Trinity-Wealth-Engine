import { act, render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import PortfolioWatchlistTab from './PortfolioWatchlistTab'
import { api } from '../../api/client'
import type { ActualWatchlistItemDTO } from '../../api/types'

vi.mock('../../api/client', () => ({
  api: {
    getPortfolioOpportunities: vi.fn(),
    removeWatchlistItem: vi.fn(),
    upsertWatchlistItem: vi.fn(),
    getScreenerWatchlistChanges: vi.fn(),
  },
}))

describe('PortfolioWatchlistTab', () => {
  const mockItems: ActualWatchlistItemDTO[] = [
    {
      symbol: 'MSFT',
      asset_type: 'Stock',
      target_price: 450.0,
      added_date: '2026-10-15',
      notes: 'Leading tech AI proxy',
      suggested_bucket_id: 'CORE',
      evaluation_ref: 'eval_123',
    },
    {
      symbol: 'TLWorld',
      asset_type: 'ETF',
      target_price: null,
      added_date: '2026-10-18',
      notes: 'Global equity diversifier',
      suggested_bucket_id: null,
    },
  ]

  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.getPortfolioOpportunities).mockResolvedValue({
      portfolio_id: 'default',
      evaluation_id: 'test_eval',
      evaluated_at: '2026-10-19T10:00:00Z',
      readiness: 'ready',
      total_candidates_scanned: 0,
      passed_candidates_count: 0,
      candidates: [],
      warnings: [],
      missing_requirements: [],
      snapshot_meta: {},
    })
  })

  const pickedItem: ActualWatchlistItemDTO = {
    symbol: 'DOX',
    asset_type: 'Stock',
    target_price: null,
    added_date: '2026-12-23',
    notes: null,
    source_refs: ['screener:us:quality:us-1.1:2026-12-23:rank-5:on-list:none'],
  }
  const showItems = (items: ActualWatchlistItemDTO[]) =>
    render(<PortfolioWatchlistTab portfolioId="growth" items={items} lastUpdated={null} onSuccess={vi.fn()} />)

  it('tells which picked stock left its list and why', async () => {
    vi.mocked(api.getScreenerWatchlistChanges).mockResolvedValue({
      status: 'ready',
      as_of: '2027-01-10',
      refreshing: false,
      stocks: [
        {
          symbol: 'DOX',
          status: 'not_ranked',
          needs_attention: true,
          recipe: 'quality',
          picked_on: '2026-12-23',
          picked_rank: 5,
          rank: null,
          reason: 'too_expensive',
          new_warnings: ['weak_price'],
        },
      ],
    })
    showItems([...mockItems, pickedItem])
    expect(await screen.findByText(/มี 1 ตัวที่หลุดเกณฑ์/)).toBeInTheDocument()
    expect(screen.getByText('ไม่เข้าสูตรคุณภาพแล้ว: อยู่ในกลุ่มแพงสุด 20% ของ sector')).toBeInTheDocument()
    expect(screen.getByText('ป้ายเตือนใหม่: ราคาอ่อนแรง')).toBeInTheDocument()
    expect(api.getScreenerWatchlistChanges).toHaveBeenCalledExactlyOnceWith('growth')
  })

  it('dates an old ranking and replaces it when the new one is ready', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const state = { symbol: 'DOX', recipe: 'quality' as const, picked_on: '2026-12-23', picked_rank: 5, rank: 6, new_warnings: [] }
    vi.mocked(api.getScreenerWatchlistChanges)
      .mockResolvedValueOnce({
        status: 'ready', as_of: '2026-12-23', refreshing: true, stocks: [{ ...state, status: 'on_list', needs_attention: false }],
      })
      .mockResolvedValue({
        status: 'ready', as_of: '2027-01-12', refreshing: false, stocks: [{ ...state, status: 'left_list', needs_attention: true }],
      })
    showItems([pickedItem])
    expect(await screen.findByText(/ใช้อันดับวันที่ 23 ธ\.ค\. 2569 กำลังอัปเดต/)).toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })
    expect(await screen.findByText(/หลุดเกณฑ์สูตรคุณภาพ/)).toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000)
    })
    expect(api.getScreenerWatchlistChanges).toHaveBeenCalledTimes(2)
    vi.useRealTimers()
  })

  it('says so when picked stocks could not be checked', async () => {
    vi.mocked(api.getScreenerWatchlistChanges).mockRejectedValue(new Error('down'))
    showItems([pickedItem])
    expect(await screen.findByText(/ยังตรวจไม่ได้ว่าหุ้นที่คัดจากสูตร/)).toBeInTheDocument()
  })

  it('does not ask about stocks that were not picked from a ranking', () => {
    showItems(mockItems)
    expect(api.getScreenerWatchlistChanges).not.toHaveBeenCalled()
  })

  it('renders watchlist table with Strategy Bucket and target prices', () => {
    render(
      <PortfolioWatchlistTab
        portfolioId="default"
        items={mockItems}
        lastUpdated="2026-10-19T10:00:00Z"
        onSuccess={vi.fn()}
      />
    )

    expect(screen.getByText('Watchlist (2 รายการ)')).toBeInTheDocument()
    expect(screen.getByText('MSFT')).toBeInTheDocument()
    expect(screen.getByText('CORE')).toBeInTheDocument()
    expect(screen.getByText('450.00')).toBeInTheDocument()
    expect(screen.getByText('Leading tech AI proxy')).toBeInTheDocument()

    expect(screen.getByText('TLWorld')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })

  it('opens 3D Smart Opportunity Finder drawer on button click', async () => {
    render(
      <PortfolioWatchlistTab
        portfolioId="default"
        items={mockItems}
        lastUpdated="2026-10-19T10:00:00Z"
        onSuccess={vi.fn()}
      />
    )

    const finderBtn = screen.getByRole('button', { name: /3D Opportunity Finder/i })
    fireEvent.click(finderBtn)

    await waitFor(() => {
      expect(screen.getByText(/3-Dimensional Smart Opportunity Finder/i)).toBeInTheDocument()
    })
  })

  it('opens add watchlist modal on button click', () => {
    render(
      <PortfolioWatchlistTab
        portfolioId="default"
        items={mockItems}
        lastUpdated="2026-10-19T10:00:00Z"
        onSuccess={vi.fn()}
      />
    )

    const addBtn = screen.getByRole('button', { name: /\+ Add to Watchlist/i })
    fireEvent.click(addBtn)

    expect(screen.getByText('เพิ่มสินทรัพย์เฝ้าระวัง (Add to Watchlist)')).toBeInTheDocument()
  })
})
