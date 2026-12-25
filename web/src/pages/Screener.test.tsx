import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api/client'
import type { StockBuzzDTO, TalkedAboutStockDTO, FundHeldRankingDTO, PortfolioFitDTO, ScreenerRankingDTO, ScreenerStockDTO, StockFitDTO } from '../api/types'
import Screener from './Screener'

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return {
    ...actual,
    api: {
      ...actual.api,
      getScreenerRanking: vi.fn(),
      getFundHeldRanking: vi.fn(),
      refreshScreener: vi.fn(),
      getStockBuzz: vi.fn(),
      listPortfolios: vi.fn(),
      getActualWatchlist: vi.fn(),
      upsertWatchlistItem: vi.fn(),
      removeWatchlistItem: vi.fn(),
      getScreenerPortfolioFit: vi.fn(),
      checkScreenerAccounts: vi.fn(),
    },
  }
})

const stock = (symbol: string, rank: number, changes: Partial<ScreenerStockDTO> = {}): ScreenerStockDTO => ({
  symbol,
  name: `${symbol} Inc.`,
  sector: 'Technology',
  rank,
  score: 90 - rank,
  sector_percentile: 95,
  is_member: true,
  member_since: '2026-12-23',
  factors_used_pct: 100,
  factors: [
    { name: 'earnings_yield_5y', weight: 40, percentile: 98 },
    { name: 'ev_ebitda', weight: 30, percentile: 20 },
    { name: 'pe', weight: 20, percentile: null },
  ],
  metrics: { earnings_yield_5y: 0.123, latest_year_pe: 8.4, latest_year_pb: 2.5 },
  flags: [],
  price: 50,
  market_cap: 12_300_000_000,
  years_used: 5,
  fiscal_end: '2025-12-31',
  fundamentals_source: 'sec',
  tracking_ref: `screener:us:value:us-1.1:2026-12-23:rank-${rank}:on-list:none`,
  ...changes,
})

const ranking = (changes: Partial<ScreenerRankingDTO> = {}): ScreenerRankingDTO => ({
  status: 'ready',
  recipe: 'value',
  recipe_version: 'us-1.1',
  returns_proven: false,
  as_of: '2026-12-23',
  refreshing: false,
  universe_size: 1790,
  ranked_count: 1053,
  not_ranked: { low_quality: 472 },
  excluded: { reit: 91 },
  dropped: {},
  stocks: [stock('DOX', 1), stock('BRK-B', 2, { flags: ['weak_price', 'accounts_from_yahoo'] })],
  ...changes,
})

const stockFit = (symbol: string, changes: Partial<StockFitDTO> = {}): StockFitDTO => ({
  symbol,
  policy_fit: 'pass',
  policy_reasons: [],
  capacity_status: 'available',
  issuer_room_thb: 80_000,
  sector_room_thb: 39_000,
  direct_value_thb: 0,
  indirect_value_thb: 0,
  weight_pct: 0,
  through_funds: [],
  ...changes,
})

const portfolioFit = (changes: Partial<PortfolioFitDTO> = {}): PortfolioFitDTO => ({
  portfolio_id: 'default',
  has_confirmed_policy: true,
  written_exclusions: ['หุ้นที่ยังไม่มีกำไรสุทธิ'],
  fund_holdings_known_pct: 25.6,
  single_stock_cap_pct: 10,
  cap_is_investors_own: true,
  sector_cap_pct: 30,
  stocks: [
    stockFit('DOX'),
    stockFit('BRK-B', { direct_value_thb: 1000, indirect_value_thb: 1275, weight_pct: 6.4, through_funds: ['SCBS&P500E'] }),
  ],
  ...changes,
})

const talked = (symbol: string, rank: number, changes: Partial<TalkedAboutStockDTO> = {}): TalkedAboutStockDTO => ({
  rank,
  symbol,
  name: `${symbol} Inc.`,
  mentions: 30,
  mentions_day_before: 25,
  is_rising: false,
  is_trending: false,
  price: 10,
  change_pct: 1.2,
  in_screener: true,
  on_lists: [],
  ...changes,
})

const buzz = (changes: Partial<StockBuzzDTO> = {}): StockBuzzDTO => ({
  updated_at: '2026-12-24T11:12:00+00:00',
  is_old: false,
  trending_known: true,
  stocks: [
    talked('NVDA', 1, { mentions: 306, mentions_day_before: 287, on_lists: ['quality', 'growth'] }),
    talked('GPRO', 2, { mentions: 16, mentions_day_before: 1, is_rising: true, is_trending: true, change_pct: 56.12, in_screener: false }),
    talked('PDD', 3, { mentions: 5, mentions_day_before: null, change_pct: -0.4 }),
  ],
  doubtful: [talked('DTE', 1, { mentions: 50 })],
  ...changes,
})

const show = (url = '/screener?recipe=value') =>
  render(
    <MemoryRouter initialEntries={[url]}>
      <Screener />
    </MemoryRouter>,
  )

describe('Talked-about stocks', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getStockBuzz).mockResolvedValue(buzz())
    vi.mocked(api.listPortfolios).mockResolvedValue([])
    vi.mocked(api.getActualWatchlist).mockResolvedValue({ last_updated: null, items: [] })
  })
  const row = async (symbol: string) => (await screen.findByRole('link', { name: new RegExp(`^${symbol} `) })).closest('li')!

  it('lists them with the change since the day before, without loading a ranking', async () => {
    show('/screener?tab=buzz')
    const nvda = within(await row('NVDA'))
    expect(nvda.getByText('306 ครั้ง')).toBeInTheDocument()
    expect(nvda.getByText('วันก่อน 287')).toBeInTheDocument()
    expect(nvda.getByText('+1.2%')).toHaveTextContent('ราคา +1.2%')
    expect(nvda.getByText('ผ่านเกณฑ์คุณภาพ, เติบโต')).toBeInTheDocument()
    expect(within(await row('PDD')).getByText('วันก่อนไม่ติดรายชื่อ')).toBeInTheDocument()
    expect(within(await row('GPRO')).getByText('ติดกระแส Yahoo')).toBeInTheDocument()
    expect(within(await row('GPRO')).getByText('ไม่อยู่ในตัวสแกน')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /^NVDA / })).toHaveAttribute('href', '/equity/NVDA')
    expect(screen.getByText(/DTE \(50\)/)).toBeInTheDocument()
    expect(api.getScreenerRanking).not.toHaveBeenCalled()
  })

  it('narrows to the ones that just took off', async () => {
    show('/screener?tab=buzz')
    await row('NVDA')
    await userEvent.click(screen.getByRole('button', { name: 'เพิ่งพุ่ง (1)' }))
    expect(screen.queryByRole('link', { name: /^NVDA / })).not.toBeInTheDocument()
    expect(await row('GPRO')).toBeInTheDocument()
  })

  it('says when the answer is an earlier one and when Yahoo is missing', async () => {
    vi.mocked(api.getStockBuzz).mockResolvedValue(buzz({ is_old: true, trending_known: false }))
    show('/screener?tab=buzz')
    expect(await screen.findByText(/อัปเดตล่าสุดไม่สำเร็จ/)).toBeInTheDocument()
    expect(screen.getByText(/ไม่มีป้าย "ติดกระแส Yahoo"/)).toBeInTheDocument()
  })

  it('can be tried again after a failure', async () => {
    vi.mocked(api.getStockBuzz).mockRejectedValueOnce(new Error('503'))
    show('/screener?tab=buzz')
    await userEvent.click(await screen.findByRole('button', { name: 'ลองใหม่' }))
    expect(await row('NVDA')).toBeInTheDocument()
  })
})

describe('Screener page', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getScreenerRanking).mockResolvedValue(ranking())
    vi.mocked(api.refreshScreener).mockResolvedValue({ started: true })
    vi.mocked(api.listPortfolios).mockResolvedValue([{ id: 'default', name: 'หลัก' }])
    vi.mocked(api.getScreenerPortfolioFit).mockResolvedValue(portfolioFit())
    vi.mocked(api.getActualWatchlist).mockResolvedValue({ last_updated: null, items: [] })
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('shows the ranking, its warnings and that it is unproven', async () => {
    show()
    const row = (await screen.findByText('BRK-B Inc.')).closest('tr')!
    expect(within(row).getAllByText('ราคาอ่อนแรง').length).toBeGreaterThan(0)
    expect(screen.getByText(/ยังไม่พิสูจน์ผลตอบแทน/)).toBeInTheDocument()
    expect(api.getScreenerRanking).toHaveBeenCalledWith('value', undefined)
  })

  it('dates the dividend growth record when it is older than the ranking', async () => {
    vi.mocked(api.getScreenerRanking).mockImplementation(async (recipe) => ranking({ recipe, dividend_growth_as_of: '2026-12-20' }))
    show('/screener?recipe=dividend')
    expect(await screen.findByText(/จำนวนปีที่ปันผลโตใช้ข้อมูลวันที่ 20 ธ.ค. 2569/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ราคาถูก' }))
    await waitFor(() => expect(api.getScreenerRanking).toHaveBeenLastCalledWith('value', undefined))
    expect(await screen.findByText('DOX Inc.')).toBeInTheDocument()
    expect(screen.queryByText(/จำนวนปีที่ปันผลโตใช้ข้อมูล/)).not.toBeInTheDocument()
  })

  it('says that the dividend recipe is paused instead of showing an empty list', async () => {
    vi.mocked(api.getScreenerRanking).mockImplementation(async (recipe) =>
      ranking(recipe === 'dividend' ? { recipe, stocks: [], ranked_count: 0, dividend_growth_as_of: null } : { recipe, dividend_growth_as_of: null }))
    show('/screener?recipe=dividend')
    expect(await screen.findByText(/พักสูตรปันผลไว้ก่อน/)).toBeInTheDocument()
    expect(screen.queryByText(/ไม่มีหุ้นใน sector นี้/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ราคาถูก' }))
    expect(await screen.findByText('DOX Inc.')).toBeInTheDocument()
    expect(screen.queryByText(/พักสูตรปันผลไว้ก่อน/)).not.toBeInTheDocument()
  })

  it('shows price to book from the accounts and warns when the company changed size', async () => {
    vi.mocked(api.getScreenerRanking).mockResolvedValue(ranking({ stocks: [stock('SNN', 1, { flags: ['size_changed'] })] }))
    show('/screener')
    expect((await screen.findAllByText('ขนาดเปลี่ยนมาก')).length).toBeGreaterThan(0)
    await userEvent.click(screen.getByRole('button', { name: 'รายละเอียด SNN' }))
    expect(await screen.findByText('P/B จากงบปีล่าสุด')).toBeInTheDocument()
    expect(screen.getByText('2.5 เท่า')).toBeInTheDocument()
  })

  it('opens a stock from the map with its details and actions, and counts what the map cannot show', async () => {
    vi.mocked(api.getScreenerRanking).mockResolvedValue(
      ranking({
        stocks: [
          stock('DOX', 1, { quality_score: 80, cheapness_score: 70 }),
          stock('BRK-B', 2, { quality_score: 60, cheapness_score: 90 }),
          stock('NEW', 3, { quality_score: null, cheapness_score: 50 }),
        ],
      }),
    )
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'แผนที่' }))
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(screen.getByText(/ไม่แสดง 1 ตัว/)).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /^DOX: ความถูก 70, คุณภาพ 80/ }))
    expect(screen.getByText('EV/EBITDA ต่ำ')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'เพิ่ม DOX เข้า Watchlist' })).toBeInTheDocument()
    expect(screen.queryByText('BRK-B Inc.')).not.toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'ตาราง' }))
    expect(screen.getByText('BRK-B Inc.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'รายละเอียด DOX' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('opens the factors and key figures of one stock', async () => {
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'รายละเอียด DOX' }))
    expect(screen.getByText('EV/EBITDA ต่ำ')).toBeInTheDocument()
    expect(screen.getByText('12.3%')).toBeInTheDocument()
    expect(screen.getByText('ไม่มี')).toBeInTheDocument()
  })

  it('asks again when the recipe or sector changes', async () => {
    show()
    await screen.findByText('DOX Inc.')
    await userEvent.click(screen.getByRole('button', { name: 'ปันผล' }))
    await waitFor(() => expect(api.getScreenerRanking).toHaveBeenLastCalledWith('dividend', undefined))
    await userEvent.selectOptions(screen.getByLabelText('Sector'), 'Energy')
    await waitFor(() => expect(api.getScreenerRanking).toHaveBeenLastCalledWith('dividend', 'Energy'))
  })

  it('never shows a late answer under another recipe', async () => {
    let answerValue: (r: ScreenerRankingDTO) => void = () => {}
    vi.mocked(api.getScreenerRanking).mockImplementation((recipe) =>
      recipe === 'value'
        ? new Promise((resolve) => (answerValue = resolve))
        : Promise.resolve(ranking({ recipe, stocks: [stock('OZK', 1)] })),
    )
    show()
    await userEvent.click(screen.getByRole('button', { name: 'ปันผล' }))
    await screen.findByText('OZK Inc.')
    await act(async () => answerValue(ranking()))
    expect(screen.queryByText('DOX Inc.')).not.toBeInTheDocument()
  })

  it('saves why the stock is interesting and when to stop, with where it came from', async () => {
    vi.mocked(api.upsertWatchlistItem).mockResolvedValue({
      last_updated: null,
      items: [{ symbol: 'DOX', asset_type: 'Stock', target_price: null, added_date: '2026-12-23', notes: null }],
    })
    show('/screener?recipe=value&portfolio=growth')
    await userEvent.click(await screen.findByRole('button', { name: 'เพิ่ม DOX เข้า Watchlist' }))
    await userEvent.type(screen.getByLabelText('เหตุผลที่สนใจ'), 'ราคาถูก')
    await userEvent.type(screen.getByLabelText('จะเลิกสนใจเมื่อ'), 'รายได้หด')
    await userEvent.click(screen.getByRole('button', { name: '+ เพิ่มเข้า Watchlist' }))
    await screen.findByText('อยู่ใน Watchlist')
    const [symbol, payload, portfolio] = vi.mocked(api.upsertWatchlistItem).mock.calls[0]!
    expect([symbol, portfolio]).toEqual(['DOX', 'growth'])
    expect(payload.notes).toMatch(
      /^เหตุผลที่สนใจ: ราคาถูก\nจะเลิกสนใจเมื่อ: รายได้หด\nคัดจากสูตรราคาถูก us-1\.1 อันดับ 1 วันที่ /,
    )
    expect(payload.source_refs).toEqual(['screener:us:value:us-1.1:2026-12-23:rank-1:on-list:none'])
  })

  it('compares every listed stock with the chosen portfolio', async () => {
    show('/screener?recipe=value&portfolio=growth')
    expect(await screen.findByText('ถืออยู่แล้ว 6.4% (รวมในกองทุน)')).toBeInTheDocument()
    expect(api.getScreenerPortfolioFit).toHaveBeenCalledExactlyOnceWith(['DOX', 'BRK-B'], 'growth')
    expect(screen.getByText('หุ้นที่ยังไม่มีกำไรสุทธิ')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'รายละเอียด BRK-B' }))
    expect(screen.getByText('อย่างน้อย ฿1,275 (SCBS&P500E)')).toBeInTheDocument()
    expect(screen.getByText('ไม่เกิน ฿39,000 (sector ไม่เกิน 30% ค่าเริ่มต้นของระบบ)')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'รายละเอียด DOX' }))
    expect(screen.getByText('ไม่พบในหุ้นหลักที่กองทุนเปิดเผย')).toBeInTheDocument()
  })

  it('marks stocks that break a rule or a cap, and never calls unknown room free', async () => {
    vi.mocked(api.getScreenerPortfolioFit).mockResolvedValue(
      portfolioFit({
        stocks: [
          stockFit('DOX', { policy_fit: 'fail', capacity_status: 'constrained', sector_room_thb: 0 }),
          stockFit('BRK-B', { capacity_status: 'unknown', issuer_room_thb: null, sector_room_thb: null }),
        ],
      }),
    )
    show()
    expect(await screen.findByText('ชนข้อห้ามของคุณ')).toBeInTheDocument()
    expect(screen.getByText('พอร์ตเต็มเพดานแล้ว')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'รายละเอียด BRK-B' }))
    expect(screen.getByText(/ยังไม่รู้ เพราะข้อมูลในกองทุนไม่พอ/)).toBeInTheDocument()
  })

  it('says when the limit is the investor own rule', async () => {
    vi.mocked(api.getScreenerPortfolioFit).mockResolvedValue(portfolioFit({ stocks: [stockFit('DOX', { issuer_room_thb: 20_000 })] }))
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'รายละเอียด DOX' }))
    expect(await screen.findByText('ไม่เกิน ฿20,000 (หุ้นเดียวไม่เกิน 10% ตามหลักลงทุนของคุณ)')).toBeInTheDocument()
  })

  it('shows filed amounts in the currency of the accounts', async () => {
    vi.mocked(api.getScreenerRanking).mockResolvedValue(ranking({ stocks: [stock('ENB', 1, { reporting_currency: 'CAD' })] }))
    vi.mocked(api.checkScreenerAccounts).mockResolvedValue({
      symbol: 'ENB',
      status: 'matches',
      fiscal_end: '2025-12-31',
      is_financial: false,
      figures: [],
      latest_quarter: { end: '2026-09-30', revenue: 21_077_000_000, net_income: null },
    })
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'รายละเอียด ENB' }))
    await userEvent.click(screen.getByRole('button', { name: 'เทียบกับงบ SEC' }))
    expect(await screen.findByText(/รายได้ 21\.1B CAD/)).toBeInTheDocument()
  })

  it('keeps the ranking when the portfolio cannot be compared', async () => {
    vi.mocked(api.getScreenerPortfolioFit).mockRejectedValue(new ApiError(503, 'busy'))
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'รายละเอียด DOX' }))
    expect(await screen.findByText('เทียบกับพอร์ตไม่สำเร็จ')).toBeInTheDocument()
  })

  it('checks the accounts only on request and can be asked again after a failure', async () => {
    vi.mocked(api.checkScreenerAccounts)
      .mockRejectedValueOnce(new ApiError(503, 'busy'))
      .mockResolvedValueOnce({
        symbol: 'DOX',
        status: 'differs',
        fiscal_end: '2025-09-30',
        is_financial: false,
        newer_fiscal_end: '2026-09-30',
        figures: [
          { name: 'revenue', used: 4_500_000_000, filed: 5_000_000_000, gap_pct: 10, matches: false },
          { name: 'net_income', used: null, filed: 560_000_000, gap_pct: null, matches: null },
        ],
        latest_quarter: { end: '2026-09-30', revenue: 1_200_000_000, net_income: -5_000_000, revenue_change_pct: 4.2, net_income_change_pct: null },
      })
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'รายละเอียด DOX' }))
    expect(api.checkScreenerAccounts).not.toHaveBeenCalled()
    await userEvent.click(screen.getByRole('button', { name: 'เทียบกับงบ SEC' }))
    expect(await screen.findByText(/ดึงงบไม่สำเร็จ/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'เทียบกับงบ SEC' }))
    expect(await screen.findByText(/ต่างจากงบที่ยื่นต่อ SEC เกิน 5%/)).toBeInTheDocument()
    expect(screen.getByText('$4.5B')).toBeInTheDocument()
    expect(screen.getByText(/อันดับยังใช้งบปีก่อนหน้า/)).toBeInTheDocument()
    expect(screen.getByText(/รายได้ \$1\.2B \(\+4\.2% จากปีก่อน\) กำไรสุทธิ -\$5\.0M/)).toBeInTheDocument()
  })

  it('does not offer to add a stock that is already watched, whatever the spelling', async () => {
    vi.mocked(api.getActualWatchlist).mockResolvedValue({
      last_updated: null,
      items: [{ symbol: 'BRK.B', asset_type: 'Stock', target_price: null, added_date: '2026-01-01', notes: 'เดิม' }],
    })
    show()
    await screen.findByText('อยู่ใน Watchlist')
    expect(screen.queryByRole('button', { name: 'เพิ่ม BRK-B เข้า Watchlist' })).not.toBeInTheDocument()
  })

  describe('Watchlist tab', () => {
    const watched = (...symbols: string[]) => ({
      last_updated: null,
      items: symbols.map((symbol) => ({ symbol, asset_type: 'Fund', target_price: null, added_date: '2026-01-01', notes: null })),
    })
    const TWO = [{ id: 'default', name: 'หลัก' }, { id: 'growth', name: 'เติบโต' }]

    it('opens from its address and works while the ranking cannot be read', async () => {
      vi.mocked(api.getScreenerRanking).mockRejectedValue(new Error('503'))
      vi.mocked(api.getActualWatchlist).mockResolvedValue(watched('SCBGOLD'))
      show('/screener?tab=watchlist&portfolio=growth&sector=Technology')
      expect(await screen.findByText('SCBGOLD')).toBeInTheDocument()
      expect(api.getActualWatchlist).toHaveBeenCalledWith('growth')
      expect(api.getScreenerRanking).not.toHaveBeenCalled()
      await userEvent.click(screen.getByRole('button', { name: 'ค้นหาหุ้น' }))
      expect(await screen.findByText('โหลดอันดับหุ้นไม่สำเร็จ')).toBeInTheDocument()
    })

    it('updates the list and its count after a removal', async () => {
      vi.spyOn(window, 'confirm').mockReturnValue(true)
      vi.mocked(api.getActualWatchlist).mockResolvedValue(watched('AAA', 'BBB'))
      vi.mocked(api.removeWatchlistItem).mockResolvedValue(watched('BBB'))
      show('/screener?tab=watchlist')
      await screen.findByText('AAA')
      await userEvent.click(screen.getAllByRole('button', { name: /Delete/ })[0]!)
      expect(await screen.findByRole('button', { name: 'Watchlist (1)' })).toBeInTheDocument()
      expect(screen.queryByText('AAA')).not.toBeInTheDocument()
    })

    it('never shows an old portfolio after a quick switch', async () => {
      let answerDefault: (state: ReturnType<typeof watched>) => void = () => {}
      let answerRemoval: (state: ReturnType<typeof watched>) => void = () => {}
      vi.spyOn(window, 'confirm').mockReturnValue(true)
      vi.mocked(api.listPortfolios).mockResolvedValue(TWO)
      vi.mocked(api.getActualWatchlist).mockImplementation((id) =>
        id === 'growth' ? Promise.resolve(watched('GROWTH')) : new Promise((resolve) => { answerDefault = resolve }))
      vi.mocked(api.removeWatchlistItem).mockReturnValue(new Promise((resolve) => { answerRemoval = resolve }))
      show('/screener?tab=watchlist')
      const picker = await screen.findByRole('combobox', { name: 'พอร์ต' })
      await userEvent.selectOptions(picker, 'growth')
      await screen.findByText('GROWTH')
      await act(async () => answerDefault(watched('OLD')))
      expect(screen.queryByText('OLD')).not.toBeInTheDocument()

      await userEvent.click(screen.getByRole('button', { name: /Delete/ }))
      await userEvent.selectOptions(picker, 'default')
      await act(async () => answerDefault(watched('MAIN')))
      await act(async () => answerRemoval(watched('LATE')))
      expect(screen.getByText('MAIN')).toBeInTheDocument()
      expect(screen.queryByText('LATE')).not.toBeInTheDocument()
    })

    it('says so when it cannot be read, and tries again', async () => {
      vi.mocked(api.getActualWatchlist).mockRejectedValueOnce(new Error('503')).mockResolvedValue(watched('AAA'))
      show('/screener?tab=watchlist')
      await userEvent.click(await screen.findByRole('button', { name: 'โหลด Watchlist อีกครั้ง' }))
      expect(await screen.findByText('AAA')).toBeInTheDocument()
      expect(screen.queryByText('โหลด Watchlist ไม่สำเร็จ')).not.toBeInTheDocument()
    })
  })

  it('waits for the first build and then shows it', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    vi.mocked(api.getScreenerRanking).mockResolvedValueOnce(ranking({ status: 'building', stocks: [], as_of: null }))
    show()
    await screen.findByText(/กำลังสร้างอันดับครั้งแรก/)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })
    expect(await screen.findByText('DOX Inc.')).toBeInTheDocument()
    const calls = vi.mocked(api.getScreenerRanking).mock.calls.length
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000)
    })
    expect(api.getScreenerRanking).toHaveBeenCalledTimes(calls)
  })

  it('explains a failure and tries again on request', async () => {
    vi.mocked(api.getScreenerRanking).mockRejectedValueOnce(new ApiError(503, 'Yahoo down'))
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'ลองใหม่' }))
    expect(api.refreshScreener).toHaveBeenCalledOnce()
    expect(await screen.findByText('DOX Inc.')).toBeInTheDocument()
  })

  describe('stocks held through funds', () => {
    const fundHeld = (changes: Partial<FundHeldRankingDTO> = {}): FundHeldRankingDTO => ({
      ...ranking({ stocks: [stock('MSFT', 137)], ranked_count: 1 }),
      has_funds: true,
      funds_read_pct: 100,
      fund_holdings_known_pct: 25.6,
      left_out: [{ symbol: 'ROG', name: 'Roche Holding AG', through_funds: ['TLWORLDXUS-X'], reason: 'outside_universe' }],
      ...changes,
    })

    it('keeps the market rank and names the stocks that have none', async () => {
      vi.mocked(api.getFundHeldRanking).mockResolvedValue(fundHeld())
      show('/screener?recipe=value&portfolio=growth')
      await screen.findByText('DOX Inc.')
      await userEvent.click(screen.getByLabelText('เฉพาะหุ้นที่กองทุนของฉันถือ'))
      const row = (await screen.findByText('MSFT Inc.')).closest('tr')!
      expect(within(row).getByText('137')).toBeInTheDocument()
      expect(screen.queryByText('DOX Inc.')).not.toBeInTheDocument()
      expect(api.getFundHeldRanking).toHaveBeenCalledWith('value', undefined, 'growth')
      expect(screen.getByText(/Roche Holding AG/)).toBeInTheDocument()
      expect(screen.getByText(/ราว 26% ของเงินในกองทุน/)).toBeInTheDocument()
      expect(screen.queryByText(/หุ้นบางตัวอาจหายไป/)).not.toBeInTheDocument()
    })

    it('warns when some funds could not be read', async () => {
      vi.mocked(api.getFundHeldRanking).mockResolvedValue(fundHeld({ funds_read_pct: 60 }))
      show('/screener?held=funds')
      expect(await screen.findByText(/หุ้นบางตัวอาจหายไป/)).toBeInTheDocument()
    })

    it('tells a failure from a portfolio without funds', async () => {
      vi.mocked(api.getFundHeldRanking).mockRejectedValueOnce(new Error('503'))
      vi.mocked(api.getFundHeldRanking).mockResolvedValueOnce(fundHeld({ has_funds: false, stocks: [], left_out: [] }))
      show('/screener?held=funds')
      expect(await screen.findByText('โหลดหุ้นที่กองทุนของคุณถือไม่สำเร็จ')).toBeInTheDocument()
      await userEvent.click(screen.getByRole('button', { name: 'ลองใหม่' }))
      expect(await screen.findByText('พอร์ตนี้ยังไม่มีกองทุน')).toBeInTheDocument()
      expect(api.refreshScreener).not.toHaveBeenCalled()
    })
  })
})
