import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaReviewDTO, ArenaStandingDTO } from '../api/types'
import { createCity, type CityEvents } from '../components/arena/city/cityScene'
import Arena from './Arena'

vi.mock('../components/arena/city/cityScene', () => ({ createCity: vi.fn() }))
vi.mock('../components/arena/city/cityView', () => ({ canDrawCity: () => true, firstView: () => 'city', prefersLessMotion: () => false, rememberView: vi.fn() }))
vi.mock('../api/client', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../api/client')>()),
  api: { getArena: vi.fn(), getArenaContestant: vi.fn(), getArenaTalk: vi.fn(), getArenaEvents: vi.fn(), getArenaReview: vi.fn() },
}))

const row = (id: string, gain: number, kind: ArenaStandingDTO['kind']): ArenaStandingDTO => ({
  id, name: id, kind, place: 1, value: 1, gain_pct: gain, excess_pct: 0, round_gain_pct: 0, worst_fall_pct: 0,
  beats_random_pct: 50, costs: 0, cash_pct: 0, rounds_won: 0, behind_monkey: false,
})
const arena: ArenaOverviewDTO = {
  weather: { storm: false, headline: null }, enabled: true, next_start: { practice: '2026-12-28', season: '2027-01-04', press_before: '2026-12-28T19:00:00+07:00' }, halted: [], rivals: [],
  season: {
    id: 1, status: 'active', practice: true, start_cash: 100_000, round_count: 6, rounds_finished: 0, rounds_to_rank: 3, too_early: true,
    random_books: 1000, picks: 12, per_sector: 3, buy_quality: 70, buy_value: 50, buy_dividend_years: 5, keep_quality: 60, keep_value: 30, cost_pct: 0.1, min_picks: 10, max_picks: 15, shortlist: 15, max_borrowed: 3, max_weight_pct: 10, max_sector_pct: 30,
    unusual_move: 3, market_move_pct: 3, vix_level: 30, stock_answers: 10, stock_turnover_pct: 25, wide_answers: 4, wide_turnover_pct: 25, reveal_after: 5, medal_answer_pts: 0.2, medal_hold_pts: 1, medal_month_pts: 3, half_at_pct: 15, cash_at_pct: 25, created_at: '2027-01-02T03:00:00Z', last_run_at: new Date().toISOString(), last_error: null,
  },
  players: [{ id: 'ai-value', name: 'AI Value', kind: 'ai' }, { id: 'monkey', name: 'monkey', kind: 'monkey' }],
  rounds: [{ number: 1, month: '2027-01', fill_on: '2027-01-04', list_as_of: '2027-01-04', champion: null }],
  standings: [row('monkey', 5, 'monkey'), row('ai-value', 2, 'ai')],
  chart: { days: ['2026-12-31', '2027-01-04'], lines: { monkey: [0, 5], 'ai-value': [0, 2] }, random: { low: [0, -1], middle: [0, 0], high: [0, 1] } },
}
const book = (id: string): ArenaContestantDTO => ({
  id, name: id, kind: 'ai', value: 1, cash: 0, dividends: 0, costs: 0, stop_level_pct: null, stop_sold_all: false, ordered: [], trades: [],
  holdings: [{ symbol: 'TST', name: 'Test Inc.', sector: null, shares: 1, price: 1, value: 1, weight_pct: 100, missing_sessions: 0, reason: 'เหตุผลทดสอบ', cites: [] }],
})
const nothing: ArenaReviewDTO = { rounds: [], season: null, replay: { books: [], events: [] }, hall: [] }
const city = { setData: vi.fn(), select: vi.fn(), setMood: vi.fn(), setHeadline: vi.fn(), talk: vi.fn(), zoom: vi.fn(), setCovered: vi.fn(), dispose: vi.fn() }

describe('Arena over the city', () => {
  beforeEach(async () => {
    vi.resetAllMocks()
    vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
    vi.mocked(createCity).mockReturnValue(city)
    vi.mocked(api.getArena).mockResolvedValue(arena)
    vi.mocked(api.getArenaContestant).mockImplementation(async (id) => book(id))
    vi.mocked(api.getArenaTalk).mockResolvedValue({
      number: 1, month: '2027-01', stocks: [{ symbol: 'TST', name: 'Test Inc.' }], overlap_before_pct: null, overlap_after_pct: null, too_alike: false, economy_report_on: null,
      players: [{ id: 'ai-value', name: 'AI Value', status: 'debated', model: 'm', favourite: 'TST', tease: '', moves: [], because: [], replies: [], comments: [{ symbol: 'TST', stance: 'for', text: 'หนี้ต่ำ', cites: [] }] }],
    })
    vi.mocked(api.getArenaReview).mockResolvedValue(nothing)
    render(<MemoryRouter><Arena /></MemoryRouter>)
    await screen.findByRole('button', { name: 'กลางคืน' })
  })

  it('shows one tab at a time and folds away', async () => {
    expect(screen.getByRole('table', { name: 'อันดับผู้แข่งและตัวเทียบ' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'กราฟ' }))
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(screen.getByRole('img', { name: /กราฟผลตอบแทน/ })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ย่อ' }))
    expect(screen.queryByRole('img', { name: /กราฟผลตอบแทน/ })).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'กติกา' }))
    expect(screen.getByText(/มาตราส่วนเดียวกัน/)).toBeInTheDocument()
  })

  it('opens the holdings of the tower that was clicked, even when folded', async () => {
    await userEvent.click(screen.getByRole('button', { name: 'ย่อ' }))
    const events = vi.mocked(createCity).mock.calls.at(-1)![1] as CityEvents
    events.onSelect('ai-value')
    expect(await screen.findByText('เหตุผลทดสอบ')).toBeInTheDocument()
    expect(city.select).toHaveBeenLastCalledWith('ai-value')
    await userEvent.click(screen.getByRole('button', { name: 'ดูทั้งเมือง' }))
    expect(city.select).toHaveBeenLastCalledWith(null)
    expect(screen.getByRole('table', { name: 'อันดับผู้แข่งและตัวเทียบ' })).toBeInTheDocument()
  })

  it('has the events in a tab of their own', async () => {
    vi.mocked(api.getArenaEvents).mockResolvedValue({ can_announce: true, reveal_after: 5, events: [], waiting: [], week: null })
    await userEvent.click(screen.getByRole('button', { name: 'เหตุการณ์' }))
    expect(await screen.findByText(/ยังไม่มีเหตุการณ์/)).toBeInTheDocument()
  })

  it('has the summary in a tab of its own', async () => {
    await userEvent.click(screen.getByRole('button', { name: 'สรุป' }))
    expect(await screen.findByText(/จบรอบแรกแล้วจะมีสรุปที่นี่/)).toBeInTheDocument()
  })

  it('ends the debate when another tab is opened', async () => {
    await userEvent.click(screen.getByRole('button', { name: 'คืนถก' }))
    await userEvent.click(await screen.findByRole('button', { name: 'ดูคืนถก' }))
    expect(screen.getByRole('region', { name: 'คืนถก' }).querySelector('[aria-live]')).toHaveTextContent('หนี้ต่ำ')
    expect(city.talk).toHaveBeenLastCalledWith(expect.anything(), 'ai-value')
    await userEvent.click(screen.getByRole('button', { name: 'อันดับ' }))
    await waitFor(() => expect(city.talk).toHaveBeenLastCalledWith(expect.anything(), null))
  })
})
