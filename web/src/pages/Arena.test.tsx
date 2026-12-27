import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api/client'
import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaSeasonDTO, ArenaStandingDTO } from '../api/types'
import Arena from './Arena'

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return {
    ...actual,
    api: {
      ...actual.api,
      getArena: vi.fn(),
      getArenaContestant: vi.fn(),
      startArenaSeason: vi.fn(),
      stopArenaSeason: vi.fn(),
      settleArenaStock: vi.fn(),
    },
  }
})

const season: ArenaSeasonDTO = {
  id: 1, status: 'active', practice: false, start_cash: 100_000, round_count: 6, rounds_finished: 1, rounds_to_rank: 3,
  too_early: true, random_books: 1000, picks: 12, per_sector: 3, cost_pct: 0.1, half_at_pct: 15, cash_at_pct: 25,
  created_at: '2027-01-02T03:00:00Z', last_run_at: '2027-02-03T01:00:00Z', last_error: null,
  booked_to: '2027-02-02', next_round_on: '2027-03-01',
}

const row = (id: string, gain: number, changes: Partial<ArenaStandingDTO> = {}): ArenaStandingDTO => ({
  id, name: id, kind: 'formula', place: 1, value: 100_000 + gain * 1000, gain_pct: gain, excess_pct: gain - 2,
  round_gain_pct: 1, worst_fall_pct: -3, beats_random_pct: 62, costs: 120, cash_pct: 1, rounds_won: 0, behind_monkey: false,
  ...changes,
})

const empty: ArenaOverviewDTO = {
  enabled: true, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04' },
  rounds: [], standings: [], chart: null, halted: [],
}

const playing: ArenaOverviewDTO = {
  ...empty,
  season,
  rounds: [
    { number: 1, month: '2027-01', fill_on: '2027-01-04', list_as_of: '2027-01-04', champion: 'monkey' },
    { number: 2, month: '2027-02', fill_on: '2027-02-01', list_as_of: '2027-02-01', champion: null },
  ],
  standings: [
    row('monkey', 5, { kind: 'monkey', rounds_won: 1 }),
    row('formula-value', 3, { place: 2, behind_monkey: true }),
    row('spy', 2, { kind: 'benchmark', place: null, excess_pct: null, behind_monkey: true }),
  ],
  chart: {
    days: ['2026-12-31', '2027-01-04', '2027-02-02'],
    lines: { monkey: [0, 1, 5], 'formula-value': [0, 2, 3], spy: [0, 1, 2] },
    random: { low: [0, -1, -2], middle: [0, 0, 1], high: [0, 2, 6] },
  },
}

const contestant = (id: string): ArenaContestantDTO => ({
  id, name: id, kind: 'monkey', value: 105_000, cash: 500, dividends: 40, costs: 120, stop_level_pct: null, stop_sold_all: false,
  holdings: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', shares: 10, price: 50, value: 500, weight_pct: 8.3, missing_sessions: 0, reason: 'กล้วยหล่นทับชื่อนี้พอดี' }],
  ordered: [],
  trades: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', day: '2027-01-04', side: 'buy', why: 'rebalance', shares: 10, price: 49, cost: 0.5 }],
})

const open = (arena: ArenaOverviewDTO) => {
  vi.mocked(api.getArena).mockResolvedValue(arena)
  render(<MemoryRouter><Arena /></MemoryRouter>)
}

describe('Arena', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getArenaContestant).mockImplementation(async (id) => contestant(id))
  })

  it('ranks the players, marks who is behind the monkey and says it is early', async () => {
    open(playing)
    const table = await screen.findByRole('table', { name: 'อันดับผู้แข่งและตัวเทียบ' })
    const rows = within(table).getAllByRole('row').slice(1)
    expect(rows.map((r) => r.textContent)).toEqual([
      expect.stringContaining('ลิงปาเป้า'), expect.stringContaining('สูตร Value'), expect.stringContaining('SPY'),
    ])
    expect(within(rows[1]!).getByText('แพ้ลิงอยู่')).toBeInTheDocument()
    expect(within(rows[2]!).queryByText('แพ้ลิงอยู่')).not.toBeInTheDocument()
    expect(within(rows[1]!).getByText('+1.0 จุด')).toBeInTheDocument()
    expect(screen.getByText(/ต้องครบ 3 รอบก่อน/)).toBeInTheDocument()
    expect(screen.getByText(/เงินจำลองทั้งหมด/)).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /ลิงปาเป้า \+5\.0%.*SPY \+2\.0%/ })).toBeInTheDocument()
    expect(screen.getByText(/แชมป์ประจำรอบ/).closest('p')).toHaveTextContent('ม.ค. 🐒 ลิงปาเป้า')
  })

  it('shows the leader first and another portfolio when chosen', async () => {
    open(playing)
    expect(await screen.findByText('กล้วยหล่นทับชื่อนี้พอดี')).toBeInTheDocument()
    expect(api.getArenaContestant).toHaveBeenLastCalledWith('monkey')
    await userEvent.click(screen.getByRole('button', { name: /สูตร Value/ }))
    expect(await screen.findByRole('heading', { name: 'พอร์ตของ สูตร Value' })).toBeInTheDocument()
    expect(api.getArenaContestant).toHaveBeenLastCalledWith('formula-value')
    expect(await screen.findByRole('link', { name: 'TST' })).toHaveAttribute('href', '/equity/TST')
  })

  it('starts a season only after it is confirmed', async () => {
    vi.mocked(api.startArenaSeason).mockResolvedValue({ season_id: 1, practice: false, first_month: '2027-01' })
    open(empty)
    await userEvent.click(await screen.findByRole('button', { name: 'ฤดูกาลจริง เริ่ม 4 ม.ค.' }))
    expect(api.startArenaSeason).not.toHaveBeenCalled()
    const dialog = screen.getByRole('dialog')
    expect(dialog).toHaveTextContent('4 ม.ค. 2027')
    await userEvent.click(within(dialog).getByRole('button', { name: 'เริ่ม' }))
    await waitFor(() => expect(api.startArenaSeason).toHaveBeenCalledWith(false))
    expect(await screen.findByText('เริ่มฤดูกาลจริงแล้ว')).toBeInTheDocument()
  })

  it('says why a season could not be started', async () => {
    vi.mocked(api.startArenaSeason).mockRejectedValue(new ApiError(409, 'มีฤดูกาลที่กำลังแข่งอยู่แล้ว'))
    open(empty)
    await userEvent.click(await screen.findByRole('button', { name: /รอบซ้อม/ }))
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'เริ่ม' }))
    expect(await screen.findByText('มีฤดูกาลที่กำลังแข่งอยู่แล้ว')).toBeInTheDocument()
  })

  it('offers no start while switched off', async () => {
    open({ ...empty, enabled: false })
    expect(await screen.findByText('สนามยังปิดอยู่')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /เริ่ม/ })).not.toBeInTheDocument()
  })

  it('warns when the scheduled job has never run and passes on its last problem', async () => {
    open({ ...playing, season: { ...season, last_run_at: null, last_error: 'ดึงราคาไม่สำเร็จ' } })
    expect(await screen.findByText(/งานตั้งเวลาของสนามยังไม่เคยทำงาน/)).toBeInTheDocument()
    expect(screen.getByText('ดึงราคาไม่สำเร็จ')).toBeInTheDocument()
  })

  it('warns when the scheduled job has stopped coming', async () => {
    const hoursAgo = (hours: number) => new Date(Date.now() - hours * 3_600_000).toISOString()
    open({ ...playing, season: { ...season, last_run_at: hoursAgo(5) } })
    expect(await screen.findByText(/งานตั้งเวลาไม่ได้ทำงานตั้งแต่/)).toBeInTheDocument()
    vi.mocked(api.getArena).mockResolvedValue({ ...playing, season: { ...season, last_run_at: hoursAgo(1) } })
    await userEvent.click(screen.getByRole('button', { name: 'โหลดใหม่' }))
    await waitFor(() => expect(screen.queryByText(/งานตั้งเวลาไม่ได้ทำงานตั้งแต่/)).not.toBeInTheDocument())
  })

  it('shows what was chosen before the first day is over', async () => {
    vi.mocked(api.getArenaContestant).mockResolvedValue({
      ...contestant('monkey'), holdings: [], trades: [],
      ordered: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', weight_pct: 8.3, reason: 'ชื่อย่อดูน่าเคี้ยว' }],
    })
    open({ ...playing, rounds: playing.rounds.slice(0, 1), standings: [], chart: null })
    expect(await screen.findByText(/ผลวันแรกจะมาหลังตลาดปิดวันที่ 4 ม.ค. 2027/)).toBeInTheDocument()
    expect(await screen.findByText('ชื่อย่อดูน่าเคี้ยว')).toBeInTheDocument()
  })

  it('settles a stock that no longer trades', async () => {
    vi.mocked(api.settleArenaStock).mockResolvedValue({ symbol: 'OLD', effective_on: '2027-02-03' })
    open({ ...playing, halted: [{ symbol: 'OLD', name: 'Old Inc.', last_price: 20, missing_sessions: 6, settling: false }] })
    await userEvent.type(await screen.findByLabelText('ราคาปิดบัญชี ($)'), '21.5')
    await userEvent.type(screen.getByLabelText('แหล่งที่มา'), 'made-up notice')
    await userEvent.click(screen.getByRole('button', { name: 'ยืนยันราคา' }))
    await waitFor(() => expect(api.settleArenaStock).toHaveBeenCalledWith({ symbol: 'OLD', price: '21.5', source: 'made-up notice' }))
    await waitFor(() => expect(api.getArena).toHaveBeenCalledTimes(2))
  })

  it('says when the page could not be loaded', async () => {
    vi.mocked(api.getArena).mockRejectedValue(new Error('down'))
    render(<MemoryRouter><Arena /></MemoryRouter>)
    expect(await screen.findByRole('alert')).toHaveTextContent('โหลดสนามไม่สำเร็จ')
  })
})
