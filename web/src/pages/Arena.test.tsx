import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api/client'
import type { ArenaContestantDTO, ArenaEventsDTO, ArenaOverviewDTO, ArenaSeasonDTO, ArenaStandingDTO, ArenaTalkDTO } from '../api/types'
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
      getArenaTalk: vi.fn(),
      guessArenaRound: vi.fn(),
      getArenaEvents: vi.fn(),
      announceArenaNews: vi.fn(),
    },
  }
})

const season: ArenaSeasonDTO = {
  id: 1, status: 'active', practice: false, start_cash: 100_000, round_count: 6, rounds_finished: 1, rounds_to_rank: 3,
  too_early: true, random_books: 1000, picks: 12, per_sector: 3, cost_pct: 0.1, min_picks: 10, max_picks: 15, shortlist: 15, max_borrowed: 3, max_weight_pct: 10, max_sector_pct: 30, unusual_move: 3, market_move_pct: 3, vix_level: 30, stock_answers: 10, stock_turnover_pct: 25, wide_answers: 4, wide_turnover_pct: 25, half_at_pct: 15, cash_at_pct: 25,
  created_at: '2027-01-02T03:00:00Z', last_run_at: '2027-02-03T01:00:00Z', last_error: null,
  booked_to: '2027-02-02', next_round_on: '2027-03-01',
}

const row = (id: string, gain: number, changes: Partial<ArenaStandingDTO> = {}): ArenaStandingDTO => ({
  id, name: id, kind: 'formula', place: 1, value: 100_000 + gain * 1000, gain_pct: gain, excess_pct: gain - 2,
  round_gain_pct: 1, worst_fall_pct: -3, beats_random_pct: 62, costs: 120, cash_pct: 1, rounds_won: 0, behind_monkey: false,
  ...changes,
})

const empty: ArenaOverviewDTO = {
  weather: { storm: false, headline: null }, enabled: true, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04' },
  rounds: [], standings: [], chart: null, halted: [], players: [], rivals: [],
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
  holdings: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', shares: 10, price: 50, value: 500, weight_pct: 8.3, missing_sessions: 0, reason: 'กล้วยหล่นทับชื่อนี้พอดี', cites: [] }],
  ordered: [],
  trades: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', day: '2027-01-04', side: 'buy', why: 'rebalance', shares: 10, price: 49, cost: 0.5 }],
})

const withAi: ArenaOverviewDTO = {
  ...playing,
  players: [{ id: 'ai-value', name: 'AI Value', kind: 'ai' }, { id: 'monkey', name: 'monkey', kind: 'monkey' }],
  rivals: [{ ai: 'ai-value', formula: 'formula-value', won: 1, lost: 0, drawn: 0 }],
  guessing: {
    round: { number: 3, closes_at: '2027-03-01T20:00:00+07:00', mine: null },
    history: [
      { number: 1, who: 'you', champion: 'ai-value', below_monkey: null, champion_right: false, below_right: false },
      { number: 1, who: 'monkey', champion: 'monkey', below_monkey: 'ai-value', champion_right: true, below_right: true },
    ],
  },
}
const talk: ArenaTalkDTO = {
  number: 2, month: '2027-02', stocks: [{ symbol: 'TST', name: 'Test Inc.' }], overlap_before_pct: 20.4, overlap_after_pct: 25.6, too_alike: false, economy_report_on: null,
  players: [{
    id: 'ai-value', name: 'AI Value', status: 'debated', model: 'm', favourite: 'TST', tease: 'ลิงยังอ่านงบได้ดีกว่า',
    comments: [{ symbol: 'TST', stance: 'against', text: 'หนี้สูงเกินไป', cites: [{ name: 'net_debt_to_ebitda', value: 7.2 }] }],
    moves: [{ symbol: 'TST', from_pct: 8, to_pct: 0 }], because: [{ symbol: 'TST', contestant: 'ai-macro', why: 'ดอกเบี้ยยังสูง' }],
  }],
}

const quiet: ArenaEventsDTO = { can_announce: true, reveal_after: 5, events: [], waiting: [], week: null }
const eventful: ArenaEventsDTO = {
  ...quiet,
  week: { first_day: '2027-02-01', last_day: '2027-02-05', lines: ['AI Value นำสัปดาห์นี้ +2.0%'] },
  waiting: [{ title: 'ข่าวที่เพิ่งประกาศ', made_at: '2027-02-02T05:00:00Z', too_late: false }],
  events: [{
    number: 1, round_number: 2, found_at: '2027-02-02T01:00:00Z', wide: false, missed: false,
    happenings: [{ kind: 'earnings', day: '2027-02-01', headline: 'TST ประกาศงบ', symbol: 'TST', name: 'Test Inc.', facts: { eps_usd: 1.1, eps_surprise_pct: 10 }, detail: '', link: null, after_pct: -4.2 }],
    answers: [
      { id: 'ai-value', name: 'AI Value', status: 'changed', why: 'กำไรดีแต่ราคาแพงแล้ว', fill_on: '2027-02-02', filled: true, worth_pts: 0.31,
        changes: [{ symbol: 'TST', name: 'Test Inc.', from_pct: 8, to_pct: 0, why: 'ขายทำกำไร', cites: [{ name: 'eps_surprise_pct', value: 10 }] }] },
      { id: 'ai-growth', name: 'AI Growth', status: 'kept', why: 'ยังโตดี', fill_on: null, filled: false, worth_pts: null, changes: [] },
      { id: 'monkey', name: 'monkey', status: 'quota', why: '', fill_on: null, filled: false, worth_pts: null, changes: [] },
    ],
  }],
}

const open = (arena: ArenaOverviewDTO) => {
  vi.mocked(api.getArena).mockResolvedValue(arena)
  return render(<MemoryRouter><Arena /></MemoryRouter>)
}

describe('Arena', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getArenaContestant).mockImplementation(async (id) => contestant(id))
    vi.mocked(api.getArenaTalk).mockResolvedValue(talk)
    vi.mocked(api.getArenaEvents).mockResolvedValue(quiet)
  })

  it('shows who did what about an event and how it turned out', async () => {
    vi.mocked(api.getArenaEvents).mockResolvedValue(eventful)
    open(withAi)
    const panel = await screen.findByRole('region', { name: 'เหตุการณ์ระหว่างเดือน' })
    await within(panel).findByRole('heading', { name: 'TST ประกาศงบ' })
    expect(panel).toHaveTextContent('ต่างจากคาด 10%')
    expect(panel).toHaveTextContent('5 วันทำการต่อมา TST −4.2%')
    const of = (name: string) => within(panel).getByText(name).closest('li')!
    expect(of('AI Value')).toHaveTextContent('ปรับพอร์ต · +0.31 จุด เทียบกับไม่ปรับ')
    expect(of('AI Value')).toHaveTextContent('ขาย TST 8.0% → 0.0%')
    expect(of('AI Growth')).toHaveTextContent('ถือต่อยังโตดี')
    expect(of('🐒 ลิงปาเป้า')).toHaveTextContent('ใช้สิทธิ์ปรับครบแล้ว')
    expect(panel).toHaveTextContent('AI Value นำสัปดาห์นี้ +2.0%')
    expect(panel).toHaveTextContent('ข่าวที่เพิ่งประกาศ รอผู้แข่งตอบ')
  })

  it('announces news and says why it was refused', async () => {
    vi.mocked(api.announceArenaNews).mockRejectedValueOnce(new ApiError(409, 'ประกาศเรื่องนี้ไปแล้ว'))
    open(withAi)
    const panel = await screen.findByRole('region', { name: 'เหตุการณ์ระหว่างเดือน' })
    await userEvent.click(await within(panel).findByText('ประกาศข่าวใหญ่ให้ผู้แข่ง'))
    await userEvent.type(within(panel).getByLabelText('หัวข้อข่าว'), 'ข่าวใหญ่ของโลก')
    await userEvent.click(within(panel).getByRole('button', { name: 'ประกาศข่าว' }))
    expect(await within(panel).findByRole('alert')).toHaveTextContent('ประกาศเรื่องนี้ไปแล้ว')
    vi.mocked(api.announceArenaNews).mockResolvedValue({ title: 'ข่าวใหญ่ของโลก', made_at: '2027-02-02T05:00:00Z' })
    await userEvent.click(within(panel).getByRole('button', { name: 'ประกาศข่าว' }))
    expect(await within(panel).findByRole('status')).toHaveTextContent('ประกาศแล้ว')
    expect(api.announceArenaNews).toHaveBeenLastCalledWith({ title: 'ข่าวใหญ่ของโลก', detail: '', link: '' })
    expect(api.getArenaEvents).toHaveBeenCalledTimes(2)
  })

  it('shows what events and the debate brought an AI, and nothing of it for a formula', async () => {
    open({ ...withAi, standings: [row('ai-value', 5, { kind: 'ai', events_pts: 0.4, debate_pts: null }), row('formula-value', 3)] })
    expect(await screen.findByText(/ผลจากการปรับตามเหตุการณ์/)).toHaveTextContent('ปรับตามเหตุการณ์ +0.40 จุด · ผลจากการถก ยังไม่มี')
    await userEvent.click(screen.getByRole('button', { name: /สูตร Value/ }))
    await screen.findByRole('heading', { name: 'พอร์ตของ สูตร Value' })
    expect(screen.queryByText(/ผลจากการปรับตามเหตุการณ์/)).not.toBeInTheDocument()
  })

  it('plays the debate one speaker at a time and ends with the decision', async () => {
    open(withAi)
    await userEvent.click(await screen.findByRole('button', { name: 'ดูคืนถก' }))
    expect(api.getArenaTalk).toHaveBeenCalledWith(2)
    const debate = screen.getByRole('region', { name: 'คืนถก' })
    const now = () => debate.querySelector('[aria-live]')!
    expect(now()).toHaveTextContent('AI Value · TST · ไม่น่าถือ')
    expect(now()).toHaveTextContent('หนี้สุทธิต่อ EBITDA 7.2')
    await userEvent.click(within(debate).getByRole('button', { name: 'ถัดไป' }))
    expect(now()).toHaveTextContent('ปรับพอร์ตหลังถก: TST 8% → 0%')
    expect(now()).toHaveTextContent('TST เปลี่ยนเพราะ AI Macro: ดอกเบี้ยยังสูง')
    expect(within(debate).getByRole('button', { name: 'ถัดไป' })).toBeDisabled()
    expect(debate).toHaveTextContent('20% ก่อนถก และ 26% หลังถก')
  })

  it('warns only when the AI portfolios are too alike', async () => {
    const { unmount } = open(withAi)
    expect(await screen.findByText(/20% ก่อนถก/)).not.toHaveTextContent('คล้ายกันเกินไป')
    unmount()
    vi.mocked(api.getArenaTalk).mockResolvedValue({ ...talk, too_alike: true })
    open(withAi)
    expect(await screen.findByText(/20% ก่อนถก/)).toHaveTextContent('คล้ายกันเกินไป')
  })

  it('has no debate in a season without AI', async () => {
    open(playing)
    await screen.findByRole('table', { name: 'อันดับผู้แข่งและตัวเทียบ' })
    expect(api.getArenaTalk).not.toHaveBeenCalled()
  })

  it('sends one guess for the round on screen and keeps score against the monkey', async () => {
    vi.mocked(api.guessArenaRound).mockRejectedValueOnce(new ApiError(409, 'รอบนี้ปิดรับคำทายแล้ว'))
    open(withAi)
    const card = await screen.findByRole('region', { name: 'ทายผล' })
    expect(card).toHaveTextContent('คุณแชมป์ถูก 0 · คนแพ้ลิงถูก 0 จาก 1 รอบ')
    expect(card).toHaveTextContent('ลิงแชมป์ถูก 1 · คนแพ้ลิงถูก 1 จาก 1 รอบ')
    const send = within(card).getByRole('button', { name: 'ส่งคำทาย' })
    expect(send).toBeDisabled()
    await userEvent.selectOptions(within(card).getByLabelText('แชมป์รอบที่ 3'), 'ai-value')
    await userEvent.selectOptions(within(card).getByLabelText('ใครจะแพ้ลิง'), 'ไม่มีใครแพ้ลิง')
    await userEvent.click(send)
    expect(await within(card).findByText('รอบนี้ปิดรับคำทายแล้ว')).toBeInTheDocument()
    expect(api.guessArenaRound).toHaveBeenCalledWith({ round_number: 3, champion: 'ai-value', below_monkey: null })
    expect(screen.getByText(/คู่ปรับ/).closest('p')).toHaveTextContent('AI Value ชนะ 1 แพ้ 0 ต่อ สูตร Value')
  })

  it('marks an AI behind the monkey like anyone else', async () => {
    open({ ...playing, standings: [row('monkey', 5, { kind: 'monkey' }), row('ai-value', 3, { kind: 'ai', behind_monkey: true })] })
    expect(await screen.findByText('แพ้ลิงอยู่')).toBeInTheDocument()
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

  it('says that the first check is still to come and passes on its last problem', async () => {
    open({ ...playing, season: { ...season, last_run_at: null, last_error: 'ดึงราคาไม่สำเร็จ' } })
    expect(await screen.findByText(/ยังไม่ได้ตรวจสนามครั้งแรก/)).toBeInTheDocument()
    expect(screen.getByText('ดึงราคาไม่สำเร็จ')).toBeInTheDocument()
  })

  it('keeps the plain view and says why where 3D cannot be drawn', async () => {
    open(playing)
    await userEvent.click(await screen.findByRole('button', { name: 'มุมมองเมือง 3D' }))
    expect(screen.getByText(/เปิดภาพ 3D ไม่ได้/)).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'เมืองสนามแข่ง' })).not.toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'อันดับผู้แข่งและตัวเทียบ' })).toBeInTheDocument()
  })

  it('warns when the server has stopped looking', async () => {
    const hoursAgo = (hours: number) => new Date(Date.now() - hours * 3_600_000).toISOString()
    open({ ...playing, season: { ...season, last_run_at: hoursAgo(5) } })
    expect(await screen.findByText(/ระบบไม่ได้ตรวจสนามตั้งแต่/)).toBeInTheDocument()
    vi.mocked(api.getArena).mockResolvedValue({ ...playing, season: { ...season, last_run_at: hoursAgo(1) } })
    await userEvent.click(screen.getByRole('button', { name: 'โหลดใหม่' }))
    await waitFor(() => expect(screen.queryByText(/ระบบไม่ได้ตรวจสนามตั้งแต่/)).not.toBeInTheDocument())
  })

  it('shows what was chosen before the first day is over', async () => {
    vi.mocked(api.getArenaContestant).mockResolvedValue({
      ...contestant('monkey'), holdings: [], trades: [],
      ordered: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', weight_pct: 8.3, reason: 'ชื่อย่อดูน่าเคี้ยว', cites: [] }],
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
