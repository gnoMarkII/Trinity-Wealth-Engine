import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api/client'
import type { ArenaCalendarDTO, ArenaContestantDTO, ArenaEventsDTO, ArenaOverviewDTO, ArenaReviewDTO, ArenaSeasonDTO, ArenaStandingDTO, ArenaTalkDTO } from '../api/types'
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
      getArenaEvents: vi.fn(), getArenaReview: vi.fn(), getArenaCalendar: vi.fn(), runArena: vi.fn(), seeToArenaData: vi.fn(),
      announceArenaNews: vi.fn(),
    },
  }
})

const season: ArenaSeasonDTO = {
  id: 1, status: 'active', practice: false, start_cash: 100_000, round_count: 6, rounds_finished: 1, rounds_to_rank: 3,
  too_early: true, random_books: 1000, picks: 12, per_sector: 3, buy_quality: 70, buy_value: 50, buy_dividend_years: 5, keep_quality: 60, keep_value: 30, cost_pct: 0.1, min_picks: 10, max_picks: 15, shortlist: 15, max_borrowed: 3, max_weight_pct: 10, max_sector_pct: 30, unusual_move: 3, market_move_pct: 3, vix_level: 30, stock_answers: 10, stock_turnover_pct: 25, wide_answers: 4, wide_turnover_pct: 25, reveal_after: 5, medal_answer_pts: 0.2, medal_hold_pts: 1, medal_month_pts: 3, half_at_pct: 15, cash_at_pct: 25,
  created_at: '2027-01-02T03:00:00Z', last_run_at: '2027-02-03T01:00:00Z', last_error: null,
  booked_to: '2027-02-02', next_round_on: '2027-03-01',
}

const row = (id: string, gain: number, changes: Partial<ArenaStandingDTO> = {}): ArenaStandingDTO => ({
  id, name: id, kind: 'formula', place: 1, value: 100_000 + gain * 1000, gain_pct: gain, excess_pct: gain - 2,
  round_gain_pct: 1, worst_fall_pct: -3, beats_random_pct: 62, costs: 120, cash_pct: 1, rounds_won: 0, behind_monkey: false,
  ...changes,
})

const empty: ArenaOverviewDTO = {
  weather: { storm: false, headline: null }, enabled: true, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04', press_before: '2026-12-28T19:00:00+07:00' },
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
    row('formula-ours', 3, { place: 2, behind_monkey: true }),
    row('spy', 2, { kind: 'benchmark', place: null, excess_pct: null, behind_monkey: true }),
  ],
  chart: {
    days: ['2026-12-31', '2027-01-04', '2027-02-02'],
    lines: { monkey: [0, 1, 5], 'formula-ours': [0, 2, 3], spy: [0, 1, 2] },
    random: { low: [0, -1, -2], middle: [0, 0, 1], high: [0, 2, 6] },
  },
}

const contestant = (id: string): ArenaContestantDTO => ({
  id, name: id, kind: 'monkey', value: 105_000, cash: 500, dividends: 40, costs: 120, stop_level_pct: null, stop_sold_all: false,
  holdings: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', shares: 10, price: 50, value: 500, weight_pct: 8.3, missing_sessions: 0, reason: 'กล้วยหล่นทับชื่อนี้พอดี', cites: [] }],
  ordered: [],
  trades: [{ symbol: 'TST', name: 'Test Inc.', sector: 'Energy', day: '2027-01-04', side: 'buy', why: 'rebalance', note: '', shares: 10, price: 49, cost: 0.5 }],
})

const withAi: ArenaOverviewDTO = {
  ...playing,
  players: [{ id: 'ai-value', name: 'AI Value', kind: 'ai' }, { id: 'monkey', name: 'monkey', kind: 'monkey' }],
  rivals: [{ ai: 'ai-value', formula: 'formula-ours', won: 1, lost: 0, drawn: 0 }],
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
    replies: [{ symbol: 'TST', contestant: 'ai-macro', convinced: true, text: 'จริง หนี้สูงกว่าที่คิด', cites: [] }],
  }],
}

const quiet: ArenaEventsDTO = { can_announce: true, reveal_after: 5, events: [], waiting: [], week: null }
const eventful: ArenaEventsDTO = {
  ...quiet,
  week: { first_day: '2027-02-01', last_day: '2027-02-05', lines: ['AI Value นำสัปดาห์นี้ +2.0%'] },
  waiting: [{ title: 'ข่าวที่เพิ่งประกาศ', made_at: '2027-02-02T05:00:00Z', too_late: false }],
  events: [{
    number: 1, round_number: 2, found_at: '2027-02-02T01:00:00Z', wide: false, missed: false, lacking: [], data_pending: false,
    happenings: [{ kind: 'earnings', day: '2027-02-01', headline: 'TST ประกาศงบ', symbol: 'TST', name: 'Test Inc.', facts: { eps_usd: 1.1, eps_surprise_pct: 10 }, detail: '', link: null, after_pct: -4.2 }],
    answers: [
      { id: 'ai-value', name: 'AI Value', status: 'changed', why: 'กำไรดีแต่ราคาแพงแล้ว', fill_on: '2027-02-02', filled: true, worth_pts: 0.31,
        changes: [{ symbol: 'TST', name: 'Test Inc.', from_pct: 8, to_pct: 0, why: 'ขายทำกำไร', cites: [{ name: 'eps_surprise_pct', value: 10 }] }] },
      { id: 'ai-growth', name: 'AI Growth', status: 'kept', why: 'ยังโตดี', fill_on: null, filled: false, worth_pts: null, changes: [] },
      { id: 'monkey', name: 'monkey', status: 'quota', why: '', fill_on: null, filled: false, worth_pts: null, changes: [] },
    ],
  }],
}

const february: ArenaCalendarDTO = {
  month: '2027-02', today: '2027-02-03', round_number: 2, is_plan: false, champion: null,
  days: Array.from({ length: 28 }, (_, i) => ({
    day: `2027-02-${String(i + 1).padStart(2, '0')}`, market_open: i % 7 < 5, starts_round: i === 0, ends_round: i === 25, keep_on: i >= 26, events: i === 2 ? 1 : 0,
  })),
}
const nothing: ArenaReviewDTO = { rounds: [], season: null, replay: { books: [], events: [] }, hall: [] }
const origin = { sectors: 1.5, stocks: -0.25, other: 0.1 }
const reviewed: ArenaReviewDTO = {
  ...nothing,
  rounds: [
    {
      number: 2, month: '2027-02', first_day: '2027-02-01', last_day: '2027-02-26', champion: 'ai-value', index_gain_pct: 1, beat_index: 1,
      results: [{ id: 'ai-value', place: 1, gain_pct: 3, excess_pct: 2, origin }, { id: 'monkey', place: 2, gain_pct: 0.5, excess_pct: -0.5, origin: null }],
      decisions: [
        { helped: true, month: '2027-02', kind: 'pick', contestant: 'ai-value', points: 1.2, symbol: 'TST', why: 'กำไรโต', about: null },
        { helped: false, month: '2027-02', kind: 'answer', contestant: 'monkey', points: -0.4, symbol: null, why: '', about: 'TST ประกาศงบ' },
      ],
      medals: [{ kind: 'steady', contestant: 'ai-value', points: 1.4, cases: 2, about: null }],
      favourites: [{ id: 'ai-value', symbol: 'TST', excess_pct: 4 }],
    },
    { number: 1, month: '2027-01', first_day: '2027-01-04', last_day: '2027-01-29', champion: null, index_gain_pct: 0, beat_index: 0, results: [], decisions: [], medals: [], favourites: [] },
  ],
  season: {
    champion: null, decisions: [{ helped: true, month: '2027-01', kind: 'pick', contestant: 'monkey', points: 7.2, symbol: 'TST', why: '', about: null }],
    rows: [{ id: 'ai-value', excess_pct: 2.5, beta: 0.8, market_pts: -0.3, origin, medals: { steady: 2 } }],
    screens: { ready: false, rounds_needed: 6, rows: [] },
  },
  hall: [{ season_id: 1, status: 'finished', first_month: '2026-07', last_month: '2026-12', champion: 'monkey', excess_pct: 3.2, rounds: [{ month: '2026-07', champion: 'monkey' }, { month: '2026-08', champion: null }], decisions: [] }],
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
    vi.mocked(api.getArenaCalendar).mockResolvedValue(february)
    vi.mocked(api.getArenaReview).mockResolvedValue(nothing)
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

  it('sums up a round, the season and the seasons before', async () => {
    vi.mocked(api.getArenaReview).mockResolvedValue(reviewed)
    open(withAi)
    const panel = await screen.findByRole('region', { name: 'สรุปผล' })
    const round = await within(panel).findByRole('region', { name: 'สรุปรอบ ก.พ. 2027' })
    expect(round).toHaveTextContent('🏆 AI Value ชนะรอบ ก.พ. 2027 +3.0%')
    expect(round).toHaveTextContent('👍 AI Value ถือ TST +1.2 จุด“กำไรโต”')
    expect(round).toHaveTextContent('👎 🐒 ลิงปาเป้า ปรับพอร์ตหลัง TST ประกาศงบ −0.4 จุด')
    expect(round).toHaveTextContent('เฉลี่ยอย่างน้อย 1 จุดใน 5 วันทำการ')
    expect(within(round).getAllByRole('link', { name: 'TST' })[0]).toHaveAttribute('href', '/equity/TST')
    expect(within(round).getByRole('row', { name: /AI Value/ })).toHaveTextContent('AI Value+2.0+1.5−0.3+0.1')
    await userEvent.click(within(panel).getByRole('button', { name: 'ม.ค.' }))
    expect(panel).toHaveTextContent('รอบ ม.ค. 2027 มีผู้ชนะร่วมกัน')
    await userEvent.click(within(panel).getByRole('button', { name: 'ทั้งฤดูกาล' }))
    const whole = within(panel).getByRole('region', { name: 'สรุปทั้งฤดูกาล' })
    expect(whole).toHaveTextContent('ยังไม่จบฤดูกาล')
    expect(whole).toHaveTextContent('ถือ TST รอบ ม.ค. +7.2 จุด')
    expect(whole).toHaveTextContent('0.80−0.3')
    expect(whole).toHaveTextContent('ดูได้เมื่อครบ 6 รอบ')
    expect(within(panel).getByRole('region', { name: 'หอเกียรติยศ' })).toHaveTextContent('ก.ค. ลิงปาเป้า · ส.ค. ชนะร่วมกัน'.replace('ลิง', '🐒 ลิง'))
  })

  it('says when the summary could not be read and tries again', async () => {
    vi.mocked(api.getArenaReview).mockRejectedValueOnce(new Error('offline'))
    open(withAi)
    const panel = await screen.findByRole('region', { name: 'สรุปผล' })
    expect(await within(panel).findByRole('alert')).toHaveTextContent('โหลดสรุปไม่สำเร็จ')
    vi.mocked(api.getArenaReview).mockResolvedValue(reviewed)
    await userEvent.click(within(panel).getByRole('button', { name: 'ลองใหม่' }))
    expect(await screen.findByRole('region', { name: 'สรุปรอบ ก.พ. 2027' })).toBeInTheDocument()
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
    open({ ...withAi, standings: [row('ai-value', 5, { kind: 'ai', events_pts: 0.4, debate_pts: null }), row('formula-ours', 3)] })
    expect(await screen.findByText(/ผลจากการปรับตามเหตุการณ์/)).toHaveTextContent('ปรับตามเหตุการณ์ +0.40 จุด · ผลจากการถก ยังไม่มี')
    await userEvent.click(screen.getByRole('button', { name: /สูตรของเรา/ }))
    await screen.findByRole('heading', { name: 'พอร์ตของ สูตรของเรา' })
    expect(screen.queryByText(/ผลจากการปรับตามเหตุการณ์/)).not.toBeInTheDocument()
  })

  it('says which new data an event was answered without', async () => {
    const lacking = [{ what: 'stocks' as const, state: 'missing' as const, on: null, have: 0, of: 1, names: ['TST'], thin: [] }]
    vi.mocked(api.getArenaEvents).mockResolvedValue({ ...eventful, events: [{ ...eventful.events[0]!, lacking }] })
    const { unmount } = open(withAi)
    expect(await screen.findByText(/AI จึงตอบด้วยข้อมูลเท่าที่มี/)).toHaveTextContent('ข้อมูลหุ้นรายตัว ไม่มี (0 จาก 1 · ไม่มี TST)')
    unmount()
    vi.mocked(api.getArenaEvents).mockResolvedValue({ ...eventful, events: [{ ...eventful.events[0]!, lacking, data_pending: true, answers: [] }] })
    open(withAi)
    expect(await screen.findByText(/กำลังลองดึงใหม่/)).toBeInTheDocument()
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
    expect(now()).toHaveTextContent('ตอบ AI Macro: จริง หนี้สูงกว่าที่คิด')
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
    expect(screen.getByText(/คู่ปรับ/).closest('p')).toHaveTextContent('AI Value ชนะ 1 แพ้ 0 ต่อ สูตรของเรา')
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
      expect.stringContaining('ลิงปาเป้า'), expect.stringContaining('สูตรของเรา'), expect.stringContaining('SPY'),
    ])
    expect(within(rows[1]!).getByText('แพ้ลิงอยู่')).toBeInTheDocument()
    expect(within(rows[2]!).queryByText('แพ้ลิงอยู่')).not.toBeInTheDocument()
    expect(within(rows[1]!).getByText('+1.0 จุด')).toBeInTheDocument()
    expect(screen.getByText(/ต้องครบ 3 รอบก่อน/)).toBeInTheDocument()
    expect(screen.getByText(/เงินจำลองทั้งหมด/)).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /ลิงปาเป้า \+5\.0%.*SPY \+2\.0%/ })).toBeInTheDocument()
    expect(screen.getByText(/แชมป์ประจำรอบ/).closest('p')).toHaveTextContent('ม.ค. 🐒 ลิงปาเป้า')
  })

  it('says what the house formula looks for and what its result cannot tell', async () => {
    vi.mocked(api.getArenaContestant).mockImplementation(async (id) => ({ ...contestant(id), kind: id === 'monkey' ? 'monkey' : 'formula',
      trades: [{ ...contestant(id).trades[0]!, side: 'sell', note: id === 'monkey' ? '' : 'ปันผลหยุดโต' }] }))
    open(playing)
    expect(await screen.findByText(/Quality ตั้งแต่ 70 กับ Value ตั้งแต่ 50/)).toHaveTextContent('Quality ต่ำกว่า 60 Value ต่ำกว่า 30')
    expect(screen.queryByText(/ใช้เฉพาะหลักคัดหุ้นรายตัว/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /สูตรของเรา/ }))
    expect(await screen.findByText(/ใช้เฉพาะหลักคัดหุ้นรายตัว/)).toBeInTheDocument()
    expect(screen.getByText('ปันผลหยุดโต')).toBeInTheDocument()
  })

  it('shows the leader first and another portfolio when chosen', async () => {
    open(playing)
    expect(await screen.findByText('กล้วยหล่นทับชื่อนี้พอดี')).toBeInTheDocument()
    expect(api.getArenaContestant).toHaveBeenLastCalledWith('monkey')
    await userEvent.click(screen.getByRole('button', { name: /สูตรของเรา/ }))
    expect(await screen.findByRole('heading', { name: 'พอร์ตของ สูตรของเรา' })).toBeInTheDocument()
    expect(api.getArenaContestant).toHaveBeenLastCalledWith('formula-ours')
    expect(await screen.findByRole('link', { name: 'TST' })).toHaveAttribute('href', '/equity/TST')
  })

  it('says what to do now: nothing, wait, or open the round at once', async () => {
    vi.mocked(api.runArena).mockResolvedValue(undefined)
    open(playing)
    expect(await screen.findByText(/ตอนนี้ไม่ต้องกดอะไร รอบถัดไปเริ่ม 1 มี.ค. 2027/)).toBeInTheDocument()
    vi.mocked(api.getArena).mockResolvedValue({ ...playing, season: { ...season, opening_for: '2027-03-02' } })
    await userEvent.click(screen.getByRole('button', { name: 'โหลดใหม่' }))
    const todo = await screen.findByRole('region', { name: 'ต้องทำอะไรตอนนี้' })
    expect(todo).toHaveTextContent('กำลังเตรียมรอบที่ 3')
    expect(todo).toHaveTextContent('2 มี.ค. 2027')
    await userEvent.click(within(todo).getByRole('button', { name: 'เปิดรอบนี้เลย' }))
    expect(api.runArena).toHaveBeenCalledOnce()
    expect(await screen.findByText(/สั่งแล้ว/)).toBeInTheDocument()
  })

  it('waits for the user when data is lacking, who fetches it again or goes on', async () => {
    vi.mocked(api.seeToArenaData).mockResolvedValue(undefined)
    const item = { on: null, have: null, of: null, names: [], thin: [] }
    const readiness: NonNullable<ArenaOverviewDTO['readiness']> = {
      step: 'stocks', checked_at: '2027-03-02T03:00:00Z', waiting: true, waits_until: '2027-03-02T18:00:00+07:00', can_go_on: true, asked: false,
      items: [
        { ...item, what: 'economy', state: 'ready', on: '2027-03-02' },
        { ...item, what: 'numbers', state: 'partial', have: 16, of: 17, names: ['cpi_yoy_pct'] },
        { ...item, what: 'stocks', state: 'partial', have: 47, of: 48, names: ['TST'], thin: ['ABC'] },
      ],
    }
    const held = { ...playing, readiness, season: { ...season, opening_for: '2027-03-02' } }
    open(held)
    const panel = await screen.findByRole('region', { name: 'ความพร้อมของข้อมูล' })
    expect(screen.getByRole('heading', { name: 'รอบที่ 3 รอคุณดูข้อมูล' })).toBeInTheDocument()
    expect(panel).toHaveTextContent('16 จาก 17 · ไม่มี เงินเฟ้อ CPI')
    expect(panel).toHaveTextContent('47 จาก 48 · ไม่มี TST · ข้อมูลบาง ABC')
    expect(within(panel).queryByRole('button', { name: 'ดึงรายงานเศรษฐกิจใหม่' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'เปิดรอบนี้เลย' })).not.toBeInTheDocument()

    vi.mocked(api.seeToArenaData).mockRejectedValueOnce(new ApiError(409, 'รอบนี้ไม่ได้รอแล้ว'))
    await userEvent.click(within(panel).getByRole('button', { name: 'ใช้เท่าที่มี ไปต่อเลย' }))
    expect(api.seeToArenaData).toHaveBeenLastCalledWith({ step: 'stocks', fetch_again: null })
    expect(await within(panel).findByRole('alert')).toHaveTextContent('รอบนี้ไม่ได้รอแล้ว')

    vi.mocked(api.getArena).mockResolvedValue({ ...held, readiness: { ...readiness, asked: true } })
    await userEvent.click(within(panel).getByRole('button', { name: 'ดึงข้อมูลหุ้นรายตัวใหม่' }))
    expect(api.seeToArenaData).toHaveBeenLastCalledWith({ step: 'stocks', fetch_again: 'stocks' })
    expect(await within(panel).findByText(/รับคำสั่งแล้ว/)).toBeInTheDocument()
    expect(within(panel).queryByRole('button')).not.toBeInTheDocument()
  })

  it('shows the month with what each day is for and goes to the next', async () => {
    open(playing)
    const calendar = await screen.findByRole('region', { name: 'ปฏิทิน' })
    expect(calendar).toHaveTextContent('รอบที่ 2: 1 ก.พ. 2027 ถึง 26 ก.พ. 2027')
    expect(within(calendar).getByText('เริ่มรอบ ใช้ราคาเปิดวันนี้')).toBeInTheDocument()
    expect(within(calendar).getAllByText('เปิดแอปไว้ · ตลาดหุ้นสหรัฐปิด')).toHaveLength(2)
    expect(calendar.querySelector('[aria-current="date"]')).toHaveTextContent('เหตุการณ์ 1 เรื่อง')
    await userEvent.click(within(calendar).getByRole('button', { name: 'เดือนถัดไป' }))
    expect(api.getArenaCalendar).toHaveBeenLastCalledWith('2027-03')
  })

  it('offers to read the calendar again', async () => {
    vi.mocked(api.getArenaCalendar).mockRejectedValueOnce(new Error('down'))
    open(playing)
    await screen.findByText('โหลดปฏิทินไม่สำเร็จ')
    await userEvent.click(screen.getByRole('button', { name: 'ลองใหม่' }))
    expect(await screen.findByRole('region', { name: 'ปฏิทิน' })).toBeInTheDocument()
  })

  it('starts a season only after it is confirmed', async () => {
    vi.mocked(api.startArenaSeason).mockResolvedValue({ season_id: 1, practice: false, first_month: '2027-01' })
    open(empty)
    await userEvent.click(await screen.findByRole('button', { name: 'เริ่มฤดูกาลจริง' }))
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
    await userEvent.click(await screen.findByRole('button', { name: 'เริ่มรอบซ้อม' }))
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'เริ่ม' }))
    expect(await screen.findByText('มีฤดูกาลที่กำลังแข่งอยู่แล้ว')).toBeInTheDocument()
  })

  it('offers no start while switched off', async () => {
    open({ ...empty, enabled: false })
    expect(await screen.findByText('สนามถูกปิดไว้')).toBeInTheDocument()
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
