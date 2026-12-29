import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from '../api/client'
import type { ArenaHistoryDTO, ArenaPastEventDTO, ArenaStockTrailDTO, ArenaTrailDTO } from '../api/types'
import ArenaHistory from './ArenaHistory'

vi.mock('../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api/client')>()
  return { ...actual, api: { ...actual.api, getArenaHistory: vi.fn(), getArenaTrail: vi.fn(), getArenaStockTrail: vi.fn() } }
})

const value = { id: 'ai-value', name: 'AI Value', kind: 'ai' as const }
const ours = { id: 'formula-ours', name: 'สูตรของเรา', kind: 'formula' as const }
const monkey = { id: 'monkey', name: 'ลิง', kind: 'monkey' as const }
const past = (number: number, month: string) => ({ number, month, fill_on: `${month}-04` })
const history: ArenaHistoryDTO = {
  seasons: [
    { id: 3, status: 'active', practice: false, first_month: '2027-07', ai_model: 'm', rounds: [], contestants: [value] },
    { id: 2, status: 'active', practice: false, first_month: '2027-01', ai_model: 'm', rounds: [past(1, '2027-01'), past(2, '2027-02')], contestants: [value, ours, monkey] },
    { id: 1, status: 'stopped', practice: true, first_month: '2026-12', ai_model: 'm', rounds: [past(1, '2026-12')], contestants: [value] },
  ],
}

const aaa = { symbol: 'AAA', name: 'Test A', sector: 'Technology' }
const bbb = { symbol: 'BBB', name: 'Test B', sector: 'Energy' }
const note = { ...aaa, good: 'กำไรโต', bad: 'ราคาแพง', news: 'กำลังซื้อคู่แข่ง', view: 'want' as const, listed: true, opened: ['valuation'], moat: { size: 'narrow' as const, sources: ['brand' as const, 'cost' as const], why: 'ร้านค้าติดยี่ห้อ', cites: [{ name: 'roe_5y_pct', value: 21 }, { name: 'segment_pct.Test shops', value: 70 }] } }
const order = { ...aaa, weight_pct: 8, reason: 'ถูกกว่ามูลค่า', cites: [{ name: 'pe', value: 12 }] }
const trail: ArenaTrailDTO = {
  season_id: 2, contestant: value, number: 2, month: '2027-02', submitted_at: '2027-02-01T05:00:00Z', fill_on: '2027-02-01', lacking: [{ what: 'calendar', state: 'missing', on: null, have: 0, of: null, names: [], thin: [] }], list_as_of: '2027-02-01',
  reveal_after: 5, status: 'debated', seed: null, held: [{ ...bbb, weight_pct: 9, bought_because: 'ปันผลมั่นคง', decided_on: '2027-01-04', change_since_pct: -3.5 }],
  economy: { numbers: [{ name: 'vix', value: 17.4, day: '2027-01-29' }], report_on: '2027-01-31', regimes: [{ name: 'Reflation', pct: 50 }], risks: [], sectors_on: null, sectors: [], ahead: [] },
  proposed: [aaa, bbb], listed: [aaa],
  notes: [note, { ...bbb, good: 'ปันผลดี', bad: 'หนี้สูง', view: 'reject', listed: false, opened: [] }],
  draft: { favourite: 'AAA', tease: '', picks: [order] },
  debate: {
    said: [{ contestant: 'ai-value', symbol: 'AAA', stance: 'for', text: 'ยังถูก', cites: [] }],
    heard: [{ contestant: 'ai-macro', symbol: 'BBB', stance: 'against', text: 'น้ำมันลง', cites: [] }],
    moves: [{ symbol: 'BBB', from_pct: 8, to_pct: 0 }], because: [{ symbol: 'BBB', contestant: 'ai-macro', why: 'เชื่อเรื่องน้ำมัน' }],
    replies: [{ symbol: 'AAA', contestant: 'ai-macro', convinced: false, text: 'หนี้ลดลงแล้ว', cites: [] }],
  },
  picks: [order], formula: null, events: [], trades: [],
  result: { finished: false, gain_pct: 1.5, spy_gain_pct: 0.5, events_pts: null, debate_pts: 0.25 },
  rejected: [{ step: 'draft', attempt: 1, gave_up: false, answered_at: '2027-02-01T04:00:00Z', problems: ['AAA: no reason'], lines: ['AAA 8%:'] }],
}

const seen = { full: true, as_of: '2027-01-29', industry: 'Test Makers', business: 'Sells test goods.', revenue_year: '2026-12-31', revenue_parts: [{ name: 'segment_pct.Test shops', value: 70, note: null }, { name: 'segment_pct.other or not split', value: 30, note: null }, { name: 'place_pct.United States', value: 100, note: null }], values: [{ name: 'pe', value: 12, note: null }, { name: 'roic_pct', value: null, note: 'ไม่มีข้อมูล' }], warnings: ['หนี้สูง'], topics: [], next_earnings: '2027-02-18', headlines: [{ day: '2027-01-28', title: 'Test Inc. buys a rival' }] }
const quiet = { held_pct: null, data: null, proposed: false, listed: false, note: null, draft: null, comments: [], move: null, because: [], replies: [], pick: null, formula: null, events: [], trades: [] }
const story: ArenaStockTrailDTO = {
  ...aaa, season_id: 2, contestant: value, reveal_after: 5,
  rounds: [
    { ...quiet, number: 1, month: '2027-01', fill_on: '2027-01-04', status: 'debated', data: { ...seen, full: false } },
    { ...quiet, number: 2, month: '2027-02', fill_on: '2027-02-01', status: 'debated', data: seen, proposed: true, listed: true, note, draft: order, pick: order },
  ],
}

const show = (address = '/arena/history') => render(<MemoryRouter initialEntries={[address]}><ArenaHistory /></MemoryRouter>)

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(api.getArenaHistory).mockResolvedValue(history)
  vi.mocked(api.getArenaTrail).mockResolvedValue(trail)
  vi.mocked(api.getArenaStockTrail).mockResolvedValue(story)
})

describe('ArenaHistory', () => {
  it('starts with the latest round there is and tells it in order', async () => {
    show()
    await screen.findByText('พอร์ตจริง')
    expect(api.getArenaTrail).toHaveBeenCalledWith(2, 2, 'ai-value')
    expect(screen.getAllByRole('heading', { level: 3 }).map((h) => h.textContent)).toEqual([
      'สิ่งที่เห็นตอนนั้น', 'หุ้นที่สนใจ', 'ชั่งข้อดีข้อเสีย', 'ร่างพอร์ตก่อนถก', 'คืนถก', 'พอร์ตจริง', 'ระหว่างเดือน', 'ผลถึงตอนนี้',
    ])
    expect(screen.getByText(/เปลี่ยนเพราะความเห็นของ/)).toHaveTextContent('AI Macro: เชื่อเรื่องน้ำมัน')
    expect(screen.getByText('เหตุผลเดิม: ปันผลมั่นคง').closest('li')).toHaveTextContent('BBB 9.0% เลือกเมื่อ 4 ม.ค. 2027 · ตั้งแต่นั้น −3.5%')
    expect(screen.getByText(/กำลังซื้อคู่แข่ง/)).toHaveTextContent('ข่าวและงบที่จะออก กำลังซื้อคู่แข่ง')
    expect(screen.getByText(/ตอบข้อค้านของ/)).toHaveTextContent('AAA ตอบข้อค้านของ AI Macro ยังถือตามเดิมหนี้ลดลงแล้ว')
    expect(screen.getByText('คำตอบที่ถูกตีกลับ (1)')).toBeInTheDocument()
    expect(screen.getByText('AAA ไม่ได้ให้เหตุผล')).toBeInTheDocument()
    expect(screen.getByText('+1.5%')).toBeInTheDocument()
  })

  it('tells what the AI thinks protects a business, and what it was told about it', async () => {
    const page = show()
    expect(await screen.findByText(/Moat \(ความเห็นของ AI\)/)).toHaveTextContent('แคบ จากแบรนด์, ต้นทุนต่ำกว่า')
    expect(screen.getByText(/ROE เฉลี่ย 5 ปี 21%/)).toHaveTextContent('ธุรกิจ Test shops 70% ของรายได้')
    page.unmount()
    show('/arena/history?stock=AAA')
    expect((await screen.findAllByText('ธุรกิจ: Test Makers')).length).toBeGreaterThan(0)
    expect(screen.getAllByText('Sells test goods.').length).toBeGreaterThan(0)
    expect(screen.getAllByText('รายได้มาจากไหน ปีบัญชีถึง 31 ธ.ค. 2026').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Test shops 70.0%').length).toBeGreaterThan(0)
    expect(screen.queryByText('แบ่งตามสินค้า')).not.toBeInTheDocument()
  })

  it('shows why a stock was turned down', async () => {
    show()
    await userEvent.click(await screen.findByRole('button', { name: 'ไม่เอา (1)' }))
    expect(screen.getByText('หนี้สูง')).toBeInTheDocument()
    expect(screen.queryByText('ราคาแพง')).not.toBeInTheDocument()
  })

  it('follows one stock through the rounds and comes back to the same round', async () => {
    show('/arena/history?season=2&round=1&who=ai-value')
    await userEvent.click((await screen.findAllByRole('button', { name: 'AAA' }))[0]!)
    const told = await screen.findByRole('region', { name: 'เรื่องของ AAA' })
    expect(api.getArenaStockTrail).toHaveBeenCalledWith(2, 'ai-value', 'AAA')
    expect(await within(told).findByText('รอบ ม.ค. 2027 · ไม่ได้เลือก')).toBeInTheDocument()
    expect(within(told).getByText('รอบ ก.พ. 2027 · เลือกเข้าพอร์ต 8.0%')).toBeInTheDocument()
    expect(within(told).getAllByText('ROIC: ไม่มีข้อมูล')).toHaveLength(2)
    await userEvent.click(screen.getByRole('button', { name: 'กลับไปดูทั้งรอบ' }))
    await screen.findByText('พอร์ตจริง')
    expect(api.getArenaTrail).toHaveBeenLastCalledWith(2, 1, 'ai-value')
  })

  it('goes to an older season and to another contestant', async () => {
    show()
    await screen.findByText('พอร์ตจริง')
    await userEvent.click(screen.getByRole('button', { name: 'สูตรของเรา' }))
    await waitFor(() => expect(api.getArenaTrail).toHaveBeenLastCalledWith(2, 2, 'formula-ours'))
    await userEvent.selectOptions(screen.getByLabelText('ฤดูกาล'), '1')
    await waitFor(() => expect(api.getArenaTrail).toHaveBeenLastCalledWith(1, 1, 'ai-value'))
  })

  it('shows the bars of the formula, and only the draw of the monkey', async () => {
    vi.mocked(api.getArenaTrail).mockResolvedValue({
      ...trail, contestant: ours, status: 'chosen', economy: null, proposed: [], listed: [], notes: [], draft: null, debate: null, rejected: [],
      formula: { looked_at: 1, stocks: [{ ...bbb, outcome: 'sector_full', checks: [{ name: 'quality', passed: true, value: 90, limit: 70 }], marks: [], why_sold: '' }] },
    })
    const page = show('/arena/history?who=formula-ours')
    expect(await screen.findByText('ผ่านเกณฑ์แต่ไม่ได้ซื้อ (1)')).toBeInTheDocument()
    expect(screen.getByText(/Quality 90/)).toBeInTheDocument()
    expect(screen.queryByText('คืนถก')).not.toBeInTheDocument()
    page.unmount()
    vi.mocked(api.getArenaTrail).mockResolvedValue({ ...trail, contestant: monkey, status: 'chosen', seed: 42, economy: null, notes: [], draft: null, debate: null, rejected: [] })
    show('/arena/history?who=monkey')
    expect(await screen.findByText('สุ่มด้วยเลข 42 ไม่มีเหตุผล')).toBeInTheDocument()
  })

  it('says so when an AI was silent and when nothing was kept', async () => {
    vi.mocked(api.getArenaTrail).mockResolvedValue({ ...trail, status: 'kept', economy: null, proposed: [], listed: [], notes: [], draft: null, debate: null, picks: [], result: null, rejected: [] })
    show()
    expect(await screen.findByText('AI ส่งพอร์ตไม่ได้ จึงถือพอร์ตเดิมต่อ')).toBeInTheDocument()
    expect(screen.getAllByText(/ไม่ได้บันทึกไว้/).length).toBeGreaterThan(1)
    expect(screen.getByText('รอราคาปิดวันแรก')).toBeInTheDocument()
  })

  it('offers another try after a failure, and none for what does not exist', async () => {
    vi.mocked(api.getArenaTrail).mockRejectedValueOnce(new Error('down'))
    const page = show()
    await userEvent.click(await screen.findByRole('button', { name: 'ลองใหม่' }))
    expect(await screen.findByText('พอร์ตจริง')).toBeInTheDocument()
    page.unmount()
    vi.mocked(api.getArenaStockTrail).mockRejectedValue(new ApiError(404, 'ไม่พบหุ้น NOPE ในฤดูกาลนี้'))
    show('/arena/history?stock=NOPE')
    expect(await screen.findByRole('alert')).toHaveTextContent('ไม่พบหุ้น NOPE ในฤดูกาลนี้')
    expect(screen.queryByRole('button', { name: 'ลองใหม่' })).not.toBeInTheDocument()
  })

  it('shows what an AI had before it when it answered an event, and its instructions', async () => {
    const event: ArenaPastEventDTO = {
      number: 1, found_at: '2027-02-05T01:00:00Z', rejected: [], touched: [{ ...aaa, effect: 'worse', how: 'ขายได้น้อยลง' }],
      lacking: [], data_pending: false, happenings: [{ kind: 'earnings', day: '2027-02-04', headline: 'AAA ประกาศงบ', symbol: 'AAA', name: 'Test A', facts: {}, detail: '', link: null, after_pct: null }],
      answer: { id: 'ai-value', name: 'AI Value', status: 'kept', why: 'เหตุผลเดิมยังอยู่', fill_on: null, filled: false, worth_pts: null, changes: [] },
      seen: {
        cash_pct: 4, may_change_pct: 20, answers_left: 2, economy: null,
        stocks: [
          { ...aaa, weight_pct: 8, since_round_pct: -3.2, data: seen, headlines: [{ day: '2027-02-04', title: 'Made-up headline' }], talked_about: { rank: 3, mentions: 120 }, earlier_reports: [{ name: 'rose_after_pct', value: 60, note: null }] },
          { ...bbb, weight_pct: 9, since_round_pct: null, data: null, headlines: [], talked_about: null, earlier_reports: [] },
        ],
      },
    }
    const instructions = { model: 'model-a', parts: [{ name: 'common' as const, text: 'Use only this data.' }, { name: 'school' as const, text: 'Buy cheap.' }] }
    vi.mocked(api.getArenaTrail).mockResolvedValue({ ...trail, events: [event], instructions })
    const page = show()
    await userEvent.click(await screen.findByText('ข้อมูลที่เห็นตอนตอบ'))
    expect(screen.getByText('เงินสด 4.0% · ปรับพอร์ตได้ไม่เกิน 20.0% · ตอบได้ 2 ครั้งรวมครั้งนี้')).toBeInTheDocument()
    expect(screen.getByText('AAA · ถือ 8.0% · ตั้งแต่ต้นรอบ −3.2%')).toBeInTheDocument()
    expect(screen.getByText(/ขายได้น้อยลง/)).toHaveTextContent('AAA แย่ลง ขายได้น้อยลง')
    expect(screen.getByText(/Made-up headline/)).toBeInTheDocument()
    expect(screen.getByText('ขึ้นหลังงบ 60%')).toBeInTheDocument()
    expect(screen.getByText('แนวคิดของรายนี้')).toBeInTheDocument()
    expect(screen.getByText('Buy cheap.')).toBeInTheDocument()
    page.unmount()
    vi.mocked(api.getArenaTrail).mockResolvedValue({ ...trail, events: [{ ...event, seen: null }] })
    show()
    await screen.findByText('พอร์ตจริง')
    expect(screen.queryByText('ข้อมูลที่เห็นตอนตอบ')).not.toBeInTheDocument()
    expect(screen.queryByText('คำสั่งที่ให้ AI รายนี้')).not.toBeInTheDocument()
  })

  it('says when there is no round yet', async () => {
    vi.mocked(api.getArenaHistory).mockResolvedValue({ seasons: [history.seasons[0]!] })
    show()
    expect(await screen.findByText(/ยังไม่มีรอบที่เลือกหุ้นแล้ว/)).toBeInTheDocument()
  })
})
