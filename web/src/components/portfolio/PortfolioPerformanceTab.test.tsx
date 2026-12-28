import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type {
  ActualPortfolioStateDTO,
  PerformanceSnapshotDTO,
  PeriodPointDTO,
  PeriodResultDTO,
  YearlyReportDTO,
  YearResultDTO,
} from '../../api/types'
import PortfolioPerformanceTab from './PortfolioPerformanceTab'

vi.mock('../../api/client', () => ({
  api: { getYearlyReport: vi.fn(), refreshYearlyReport: vi.fn(), getActualPerformance: vi.fn() },
}))

const point = (day: string, portfolio_pct: number, index_pct: number, held_pct: number | null, profit: number, value: number): PeriodPointDTO =>
  ({ day, portfolio_pct, index_pct, held_pct, profit, value })

const thisYear: YearResultDTO = {
  year: 2026,
  measured_from: '2025-12-31',
  last_day: '2026-03-03',
  start_value: 1_000,
  net_bought: 500,
  profit: 100,
  end_value: 1_600,
  realized: 130,
  unrealized_change: -30,
  portfolio_pct: 8,
  index_pct: 10,
  index_usd_pct: 6,
  usd_thb_pct: 3.8,
  trading: {
    buys: 4, sells: 2, bought: 900, sold: 400, sold_after_days: 120, sold_after_min: 14, sold_after_max: 300,
    best_buys: [{ symbol: 'AAPL', day: '2026-01-05', paid: 200, profit: 80, pct: 40, held: false }],
    worst_buys: [{ symbol: 'NOK', day: '2026-02-05', paid: 100, profit: -20, pct: -20, held: true }],
    assets: [
      { symbol: 'AAPL', buys: 2, sells: 2, bought: 500, sold: 400, days_held: 1200, held: false },
      { symbol: 'NOK', buys: 2, sells: 0, bought: 400, sold: 0, days_held: 26, held: true },
    ],
  },
  money: {
    dividends: 12.4, dividends_waiting: 3, dividends_by_symbol: [{ symbol: 'AAPL', amount: 10 }, { symbol: 'GONE', amount: 2.4 }],
    deposited: null, withdrawn: null,
  },
  held_pct: 3,
  index_profit: 150,
  assets: [
    { symbol: 'AAPL', profit: 160 },
    { symbol: 'KO', profit: 0 },
    { symbol: 'NFLX', profit: -20 },
    { symbol: 'NOK', profit: -40 },
  ],
  estimated_trades: [],
  points: [
    point('2026-01-01', 0, 0, 0, 0, 1_000),
    point('2026-01-15', 5, -2, 1, 140, 1_640),
    point('2026-03-03', 8, 10, 3, 100, 1_600),
  ],
  months: [
    { month: '2026-01', portfolio_pct: 6, index_pct: -1 },
    { month: '2026-02', portfolio_pct: 1.9, index_pct: 11.1 },
    { month: '2026-03', portfolio_pct: 0, index_pct: 0 },
  ],
}
const lastYear: YearResultDTO = {
  ...thisYear,
  year: 2025,
  measured_from: '2025-06-02',
  last_day: '2025-12-31',
  start_value: 0,
  net_bought: 900,
  end_value: 1_000,
  realized: 0,
  unrealized_change: 100,
  portfolio_pct: 20,
  index_pct: 5,
  held_pct: null,
  index_profit: null,
  assets: [{ symbol: 'GOLD-99.99', profit: 100 }],
  estimated_trades: ['GOLD-99.99'],
  points: [point('2025-06-02', 0, 0, null, 0, 900), point('2025-12-31', 20, 5, null, 100, 1_000)],
  months: [{ month: '2025-06', portfolio_pct: 20, index_pct: 5 }],
}
const recent: PeriodResultDTO = {
  ...thisYear,
  measured_from: '2026-02-01',
  start_value: 1_500,
  profit: 45,
  realized: 5,
  points: [
    point('2026-02-27', 1, 0, 1, 15, 1_570),
    point('2026-03-02', 0.9, 0, 1, 14, 1_569),
    point('2026-03-03', 3, 1, 2, 45, 1_600),
  ],
}
const sinceStart: PeriodResultDTO = {
  ...thisYear,
  measured_from: '2025-06-02',
  start_value: 0,
  held_pct: null,
  profit: 200,
  estimated_trades: ['GOLD-99.99'],
  points: [point('2025-06-02', 0, 0, null, 0, 900), point('2026-03-03', 30, 15, null, 200, 1_600)],
  months: [...lastYear.months, ...thisYear.months],
}
const report = (changes: Partial<YearlyReportDTO> = {}): YearlyReportDTO => ({
  refreshing: false,
  problem: null,
  built_at: '2026-03-04T06:05:09+07:00',
  late_navs: [],
  not_counted: [],
  cash_from: null,
  recent,
  years: [thisYear, lastYear],
  since_start: sinceStart,
  ...changes,
})
const noReport: Partial<YearlyReportDTO> = { built_at: null, years: [], recent: null, since_start: null }

const recorded = (Date: string, Total_NAV: number, Total_Cost: number, Cash_Balance = 0): PerformanceSnapshotDTO => ({
  Date, Total_NAV, Total_Cost, Unrealized_PnL: Total_NAV - Total_Cost, Cash_Balance,
})

const answer = (...reports: YearlyReportDTO[]) => {
  const mock = vi.mocked(api.getYearlyReport)
  reports.forEach((r, i) => (i === reports.length - 1 ? mock.mockResolvedValue(r) : mock.mockResolvedValueOnce(r)))
}
const portfolio = (name: string) => ({ name }) as ActualPortfolioStateDTO
const tab = (props: Partial<Parameters<typeof PortfolioPerformanceTab>[0]> = {}) => (
  <PortfolioPerformanceTab portfolioId="default" active portfolio={null} {...props} />
)
const choose = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }))
/** The button of a year, which is there once its figures are. */
const loaded = (year = 2026) => screen.findByRole('button', { name: new RegExp(`^ปี ${year}`) })
/** The row above the chart that reads out the figures. */
const legend = () => within(screen.getByRole('region', { name: 'ผลงาน' })).getAllByRole('list')[0]!

describe('PortfolioPerformanceTab', () => {
  beforeEach(() => {
    vi.mocked(api.getYearlyReport).mockReset()
    vi.mocked(api.refreshYearlyReport).mockReset()
    vi.mocked(api.getActualPerformance).mockReset().mockResolvedValue([])
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('opens on this year and shows what it earned', async () => {
    answer(report())
    render(tab())

    expect(await screen.findByText('ปี 2026 ยังแพ้ S&P 500 แต่ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ')).toBeInTheDocument()
    expect(api.getYearlyReport).toHaveBeenCalledWith('default')
    expect(within(screen.getByRole('group', { name: 'เลือกช่วง' })).getAllByRole('button').map((b) => b.textContent)).toEqual([
      '30 วันล่าสุด ถึง 3 มี.ค.+8.0%S&P 500 +10.0%',
      'ปี 2026 ถึง 3 มี.ค.+8.0%S&P 500 +10.0%',
      'ปี 2025 เริ่ม 2 มิ.ย.+20.0%S&P 500 +5.0%',
      'ตั้งแต่เริ่ม 2 มิ.ย. 2025+8.0%S&P 500 +10.0%',
    ])
    expect(screen.getByRole('button', { name: /^ปี 2026/ })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('กำไร (บาท)').parentElement).toHaveTextContent('+100ขายแล้ว +130ยังไม่ขาย เปลี่ยนไป −30')
    expect(screen.getByText('ถ้าซื้อ S&P 500 แทน (บาท)').parentElement).toHaveTextContent('+150มากกว่าเรา 50')
    expect(screen.getByText('ถ้าถือพอร์ตต้นปีเฉยๆ').parentElement).toHaveTextContent('+3.0%เราทำได้ +8.0%')
    expect(screen.getByText(/คิดเป็นบาทที่ราคาปิด 3 มี\.ค\. 2026/)).toBeInTheDocument()
    expect(screen.queryByText(/^วันซื้อขาย .*เป็นค่าประมาณ/)).not.toBeInTheDocument()
    expect(api.getActualPerformance).not.toHaveBeenCalled()
  })

  it('lists only gains as best and only losses as worst, the largest first', async () => {
    answer(report())
    render(tab())

    const rows = (title: string) =>
      within(screen.getByText(title).parentElement!).queryAllByRole('listitem').map((row) => row.textContent)
    await screen.findByText('ตัวที่ทำกำไรมากที่สุด (บาท)')
    expect(rows('ตัวที่ทำกำไรมากที่สุด (บาท)')).toEqual(['AAPL+160'])
    expect(rows('ตัวที่ขาดทุนมากที่สุด (บาท)')).toEqual(['NOK−40', 'NFLX−20'])
  })

  it('shows any other period in the same way', async () => {
    answer(report())
    render(tab())
    await loaded()

    choose(/^ปี 2025/)
    expect(screen.getByText('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจากทองคำ')).toBeInTheDocument()
    expect(screen.getByText('กำไร (บาท)').parentElement).toHaveTextContent('+100ขายแล้ว 0ยังไม่ขาย +100')
    expect(screen.queryByText(/^ถ้าถือ/)).not.toBeInTheDocument()
    expect(screen.queryByText('ถ้าซื้อ S&P 500 แทน (บาท)')).not.toBeInTheDocument()
    expect(screen.getByText('ไม่มีตัวที่ขาดทุน')).toBeInTheDocument()
    expect(screen.getByText('วันซื้อขาย GOLD-99.99 ในช่วงนี้เป็นค่าประมาณ')).toBeInTheDocument()

    choose(/^30 วันล่าสุด/)
    expect(screen.getByText('30 วันล่าสุด แพ้ S&P 500 แต่ดีกว่าถือพอร์ตเดิมไว้เฉยๆ')).toBeInTheDocument()
    expect(screen.getByText('กำไร (บาท)').parentElement).toHaveTextContent('+45ขายแล้ว +5ยังไม่ขาย เปลี่ยนไป +40')
    expect(screen.getByText('ถ้าถือพอร์ตเดิมเฉยๆ')).toBeInTheDocument()
    expect(screen.queryByText(/คิดต่อเนื่องจากวันแรก/)).not.toBeInTheDocument()

    choose(/^ตั้งแต่เริ่ม/)
    expect(screen.getByText('กำไร (บาท)').parentElement).toHaveTextContent('+200ขายแล้ว +130ยังไม่ขาย +70')
    expect(screen.getByText(/คิดต่อเนื่องจากวันแรก จึงไม่เท่ากับผลรวมของแต่ละปี/)).toBeInTheDocument()
  })

  it('reads out the figures of the day under the pointer, or of the last day', async () => {
    answer(report())
    render(tab())

    const plot = await screen.findByTestId('plot')
    expect(legend()).toHaveTextContent('3 มี.ค.พอร์ตเรา +8.0% (+100 บาท)S&P 500 +10.0%ถือเฉยๆ +3.0%')
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 610 } as DOMRect)
    fireEvent.pointerMove(plot, { clientX: 150 })
    expect(legend()).toHaveTextContent('15 ม.ค.พอร์ตเรา +5.0% (+140 บาท)S&P 500 −2.0%ถือเฉยๆ +1.0%')
    fireEvent.pointerLeave(plot)
    expect(legend()).toHaveTextContent('3 มี.ค.')

    choose(/^ตั้งแต่เริ่ม/)
    expect(legend()).toHaveTextContent('3 มี.ค. 2026พอร์ตเรา +30.0% (+200 บาท)S&P 500 +15.0%')
    expect(legend()).not.toHaveTextContent('ถือเฉยๆ')
  })

  it('compares months, and stays on them for another period without the month pointed at before', async () => {
    answer(report())
    render(tab())
    await loaded()

    choose('รายเดือน')
    const plot = screen.getByTestId('plot')
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 300 } as DOMRect)
    expect(screen.getByText('ชนะ S&P 500 1 จาก 3 เดือน')).toBeInTheDocument()
    fireEvent.pointerDown(plot, { clientX: 150, pointerType: 'touch' })
    fireEvent.pointerLeave(plot, { pointerType: 'touch' })
    expect(legend()).toHaveTextContent('ก.พ. พอร์ตเรา +1.9%S&P 500 +11.1%')

    choose(/^ปี 2025/)
    expect(screen.getByRole('button', { name: 'รายเดือน' })).toHaveAttribute('aria-pressed', 'true')
    expect(legend()).toHaveTextContent('มิ.ย. พอร์ตเรา +20.0%S&P 500 +5.0%')
  })

  it('has no months for 30 days, and goes back to them for a longer period', async () => {
    answer(report())
    render(tab())
    await loaded()
    choose('รายเดือน')

    choose(/^30 วันล่าสุด/)
    expect(screen.queryByRole('button', { name: 'รายเดือน' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ผลตอบแทน' })).toHaveAttribute('aria-pressed', 'true')
    choose(/^ปี 2026/)
    expect(screen.getByRole('button', { name: 'รายเดือน' })).toHaveAttribute('aria-pressed', 'true')
  })

  it.each<[string, string | null, RegExp, RegExp]>([
    ['no cash was ever recorded', null, /กำไรของช่วงนี้ $/, /เงินสด/],
    ['cash was recorded all along', '2026-01-01', /กำไรของช่วงนี้ มูลค่ารวมเงินสดแล้ว$/, /ยังไม่ได้บันทึก/],
    ['cash was recorded only later', '2026-02-10', /ก่อน 10 ก\.พ\. 2026 ระบบยังไม่ได้บันทึกเงินสด/, /รวมเงินสดแล้ว/],
  ])('shows the value over the money put in, and what it says of cash: %s', async (_, cash_from, says, not) => {
    answer(report({ cash_from }))
    render(tab())
    await loaded()
    choose('มูลค่า')

    expect(legend()).toHaveTextContent('3 มี.ค.มูลค่า 1,600เงินที่ใส่ 1,500กำไร +100')
    const note = screen.getByText(/^ช่องว่างระหว่างสองเส้นคือกำไรของช่วงนี้/)
    expect(note.textContent).toMatch(says)
    expect(note.textContent).not.toMatch(not)
  })

  it('shows the profit of each of 30 days under its weekday', async () => {
    answer(report())
    render(tab())
    await loaded()
    choose(/^30 วันล่าสุด/)
    choose('รายวัน')

    const cells = ['27 ก.พ.', '2 มี.ค.', '3 มี.ค.'].map((day) => screen.getByText(day).parentElement!)
    expect(cells.map((cell) => cell.textContent)).toEqual(['27 ก.พ.+15', '2 มี.ค.−1', '3 มี.ค.+31'])
    expect(cells.map((cell) => cell.style.gridColumn)).toEqual(['5', '1', '2'])
    expect(screen.getByText(/^กำไร 2 วัน ขาดทุน 1 วัน/)).toHaveTextContent('ดีที่สุด 3 มี.ค. +31 แย่ที่สุด 2 มี.ค. −1 บาท')
  })

  it('shows longer periods as squares, a block per year, and reads out the one pointed at', async () => {
    answer(report())
    render(tab())
    await loaded()
    choose(/^ตั้งแต่เริ่ม/)
    choose('รายวัน')

    const blocks = screen.getAllByTestId('day-squares')
    expect(blocks.map((block) => block.getAttribute('aria-label'))).toEqual([
      'กำไรขาดทุนรายวัน 3 มี.ค. 2026 ถึง 3 มี.ค. 2026',
      'กำไรขาดทุนรายวัน 2 มิ.ย. 2025 ถึง 2 มิ.ย. 2025',
    ])
    expect(legend()).toHaveTextContent('3 มี.ค. 2026 +200 บาท (+30.0%)')

    // 2 June 2025 is the Monday of the 23rd week of its year
    const block = blocks[1]!
    vi.spyOn(block, 'getBoundingClientRect').mockReturnValue({ left: 0, top: 0, width: 530, height: 50 } as DOMRect)
    fireEvent.pointerMove(block, { clientX: 225, clientY: 5 })
    expect(legend()).toHaveTextContent('2 มิ.ย. 2025 0 บาท (0.0%)')
    fireEvent.pointerMove(block, { clientX: 225, clientY: 15 })
    expect(legend()).toHaveTextContent('3 มี.ค. 2026')
  })

  it('splits a year in two halves on a phone', async () => {
    vi.stubGlobal('matchMedia', (query: string) => ({ matches: query.includes('767px'), addEventListener() {}, removeEventListener() {} }))
    const points = [...lastYear.points, point('2025-12-30', 19, 5, null, 90, 990)].sort((a, b) => a.day.localeCompare(b.day))
    answer(report({ years: [{ ...lastYear, points }] }))
    render(tab())
    await loaded(2025)
    choose('รายวัน')
    expect(screen.getAllByTestId('day-squares')).toHaveLength(2)
  })

  it('reads the recorded values once their table is opened, the latest day first', async () => {
    answer(report())
    vi.mocked(api.getActualPerformance).mockResolvedValue([
      recorded('2026-03-01', 1_500, 1_400), recorded('2026-03-02', 9_999, 1_400), recorded('2026-03-02', 1_390.4, 1_400, 250),
    ])
    render(tab({ portfolioId: 'growth' }))
    await loaded()
    expect(api.getActualPerformance).not.toHaveBeenCalled()

    choose(/^ตารางรายวัน/)
    const table = await screen.findByRole('table')
    expect(api.getActualPerformance).toHaveBeenCalledExactlyOnceWith(undefined, 'growth')
    expect(Array.from((table as HTMLTableElement).rows, (row) => Array.from(row.cells, (cell) => cell.textContent))).toEqual([
      ['วันที่บันทึก', 'มูลค่า', 'ต้นทุน', 'กำไรที่ยังไม่ขาย', 'เงินสด'],
      ['2 มี.ค. 2026', '1,390', '1,400', '−10', '250'],
      ['1 มี.ค. 2026', '1,500', '1,400', '+100', '–'],
    ])
    choose(/^ตารางรายวัน/)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })

  it('lists the recorded days of the period chosen, with the morning after its latest day', async () => {
    answer(report())
    const days = ['2025-06-02', '2025-06-03', '2025-12-31', '2026-01-01', '2026-02-01', '2026-02-02', '2026-03-03', '2026-03-04']
    vi.mocked(api.getActualPerformance).mockResolvedValue(days.map((day) => recorded(day, 1_500, 1_400)))
    render(tab())
    await loaded()
    choose(/^ตารางรายวัน/)
    await screen.findByRole('table')
    const listed = () => screen.getAllByRole('rowheader').map((day) => day.textContent)

    expect(listed()).toEqual(['4 มี.ค. 2026', '3 มี.ค. 2026', '2 ก.พ. 2026', '1 ก.พ. 2026', '1 ม.ค. 2026'])
    choose(/^ปี 2025/)
    expect(listed()).toEqual(['31 ธ.ค. 2025', '3 มิ.ย. 2025'])
    choose(/^30 วันล่าสุด/)
    expect(listed()).toEqual(['4 มี.ค. 2026', '3 มี.ค. 2026', '2 ก.พ. 2026'])
    choose(/^ตั้งแต่เริ่ม/)
    expect(listed()).toHaveLength(7)
    expect(api.getActualPerformance).toHaveBeenCalledTimes(1)
  })

  it('says so when no day of the period was recorded', async () => {
    answer(report())
    vi.mocked(api.getActualPerformance).mockResolvedValue([recorded('2026-03-01', 1_500, 1_400)])
    render(tab())
    await loaded()
    choose(/^ตารางรายวัน/)
    await screen.findByRole('table')
    choose(/^ปี 2025/)
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
    expect(screen.getByText('ช่วงนี้ไม่มีวันที่ระบบบันทึกไว้')).toBeInTheDocument()
  })

  it('says so when the recorded values do not load', async () => {
    answer(report())
    vi.mocked(api.getActualPerformance).mockRejectedValueOnce(new Error('down')).mockResolvedValue([recorded('2026-03-01', 1_500, 1_400)])
    render(tab())
    await loaded()

    choose(/^ตารางรายวัน/)
    expect(await screen.findByText('โหลดมูลค่าที่บันทึกไว้ไม่สำเร็จ')).toBeInTheDocument()
    choose(/^ตารางรายวัน/)
    choose(/^ตารางรายวัน/)
    expect(await screen.findByRole('table')).toBeInTheDocument()
  })

  it('shows the recorded values until the first report is there, and then stops asking', async () => {
    vi.useFakeTimers()
    vi.mocked(api.getActualPerformance).mockResolvedValue([recorded('2026-03-01', 1_500, 1_400), recorded('2026-03-02', 1_520, 1_400)])
    answer(report({ ...noReport, refreshing: true }), report())
    render(tab())
    await act(async () => {})
    expect(screen.getByText('กำลังคิดผลงานครั้งแรก รอสักครู่')).toBeInTheDocument()
    expect(legend()).toHaveTextContent('2 มี.ค.มูลค่า 1,520ต้นทุน 1,400กำไรที่ยังไม่ขาย +120')
    expect(screen.queryByRole('button', { name: /อัปเดต/ })).not.toBeInTheDocument()

    await act(async () => vi.advanceTimersByTimeAsync(3_000))
    expect(screen.getByRole('button', { name: /^ปี 2026/ })).toBeInTheDocument()
    expect(screen.queryByText(/ต้นทุน 1,400/)).not.toBeInTheDocument()
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(2)
  })

  it('works the figures out again on request, keeping the old ones on screen meanwhile', async () => {
    vi.useFakeTimers()
    const newer = report({ built_at: '2026-03-04T16:21:42+07:00', years: [{ ...thisYear, portfolio_pct: 12 }] })
    answer(report(), newer)
    vi.mocked(api.refreshYearlyReport).mockResolvedValue(report({ refreshing: true }))
    render(tab({ portfolioId: 'growth' }))
    await act(async () => {})
    expect(screen.getByText('คิดล่าสุด 4 มี.ค. 06:05')).toBeInTheDocument()

    choose('อัปเดต')
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
    await act(async () => {})
    expect(api.refreshYearlyReport).toHaveBeenCalledExactlyOnceWith('growth')
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
    expect(screen.getByText(/^ปี 2026 ยังแพ้/)).toBeInTheDocument()

    await act(async () => vi.advanceTimersByTimeAsync(3_000))
    expect(screen.getByText('คิดล่าสุด 4 มี.ค. 16:21')).toBeInTheDocument()
    expect(screen.getByText(/^ปี 2026 ยังชนะ/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'อัปเดต' })).toBeEnabled()
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(2)
  })

  it('says so when the request for new figures does not get through', async () => {
    answer(report())
    vi.mocked(api.refreshYearlyReport).mockRejectedValueOnce(new Error('down')).mockResolvedValue(report())
    render(tab())

    fireEvent.click(await screen.findByRole('button', { name: 'อัปเดต' }))
    expect(await screen.findByText('สั่งอัปเดตไม่สำเร็จ ลองอีกครั้ง')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^ปี 2026/ })).toBeInTheDocument()

    choose('อัปเดต')
    expect(await screen.findByText('คิดล่าสุด 4 มี.ค. 06:05')).toBeInTheDocument()
    expect(screen.queryByText(/สั่งอัปเดตไม่สำเร็จ/)).not.toBeInTheDocument()
  })

  it('goes on waiting for the new figures when an older answer comes in late', async () => {
    answer(report())
    const { rerender } = render(tab())
    await loaded()
    let answerLate = (_: YearlyReportDTO) => {}
    vi.mocked(api.getYearlyReport).mockReturnValueOnce(new Promise((resolve) => { answerLate = resolve }))
    rerender(tab({ portfolio: portfolio('after a trade') }))

    vi.mocked(api.refreshYearlyReport).mockResolvedValue(report({ refreshing: true }))
    choose('อัปเดต')
    await act(async () => {})
    await act(async () => answerLate(report()))
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
  })

  it('names the funds that count at an older NAV, in every period up to the latest day', async () => {
    const late = (symbol: string, day: string) => ({ symbol, day })
    answer(report({ late_navs: [late('FUND-A', '2026-03-02'), late('FUND-B', '2026-02-27'), late('FUND-C', '2026-03-02')] }))
    render(tab())

    const notes = async () => (await screen.findByText(/^คิดเป็นบาทที่ราคาปิด/)).parentElement!
    expect(await notes()).toHaveTextContent(
      'FUND-A, FUND-C ยังใช้ NAV ของ 2 มี.ค. เพราะยังไม่มีของวันหลังจากนั้นFUND-B ยังใช้ NAV ของ 27 ก.พ. เพราะ'
    )
    for (const [name, named] of [[/^30 วันล่าสุด/, true], [/^ตั้งแต่เริ่ม/, true], [/^ปี 2025/, false]] as const) {
      choose(name)
      expect((await notes()).textContent!.includes('FUND-A')).toBe(named)
    }
  })

  it('reads the report again after a trade, but not while another tab is open', async () => {
    answer(report())
    const before = portfolio('before')
    const { rerender } = render(tab({ portfolio: before }))
    await loaded()

    rerender(tab({ portfolio: before }))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(1)
    rerender(tab({ portfolio: portfolio('after a trade') }))
    await waitFor(() => expect(api.getYearlyReport).toHaveBeenCalledTimes(2))
    rerender(tab({ portfolio: portfolio('after another'), active: false }))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(2)
    rerender(tab({ portfolio: portfolio('after another'), active: true }))
    await waitFor(() => expect(api.getYearlyReport).toHaveBeenCalledTimes(3))
  })

  it.each<[string, Partial<YearlyReportDTO>, RegExp, number]>([
    ['no trades', { problem: { reason: 'no_trades', symbols: [] } }, /ยังไม่มีรายการซื้อขาย/, 0],
    ['a provident fund', { problem: { reason: 'statement', symbols: ['PVD'] } }, /คิดมูลค่าจาก Statement/, 0],
    ['a split', { problem: { reason: 'split', symbols: ['NVDA'] } }, /^NVDA แตกพาร์ระหว่างที่ถือ/, 1],
    ['no prices', { problem: { reason: 'prices', symbols: ['NOK'] } }, /^ดึงราคาปิดย้อนหลังของ NOK ไม่ได้/, 1],
    ['no close after the first purchase', {}, /^รอราคาปิดวันแรก/, 1],
  ])('without returns, shows the recorded values and says why: %s', async (_, changes, text, buttons) => {
    // A flat line, as of a portfolio that only holds cash
    vi.mocked(api.getActualPerformance).mockResolvedValue([recorded('2026-01-01', 100_000, 100_000), recorded('2026-03-02', 100_000, 100_000)])
    answer(report({ ...noReport, ...changes }))
    render(tab())
    expect(await screen.findByText(text)).toBeInTheDocument()
    expect(screen.queryAllByRole('button', { name: 'อัปเดต' })).toHaveLength(buttons)
    await waitFor(() => expect(legend()).toHaveTextContent('2 มี.ค.มูลค่า 100,000ต้นทุน 100,000กำไรที่ยังไม่ขาย 0'))
    expect(screen.getByRole('button', { name: /^ตารางรายวัน/ })).toBeInTheDocument()
  })

  it('shows only the reason where nothing was recorded either', async () => {
    answer(report({ ...noReport, problem: { reason: 'no_trades', symbols: [] } }))
    render(tab())
    expect(await screen.findByText(/ยังไม่มีรายการซื้อขาย/)).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByRole('button', { name: /^ตารางรายวัน/ })).not.toBeInTheDocument())
    expect(screen.queryByTestId('plot')).not.toBeInTheDocument()
  })

  it('keeps the last figures and says why they are not up to date', async () => {
    answer(report({ problem: { reason: 'prices', symbols: ['NOK'] } }))
    render(tab())

    expect(await screen.findByText(/^ดึงราคาปิดย้อนหลังของ NOK ไม่ได้.* ระหว่างนี้แสดงผลครั้งล่าสุดที่คิดได้$/)).toBeInTheDocument()
    expect(screen.getByText('คิดล่าสุด 4 มี.ค. 06:05')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^ปี 2026/ })).toBeInTheDocument()
  })

  it('offers to try again when the report does not load', async () => {
    vi.mocked(api.getYearlyReport).mockRejectedValueOnce(new Error('down'))
    render(tab())

    const retry = await screen.findByRole('button', { name: 'ลองใหม่' })
    answer(report())
    fireEvent.click(retry)
    expect(await loaded()).toBeInTheDocument()
  })

  it('sums up the trades of the period, and lists each asset on request', async () => {
    vi.mocked(api.getYearlyReport).mockResolvedValue(report({
      years: [thisYear, {
        ...lastYear,
        trading: { ...thisYear.trading, buys: 0, sells: 0, sold_after_days: null, best_buys: [], worst_buys: [] },
        money: { ...thisYear.money, dividends_waiting: 0, deposited: 5_000, withdrawn: 700 },
      }],
    }))
    render(<PortfolioPerformanceTab portfolioId="default" active portfolio={null} />)
    const trading = await screen.findByRole('region', { name: 'การซื้อขาย' })
    expect(screen.getByText(/S&P 500 \+10\.0% คิดเป็นบาท มาจากดัชนี \+6\.0% และดอลลาร์แข็งขึ้นเทียบบาท \+3\.8%/)).toBeInTheDocument()
    for (const text of ['6 ครั้ง', 'ซื้อ 4 · ขาย 2', '+500', '120 วัน', 'สั้นสุด 14 · นานสุด 300 วัน', 'รอเงินเข้าอีก 3', '+40.0%', '−20.0%']) {
      expect(within(trading).getByText(text)).toBeInTheDocument()
    }
    expect(within(trading).queryByText(/ฝาก/)).not.toBeInTheDocument()

    fireEvent.click(within(trading).getByRole('button', { name: /ดูรายตัวทั้ง 3 ตัว/ }))
    const rows = within(trading).getAllByRole('row').slice(1).map((row) => [...row.children].map((cell) => cell.textContent))
    expect(rows).toEqual([
      ['AAPL', '2/2', '1,200', '+160', '10'],
      ['NOK', '2/0', '26', '−40', '–'],
      ['GONE', '0/0', '–', '0', '2'], // sold earlier, its dividend came in this period
    ])

    fireEvent.click(screen.getByRole('button', { name: /ปี 2025/ }))
    expect(within(trading).getByText('ไม่ได้ขายในช่วงนี้')).toBeInTheDocument()
    expect(within(trading).getByText('ฝาก 5,000 · ถอน 700')).toBeInTheDocument()
    expect(within(trading).queryByText('ซื้อได้ดีที่สุด')).not.toBeInTheDocument()
  })

  it('says which cooperative shares are not in the results', async () => {
    vi.mocked(api.getYearlyReport).mockResolvedValue(report({ not_counted: ['COOP_DEMO'] }))
    render(<PortfolioPerformanceTab portfolioId="default" active portfolio={null} />)
    expect(await screen.findByText(/ไม่รวมหุ้นสหกรณ์ \(COOP_DEMO\)/)).toBeInTheDocument()
  })
})
