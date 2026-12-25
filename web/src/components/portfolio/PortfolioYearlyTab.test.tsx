import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { ActualPortfolioStateDTO, YearlyReportDTO, YearResultDTO } from '../../api/types'
import PortfolioYearlyTab from './PortfolioYearlyTab'

vi.mock('../../api/client', () => ({ api: { getYearlyReport: vi.fn(), refreshYearlyReport: vi.fn() } }))

const thisYear: YearResultDTO = {
  year: 2026,
  measured_from: '2025-12-31',
  last_day: '2026-02-03',
  start_value: 1_000,
  net_bought: 500,
  profit: 100,
  end_value: 1_600,
  realized: 130,
  unrealized_change: -30,
  portfolio_pct: 8,
  index_pct: 10,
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
    { day: '2026-01-01', portfolio_pct: 0, index_pct: 0, held_pct: 0 },
    { day: '2026-01-15', portfolio_pct: 5, index_pct: -2, held_pct: 1 },
    { day: '2026-02-03', portfolio_pct: 8, index_pct: 10, held_pct: 3 },
  ],
  months: [
    { month: '2026-01', portfolio_pct: 6, index_pct: -1 },
    { month: '2026-02', portfolio_pct: 1.9, index_pct: 11.1 },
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
  points: [
    { day: '2025-06-02', portfolio_pct: 0, index_pct: 0, held_pct: null },
    { day: '2025-12-31', portfolio_pct: 20, index_pct: 5, held_pct: null },
  ],
  months: [{ month: '2025-06', portfolio_pct: 20, index_pct: 5 }],
}
const report = (changes: Partial<YearlyReportDTO> = {}): YearlyReportDTO => ({
  refreshing: false,
  problem: null,
  built_at: '2026-02-04T06:05:09+07:00',
  late_navs: [],
  years: [thisYear, lastYear],
  ...changes,
})

const answer = (...reports: YearlyReportDTO[]) => {
  const mock = vi.mocked(api.getYearlyReport)
  reports.forEach((r, i) => (i === reports.length - 1 ? mock.mockResolvedValue(r) : mock.mockResolvedValueOnce(r)))
}
const portfolio = (name: string) => ({ name }) as ActualPortfolioStateDTO
const tab = (props: Partial<Parameters<typeof PortfolioYearlyTab>[0]> = {}) => (
  <PortfolioYearlyTab portfolioId="default" active portfolio={null} onRebuilt={() => {}} {...props} />
)

describe('PortfolioYearlyTab', () => {
  beforeEach(() => {
    vi.mocked(api.getYearlyReport).mockReset()
    vi.mocked(api.refreshYearlyReport).mockReset()
  })
  afterEach(() => vi.useRealTimers())

  it('opens on the latest year and shows what it earned', async () => {
    answer(report())
    render(tab())

    expect(await screen.findByText('ปี 2026 ยังแพ้ S&P 500 แต่ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ')).toBeInTheDocument()
    expect(api.getYearlyReport).toHaveBeenCalledWith('default')
    expect(screen.getByRole('button', { name: /^2026 ถึง 3 ก\.พ\./ })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('กำไรทั้งปี (บาท)').parentElement).toHaveTextContent('+100ขายแล้ว +130ยังไม่ขาย เปลี่ยนจากต้นปี −30')
    expect(screen.getByText('ถ้าซื้อ S&P 500 แทน (บาท)').parentElement).toHaveTextContent('+150มากกว่าเรา 50')
    expect(screen.getByText('ถ้าถือพอร์ตต้นปีเฉยๆ').parentElement).toHaveTextContent('+3.0%เราทำได้ +8.0%')
    expect(screen.getByText('รวมเป็น 1,600 บาท').closest('ul')).toHaveTextContent('ต้นปี 1,000ซื้อเพิ่มสุทธิ 500กำไร 100')
    expect(screen.getByText(/คิดเป็นบาทที่ราคาปิด 3 ก\.พ\. 2026/)).toBeInTheDocument()
    expect(screen.queryByText(/เป็นค่าประมาณ/)).not.toBeInTheDocument()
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

  it('switches to another year', async () => {
    answer(report())
    render(tab())

    fireEvent.click(await screen.findByRole('button', { name: /^2025 เริ่ม 2 มิ\.ย\./ }))

    expect(screen.getByText('ปี 2025 ชนะ S&P 500 กำไรส่วนใหญ่มาจากทองคำ')).toBeInTheDocument()
    expect(screen.queryByText('ถ้าถือพอร์ตต้นปีเฉยๆ')).not.toBeInTheDocument()
    expect(screen.queryByText('ถ้าซื้อ S&P 500 แทน (บาท)')).not.toBeInTheDocument()
    expect(screen.getByText('ไม่มีตัวที่ขาดทุน')).toBeInTheDocument()
    expect(screen.getByText('วันซื้อขาย GOLD-99.99 ในปีนี้เป็นค่าประมาณ')).toBeInTheDocument()
  })

  it('shows the figures of the day or month under the pointer', async () => {
    answer(report())
    render(tab())

    const plot = await screen.findByTestId('year-plot')
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 330 } as DOMRect)
    fireEvent.pointerMove(plot, { clientX: 140 })
    expect(screen.getByText('15 ม.ค. 2026').parentElement).toHaveTextContent('พอร์ตเรา+5.0%S&P 500−2.0%ถือเฉยๆ+1.0%')

    fireEvent.click(screen.getByRole('button', { name: 'รายเดือน' }))
    expect(screen.queryByText('15 ม.ค. 2026')).not.toBeInTheDocument()
    fireEvent.pointerMove(plot, { clientX: 300 })
    expect(screen.getByText('ก.พ. 2026').parentElement).toHaveTextContent('พอร์ตเรา+1.9%S&P 500+11.1%')
    fireEvent.pointerLeave(plot)
    expect(screen.queryByText('ก.พ. 2026')).not.toBeInTheDocument()
  })

  it('stays on months when another year is chosen, without the figures pointed at before', async () => {
    answer(report())
    render(tab())

    const plot = await screen.findByTestId('year-plot')
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 330 } as DOMRect)
    fireEvent.click(screen.getByRole('button', { name: 'รายเดือน' }))
    fireEvent.pointerDown(plot, { clientX: 300, pointerType: 'touch' })
    expect(screen.getByText('ก.พ. 2026')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /^2025/ }))
    expect(screen.getByRole('button', { name: 'รายเดือน' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.queryByText('ก.พ. 2026')).not.toBeInTheDocument()
  })

  it('leaves out the name of a first month too short for it', async () => {
    const days = ['2025-01-30', '2025-02-03', '2025-06-02', '2025-12-31']
    const points = days.map((day) => ({ day, portfolio_pct: 0, index_pct: 0, held_pct: null }))
    answer(report({ years: [{ ...lastYear, points }] }))
    render(tab())

    const chart = (await screen.findByTestId('year-plot')).parentElement!
    expect(within(chart).queryByText('ม.ค.')).not.toBeInTheDocument()
    expect(within(chart).getByText('ก.พ.')).toBeInTheDocument()
  })

  it('asks again until the rebuild is over, and then stops', async () => {
    vi.useFakeTimers()
    answer(report({ refreshing: true, years: [] }), report())
    render(tab())
    await act(async () => {})
    expect(screen.getByText('กำลังคิดผลงานรายปีครั้งแรก รอสักครู่')).toBeInTheDocument()

    await act(async () => vi.advanceTimersByTimeAsync(3_000))
    expect(screen.getByText(/^ปี 2026/)).toBeInTheDocument()
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(2)
  })

  it('works the figures out again on request, keeping the old ones on screen meanwhile', async () => {
    vi.useFakeTimers()
    const onRebuilt = vi.fn()
    const newer = report({ built_at: '2026-02-04T16:21:42+07:00', years: [{ ...thisYear, portfolio_pct: 12 }] })
    answer(report(), newer)
    vi.mocked(api.refreshYearlyReport).mockResolvedValue(report({ refreshing: true }))
    render(tab({ portfolioId: 'growth', onRebuilt }))
    await act(async () => {})
    expect(screen.getByText('คิดล่าสุด 4 ก.พ. 06:05')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'อัปเดต' }))
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
    await act(async () => {})
    expect(api.refreshYearlyReport).toHaveBeenCalledExactlyOnceWith('growth')
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
    expect(screen.getByText(/^ปี 2026 ยังแพ้/)).toBeInTheDocument()
    expect(onRebuilt).not.toHaveBeenCalled()

    await act(async () => vi.advanceTimersByTimeAsync(3_000))
    expect(screen.getByText('คิดล่าสุด 4 ก.พ. 16:21')).toBeInTheDocument()
    expect(screen.getByText(/^ปี 2026 ยังชนะ/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'อัปเดต' })).toBeEnabled()
    await act(async () => vi.advanceTimersByTimeAsync(30_000))
    expect(api.getYearlyReport).toHaveBeenCalledTimes(2)
    expect(onRebuilt).toHaveBeenCalledTimes(1)
  })

  it('says so when the request for new figures does not get through', async () => {
    answer(report())
    vi.mocked(api.refreshYearlyReport).mockRejectedValueOnce(new Error('down')).mockResolvedValue(report())
    render(tab())

    fireEvent.click(await screen.findByRole('button', { name: 'อัปเดต' }))
    expect(await screen.findByText('สั่งอัปเดตไม่สำเร็จ ลองอีกครั้ง')).toBeInTheDocument()
    expect(screen.getByText(/^ปี 2026/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'อัปเดต' }))
    expect(await screen.findByText('คิดล่าสุด 4 ก.พ. 06:05')).toBeInTheDocument()
    expect(screen.queryByText(/สั่งอัปเดตไม่สำเร็จ/)).not.toBeInTheDocument()
  })

  it('goes on waiting for the new figures when an older answer comes in late', async () => {
    answer(report())
    const { rerender } = render(tab())
    await screen.findByText(/^ปี 2026/)
    let answerLate = (_: YearlyReportDTO) => {}
    vi.mocked(api.getYearlyReport).mockReturnValueOnce(new Promise((resolve) => { answerLate = resolve }))
    rerender(tab({ portfolio: portfolio('after a trade') }))

    vi.mocked(api.refreshYearlyReport).mockResolvedValue(report({ refreshing: true }))
    fireEvent.click(screen.getByRole('button', { name: 'อัปเดต' }))
    await act(async () => {})
    await act(async () => answerLate(report()))
    expect(screen.getByRole('button', { name: 'กำลังอัปเดต' })).toBeDisabled()
  })

  it('names the funds that count at an older NAV, in the latest year only', async () => {
    const late = (symbol: string, day: string) => ({ symbol, day })
    answer(report({ late_navs: [late('FUND-A', '2026-02-02'), late('FUND-B', '2026-01-30'), late('FUND-C', '2026-02-02')] }))
    render(tab())

    const notes = async () => (await screen.findByText(/^คิดเป็นบาทที่ราคาปิด/)).parentElement!
    expect(await notes()).toHaveTextContent(
      'FUND-A, FUND-C ยังใช้ NAV ของ 2 ก.พ. เพราะยังไม่มีของวันหลังจากนั้นFUND-B ยังใช้ NAV ของ 30 ม.ค. เพราะ'
    )
    fireEvent.click(screen.getByRole('button', { name: /^2025/ }))
    expect(await notes()).not.toHaveTextContent('FUND')
  })

  it('reads the report again after a trade, but not while another tab is open', async () => {
    answer(report())
    const before = portfolio('before')
    const { rerender } = render(tab({ portfolio: before }))
    await screen.findByText(/^ปี 2026/)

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
  ])('explains why there is nothing yet, and offers to look again where that may help: %s', async (_, changes, text, buttons) => {
    answer(report({ built_at: null, years: [], ...changes }))
    render(tab())
    expect(await screen.findByText(text)).toBeInTheDocument()
    expect(screen.queryAllByRole('button', { name: 'อัปเดต' })).toHaveLength(buttons)
  })

  it('keeps the last figures and says why they are not up to date', async () => {
    answer(report({ problem: { reason: 'prices', symbols: ['NOK'] } }))
    render(tab())

    expect(await screen.findByText(/^ดึงราคาปิดย้อนหลังของ NOK ไม่ได้.* ระหว่างนี้แสดงผลครั้งล่าสุดที่คิดได้$/)).toBeInTheDocument()
    expect(screen.getByText('คิดล่าสุด 4 ก.พ. 06:05')).toBeInTheDocument()
    expect(screen.getByText(/^ปี 2026/)).toBeInTheDocument()
  })

  it('offers to try again when the report does not load', async () => {
    vi.mocked(api.getYearlyReport).mockRejectedValueOnce(new Error('down'))
    render(tab())

    const retry = await screen.findByRole('button', { name: 'ลองใหม่' })
    answer(report())
    fireEvent.click(retry)
    expect(await screen.findByText(/^ปี 2026/)).toBeInTheDocument()
  })
})
