import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { MarginCycleDTO } from '../../api/types'
import { MarginCycle } from './MarginCycle'

const fall = (year: number, more: Partial<MarginCycleDTO['falls'][number]> = {}) => ({
  high_end: `${year}-03-31`, high_pct: 50, known_on: `${year}-04-20`, low_end: `${year}-12-31`, low_pct: -12.5, is_over: true,
  price_after_year_pct: 4.5, price_lowest_pct: -40.6, ...more,
})
const FOUND: MarginCycleDTO = {
  ticker: 'T01', status: 'ok', basis: 'gross', beats_pct: 66.6, is_cyclical: true, missing: [], checked_at: '2027-01-04T00:00:00+00:00', is_old: false,
  margins: [2020, 2021, 2022, 2023].map((year, i) => ({ end: `${year}-03-31`, pct: 20 + i * 10, after_gap: i === 2 })),
  prices: [{ month: '2020-03', close: 5 }, { month: '2023-03', close: 1200 }],
  falls: [fall(2020), fall(2022, { is_over: false, known_on: null, price_after_year_pct: null })],
  earnings: { pe_now: 6.1, pe_at_average_profit: 27.1, pe_at_usual_margin: 19.1, profit_now: 'above_usual' },
}
const answer = (more: Partial<MarginCycleDTO> = {}) => vi.spyOn(api, 'getMarginCycle').mockResolvedValue({ ...FOUND, ...more })

describe('MarginCycle', () => {
  afterEach(() => vi.restoreAllMocks())

  it('tells where the margin stands, the falls and the price on a usual profit', async () => {
    answer()
    const { container } = render(<MarginCycle ticker="T01" />)
    expect(screen.getByRole('status')).toBeInTheDocument()
    expect(await screen.findByText('เป็นหุ้นวัฏจักร')).toBeInTheDocument()
    expect(container).toHaveTextContent('50.0% สูงกว่า 66% ของไตรมาสก่อนหน้าตั้งแต่ปี 2020 และเป็นหุ้นวัฏจักร เคยลดแรงมาแล้ว 2 ครั้ง')
    const [, first, second] = screen.getAllByRole('row')
    expect(within(first!).getAllByRole('cell').map((c) => c.lastChild?.textContent)).toEqual(['เม.ย. 2020', '50.0% → −12.5%', '+4.5%', '−40.6%'])
    expect(second).toHaveTextContent('ไม่ทราบวัน')
    expect(second).toHaveTextContent('(ยังไม่ฟื้น)')
    expect(second).toHaveTextContent('ไม่มีข้อมูล')
    expect(container).toHaveTextContent('19.1–27.1 เท่า')
    expect(container.querySelectorAll('svg')[0]!.querySelectorAll('path')).toHaveLength(2) // one line on each side of the gap
    expect(screen.getAllByTestId('fall')).toHaveLength(4)
  })

  it('reads out both charts at the place pointed at', async () => {
    answer()
    const { container } = render(<MarginCycle ticker="T01" />)
    const plot = (await screen.findAllByTestId('plot'))[1]!
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 100 } as DOMRect)
    expect(container).toHaveTextContent('ราคาหุ้น $1,200')
    fireEvent.pointerMove(plot, { clientX: 0 })
    expect(container).toHaveTextContent('อัตรากำไรขั้นต้น 20.0%')
    expect(container).toHaveTextContent('ราคาหุ้น $5.00')
  })

  it('leaves the table out for a steady company and says when it makes a loss', async () => {
    answer({ falls: [], is_cyclical: false, beats_pct: 100, earnings: { pe_now: null, pe_at_average_profit: 20, pe_at_usual_margin: null, profit_now: 'loss' } })
    const { container } = render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText('ขาดทุน')).toBeInTheDocument()
    expect(container).toHaveTextContent('สูงที่สุดตั้งแต่ปี 2020 และไม่เคยลดแรงต่อเนื่อง')
    expect(container).toHaveTextContent('20.0 เท่า')
    expect(screen.queryByRole('table')).toBeNull()
    expect(screen.queryByTestId('fall')).toBeNull()
  })

  it('still shows the margins without prices, and the day of old figures', async () => {
    answer({ prices: [], earnings: null, missing: ['prices', 'market_value'], is_old: true })
    render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText(/ยังดึงราคาย้อนหลังไม่ได้/)).toBeInTheDocument()
    expect(screen.getByText(/ของวันที่ 4 ม.ค. 2027/)).toBeInTheDocument()
    expect(screen.getAllByTestId('plot')).toHaveLength(1)
  })

  it('holds a cyclical company against its book value and its debt on a usual profit', async () => {
    answer({
      book_value: { now: 0.61, usual: 1.16, lowest: 0.55, highest: 3.62, beats_pct: 3.1, since: '2010-05-31' },
      debt: { net_debt: 5.9e9, years_now: 10.4, years_at_average: 2.2, weakest_profit: -0.6e9 },
    })
    const first = render(<MarginCycle ticker="T01" />)
    expect(await screen.findByRole('region', { name: /P\/B/ })).toHaveTextContent('ตอนนี้ 0.61 เท่า สูงกว่า 3% ของไตรมาสตั้งแต่ปี 2010 · ค่ากลาง 1.16 เท่า (ขีดบนแถบ)ต่ำสุด 0.55สูงสุด 3.62')
    const debt = screen.getByRole('region', { name: 'หนี้เทียบกำไรปกติ' })
    expect(debt).toHaveTextContent('หนี้สุทธิ$5.9 พันล้านจ่ายด้วยกำไรปีล่าสุดทั้งหมดใช้ 10.4 ปีจ่ายด้วยกำไรเฉลี่ย 5 ปีใช้ 2.2 ปี')
    expect(debt).toHaveTextContent('ปีที่แย่ที่สุดใน 5 ปี ขาดทุน $0.6 พันล้าน')
    first.unmount()
    answer({
      book_value: { now: 0.5, usual: 1, lowest: 0.6, highest: 2, beats_pct: 0, since: '2010-05-31' },
      debt: { net_debt: -70e9, years_now: null, years_at_average: -1, weakest_profit: 1e9 },
    })
    render(<MarginCycle ticker="T01" />)
    expect(await screen.findByRole('region', { name: /P\/B/ })).toHaveTextContent('ต่ำกว่าทุกไตรมาสตั้งแต่ปี 2010')
    expect(screen.getByRole('region', { name: 'หนี้เทียบกำไรปกติ' })).toHaveTextContent('เงินสดมากกว่าหนี้ $70.0 พันล้าน')
  })

  it('names the other margin of a company without a gross profit and says where the line is cut', async () => {
    answer({ basis: 'operating', margins: FOUND.margins.map((m, i) => ({ ...m, pct: i === 1 ? -157.7 : m.pct })) })
    const { container } = render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText(/วาดไว้ที่ −100%/)).toBeInTheDocument()
    expect(container).toHaveTextContent('อัตรากำไรจากการดำเนินงาน 4 ไตรมาสล่าสุด 50.0%')
    expect(container).toHaveTextContent('บริษัทนี้ไม่แจ้งกำไรขั้นต้น')
    expect(screen.queryByRole('region', { name: /P\/B/ })).toBeNull()
  })

  it('says why there is nothing to show', async () => {
    const none = { margins: [], falls: [], prices: [], earnings: null, beats_pct: null, is_cyclical: false }
    answer({ ...none, status: 'no_gross_profit' })
    const first = render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText(/ไม่มีตัวเลขกำไรที่ใช้เทียบได้/)).toBeInTheDocument()
    first.unmount()
    answer({ ...none, status: 'too_few_quarters' })
    const second = render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText(/ไม่ถึง 20 ไตรมาส/)).toBeInTheDocument()
    second.unmount()
    vi.spyOn(api, 'getMarginCycle').mockRejectedValue(new Error('down'))
    render(<MarginCycle ticker="T01" />)
    expect(await screen.findByText(/ดึงงบย้อนหลังไม่ได้/)).toBeInTheDocument()
  })
})
