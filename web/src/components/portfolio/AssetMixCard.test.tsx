import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { ActualHoldingDTO, PerformanceSnapshotDTO } from '../../api/types'
import { PLOT_HEIGHT } from '../../lib/plotScale'
import AssetMixCard from './AssetMixCard'

vi.mock('../../api/client', () => ({ api: { getActualPerformance: vi.fn() } }))

const holding = (symbol: string, asset_type: string, market_value_thb: number | null, unrealized_pnl_percent: number | null) =>
  ({ symbol, asset_type, market_value_thb, unrealized_pnl_percent }) as ActualHoldingDTO
const holdings = [
  holding('CASH_THB', 'Cash', 10_000, 0),
  holding('MSFT', 'Stock', 60_000, 22.49),
  holding('GOLD-99.99', 'Gold', 30_000, -10.33),
  holding('SOLD', 'Stock', 0, null),
  holding('UNPRICED', 'Fund', null, null),
]

const recorded = (Date: string, values: Record<string, number> | null, changes: Partial<PerformanceSnapshotDTO> = {}): PerformanceSnapshotDTO => ({
  Date, Total_NAV: 100, Total_Cost: 90, Unrealized_PnL: 10, Cash_Balance: 0, Asset_Class_Values_THB: values, ...changes,
})

const card = () => screen.getByRole('region', { name: 'สัดส่วนสินทรัพย์' })
const tiles = () => within(screen.getByRole('list', { name: 'สัดส่วนของแต่ละตัว' })).getAllByRole('listitem')
const textOf = (element: Element) => element.textContent!.trim()

/** Opens the view of all days recorded. */
async function openHistory(...rows: PerformanceSnapshotDTO[]) {
  vi.mocked(api.getActualPerformance).mockResolvedValue(rows)
  render(<AssetMixCard portfolioId="growth" holdings={holdings} />)
  fireEvent.click(screen.getByRole('button', { name: 'ย้อนหลัง' }))
  await waitFor(() => expect(screen.queryByText('กำลังโหลด...')).not.toBeInTheDocument())
  return {
    keys: () => within(card()).getAllByRole('listitem').map(textOf),
    areas: () => Array.from(card().querySelectorAll('path[stroke="#ffffff"]')),
    pointAt: (share: number) => {
      const plot = screen.getByTestId('plot')
      vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 100 } as DOMRect)
      fireEvent.pointerMove(plot, { clientX: share * 100 })
    },
  }
}

describe('AssetMixCard', () => {
  beforeEach(() => {
    vi.mocked(api.getActualPerformance).mockReset()
  })

  it('shows every holding once, cash among them, as large as its share', () => {
    render(<AssetMixCard portfolioId="default" holdings={holdings} />)

    expect(tiles().map(textOf)).toEqual(['MSFT60.0% (+22.5%)', 'GOLD-99.9930.0% (−10.3%)', 'CASH_THB10.0%'])
    const areas = tiles().map(({ style }) => parseFloat(style.width) * parseFloat(style.height))
    const room = areas.reduce((sum, area) => sum + area, 0)
    expect(areas.map((area) => Number((area / room).toFixed(6)))).toEqual([0.6, 0.3, 0.1])
    expect(screen.getByText('รวม 100,000 บาท')).toBeInTheDocument()
    expect(within(card()).getAllByRole('list')[0]).toHaveTextContent(/^ขาดทุนเกิน 5%กำไรเกิน 5%ไม่มีกำไรขาดทุนให้เทียบ$/)
    expect(api.getActualPerformance).not.toHaveBeenCalled()
  })

  it('tells more about the tile under the pointer', () => {
    render(<AssetMixCard portfolioId="default" holdings={holdings} />)
    const [msft, , cash] = tiles()

    fireEvent.pointerEnter(msft!)
    expect(screen.getByText('MSFT (หุ้น) 60,000 บาท คิดเป็น 60.0% กำไรเทียบต้นทุน +22.5%')).toBeInTheDocument()
    fireEvent.pointerLeave(msft!)
    expect(screen.getByText('รวม 100,000 บาท')).toBeInTheDocument()
    fireEvent.pointerDown(cash!, { pointerType: 'touch' })
    fireEvent.pointerLeave(cash!, { pointerType: 'touch' })
    expect(screen.getByText('CASH_THB (เงินสด) 10,000 บาท คิดเป็น 10.0%')).toBeInTheDocument()
  })

  it('shows no gain for the parts of a provident fund, and no colours to explain then', () => {
    render(<AssetMixCard portfolioId="pvd" holdings={[holding('PVD_SINSA_FI', 'PVD', 300, 23.38), holding('PVD_SINSA_GOLD', 'PVD', 100, 23.38)]} />)
    expect(tiles().map(textOf)).toEqual(['PVD_SINSA_FI75.0%', 'PVD_SINSA_GOLD25.0%'])
    expect(within(card()).getAllByRole('list')).toHaveLength(1)
  })

  it('reads the recorded days once their view is opened, and tells the classes apart', async () => {
    const { keys, areas, pointAt } = await openHistory(
      recorded('2026-12-22', { Gold: 50, Stock: 50, Fund: 100 }),
      recorded('2026-12-23', { Gold: 9, Stock: 1, Fund: 0 }),
      recorded('2026-12-23', { Gold: 30, Stock: 60, Cash: 10, Fund: 0 }),
    )

    expect(api.getActualPerformance).toHaveBeenCalledExactlyOnceWith(undefined, 'growth')
    expect(keys()).toEqual(['23 ธ.ค. 2026', 'หุ้น 60.0%', 'ทอง 30.0%', 'กองทุน 0.0%', 'เงินสด 10.0%'])
    expect(new Set(areas().map((area) => area.getAttribute('fill'))).size).toBe(4)
    pointAt(0)
    expect(keys()).toEqual(['22 ธ.ค. 2026', 'หุ้น 25.0% (50 บาท)', 'ทอง 25.0% (50 บาท)', 'กองทุน 50.0% (100 บาท)', 'เงินสด 0.0% (0 บาท)'])
  })

  it('fills the whole height on every day', async () => {
    const { areas } = await openHistory(recorded('2026-12-22', { Stock: 1, Gold: 2 }), recorded('2026-12-23', { Stock: 3, Gold: 1 }))
    const heights = areas().map((area) => area.getAttribute('d')!.match(/[\d.]+ [\d.]+/g)!.map((point) => Number(point.split(' ')[1])))
    const [stockOnFirst, stockOnLast] = [Number((PLOT_HEIGHT * (2 / 3)).toFixed(1)), PLOT_HEIGHT / 4]
    // Along the upper edge, and back along the lower one
    expect(heights).toEqual([
      [stockOnFirst, stockOnLast, PLOT_HEIGHT, PLOT_HEIGHT],
      [0, 0, stockOnLast, stockOnFirst],
    ])
  })

  it('leaves a gap where a day has no classes, instead of guessing them', async () => {
    const { keys, areas, pointAt } = await openHistory(
      recorded('2026-12-20', { Stock: 1 }),
      recorded('2026-12-21', { Stock: 1 }),
      recorded('2026-12-22', null),
      recorded('2026-12-23', {}),
      recorded('2026-12-24', { Stock: 1 }),
    )
    expect(areas()).toHaveLength(1)
    expect(areas()[0]!.getAttribute('d')!.match(/M/g)).toHaveLength(2)
    pointAt(0.5)
    expect(keys()).toEqual(['22 ธ.ค. 2026', 'หุ้น', 'ไม่มีข้อมูลสัดส่วนของวันนี้'])
  })

  it('names a class it does not know as it was recorded', async () => {
    const { keys } = await openHistory(recorded('2026-12-22', { Stock: 1, Bond: 1 }), recorded('2026-12-23', { Stock: 1, Bond: 3 }))
    expect(keys()).toEqual(['23 ธ.ค. 2026', 'หุ้น 25.0%', 'Bond 75.0%'])
  })

  it('says since when cash is recorded, and on which days the classes do not add up', async () => {
    const days = ['2026-11-13', '2026-11-14', '2026-11-15', '2026-11-16']
    await openHistory(
      ...days.map((day, i) => recorded(day, { Stock: 90, Cash: 10 }, { Cash_Balance: i < 2 ? 0 : 10, coverage_warning: `ต่างกัน ${i}` })),
    )
    expect(screen.getByText('ระบบเริ่มบันทึกเงินสดเมื่อ พ.ย. 2026')).toBeInTheDocument()
    const warnings = screen.getByText('บางวันยอดรวมของแต่ละประเภทไม่ตรงกับมูลค่าพอร์ต').parentElement!
    expect(within(warnings).getAllByRole('listitem').map(textOf)).toEqual(['14 พ.ย. 2026: ต่างกัน 1', '15 พ.ย. 2026: ต่างกัน 2', '16 พ.ย. 2026: ต่างกัน 3'])
  })

  it('says nothing about cash that was there from the first day', async () => {
    await openHistory(recorded('2026-12-22', { Cash: 1 }, { Cash_Balance: 1 }), recorded('2026-12-23', { Cash: 1 }, { Cash_Balance: 1 }))
    expect(screen.queryByText(/ระบบเริ่มบันทึกเงินสด/)).not.toBeInTheDocument()
    expect(screen.queryByText(/บางวันยอดรวม/)).not.toBeInTheDocument()
  })

  it.each([
    ['nothing was recorded', []],
    ['no day has its classes', [recorded('2026-12-22', null), recorded('2026-12-23', null)]],
    ['there is only one day', [recorded('2026-12-23', { Stock: 1 })]],
  ])('says that there is no history yet when %s', async (_, rows) => {
    await openHistory(...rows)
    expect(screen.getByText(/ยังไม่มีประวัติสัดส่วนให้แสดง/)).toBeInTheDocument()
    expect(screen.queryByTestId('plot')).not.toBeInTheDocument()
  })

  it('says so when the history does not load', async () => {
    vi.mocked(api.getActualPerformance).mockRejectedValue(new Error('down'))
    render(<AssetMixCard portfolioId="default" holdings={holdings} />)
    fireEvent.click(screen.getByRole('button', { name: 'ย้อนหลัง' }))
    expect(await screen.findByText('โหลดประวัติสัดส่วนไม่สำเร็จ')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ตอนนี้' }))
    expect(tiles()).toHaveLength(3)
  })
})
