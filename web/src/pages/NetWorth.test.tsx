import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import type { NetWorthDTO, NetWorthItemDTO } from '../api/types'
import NetWorth from './NetWorth'

const line = (over: Partial<NetWorthDTO['portfolios'][number]>) => ({
  portfolio_id: 'default', name: 'พอร์ตหลัก', value_thb: 600, share_pct: 60, oldest_day: '2026-12-24', newest_day: '2026-12-28',
  from_statement: false, out_of_date: [], without_price: [], ...over,
})
const DATA: NetWorthDTO = {
  net_thb: 1000, assets_thb: 1000, debts_thb: 0, items: [], gold_price: null, months: null, change_thb: null, is_complete: true, unreadable: [],
  portfolios: [
    line({}),
    line({ portfolio_id: 'pvd', name: 'กองทุน', value_thb: 300, share_pct: 30, oldest_day: '2026-06-30', newest_day: '2026-06-30', from_statement: true }),
    line({ portfolio_id: 'coop', name: 'สหกรณ์', value_thb: 100, share_pct: 10, oldest_day: null, newest_day: null }),
  ],
  access: [
    { access: 'now', value_thb: 0, share_pct: 0, types: [] },
    { access: 'days', value_thb: 600, share_pct: 60, types: [{ asset_type: 'Stock', value_thb: 600 }] },
    { access: 'tied', value_thb: 400, share_pct: 40, types: [{ asset_type: 'PVD', value_thb: 300 }, { asset_type: 'Coop', value_thb: 100 }] },
  ],
}
const open = (data: NetWorthDTO) => {
  vi.spyOn(api, 'getNetWorth').mockResolvedValue(data)
  render(<MemoryRouter><NetWorth /></MemoryRouter>)
}

describe('NetWorth', () => {
  beforeEach(() => vi.restoreAllMocks())

  it('shows the total, how soon it can be used and where it is', async () => {
    open(DATA)
    expect(await screen.findByRole('heading', { name: 'ยอดสุทธิ' })).toBeInTheDocument()
    expect(screen.getAllByText('฿1,000.00')).toHaveLength(2) // net and assets: nothing is owed
    expect(screen.queryByText(/ใช้ได้ทันที/)).not.toBeInTheDocument() // nothing there
    expect(screen.getByText('ติดเงื่อนไข 40.0%').closest('li')).toHaveTextContent('หุ้นสหกรณ์฿100.00')
    expect(screen.getByRole('link', { name: 'กองทุน' })).toHaveAttribute('href', '/portfolio?portfolio_id=pvd')
    expect(screen.getByText('ราคา 24 ธ.ค. 2026 – 28 ธ.ค. 2026')).toBeInTheDocument()
    expect(screen.getByText('ใบแจ้งยอด 30 มิ.ย. 2026')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('says so when the total is short of something or figures are old', async () => {
    open({ ...DATA, is_complete: false, unreadable: ['พอร์ตเสีย'], portfolios: [line({ without_price: ['AAA'], out_of_date: ['BBB'] })] })
    expect(await screen.findByRole('heading', { name: 'ยอดสุทธิเท่าที่รู้ (ยังไม่ครบ)' })).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('อ่านไม่ได้: พอร์ตเสียยังไม่มีราคา: AAA')
    expect(screen.getByText('ราคาเก่าแล้ว: BBB')).toBeInTheDocument()
  })

  it('can be tried again after a failure', async () => {
    vi.spyOn(api, 'getNetWorth').mockRejectedValueOnce(new Error('x')).mockResolvedValueOnce(DATA)
    render(<MemoryRouter><NetWorth /></MemoryRouter>)
    fireEvent.click(await screen.findByRole('button', { name: 'ลองใหม่' }))
    expect(await screen.findByRole('heading', { name: 'ยอดสุทธิ' })).toBeInTheDocument()
  })

  it('draws the months and tells what was only entered later', async () => {
    const month = (day: string, net: number, started: string[] = []) => ({ day, net_thb: net, assets_thb: net + 50, debts_thb: 50, started })
    open({ ...DATA, change_thb: -20, months: [month('2026-10-31', 900), month('2026-11-30', 920), month('2026-12-28', 1000, ['Demo house'])] })
    expect(await screen.findByText('−20')).toBeInTheDocument()
    const chart = within(screen.getByRole('region', { name: 'รายเดือน' }))
    expect(chart.getByRole('img', { name: 'กราฟยอดสุทธิรายเดือน จาก 900 เป็น 1,000 บาท' })).toBeInTheDocument()
    expect(chart.getByText(/เริ่มนับ Demo house/)).toHaveTextContent('ธ.ค. 2026')
    expect(chart.getByRole('row', { name: 'พ.ย. 2026 920 970 50' })).toBeInTheDocument()
    fireEvent.pointerMove(chart.getByTestId('plot'), { clientX: 0 })
    expect(chart.getByText('สิ้นเดือน ต.ค. 2026')).toBeInTheDocument()
  })

  it('says why there is no chart', async () => {
    open(DATA)
    expect(await screen.findByText(/อ่านยอดย้อนหลังไม่ได้/)).toBeInTheDocument()
    expect(screen.queryByText(/จากสิ้นเดือนก่อน/)).not.toBeInTheDocument()
  })

  const item = (over: Partial<NetWorthItemDTO> = {}): NetWorthItemDTO => ({
    item_id: 'i1', kind: 'debt', name: 'Demo loan', category: 'car_loan', closed_on: null, out_of_date: true,
    amounts: [{ day: '2026-08-01', amount_thb: 300, gold_baht: null }, { day: '2026-09-01', amount_thb: 250, gold_baht: null }],
    latest: { day: '2026-09-01', amount_thb: 250, gold_baht: null }, ...over,
  })

  it('adds an asset and shows the new totals', async () => {
    const add = vi.spyOn(api, 'addNetWorthItem').mockResolvedValue({ ...DATA, net_thb: 1500, items: [item({ kind: 'asset', name: 'Demo bank' })] })
    open(DATA)
    fireEvent.click(await screen.findByRole('button', { name: 'เพิ่มทรัพย์สิน' }))
    const dialog = within(screen.getByRole('dialog'))
    fireEvent.change(dialog.getByLabelText('ชื่อ'), { target: { value: 'Demo bank' } })
    fireEvent.change(dialog.getByLabelText('มูลค่า (บาท)'), { target: { value: '500.5' } })
    fireEvent.change(dialog.getByLabelText('ยอด ณ วันที่'), { target: { value: '2026-12-01' } })
    fireEvent.click(dialog.getByRole('button', { name: 'บันทึก' }))
    expect(await screen.findByText('฿1,500.00')).toBeInTheDocument()
    expect(add).toHaveBeenCalledWith({ kind: 'asset', name: 'Demo bank', category: 'bank', amount_thb: 500.5, day: '2026-12-01' })
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it('updates what is still owed and keeps the form open when it is refused', async () => {
    const set = vi.spyOn(api, 'setNetWorthAmount').mockRejectedValue(new Error('วันที่ต้องไม่อยู่ในอนาคต'))
    open({ ...DATA, items: [item()] })
    const debts = within(await screen.findByRole('region', { name: 'หนี้สิน' }))
    expect(debts.getByText('ยอดเก่ากว่า 3 เดือน')).toBeInTheDocument()
    fireEvent.click(debts.getByRole('button', { name: 'อัปเดตยอด Demo loan' }))
    const dialog = within(screen.getByRole('dialog'))
    fireEvent.change(dialog.getByLabelText('ยอดหนี้คงเหลือ (บาท)'), { target: { value: '200' } })
    fireEvent.click(dialog.getByRole('button', { name: 'บันทึก' }))
    expect(await dialog.findByText('วันที่ต้องไม่อยู่ในอนาคต')).toBeInTheDocument()
    expect(set).toHaveBeenCalledWith('i1', expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/), 200)
  })

  const ring = item({
    kind: 'asset', name: 'Demo ring', category: 'gold_ornament', out_of_date: false,
    amounts: [{ day: '2026-12-01', amount_thb: 25000, gold_baht: 0.5 }], latest: { day: '2026-12-28', amount_thb: 26000, gold_baht: 0.5 },
  })

  it('takes gold by its weight', async () => {
    const add = vi.spyOn(api, 'addNetWorthGold').mockResolvedValue({ ...DATA, items: [ring], gold_price: { day: '2026-12-28', buy_thb: 52000 } })
    const set = vi.spyOn(api, 'setNetWorthGold').mockResolvedValue(DATA)
    open(DATA)
    fireEvent.click(await screen.findByRole('button', { name: 'เพิ่มทรัพย์สิน' }))
    let dialog = within(screen.getByRole('dialog'))
    fireEvent.change(dialog.getByLabelText('ชื่อ'), { target: { value: 'Demo ring' } })
    fireEvent.change(dialog.getByLabelText('ประเภท'), { target: { value: 'gold_ornament' } })
    expect(dialog.queryByLabelText('ยอด ณ วันที่')).not.toBeInTheDocument()
    fireEvent.change(dialog.getByLabelText('น้ำหนัก (บาททอง)'), { target: { value: '0.5' } })
    fireEvent.click(dialog.getByRole('button', { name: 'บันทึก' }))
    const assets = within(await screen.findByRole('region', { name: 'ทรัพย์สินอื่น' }))
    expect(await assets.findByText('0.5 บาททอง × ฿52,000.00')).toBeInTheDocument()
    expect(assets.getByText('฿26,000.00')).toBeInTheDocument()
    expect(assets.getByText('ทองรูปพรรณ · ราคารับซื้อ 28 ธ.ค. 2026')).toBeInTheDocument()
    expect(add).toHaveBeenCalledWith('Demo ring', 0.5)

    fireEvent.click(assets.getByRole('button', { name: 'แก้น้ำหนัก Demo ring' }))
    dialog = within(screen.getByRole('dialog'))
    fireEvent.change(dialog.getByLabelText('น้ำหนัก (บาททอง)'), { target: { value: '1' } })
    fireEvent.click(dialog.getByRole('button', { name: 'บันทึก' }))
    await waitFor(() => expect(set).toHaveBeenCalledWith('i1', 1))
  })

  it('does not turn gold into something counted in baht', async () => {
    open({ ...DATA, items: [ring] })
    fireEvent.click(await screen.findByRole('button', { name: 'แก้ชื่อหรือประเภท', hidden: true }))
    expect(within(screen.getByRole('dialog')).getAllByRole('option').map((o) => o.textContent)).toEqual(['ทองรูปพรรณ'])
  })

  it('asks before an amount or an item is deleted', async () => {
    const ask = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValue(true)
    const removeAmount = vi.spyOn(api, 'removeNetWorthAmount').mockResolvedValue({ ...DATA, items: [item()] })
    const removeItem = vi.spyOn(api, 'deleteNetWorthItem').mockResolvedValue(DATA)
    open({ ...DATA, items: [item()] })
    fireEvent.click(await screen.findByRole('button', { name: 'ลบทั้งรายการ', hidden: true }))
    expect(ask).toHaveBeenCalledTimes(1)
    expect(removeItem).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'ลบยอดวันที่ 1 ส.ค. 2026', hidden: true }))
    await waitFor(() => expect(removeAmount).toHaveBeenCalledWith('i1', '2026-08-01'))
    await waitFor(() => expect(screen.getByRole('button', { name: 'ลบทั้งรายการ', hidden: true })).toBeEnabled())
    fireEvent.click(screen.getByRole('button', { name: 'ลบทั้งรายการ', hidden: true }))
    await waitFor(() => expect(removeItem).toHaveBeenCalledWith('i1'))
  })

  it('keeps closed items apart and can open them again', async () => {
    const reopen = vi.spyOn(api, 'closeNetWorthItem').mockResolvedValue(DATA)
    open({ ...DATA, items: [item({ closed_on: '2026-10-01', out_of_date: false })] })
    expect(await screen.findByText('ปิดแล้ว 1 รายการ')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'อัปเดตยอด Demo loan', hidden: true })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'เปิดใหม่', hidden: true }))
    await waitFor(() => expect(reopen).toHaveBeenCalledWith('i1', null))
  })
})
