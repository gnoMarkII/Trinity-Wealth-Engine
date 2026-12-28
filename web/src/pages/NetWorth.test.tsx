import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import type { NetWorthDTO } from '../api/types'
import NetWorth from './NetWorth'

const line = (over: Partial<NetWorthDTO['portfolios'][number]>) => ({
  portfolio_id: 'default', name: 'พอร์ตหลัก', value_thb: 600, share_pct: 60, oldest_day: '2026-12-24', newest_day: '2026-12-28',
  from_statement: false, out_of_date: [], without_price: [], ...over,
})
const DATA: NetWorthDTO = {
  total_thb: 1000, is_complete: true, unreadable: [],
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
    expect(await screen.findByText('฿1,000.00')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'รวมทุกพอร์ต' })).toBeInTheDocument()
    expect(screen.queryByText(/ใช้ได้ทันที/)).not.toBeInTheDocument() // nothing there
    expect(screen.getByText('ติดเงื่อนไข 40.0%').closest('li')).toHaveTextContent('หุ้นสหกรณ์฿100.00')
    expect(screen.getByRole('link', { name: 'กองทุน' })).toHaveAttribute('href', '/portfolio?portfolio_id=pvd')
    expect(screen.getByText('ราคา 24 ธ.ค. 2026 – 28 ธ.ค. 2026')).toBeInTheDocument()
    expect(screen.getByText('ใบแจ้งยอด 30 มิ.ย. 2026')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('says so when the total is short of something or figures are old', async () => {
    open({ ...DATA, is_complete: false, unreadable: ['พอร์ตเสีย'], portfolios: [line({ without_price: ['AAA'], out_of_date: ['BBB'] })] })
    expect(await screen.findByRole('heading', { name: 'รวมเท่าที่รู้ (ยังไม่ครบ)' })).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('อ่านไม่ได้: พอร์ตเสียยังไม่มีราคา: AAA')
    expect(screen.getByText('ราคาเก่าแล้ว: BBB')).toBeInTheDocument()
  })

  it('can be tried again after a failure', async () => {
    vi.spyOn(api, 'getNetWorth').mockRejectedValueOnce(new Error('x')).mockResolvedValueOnce(DATA)
    render(<MemoryRouter><NetWorth /></MemoryRouter>)
    fireEvent.click(await screen.findByRole('button', { name: 'ลองใหม่' }))
    expect(await screen.findByText('฿1,000.00')).toBeInTheDocument()
  })
})
