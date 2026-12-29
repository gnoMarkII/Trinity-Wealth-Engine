import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { CompanyProfileDTO } from '../../api/types'
import { CompanyProfileCard } from './CompanyProfileCard'

const PROFILE: CompanyProfileDTO = {
  ticker: 'T01', industry: 'Test Makers', summary_th: 'บริษัททดสอบขายของทดสอบ', business: 'Sells test goods.', revenue_year: '2026-12-31',
  revenue_parts: [
    { kind: 'segment', name: 'Shops', percent: 70.5 }, { kind: 'segment', name: null, percent: 29.5 }, { kind: 'place', name: 'Testland', percent: 100 },
  ],
  missing: [], checked_at: '2027-01-04T00:00:00+00:00',
}
const FLOW: NonNullable<CompanyProfileDTO['income_flow']> = {
  currency: 'USD', year_end: '2026-12-31', revenue: 1e9, revenue_change_pct: 12, split_fits: true,
  stages: [{ kind: 'net', amount: 1e8, change_pct: null, margin_pct: 10, items: [{ kind: 'cost', label: 'Costs', amount: -9e8, change_pct: 3 }] }],
}
const LOSS = { ...FLOW, stages: [{ kind: 'net' as const, amount: -1e8, change_pct: null, margin_pct: -10, items: [{ kind: 'cost' as const, label: 'Costs', amount: -1.1e9, change_pct: 3 }] }] }
const wide = (width: number) => vi.stubGlobal('ResizeObserver', class {
  tell: (entries: unknown[]) => void
  constructor(tell: (entries: unknown[]) => void) { this.tell = tell }
  observe() { this.tell([{ contentRect: { width } }]) }
  disconnect() {}
})
const answer = (more: Partial<CompanyProfileDTO> = {}) => vi.spyOn(api, 'getCompanyProfile').mockResolvedValue({ ...PROFILE, ...more })

describe('CompanyProfileCard', () => {
  beforeEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals() })

  it('tells what the company does and where its revenue comes from', async () => {
    answer()
    render(<CompanyProfileCard ticker="T01" />)
    expect(screen.getByRole('status')).toHaveTextContent('กำลังอ่านข้อมูลบริษัท')
    expect(await screen.findByText('บริษัททดสอบขายของทดสอบ')).toBeInTheDocument()
    expect(screen.getByText('ปีบัญชีถึง 31 ธ.ค. 2026')).toBeInTheDocument()
    expect(screen.getByText('Shops')).toBeInTheDocument()
    expect(screen.getByText('อื่น ๆ หรือไม่ได้แยกไว้')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'สินค้า' })).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'พื้นที่' }))
    expect(screen.getByText('Testland')).toBeInTheDocument()
    expect(screen.queryByText('Shops')).not.toBeInTheDocument()
  })

  it('draws the way from revenue to profit, with the same figures as a list', async () => {
    wide(900)
    answer({ income_flow: FLOW })
    const { container } = render(<CompanyProfileCard ticker="T01" />)
    const list = await screen.findByRole('list', { name: 'จากรายได้ถึงกำไร' })
    expect(list).toHaveTextContent('รายได้+12%$1.0Bต้นทุนขาย+3%−$900.0Mกำไรสุทธิ$100.0M')
    await waitFor(() => expect(list.parentElement).toHaveClass('sr-only'))
    expect(container.querySelector('svg')).toHaveTextContent('Shops')
    await userEvent.click(screen.getByRole('button', { name: 'พื้นที่' }))
    expect(container.querySelector('svg')).toHaveTextContent('Testland')
  })

  it('shows only the list on a phone and in a year with a loss', async () => {
    wide(340)
    answer({ income_flow: FLOW })
    const { container, unmount } = render(<CompanyProfileCard ticker="T01" />)
    expect((await screen.findByRole('list', { name: 'จากรายได้ถึงกำไร' })).parentElement).not.toHaveClass('sr-only')
    expect(container.querySelector('svg')).toBeNull()
    unmount()
    wide(900)
    answer({ income_flow: LOSS })
    const loss = render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText('ปีนี้ขาดทุน ค่าใช้จ่ายมากกว่ารายได้')).toBeInTheDocument()
    expect(screen.getByText('ขาดทุนสุทธิ')).toBeInTheDocument()
    expect(screen.getByText('สุทธิ −10.0%')).toBeInTheDocument()
    expect(loss.container.querySelector('svg')).toBeNull()
  })

  it('keeps apart a split of another revenue, and works without any split', async () => {
    wide(900)
    answer({ income_flow: { ...FLOW, split_fits: false } })
    const { container, unmount } = render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText(/จึงแสดงแยกจากกัน/)).toBeInTheDocument()
    await waitFor(() => expect(container.querySelector('svg')).toBeInTheDocument())
    expect(container.querySelector('svg')).not.toHaveTextContent('Shops')
    expect(screen.getByRole('list', { name: 'สัดส่วนรายได้' })).not.toHaveClass('sr-only')
    unmount()
    answer({ income_flow: FLOW, revenue_parts: [] })
    render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByRole('list', { name: 'จากรายได้ถึงกำไร' })).toBeInTheDocument()
    expect(screen.queryByRole('list', { name: 'สัดส่วนรายได้' })).not.toBeInTheDocument()
  })

  it('shows the years when they are known and says when they could not be read', async () => {
    const years = [{ end: '2026-12-31', fiscal_year: 2026, return_pct: 20 }]
    answer({ advantage: { level: 'clear', high_pct: 15, high_years: 1, high_years_without_goodwill: 1, is_estimate: false, is_falling: false, years } })
    const { unmount } = render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByRole('heading', { name: 'ความได้เปรียบในการแข่งขัน' })).toBeInTheDocument()
    unmount()
    answer({ missing: ['advantage'] })
    render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText('ยังดึงงบย้อนหลังจาก SEC ไม่ได้')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'ความได้เปรียบในการแข่งขัน' })).toBeNull()
  })

  it('starts with names that a reader can understand', async () => {
    answer({ revenue_parts: [{ kind: 'segment', name: 'TBU', percent: 100 }, { kind: 'product', name: 'Test goods', percent: 100 }] })
    render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText('Test goods')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ธุรกิจ' }))
    expect(screen.getByText('TBU')).toBeInTheDocument()
  })

  it('shows the text of the company when there is no summary', async () => {
    answer({ summary_th: '', revenue_parts: [], missing: ['summary', 'revenue'] })
    render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText('Sells test goods.')).toBeInTheDocument()
    expect(screen.queryByText(/สรุปโดย AI/)).not.toBeInTheDocument()
    expect(screen.getByText('ยังดึงที่มาของรายได้จาก SEC ไม่ได้')).toBeInTheDocument()
  })

  it('goes away when there is nothing to tell, and says so when nothing could be read', async () => {
    answer({ summary_th: '', business: '', revenue_parts: [] })
    const { container, unmount } = render(<CompanyProfileCard ticker="T01" />)
    await waitFor(() => expect(container).toBeEmptyDOMElement())
    unmount()
    vi.spyOn(api, 'getCompanyProfile').mockRejectedValue(new Error('down'))
    render(<CompanyProfileCard ticker="T01" />)
    expect(await screen.findByText(/ดึงข้อมูลบริษัทไม่ได้ในตอนนี้/)).toBeInTheDocument()
  })
})
