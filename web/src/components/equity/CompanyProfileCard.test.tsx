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
const answer = (more: Partial<CompanyProfileDTO> = {}) => vi.spyOn(api, 'getCompanyProfile').mockResolvedValue({ ...PROFILE, ...more })

describe('CompanyProfileCard', () => {
  beforeEach(() => vi.restoreAllMocks())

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
