import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { api } from '../../api/client'
import type { PortfolioCalendarDTO } from '../../api/types'
import CalendarTab from './CalendarTab'
import { economicCalendar, economicEvent, stockCalendar, stockEvent } from './calendarFixtures'

vi.mock('../../api/client', () => ({ api: { getPortfolioCalendar: vi.fn(), getEconomicCalendar: vi.fn() } }))

function Address() {
  return <output>{useLocation().pathname}</output>
}
const page = (portfolioId = 'default') => (
  <MemoryRouter>
    <CalendarTab portfolioId={portfolioId} />
    <Address />
  </MemoryRouter>
)
const comingUp = () => within(screen.getByRole('region', { name: 'กำลังจะมาถึง' }))

describe('CalendarTab', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.getPortfolioCalendar).mockResolvedValue(stockCalendar([stockEvent('AAPL', 3), stockEvent('OLD', -2)]))
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([economicEvent('ผลประชุมดอกเบี้ย Fed', 1)]))
  })

  it('lists stock and economic dates together, soonest first, and filters them', async () => {
    render(page())
    await comingUp().findByText('AAPL ประกาศงบ')
    await comingUp().findByText('ผลประชุมดอกเบี้ย Fed')
    const rows = comingUp().getAllByRole('listitem').map((r) => r.textContent)
    expect(rows).toHaveLength(2)
    expect(rows[0]).toContain('ผลประชุมดอกเบี้ย Fed')
    await userEvent.click(screen.getByRole('button', { name: 'หุ้นของฉัน' }))
    expect(comingUp().queryByText('ผลประชุมดอกเบี้ย Fed')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'เศรษฐกิจ' }))
    expect(comingUp().queryByText('AAPL ประกาศงบ')).not.toBeInTheDocument()
  })

  it('explains an economic date with its Thai time and official page', async () => {
    render(page())
    await userEvent.click(await comingUp().findByRole('button', { name: /ผลประชุมดอกเบี้ย Fed/ }))
    const dialog = within(screen.getByRole('dialog'))
    expect(dialog.getByText('เหตุผลของ ผลประชุมดอกเบี้ย Fed')).toBeInTheDocument()
    expect(dialog.getByText(/เวลา 02:00 น. ตามเวลาไทย/)).toBeInTheDocument()
    expect(dialog.getByRole('link', { name: 'Federal Reserve' })).toHaveAttribute('href', 'https://www.federalreserve.gov/')
  })

  it('opens the stock page of a stock date', async () => {
    render(page())
    await userEvent.click(await comingUp().findByRole('button', { name: /AAPL/ }))
    expect(screen.getByText('/equity/AAPL')).toBeInTheDocument()
  })

  it('keeps each half when the other one fails, and tries again', async () => {
    vi.mocked(api.getPortfolioCalendar).mockRejectedValueOnce(new Error('503'))
    render(page())
    expect(await screen.findByText('โหลดวันสำคัญของหุ้นไม่สำเร็จ')).toBeInTheDocument()
    expect(await comingUp().findByText('ผลประชุมดอกเบี้ย Fed')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ลองใหม่' }))
    expect(await comingUp().findByText('AAPL ประกาศงบ')).toBeInTheDocument()
  })

  it('shows stocks when the economic half fails', async () => {
    vi.mocked(api.getEconomicCalendar).mockRejectedValue(new Error('503'))
    render(page())
    expect(await comingUp().findByText('AAPL ประกาศงบ')).toBeInTheDocument()
    expect(await screen.findByText('โหลดวันประกาศเศรษฐกิจไม่สำเร็จ')).toBeInTheDocument()
  })

  it('drops an old portfolio answer that comes late', async () => {
    let answer: (data: PortfolioCalendarDTO) => void = () => {}
    vi.mocked(api.getPortfolioCalendar).mockImplementation((id) =>
      id === 'growth' ? Promise.resolve(stockCalendar([stockEvent('NEW', 2)])) : new Promise((resolve) => { answer = resolve }))
    const { rerender } = render(page('default'))
    rerender(page('growth'))
    await comingUp().findByText('NEW ประกาศงบ')
    await act(async () => answer(stockCalendar([stockEvent('LATE', 1)])))
    expect(comingUp().queryByText('LATE ประกาศงบ')).not.toBeInTheDocument()
    expect(comingUp().getByText('NEW ประกาศงบ')).toBeInTheDocument()
  })

  it('folds a busy day and lists all of it on request', async () => {
    vi.mocked(api.getPortfolioCalendar).mockResolvedValue(stockCalendar(['A', 'B', 'C', 'D'].map((t) => stockEvent(t, 0))))
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([]))
    render(page())
    await userEvent.click(await screen.findByRole('button', { name: /ดูทั้งหมด 4 รายการ/ }))
    expect(within(screen.getByRole('dialog')).getAllByRole('listitem')).toHaveLength(4)
  })

  it('tells which schedules are old, missing or running out', async () => {
    const source = { source_id: 'x', fetched_at: '2026-12-20T00:00:00Z', last_date: '2027-12-15' }
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([], [
      { ...source, name: 'Fed', status: 'saved' },
      { ...source, name: 'BOJ', status: 'missing' },
      { ...source, name: 'ตารางประจำปี', status: 'ending' },
      { ...source, name: 'ECB', status: 'current' },
    ]))
    render(page())
    expect(await screen.findByText(/Fed: อ่านเว็บไม่ได้ตอนนี้ ใช้ข้อมูลที่อ่านไว้วันที่ 20 ธ.ค. 2569/)).toBeInTheDocument()
    expect(screen.getByText(/BOJ: อ่านเว็บไม่ได้/)).toBeInTheDocument()
    expect(screen.getByText(/ตารางประจำปี: มีวันประกาศถึง 15 ธ.ค. 2570/)).toBeInTheDocument()
    expect(screen.queryByText(/ECB/)).not.toBeInTheDocument()
  })
})
