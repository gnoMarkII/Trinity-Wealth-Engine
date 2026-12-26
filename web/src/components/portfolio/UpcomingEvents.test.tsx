import { render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import { api } from '../../api/client'
import type { DividendRoundDTO } from '../../api/types'
import { economicCalendar, economicEvent, stockCalendar, stockEvent } from '../digest/calendarFixtures'
import UpcomingEvents from './UpcomingEvents'

vi.mock('../../api/client', () => ({ api: { getPortfolioCalendar: vi.fn(), getEconomicCalendar: vi.fn() } }))

const show = () => render(<MemoryRouter><UpcomingEvents portfolioId="growth" /></MemoryRouter>)

describe('UpcomingEvents', () => {
  beforeEach(() => vi.resetAllMocks())

  it('shows the next three stock dates and two economic dates', async () => {
    vi.mocked(api.getPortfolioCalendar).mockResolvedValue(
      stockCalendar([stockEvent('E', 9), stockEvent('PAST', -1), stockEvent('B', 2), stockEvent('A', 1), stockEvent('C', 3)]))
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(
      economicCalendar([economicEvent('CPI', 5), economicEvent('GDP', 6), economicEvent('PPI', 7)]))
    show()
    await screen.findByText('A ประกาศงบ')
    await screen.findByText('CPI')
    expect(screen.getAllByRole('listitem').map((r) => r.textContent!.split(/\d/)[0])).toEqual(
      ['A ประกาศงบ', 'B ประกาศงบ', 'C ประกาศงบ', 'CPI', 'GDP'])
    expect(screen.getByRole('link', { name: 'A ประกาศงบ' })).toHaveAttribute('href', '/equity/A')
    expect(screen.getByRole('link', { name: 'ดูปฏิทินทั้งหมด' })).toHaveAttribute('href', '/digest?tab=calendar&portfolio=growth')
    expect(api.getPortfolioCalendar).toHaveBeenCalledWith('growth')
  })

  it('says when dividends will be paid, one line per day, without those already due', async () => {
    vi.useFakeTimers({ toFake: ['Date'], now: new Date(2026, 11, 26, 23, 30) })
    try {
      vi.mocked(api.getPortfolioCalendar).mockResolvedValue(stockCalendar([]))
      vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([]))
      const round = (symbol: string, pay_date: string) => ({ symbol, pay_date }) as DividendRoundDTO
      render(<MemoryRouter><UpcomingEvents portfolioId="growth" dividends={[
        round('LATE', '2027-01-05'), round('AAA', '2026-12-28'), round('DUE', '2026-12-25'), round('BBB', '2026-12-28'),
      ]} /></MemoryRouter>)
      const lines = (await screen.findAllByRole('listitem')).map((r) => r.textContent)
      expect(lines).toHaveLength(2)
      expect(lines[0]).toMatch(/^AAA, BBB จ่ายปันผล.*อีก 2 วัน$/)
      expect(lines[1]).toMatch(/^LATE จ่ายปันผล.*อีก 10 วัน$/)
    } finally {
      vi.useRealTimers()
    }
  })

  it('says which half failed and which stocks could not be read', async () => {
    vi.mocked(api.getPortfolioCalendar).mockRejectedValueOnce(new Error('503'))
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([economicEvent('CPI', 5)]))
    const { unmount } = show()
    expect(await screen.findByText('CPI')).toBeInTheDocument()
    expect(await screen.findByText('โหลดไม่สำเร็จ')).toBeInTheDocument()
    expect(screen.queryByText('ยังไม่มีวันที่ประกาศแล้ว')).not.toBeInTheDocument()
    unmount()
    vi.mocked(api.getPortfolioCalendar).mockResolvedValue(stockCalendar([stockEvent('A', 1)], ['UNH']))
    show()
    expect(await screen.findByText('อ่านวันของหุ้นบางตัวไม่ได้: UNH')).toBeInTheDocument()
  })

  it('shows one half while the other is slow', async () => {
    vi.mocked(api.getPortfolioCalendar).mockReturnValue(new Promise(() => {}))
    vi.mocked(api.getEconomicCalendar).mockResolvedValue(economicCalendar([economicEvent('CPI', 5)]))
    show()
    expect(await screen.findByText('CPI')).toBeInTheDocument()
    expect(screen.getByText('กำลังโหลด...')).toBeInTheDocument()
  })

  it('stays away when there is nothing to show', async () => {
    vi.mocked(api.getPortfolioCalendar).mockResolvedValue(stockCalendar([]))
    vi.mocked(api.getEconomicCalendar).mockRejectedValue(new Error('503'))
    const { container } = show()
    await waitFor(() => expect(api.getEconomicCalendar).toHaveBeenCalled())
    await Promise.resolve()
    expect(container).toBeEmptyDOMElement()
  })
})
