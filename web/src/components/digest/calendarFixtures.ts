import type { CalendarEventDTO, EconomicCalendarDTO, EconomicEventDTO, PortfolioCalendarDTO } from '../../api/types'

const DAY = 86_400_000

export const dateIn = (days: number) => {
  const d = new Date(Date.now() + days * DAY)
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

export const stockEvent = (ticker: string, days: number, changes: Partial<CalendarEventDTO> = {}): CalendarEventDTO => ({
  ticker, company_name: `${ticker} Inc.`, event_type: 'earnings', event_date: dateIn(days), days_until: days, bucket: 'holding', ...changes,
})

export const economicEvent = (title: string, days: number, changes: Partial<EconomicEventDTO> = {}): EconomicEventDTO => ({
  kind: title, title, why: `เหตุผลของ ${title}`, country: 'US', importance: 'high', event_date: dateIn(days), event_time: '02:00',
  local_date: dateIn(days - 1), days_until: days, may_move: false, source_name: 'Federal Reserve', source_url: 'https://www.federalreserve.gov/', ...changes,
})

export const stockCalendar = (events: CalendarEventDTO[], tickers_failed: string[] = []): PortfolioCalendarDTO => ({
  generated_at: '2026-12-24T00:00:00Z', events, tickers_fetched: events.length, tickers_failed,
})

export const economicCalendar = (events: EconomicEventDTO[], sources: EconomicCalendarDTO['sources'] = []): EconomicCalendarDTO => ({
  generated_at: '2026-12-24T00:00:00Z', events, sources,
})
