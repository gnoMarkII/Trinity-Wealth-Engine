import type { CalendarEventDTO, EconomicEventDTO } from '../../api/types'

export type CalendarItem =
  | { kind: 'stock'; date: string; daysUntil: number; event: CalendarEventDTO }
  | { kind: 'economy'; date: string; daysUntil: number; event: EconomicEventDTO }

export const stockItems = (events: CalendarEventDTO[] = []): CalendarItem[] =>
  events.map((event) => ({ kind: 'stock', date: event.event_date, daysUntil: event.days_until, event }))

export const economyItems = (events: EconomicEventDTO[] = []): CalendarItem[] =>
  events.map((event) => ({ kind: 'economy', date: event.event_date, daysUntil: event.days_until, event }))

export const upcoming = (items: CalendarItem[]): CalendarItem[] =>
  items.filter((i) => i.daysUntil >= 0).sort((a, b) => a.daysUntil - b.daysUntil)

export const itemKey = (item: CalendarItem) =>
  item.kind === 'stock' ? `${item.event.ticker}-${item.event.event_type}-${item.date}` : `${item.event.kind}-${item.date}`

export const itemTitle = (item: CalendarItem) =>
  item.kind === 'stock'
    ? `${item.event.ticker} ${item.event.event_type === 'earnings' ? 'ประกาศงบ' : 'ขึ้น XD'}`
    : item.event.title

export const daysLabel = (days: number) => (days === 0 ? 'วันนี้' : days > 0 ? `อีก ${days} วัน` : `${-days} วันก่อน`)
