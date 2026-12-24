import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../api/client'
import { formatThaiShortDate } from '../../lib/dateFormat'
import { daysLabel, economyItems, itemKey, itemTitle, stockItems, upcoming, type CalendarItem } from '../digest/calendarItems'

const STOCKS_SHOWN = 3
const ECONOMY_SHOWN = 2

function Row({ item }: { item: CalendarItem }) {
  return (
    <li className="flex items-baseline justify-between gap-3 py-1.5 text-sm">
      {item.kind === 'stock' ? (
        <Link to={`/equity/${encodeURIComponent(item.event.ticker)}`} className="font-semibold text-sky-800 hover:underline">
          {itemTitle(item)}
        </Link>
      ) : (
        <span className="font-semibold text-slate-900">{itemTitle(item)}</span>
      )}
      <span className="shrink-0 text-xs text-slate-600">
        {formatThaiShortDate(item.date)}
        {item.kind === 'economy' && item.event.event_time ? ` ${item.event.event_time} น.` : ''} · {daysLabel(item.daysUntil)}
      </span>
    </li>
  )
}

/** The next dates to know about; it loads after the page and stays away when there is nothing to show. */
export default function UpcomingEvents({ portfolioId }: { portfolioId: string }) {
  const [stocks, setStocks] = useState<CalendarItem[] | 'failed' | null>(null)
  const [economy, setEconomy] = useState<CalendarItem[] | 'failed' | null>(null)
  const [unread, setUnread] = useState<string[]>([])

  useEffect(() => {
    let cancelled = false
    api
      .getPortfolioCalendar(portfolioId)
      .then((data) => {
        if (cancelled) return
        setStocks(upcoming(stockItems(data.events)).slice(0, STOCKS_SHOWN))
        setUnread(data.tickers_failed)
      })
      .catch(() => !cancelled && setStocks('failed'))
    api
      .getEconomicCalendar()
      .then((data) => !cancelled && setEconomy(upcoming(economyItems(data.events)).slice(0, ECONOMY_SHOWN)))
      .catch(() => !cancelled && setEconomy('failed'))
    return () => {
      cancelled = true
    }
  }, [portfolioId])

  const hasItems = [stocks, economy].some((half) => Array.isArray(half) && half.length > 0)
  if (!hasItems && unread.length === 0) return null

  return (
    <section aria-labelledby="upcoming-events-title" className="rounded-2xl border border-edge bg-panel p-4 shadow-sm sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="upcoming-events-title" className="text-base font-bold text-slate-900">วันสำคัญที่ใกล้ถึง</h3>
        <Link
          to={`/digest?${new URLSearchParams({ tab: 'calendar', portfolio: portfolioId })}`}
          className="text-xs font-bold text-sky-800 hover:underline"
        >
          ดูปฏิทินทั้งหมด
        </Link>
      </div>
      <div className="mt-2 grid gap-x-8 gap-y-3 md:grid-cols-2">
        {[
          { title: 'หุ้นของฉัน', items: stocks, missing: unread },
          { title: 'เศรษฐกิจ', items: economy, missing: [] },
        ].map(({ title, items, missing }) => (
          <div key={title}>
            <h4 className="text-xs font-semibold text-slate-600">{title}</h4>
            {Array.isArray(items) && items.length > 0 ? (
              <ul className="divide-y divide-edge">{items.map((item) => <Row key={itemKey(item)} item={item} />)}</ul>
            ) : (
              <p className="py-1.5 text-sm text-slate-600">
                {items === 'failed' ? 'โหลดไม่สำเร็จ' : items ? 'ยังไม่มีวันที่ประกาศแล้ว' : 'กำลังโหลด...'}
              </p>
            )}
            {missing.length > 0 && <p className="py-1 text-xs text-amber-800">อ่านวันของหุ้นบางตัวไม่ได้: {missing.join(', ')}</p>}
          </div>
        ))}
      </div>
    </section>
  )
}
