import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../../api/client'
import type { EconomicCalendarDTO, EconomicEventDTO, PortfolioCalendarDTO } from '../../api/types'
import { formatThaiShortDate } from '../../lib/dateFormat'
import { AlertTriangleIcon, ExternalLinkIcon } from '../ui/AppIcons'
import Button from '../ui/Button'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'
import Modal from '../ui/Modal'
import SegmentedControl from '../ui/SegmentedControl'
import { daysLabel, economyItems, itemKey, itemTitle, stockItems, upcoming, type CalendarItem } from './calendarItems'

const FILTERS = [
  { key: 'all', label: 'ทั้งหมด' },
  { key: 'stock', label: 'หุ้นของฉัน' },
  { key: 'economy', label: 'เศรษฐกิจ' },
]
const COUNTRIES = { US: 'สหรัฐ', TH: 'ไทย', EU: 'ยุโรป', JP: 'ญี่ปุ่น' }
const WEEKDAYS = ['อา.', 'จ.', 'อ.', 'พ.', 'พฤ.', 'ศ.', 'ส.']
const CHIPS_PER_DAY = 3
const NEXT_ON_PHONE = 4
const COLORS = {
  holding: 'border-violet-200 bg-violet-50 text-violet-900 hover:bg-violet-100',
  watchlist: 'border-sky-200 bg-sky-50 text-sky-900 hover:bg-sky-100',
  economy: 'border-amber-200 bg-amber-50 text-amber-900 hover:bg-amber-100',
}
const DOTS = { holding: 'bg-violet-500', watchlist: 'bg-sky-500', economy: 'bg-amber-500' }
const FOCUS = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45'

const groupOf = (item: CalendarItem) => (item.kind === 'stock' ? item.event.bucket : 'economy')

function localDate(d: Date): string {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function detailOf(item: CalendarItem): string {
  if (item.kind === 'economy') {
    return [COUNTRIES[item.event.country], item.event.event_time ? `${item.event.event_time} น.` : null].filter(Boolean).join(' · ')
  }
  const { company_name, bucket, eps_estimate } = item.event
  return [
    company_name,
    bucket === 'holding' ? 'ถืออยู่' : 'Watchlist',
    eps_estimate != null ? `คาดกำไรต่อหุ้น ${eps_estimate.toFixed(2)}` : null,
  ].filter(Boolean).join(' · ')
}

function EventRow({ item, showDate, onSelect, className }: {
  item: CalendarItem
  showDate: boolean
  onSelect: (item: CalendarItem) => void
  className?: string
}) {
  return (
    <li className={className}>
      <button
        type="button"
        onClick={() => onSelect(item)}
        className={`flex w-full items-start justify-between gap-3 rounded-lg px-2 py-2 text-left hover:bg-surface ${FOCUS}`}
      >
        <span className="min-w-0">
          <span className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <span className={`h-2 w-2 shrink-0 rounded-full ${DOTS[groupOf(item)]}`} aria-hidden="true" />
            {itemTitle(item)}
          </span>
          <span className="mt-0.5 block text-xs text-slate-600">{detailOf(item)}</span>
        </span>
        <span className="shrink-0 text-right text-xs text-slate-600">
          {showDate && <span className="block">{formatThaiShortDate(item.date)}</span>}
          <span className={item.daysUntil >= 0 && item.daysUntil <= 7 ? 'font-bold text-rose-700' : ''}>{daysLabel(item.daysUntil)}</span>
        </span>
      </button>
    </li>
  )
}

function EconomicDetail({ event, onClose }: { event: EconomicEventDTO; onClose: () => void }) {
  return (
    <Modal titleId="economic-event-title" onClose={onClose}>
      <h2 id="economic-event-title" className="text-base font-bold text-slate-900">{event.title}</h2>
      <p className="mt-1 text-sm font-semibold text-slate-800">
        {formatThaiShortDate(event.event_date)}
        {event.event_time ? ` เวลา ${event.event_time} น. ตามเวลาไทย` : ''} ({daysLabel(event.days_until)})
      </p>
      <p className="mt-3 text-sm text-slate-700">{event.why}</p>
      {event.local_date !== event.event_date && (
        <p className="mt-2 text-xs text-slate-600">ที่ประเทศต้นทางยังเป็นวันที่ {formatThaiShortDate(event.local_date)}</p>
      )}
      {!event.event_time && <p className="mt-2 text-xs text-slate-600">แหล่งข้อมูลบอกเฉพาะวัน ไม่ได้บอกเวลา</p>}
      {event.may_move && (
        <p className="mt-2 text-xs text-slate-600">วันที่นี้มาจากตารางประจำปี ถ้ามีการเลื่อนภายหลัง ระบบจะยังไม่รู้ ควรดูที่เว็บต้นทางอีกครั้ง</p>
      )}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <a
          href={event.source_url}
          target="_blank"
          rel="noreferrer"
          className={`inline-flex items-center gap-1.5 rounded text-sm font-semibold text-sky-800 hover:underline ${FOCUS}`}
        >
          {event.source_name}
          <ExternalLinkIcon className="h-3.5 w-3.5" aria-hidden="true" />
        </a>
        <Button size="sm" variant="secondary" onClick={onClose}>ปิด</Button>
      </div>
    </Modal>
  )
}

/** What the reader should know about schedules that are old, missing or about to run out. */
function sourceNotes({ sources = [] }: EconomicCalendarDTO): string[] {
  return sources.flatMap(({ name, status, fetched_at, last_date }) => {
    if (status === 'saved') return [`${name}: อ่านเว็บไม่ได้ตอนนี้ ใช้ข้อมูลที่อ่านไว้วันที่ ${formatThaiShortDate(fetched_at)}`]
    if (status === 'missing') return [`${name}: อ่านเว็บไม่ได้ จึงยังไม่มีวันประกาศของที่นี่`]
    if (status === 'ending') return [`${name}: มีวันประกาศถึง ${formatThaiShortDate(last_date)} เท่านั้น ต้องเพิ่มตารางของปีถัดไป`]
    if (status === 'ended') return [`${name}: ตารางหมดแล้วตั้งแต่ ${formatThaiShortDate(last_date)} ต้องเพิ่มตารางของปีใหม่`]
    return []
  })
}

type Loaded<T> = T | 'failed' | null
const ready = <T,>(value: Loaded<T>): T | null => (value === 'failed' ? null : value)

export default function CalendarTab({ portfolioId }: { portfolioId: string }) {
  const navigate = useNavigate()
  // The id says which portfolio the stock dates belong to, so an old answer is never shown for a new choice.
  const [stocks, setStocks] = useState<{ id: string; data: PortfolioCalendarDTO | 'failed' } | null>(null)
  const [economy, setEconomy] = useState<Loaded<EconomicCalendarDTO>>(null)
  const [attempt, setAttempt] = useState(0)
  const [filter, setFilter] = useState('all')
  const [month, setMonth] = useState(() => new Date(new Date().getFullYear(), new Date().getMonth(), 1))
  const [openDay, setOpenDay] = useState<string | null>(null)
  const [detail, setDetail] = useState<EconomicEventDTO | null>(null)

  useEffect(() => {
    let cancelled = false
    api
      .getPortfolioCalendar(portfolioId)
      .then((data) => !cancelled && setStocks({ id: portfolioId, data }))
      .catch(() => !cancelled && setStocks({ id: portfolioId, data: 'failed' }))
    return () => {
      cancelled = true
    }
  }, [portfolioId, attempt])

  useEffect(() => {
    let cancelled = false
    api
      .getEconomicCalendar()
      .then((data) => !cancelled && setEconomy(data))
      .catch(() => !cancelled && setEconomy('failed'))
    return () => {
      cancelled = true
    }
  }, [attempt])

  const stockData = stocks?.id === portfolioId ? stocks.data : null
  const items = useMemo(
    () => [
      ...(filter === 'economy' ? [] : stockItems(ready(stockData)?.events)),
      ...(filter === 'stock' ? [] : economyItems(ready(economy)?.events)),
    ],
    [filter, stockData, economy],
  )
  const byDate = useMemo(() => {
    const map = new Map<string, CalendarItem[]>()
    for (const item of items) map.set(item.date, [...(map.get(item.date) ?? []), item])
    return map
  }, [items])
  const next = useMemo(() => upcoming(items).slice(0, 12), [items])

  const cells = useMemo(() => {
    const [y, m] = [month.getFullYear(), month.getMonth()]
    const lead = month.getDay()
    const count = Math.ceil((lead + new Date(y, m + 1, 0).getDate()) / 7) * 7
    return Array.from({ length: count }, (_, i) => new Date(y, m, i - lead + 1))
  }, [month])

  const select = useCallback(
    (item: CalendarItem) => {
      setOpenDay(null)
      if (item.kind === 'stock') navigate(`/equity/${encodeURIComponent(item.event.ticker)}`)
      else setDetail(item.event)
    },
    [navigate],
  )
  const moveMonth = (by: number) => setMonth(new Date(month.getFullYear(), month.getMonth() + by, 1))

  const today = localDate(new Date())
  const monthKey = localDate(month).slice(0, 7)
  const monthDays = [...byDate.keys()].filter((d) => d.startsWith(monthKey)).sort()
  const showStocks = filter !== 'economy'
  const showEconomy = filter !== 'stock'
  const failed = [
    showStocks && stockData === 'failed' && 'โหลดวันสำคัญของหุ้นไม่สำเร็จ',
    showEconomy && economy === 'failed' && 'โหลดวันประกาศเศรษฐกิจไม่สำเร็จ',
  ].filter(Boolean)
  const notes = [
    ...(showStocks && ready(stockData)?.tickers_failed.length ? [`อ่านวันของหุ้นบางตัวไม่ได้: ${ready(stockData)!.tickers_failed.join(', ')}`] : []),
    ...(showEconomy && ready(economy) ? sourceNotes(ready(economy)!) : []),
  ]

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <span id="calendar-filter" className="sr-only">แสดงวันของ</span>
        <SegmentedControl options={FILTERS} value={filter} onChange={setFilter} ariaLabelledby="calendar-filter" />
        <div className="flex items-center gap-2">
          <Button size="sm" variant="secondary" onClick={() => moveMonth(-1)} aria-label="เดือนก่อนหน้า">‹</Button>
          <span aria-live="polite" className="min-w-[8.5rem] text-center text-sm font-bold text-slate-900">
            {month.toLocaleDateString('th-TH', { month: 'long', year: 'numeric' })}
          </span>
          <Button size="sm" variant="secondary" onClick={() => moveMonth(1)} aria-label="เดือนถัดไป">›</Button>
          <Button size="sm" variant="secondary" onClick={() => setMonth(new Date(new Date().getFullYear(), new Date().getMonth(), 1))}>เดือนนี้</Button>
        </div>
      </div>

      {showStocks && stockData === null && <TopLoadingRibbon label="กำลังโหลดวันสำคัญของหุ้น..." />}
      {showEconomy && economy === null && <TopLoadingRibbon label="กำลังโหลดวันประกาศเศรษฐกิจ..." />}
      {failed.length > 0 && (
        <div role="alert" className="flex flex-wrap items-center gap-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800">
          <span>{failed.join(' และ')}</span>
          <Button size="sm" variant="secondary" onClick={() => setAttempt((n) => n + 1)}>ลองใหม่</Button>
        </div>
      )}
      {notes.length > 0 && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <AlertTriangleIcon className="mt-px h-4 w-4 shrink-0" aria-hidden="true" />
          <ul className="space-y-0.5">{notes.map((note) => <li key={note}>{note}</li>)}</ul>
        </div>
      )}

      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
        {([['holding', 'หุ้นที่ถือ'], ['watchlist', 'Watchlist'], ['economy', 'เศรษฐกิจ (เวลาไทย)']] as const).map(([key, label]) => (
          <li key={key} className="flex items-center gap-1.5">
            <span className={`h-2 w-2 rounded-full ${DOTS[key]}`} aria-hidden="true" />
            {label}
          </li>
        ))}
      </ul>

      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_19rem]">
        {/* A month of seven narrow columns cannot be read on a phone, so it gets a list there. */}
        <section aria-label="วันสำคัญในเดือนนี้" className="rounded-2xl border border-edge bg-panel p-3 shadow-sm sm:hidden">
          {monthDays.length === 0 && <p className="py-8 text-center text-sm text-slate-600">ไม่มีวันสำคัญในเดือนนี้</p>}
          {monthDays.map((day) => (
            <div key={day} className="border-b border-edge py-2 last:border-b-0">
              <h2 className={`px-2 text-xs font-bold ${day === today ? 'text-sky-800' : 'text-slate-600'}`}>{formatThaiShortDate(day)}</h2>
              <ul>{byDate.get(day)!.map((item) => <EventRow key={itemKey(item)} item={item} showDate={false} onSelect={select} />)}</ul>
            </div>
          ))}
        </section>

        <div className="hidden overflow-hidden rounded-2xl border border-edge bg-panel shadow-sm sm:block">
          <div className="grid grid-cols-7 border-b border-edge bg-surface py-2 text-center text-xs font-semibold text-slate-600">
            {WEEKDAYS.map((d) => <div key={d}>{d}</div>)}
          </div>
          <div className="grid grid-cols-7 divide-x divide-y divide-edge">
            {cells.map((d) => {
              const date = localDate(d)
              const dayItems = byDate.get(date) ?? []
              const shown = dayItems.length > CHIPS_PER_DAY ? CHIPS_PER_DAY - 1 : CHIPS_PER_DAY
              return (
                <div key={date} className={`min-h-[7rem] min-w-0 p-1.5 ${d.getMonth() === month.getMonth() ? '' : 'bg-slate-50/50'}`}>
                  <span
                    aria-current={date === today ? 'date' : undefined}
                    className={`inline-block rounded-full px-1.5 py-0.5 text-xs font-semibold ${
                      date === today ? 'bg-sky-700 text-white' : d.getMonth() === month.getMonth() ? 'text-slate-800' : 'text-slate-500'
                    }`}
                  >
                    {d.getDate()}
                  </span>
                  <div className="mt-1 space-y-1">
                    {dayItems.slice(0, shown).map((item) => (
                      <button
                        key={itemKey(item)}
                        type="button"
                        title={`${itemTitle(item)}\n${detailOf(item)}`}
                        onClick={() => select(item)}
                        className={`w-full rounded border px-1.5 py-1 text-left text-[11px] font-semibold leading-tight ${COLORS[groupOf(item)]} ${FOCUS}`}
                      >
                        <span className="line-clamp-3 break-words">{itemTitle(item)}</span>
                      </button>
                    ))}
                    {dayItems.length > shown && (
                      <button
                        type="button"
                        aria-label={`ดูทั้งหมด ${dayItems.length} รายการ วันที่ ${formatThaiShortDate(date)}`}
                        onClick={() => setOpenDay(date)}
                        className={`w-full rounded px-1.5 py-0.5 text-left text-[11px] font-semibold text-slate-700 hover:bg-surface ${FOCUS}`}
                      >
                        อีก {dayItems.length - shown} รายการ
                      </button>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        <section aria-label="กำลังจะมาถึง" className="order-first rounded-2xl border border-edge bg-panel p-3 shadow-sm sm:order-none">
          <h2 className="px-2 pb-1 text-sm font-bold text-slate-900">กำลังจะมาถึง</h2>
          {next.length === 0 ? (
            <p className="px-2 py-6 text-sm text-slate-600">
              {(showStocks && !stockData) || (showEconomy && !economy) ? 'กำลังโหลด...' : 'ยังไม่มีวันสำคัญที่ประกาศแล้ว'}
            </p>
          ) : (
            <ul>
              {next.map((item, i) => (
                <EventRow key={itemKey(item)} item={item} showDate onSelect={select} className={i < NEXT_ON_PHONE ? undefined : 'hidden sm:block'} />
              ))}
            </ul>
          )}
        </section>
      </div>

      {openDay && (
        <Modal titleId="calendar-day-title" onClose={() => setOpenDay(null)}>
          <div className="flex items-center justify-between gap-3">
            <h2 id="calendar-day-title" className="text-base font-bold text-slate-900">{formatThaiShortDate(openDay)}</h2>
            <Button size="sm" variant="secondary" onClick={() => setOpenDay(null)}>ปิด</Button>
          </div>
          <ul className="mt-2 max-h-[60vh] overflow-y-auto">
            {(byDate.get(openDay) ?? []).map((item) => <EventRow key={itemKey(item)} item={item} showDate={false} onSelect={select} />)}
          </ul>
        </Modal>
      )}
      {detail && <EconomicDetail event={detail} onClose={() => setDetail(null)} />}
    </div>
  )
}
