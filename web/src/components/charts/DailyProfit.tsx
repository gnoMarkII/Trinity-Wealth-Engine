import { memo, useMemo, type PointerEvent } from 'react'
import type { PeriodPointDTO } from '../../api/types'
import { PHONE_QUERY, useMediaQuery } from '../../hooks/useMediaQuery'
import { usePointed } from '../../hooks/usePointed'
import { CHART_COLORS, dayNamer, isShort } from '../../lib/plotScale'
import {
  dayChanges,
  longDay,
  monthName,
  shortDay,
  signedBaht,
  signedPct,
  weekdayOf,
  weekOf,
  type DayChange,
} from '../../lib/yearlyReport'
import { Legend } from './Legend'

const WEEKDAYS = ['จ.', 'อ.', 'พ.', 'พฤ.', 'ศ.']
/** Percent of the portfolio from which a day gets the next stronger colour. */
const STEPS = [0.05, 0.4, 1]
const SQUARE_TONES = ['55', 'aa', 'ff']
/** Light enough to read figures on them. */
const CELL_TONES = ['1c', '38', '5c']

function colorOf({ profit, pct }: DayChange, tones: string[]): string {
  const strength = STEPS.filter((step) => Math.abs(pct) >= step).length
  return strength ? (profit < 0 ? CHART_COLORS.loss : CHART_COLORS.ours) + tones[strength - 1] : '#e9eef5'
}

/** Few days: each with its amount, a row per week. */
function DayCells({ days }: { days: DayChange[] }) {
  return (
    <div className="mt-3 grid grid-cols-5 gap-1 text-center">
      {WEEKDAYS.map((name) => <span key={name} className="text-[11px] text-slate-500">{name}</span>)}
      {days.map((day) => (
        <div
          key={day.day}
          className="rounded-md px-1 py-1"
          style={{ gridColumn: weekdayOf(day.day) + 1, background: colorOf(day, CELL_TONES) }}
        >
          <p className="text-[11px] text-slate-600">{shortDay(day.day)}</p>
          <p className="text-[13px] tabular-nums text-slate-900">{signedBaht(day.profit)}</p>
        </div>
      ))}
    </div>
  )
}

interface Block {
  /** Week of its first column. */
  start: number
  columns: number
  days: DayChange[]
}

/** A block of weeks per year, or per half-year where there is little room; the latest first. */
function blocksOf(days: DayChange[], halves: boolean): Block[] {
  const blocks = new Map<string, DayChange[]>()
  for (const day of days) {
    const secondHalf = halves && day.day.slice(5, 7) > '06'
    // The first weekday of a year or half is always in the week of its third day
    const third = `${day.day.slice(0, 4)}-${secondHalf ? '07' : '01'}-03`
    blocks.set(third, [...(blocks.get(third) ?? []), day])
  }
  return [...blocks].map(([third, inside]) => ({ start: weekOf(third), columns: halves ? 27 : 53, days: inside })).reverse()
}

const Squares = memo(function Squares({ start, days }: Block) {
  return days.map((day) => (
    <span
      key={day.day}
      className="aspect-square rounded-sm"
      style={{
        gridColumn: weekOf(day.day) - start + 1,
        gridRow: weekdayOf(day.day) + 1,
        background: colorOf(day, SQUARE_TONES),
      }}
    />
  ))
})

interface BlockProps {
  block: Block
  pointed: DayChange | null
  onPoint: (day: DayChange | null) => void
}

/** Many days: a small square each, a column per week. */
function DaySquares({ block, pointed, onPoint }: BlockProps) {
  const { start, columns, days } = block
  const firstOfMonths = days.filter((day, i) => day.day.slice(0, 7) !== days[i - 1]?.day.slice(0, 7))
  const follow = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    const column = Math.floor(((event.clientX - box.left) / (box.width || 1)) * columns)
    const row = Math.floor(((event.clientY - box.top) / (box.height || 1)) * WEEKDAYS.length)
    onPoint(days.find(({ day }) => weekOf(day) - start === column && weekdayOf(day) === row) ?? null)
  }

  return (
    <div className="mt-3">
      <div className="relative h-[18px]">
        {firstOfMonths.map(({ day }, i) => (
          <span
            key={day}
            className={`absolute whitespace-nowrap text-[11px] text-slate-500 ${i % 2 ? 'hidden sm:inline' : ''}`}
            style={{ left: `${((weekOf(day) - start) / columns) * 100}%` }}
          >
            {monthName(day)} {i === 0 && day.slice(0, 4)}
          </span>
        ))}
      </div>
      <div
        role="img"
        aria-label={`กำไรขาดทุนรายวัน ${longDay(days[0]!.day)} ถึง ${longDay(days[days.length - 1]!.day)}`}
        data-testid="day-squares"
        className="grid touch-pan-y grid-rows-5 gap-0.5"
        style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
        onPointerMove={follow}
        onPointerDown={follow}
        onPointerCancel={() => onPoint(null)}
        onPointerLeave={(event) => {
          if (event.pointerType !== 'touch') onPoint(null)
        }}
      >
        <Squares {...block} />
        {pointed && days.includes(pointed) && (
          <span
            className="rounded-sm outline outline-2 outline-slate-800"
            style={{ gridColumn: weekOf(pointed.day) - start + 1, gridRow: weekdayOf(pointed.day) + 1 }}
          />
        )}
      </div>
    </div>
  )
}

function Swatches({ color }: { color: string }) {
  return SQUARE_TONES.map((tone) => (
    <span key={tone} aria-hidden="true" className="h-2.5 w-2.5 rounded-sm" style={{ background: color + tone }} />
  ))
}

/** What each day of a period made or lost. */
export default function DailyProfit({ points }: { points: PeriodPointDTO[] }) {
  const onPhone = useMediaQuery(PHONE_QUERY)
  const days = useMemo(() => dayChanges(points), [points])
  const [pointed, onPoint] = usePointed(days)
  const shown = days[pointed ?? days.length - 1]!
  const dates = days.map((day) => day.day)
  const nameDay = dayNamer(dates)
  const short = isShort(dates)
  const blocks = useMemo(() => (short ? [] : blocksOf(days, onPhone)), [days, short, onPhone])

  const best = days.reduce((a, b) => (b.profit > a.profit ? b : a))
  const worst = days.reduce((a, b) => (b.profit < a.profit ? b : a))

  return (
    <>
      <Legend>
        <li className="flex items-center gap-1">
          ขาดทุน <span className="flex flex-row-reverse gap-0.5"><Swatches color={CHART_COLORS.loss} /></span>
          <span className="flex gap-0.5"><Swatches color={CHART_COLORS.ours} /></span> กำไร
        </li>
        {!short && (
          <li className="basis-full sm:basis-auto">
            {nameDay(shown.day)} {signedBaht(shown.profit)} บาท ({signedPct(shown.pct)})
          </li>
        )}
      </Legend>
      {short ? (
        <DayCells days={days} />
      ) : (
        blocks.map((block) => (
          <DaySquares
            key={block.start}
            block={block}
            pointed={pointed === null ? null : shown}
            onPoint={(day) => onPoint(day && days.indexOf(day))}
          />
        ))
      )}
      <p className="mt-3 text-xs tabular-nums text-slate-600">
        กำไร {days.filter((day) => day.profit > 0).length} วัน ขาดทุน {days.filter((day) => day.profit < 0).length} วัน
        {' '}ดีที่สุด {nameDay(best.day)} {signedBaht(best.profit)} แย่ที่สุด {nameDay(worst.day)} {signedBaht(worst.profit)} บาท
        {' '}สีเข้มสุดคือขยับเกิน 1% ของพอร์ต
      </p>
    </>
  )
}
