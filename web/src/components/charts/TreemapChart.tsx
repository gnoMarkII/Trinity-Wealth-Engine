import { useEffect, useMemo, useRef, useState } from 'react'
import { baht, signedPct } from '../../lib/yearlyReport'
import { BoxKey, Legend } from './Legend'

export interface TreemapItem {
  id: string
  value: number
  /** What the item is, such as its asset class. */
  group: string
  /** Gain on the cost, in percent; nothing where there is no cost to compare with. */
  gain: number | null
}

interface Tile {
  item: TreemapItem
  x: number
  y: number
  width: number
  height: number
}

const HEIGHT = 300
const LINE_HEIGHT = 16
/** Of a tile around its text, above and below together. */
const PADDING = 14
/** Of a tile beside its text, both sides together. */
const SIDE_PADDING = 12
/** Widest a letter of a name gets, so a name is only shown where all of it fits. */
const LETTER_WIDTH = 8
/** Percent from which a gain or loss is a large one. */
const LARGE = 5
const LIGHT_INK = '#ffffff'
const DARK_INK = '#0f172a'
const TONES = {
  bigLoss: { name: `ขาดทุนเกิน ${LARGE}%`, fill: '#b91c1c', ink: LIGHT_INK },
  loss: { name: 'ขาดทุน', fill: '#fecaca', ink: DARK_INK },
  gain: { name: 'กำไร', fill: '#a7f3d0', ink: DARK_INK },
  bigGain: { name: `กำไรเกิน ${LARGE}%`, fill: '#047857', ink: LIGHT_INK },
  none: { name: 'ไม่มีกำไรขาดทุนให้เทียบ', fill: '#e2e8f0', ink: DARK_INK },
}

function toneOf(gain: number | null) {
  if (!gain) return TONES.none
  if (gain > 0) return gain > LARGE ? TONES.bigGain : TONES.gain
  return gain < -LARGE ? TONES.bigLoss : TONES.loss
}

const totalOf = (items: TreemapItem[]): number => items.reduce((sum, item) => sum + item.value, 0)

/** Halves the items by value and the room along its longer side, until each has its own. */
function layOut(items: TreemapItem[], x: number, y: number, width: number, height: number): Tile[] {
  if (items.length <= 1) return items.map((item) => ({ item, x, y, width, height }))
  const total = totalOf(items)
  let cut = 1
  let share = items[0]!.value / total
  while (share < 0.5 && cut < items.length - 1) share += items[cut++]!.value / total
  const [first, rest] = [items.slice(0, cut), items.slice(cut)]
  if (width >= height) {
    const left = width * share
    return [...layOut(first, x, y, left, height), ...layOut(rest, x + left, y, width - left, height)]
  }
  const top = height * share
  return [...layOut(first, x, y, width, top), ...layOut(rest, x, y + top, width, height - top)]
}

/** Each item as a tile as large as its share, coloured by its gain. */
export function TreemapChart({ items }: { items: TreemapItem[] }) {
  const [width, setWidth] = useState(800)
  const [pointedId, setPointedId] = useState<string | null>(null)
  const roomRef = useRef<HTMLUListElement>(null)
  useEffect(() => {
    const room = roomRef.current
    if (!room || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => room.clientWidth > 0 && setWidth(room.clientWidth))
    observer.observe(room)
    return () => observer.disconnect()
  }, [])

  const { tiles, total } = useMemo(() => {
    const shown = items.filter((item) => item.value > 0).sort((a, b) => b.value - a.value)
    return { tiles: layOut(shown, 0, 0, width, HEIGHT), total: totalOf(shown) }
  }, [items, width])
  const shareOf = (item: TreemapItem) => `${((item.value / total) * 100).toFixed(1)}%`
  const pointed = tiles.find(({ item }) => item.id === pointedId)?.item
  const named = ({ item, width: room, height }: Tile) =>
    height >= PADDING + LINE_HEIGHT && room >= item.id.length * LETTER_WIDTH + SIDE_PADDING
  const unnamed = tiles.filter((tile) => !named(tile)).map(({ item }) => item)
  const tones = Object.values(TONES).filter((tone) => tiles.some(({ item }) => toneOf(item.gain) === tone))

  return (
    <>
      {tones.some((tone) => tone !== TONES.none) && (
        <Legend>
          {tones.map(({ name, fill }) => <BoxKey key={name} color={fill}>{name}</BoxKey>)}
        </Legend>
      )}
      <ul ref={roomRef} aria-label="สัดส่วนของแต่ละตัว" className="relative mt-3" style={{ height: HEIGHT }}>
        {tiles.map((tile) => {
          const { item, x, y, width: room, height } = tile
          const { fill, ink } = toneOf(item.gain)
          const lines = Math.floor((height - PADDING) / LINE_HEIGHT)
          return (
            <li
              key={item.id}
              className="absolute p-px"
              style={{ left: `${(x / width) * 100}%`, top: y, width: `${(room / width) * 100}%`, height }}
              onPointerEnter={() => setPointedId(item.id)}
              onPointerDown={() => setPointedId(item.id)}
              onPointerLeave={(event) => {
                if (event.pointerType !== 'touch') setPointedId(null)
              }}
            >
              <div
                className={`h-full overflow-hidden rounded-md px-[5px] py-1.5 text-xs ${
                  item.id === pointedId ? 'outline outline-2 -outline-offset-2 outline-slate-900' : ''
                }`}
                style={{ background: fill, color: ink }}
              >
                {/* Whole lines only; what does not fit is still there for screen readers */}
                <div
                  className={named(tile) ? 'overflow-hidden' : 'sr-only'}
                  style={{ maxHeight: lines * LINE_HEIGHT, lineHeight: `${LINE_HEIGHT}px` }}
                >
                  <p className="whitespace-nowrap font-semibold">{item.id}</p>
                  <p className="flex flex-wrap gap-x-1 tabular-nums">
                    <span>{shareOf(item)}</span>{' '}
                    {item.gain !== null && <span className={room >= 72 ? '' : 'sr-only'}>({signedPct(item.gain)})</span>}
                  </p>
                </div>
              </div>
            </li>
          )
        })}
      </ul>
      <p className="mt-2 min-h-4 text-xs tabular-nums text-slate-600">
        {pointed
          ? `${pointed.id} (${pointed.group}) ${baht(pointed.value)} บาท คิดเป็น ${shareOf(pointed)}${
              pointed.gain === null ? '' : ` กำไรเทียบต้นทุน ${signedPct(pointed.gain)}`
            }`
          : `รวม ${baht(total)} บาท`}
      </p>
      {unnamed.length > 0 && (
        <ul aria-label="ตัวที่ช่องเล็กเกินจะเขียนชื่อ" className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1.5 text-xs min-[340px]:grid-cols-2">
          {unnamed.map((item) => (
            <li key={item.id} className="flex items-baseline gap-1.5 text-slate-700">
              <span aria-hidden="true" className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: toneOf(item.gain).fill }} />
              <span className="min-w-0 font-semibold [overflow-wrap:anywhere]">{item.id}</span>
              <span className="ml-auto shrink-0 tabular-nums">{shareOf(item)}</span>
            </li>
          ))}
        </ul>
      )}
    </>
  )
}
