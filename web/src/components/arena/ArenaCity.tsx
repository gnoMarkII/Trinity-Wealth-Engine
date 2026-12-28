import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from '../../api/client'
import type { ArenaContestantDTO, ArenaOverviewDTO } from '../../api/types'
import { signedPct } from '../../lib/yearlyReport'
import { lookOf } from './arenaLabels'
import { cityModel, floorLabel, INDEX_LABEL, playersOf, WORDS_LABEL, type CityModel, type CityTower } from './city/cityData'
import type { City, LabelSpot } from './city/cityScene'
import type { CityMood } from './city/citySky'
import { prefersLessMotion } from './city/cityView'
import type { DebateLine } from './debateLines'

const MOODS: { id: CityMood; name: string }[] = [
  { id: 'day', name: 'กลางวัน' },
  { id: 'dusk', name: 'ยามเย็น' },
  { id: 'night', name: 'กลางคืน' },
]
const STORM: (typeof MOODS)[number] = { id: 'storm', name: 'พายุ' }
const TAG = 'absolute left-0 top-0 whitespace-nowrap rounded-full border border-white/20 bg-slate-950/75 text-white'

/** Nearly solid, so that text stays readable over a bright city */
const GLASS = 'rounded-2xl border border-white/15 bg-slate-950/[0.88] shadow-xl'

function caption(model: CityModel, tower: CityTower | null, hasRound: boolean): string {
  if (tower?.floors?.every((floor) => floor.weightPct == null)) return 'ขายหุ้นหมดแล้ว ตอนนี้ถือเงินสดอย่างเดียว'
  if (tower?.floors) return 'หนึ่งชั้นคือหนึ่งหุ้น ชั้นที่หนากว่าคือถือมากกว่า หุ้นที่ถือมากสุดอยู่ล่างสุด'
  if (model.indexGainPct != null) return 'เส้นเรืองแสงใต้ยอดตึกคือผลตอบแทน ยิ่งสูงยิ่งได้มาก วงแหวนขาวคือ SPY หนึ่งชั้นคือหนึ่งหุ้น หนาตามสัดส่วนที่ถือ'
  if (hasRound) return 'ทุกตึกเริ่มที่ความสูงเท่ากัน กดที่ตึกเพื่อดูหุ้นที่เลือกไว้'
  return 'เมืองก่อนเริ่มแข่ง ทุกตึกสูงเท่ากัน ความสูงจะเปลี่ยนตามผลตอบแทนเมื่อเริ่มแล้ว'
}

interface Props {
  arena: ArenaOverviewDTO
  /** Changes when the books have moved */
  version: string
  selected: string | null
  onSelect: (id: string | null) => void
  /** What an AI contestant is saying on the stage above the city */
  line: DebateLine | null
  /** What stands over the top left of the city */
  header: ReactNode
  /** The details: at the right of a wide page, along the bottom of a narrow one */
  children: ReactNode
  /** The details take only the room they need */
  compact: boolean
  /** The city could not be drawn, or stopped being drawn */
  onFail: () => void
}

export default function ArenaCity({ arena, version, selected, onSelect, line, header, children, compact, onFail }: Props) {
  const hostRef = useRef<HTMLDivElement>(null)
  const headerRef = useRef<HTMLDivElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const barRef = useRef<HTMLDivElement>(null)
  const labelsRef = useRef(new Map<string, HTMLElement>())
  const eventsRef = useRef({ onSelect, onFail })
  const [city, setCity] = useState<City | null>(null)
  const [mood, setMood] = useState<CityMood | null>(null)
  const [books, setBooks] = useState<{ version: string; found: Record<string, ArenaContestantDTO> } | null>(null)
  const hasRound = arena.rounds.length > 0

  useEffect(() => {
    eventsRef.current = { onSelect, onFail }
  }, [onSelect, onFail])

  useEffect(() => {
    let cancelled = false
    let built: City | null = null
    const place = (key: string, spot: LabelSpot | null) => {
      const label = labelsRef.current.get(key)
      if (!label) return
      label.style.visibility = spot ? 'visible' : 'hidden'
      if (!spot) return
      const shift = key.startsWith('#floor') ? '0, -50%' : key === WORDS_LABEL ? '-50%, -100%' : '-50%, -50%'
      const half = key === WORDS_LABEL ? label.offsetWidth / 2 + 8 : 0
      const x = Math.max(half, Math.min((hostRef.current?.clientWidth ?? spot.x) - half, spot.x))
      label.style.transform = `translate(${x.toFixed(1)}px, ${spot.y.toFixed(1)}px) translate(${shift})`
      label.style.zIndex = String(spot.order)
    }
    import('./city/cityScene')
      .then(({ createCity }) => {
        if (cancelled || !hostRef.current) return
        built = createCity(
          hostRef.current,
          { onSelect: (id) => eventsRef.current.onSelect(id), onLost: () => eventsRef.current.onFail(), onPlace: place },
          prefersLessMotion(),
        )
        setCity(built)
      })
      .catch(() => {
        if (!cancelled) eventsRef.current.onFail()
      })
    return () => {
      cancelled = true
      setCity(null)
      built?.dispose()
    }
  }, [])

  useEffect(() => {
    if (!hasRound) return
    let cancelled = false
    void Promise.allSettled(playersOf(arena).map((id) => api.getArenaContestant(id))).then((answers) => {
      if (cancelled) return
      // A contestant that could not be read is drawn without floors
      const found = answers.flatMap((a) => (a.status === 'fulfilled' ? [[a.value.id, a.value] as const] : []))
      setBooks({ version, found: Object.fromEntries(found) })
    })
    return () => {
      cancelled = true
    }
    // A reload brings a new `arena`, which also retries what failed
  }, [arena, version, hasRound])

  const model = useMemo(() => cityModel(arena, books?.version === version ? books.found : {}), [arena, books, version])
  // The index has no tower of its own
  const tower = model.towers.find((t) => t.id === selected) ?? null

  useEffect(() => {
    const [host, top, panel, bar] = [hostRef.current, headerRef.current, panelRef.current, barRef.current]
    if (!city || !host || !top || !panel || !bar) return
    const measure = () => {
      const [all, above, box] = [host, top, panel].map((element) => element.getBoundingClientRect()) as [DOMRect, DOMRect, DOMRect]
      const beside = box.left - all.left > all.width / 4
      city.setCovered(beside
        ? { top: above.bottom - all.top, right: compact ? 0 : all.right - box.left, bottom: 0 }
        : { top: above.bottom - all.top, right: 0, bottom: all.bottom - bar.getBoundingClientRect().top })
    }
    measure()
    const sizes = new ResizeObserver(measure)
    for (const element of [host, top, panel]) sizes.observe(element)
    return () => sizes.disconnect()
  }, [city, compact])
  useEffect(() => city?.setData(model), [city, model])
  useEffect(() => city?.select(tower?.id ?? null), [city, tower?.id])
  useEffect(() => {
    const talkers = arena.players.filter((p) => p.kind === 'ai').map((p) => ({ id: p.id, color: lookOf(p.id).color }))
    city?.talk(talkers, line?.speaker ?? null)
  }, [city, arena, line])
  // They argue in the evening before the first trade
  const { storm, headline } = arena.weather
  // The market's mood until the user picks another
  const chosenMood = mood === 'storm' && !storm ? 'dusk' : (mood ?? (storm ? 'storm' : 'dusk'))
  const shownMood = line ? 'night' : chosenMood
  useEffect(() => city?.setMood(shownMood), [city, shownMood])

  useEffect(() => city?.setHeadline(headline ?? null), [city, headline])

  const label = useCallback((key: string) => (element: HTMLElement | null) => {
    if (element) labelsRef.current.set(key, element)
    else labelsRef.current.delete(key)
  }, [])

  const controls = city && (
    <div className="pointer-events-auto flex items-center gap-2">
      <div role="group" aria-label="บรรยากาศ" className="flex rounded-full border border-white/20 bg-slate-950/80 p-1">
        {(storm ? [...MOODS, STORM] : MOODS).map(({ id, name }) => (
          <button
            key={id}
            type="button"
            aria-pressed={chosenMood === id}
            onClick={() => setMood(id)}
            className={`min-h-8 rounded-full px-3 text-xs font-medium focus-visible:outline focus-visible:outline-2 focus-visible:outline-white ${chosenMood === id ? 'bg-white text-slate-900' : 'text-white hover:bg-white/15'}`}
          >
            {name}
          </button>
        ))}
      </div>
      <div className="flex overflow-hidden rounded-full border border-white/20 bg-slate-950/80 text-lg text-white">
        <button type="button" aria-label="ซูมออก" onClick={() => city.zoom(false)} className="h-10 w-10 hover:bg-white/15">−</button>
        <button type="button" aria-label="ซูมเข้า" onClick={() => city.zoom(true)} className="h-10 w-10 hover:bg-white/15">+</button>
      </div>
    </div>
  )

  return (
    <section aria-label="เมืองสนามแข่ง" className="dark relative isolate h-full overflow-hidden bg-[#2b1d45] text-slate-100 [color-scheme:dark] [container-type:inline-size]">
      <div ref={hostRef} className="absolute inset-0" />
      {!city && <p role="status" className="absolute inset-0 grid place-items-center text-sm text-white">กำลังสร้างเมือง...</p>}

      <div className="pointer-events-none absolute inset-0 isolate overflow-hidden">
        {model.towers.map((t) => (
          <button
            key={t.id}
            ref={label(t.id)}
            type="button"
            style={{ visibility: 'hidden' }}
            onClick={() => onSelect(t.id)}
            className={`${TAG} pointer-events-auto min-h-6 px-2 text-[11px] font-semibold hover:bg-slate-900 beside:min-h-8 beside:px-3 beside:text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-white`}
          >
            {lookOf(t.id).short}{t.gainPct != null && <span className="tabular-nums"> {signedPct(t.gainPct)}</span>}
          </button>
        ))}
        {model.indexGainPct != null && (
          <span ref={label(INDEX_LABEL)} style={{ visibility: 'hidden' }} className={`${TAG} px-2 py-0.5 text-[11px] tabular-nums beside:px-3 beside:py-1 beside:text-xs`}>
            SPY {signedPct(model.indexGainPct)}
          </span>
        )}
        <p
          ref={label(WORDS_LABEL)}
          aria-hidden="true"
          style={{ visibility: 'hidden' }}
          className="absolute left-0 top-0 line-clamp-6 w-max max-w-[min(22rem,80vw)] whitespace-pre-line rounded-2xl bg-white px-4 py-2.5 text-xs text-slate-900 shadow-lg"
        >
          {line && <><strong>{lookOf(line.speaker).short}{line.symbol && ` · ${line.symbol}`}</strong>{`\n${line.text}`}</>}
        </p>
        {!line && tower?.floors?.map((floor, i) => (
          <span
            key={floor.label}
            ref={label(floorLabel(i))}
            style={{ visibility: 'hidden' }}
            className="absolute left-0 top-0 whitespace-nowrap rounded bg-slate-950/75 px-2 text-[11px] leading-[1.35rem] tabular-nums text-white"
          >
            {floor.label}{floor.weightPct != null && ` ${floor.weightPct.toFixed(1)}%`}
          </span>
        ))}
      </div>

      <div ref={headerRef} className="pointer-events-none absolute inset-x-2 top-2 z-10 beside:left-3 beside:right-[23.5rem] wide:right-[27.5rem] beside:top-3">
        {header}
      </div>
      <div className="pointer-events-none absolute inset-2 flex flex-col justify-end gap-2 beside:contents">
        <div ref={barRef} className="flex flex-col items-start gap-2 beside:pointer-events-none beside:absolute beside:bottom-3 beside:left-3 beside:right-[23.5rem] wide:right-[27.5rem]">
          {!line && controls}
          <p className={`${GLASS} hidden px-3 py-1.5 text-xs text-slate-200 beside:block`}>
            {!line && headline && <strong className="block text-white">ข่าวล่าสุด: {headline}</strong>}
            {line ? 'AI ทั้งสี่ส่งร่างพอร์ตแล้วมาถกกันบนเวทีลอยฟ้าเหนือเมือง ก่อนตัดสินใจครั้งสุดท้าย' : caption(model, tower, hasRound)}
          </p>
        </div>
        <div
          ref={panelRef}
          className={`${GLASS} pointer-events-auto flex min-h-0 flex-col overflow-hidden beside:absolute beside:right-3 beside:w-[22rem] wide:w-[26rem] ${
            compact ? `max-h-[48%] beside:max-h-[60%] ${line ? 'beside:bottom-3' : 'beside:top-3'}` : 'h-[48%] beside:top-3 beside:h-auto beside:max-h-[calc(100%-1.5rem)]'
          }`}
        >
          {children}
        </div>
      </div>
    </section>
  )
}
