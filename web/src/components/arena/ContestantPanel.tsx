import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../api/client'
import type { ArenaContestantDTO, ArenaStandingDTO } from '../../api/types'
import { shortDay } from '../../lib/yearlyReport'
import { SECTORS } from '../screener/screenerLabels'
import Button from '../ui/Button'
import Cites from './Cites'
import { CARD, dollars, lookOf, points, tone, WHY } from './arenaLabels'

const SHOWN = 20
const NUMBER = 'px-2 py-2 text-right tabular-nums'

const AI_NOTES: Record<string, string> = {
  undebated: 'รอบนี้วงถกไม่ครบ จึงใช้ร่างแรกเป็นพอร์ตจริง',
  kept: 'รอบนี้ AI ส่งพอร์ตไม่ได้ จึงถือพอร์ตเดิมต่อ',
}

const sectorName = (sector: string | null | undefined): string => (sector ? ((SECTORS as Record<string, string>)[sector] ?? sector) : '')

function StockName({ symbol, name, sector, link }: { symbol: string; name: string; sector?: string | null | undefined; link: boolean }) {
  return (
    <>
      {link ? (
        <Link to={`/equity/${encodeURIComponent(symbol)}`} className="font-bold text-slate-900 dark:text-white hover:underline">{symbol}</Link>
      ) : (
        <span className="font-bold text-slate-900 dark:text-white">{symbol}</span>
      )}
      <span className="block max-w-[14rem] truncate text-[11px] font-normal text-slate-500 dark:text-slate-400">{[name, sectorName(sector)].filter(Boolean).join(' · ')}</span>
    </>
  )
}

/** What answering events and the debate brought, against the same portfolio without them */
function Effects({ row }: { row: ArenaStandingDTO }) {
  if (row.kind !== 'ai' && row.kind !== 'monkey') return null
  const effect = (value: number | null | undefined, none: string) =>
    value == null ? none : <strong className={tone(value)}>{points(value, 2)}</strong>
  return (
    <p className="mt-2 tabular-nums">
      ผลจากการปรับตามเหตุการณ์ {effect(row.events_pts, 'ยังไม่เคยปรับ')}
      {row.kind === 'ai' && <> · ผลจากการถก {effect(row.debate_pts, 'ยังไม่มี')}</>}
    </p>
  )
}

/** What one contestant holds and why. `version` changes when the books have moved. */
export default function ContestantPanel({ id, version, standing }: { id: string; version: string; standing?: ArenaStandingDTO | undefined }) {
  const [state, setState] = useState<{ key: string; found: ArenaContestantDTO | null } | null>(null)
  const [all, setAll] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const key = `${id}|${version}|${attempt}`

  useEffect(() => {
    let cancelled = false
    api
      .getArenaContestant(id)
      .then((found) => !cancelled && setState({ key, found }))
      .catch(() => !cancelled && setState({ key, found: null }))
    return () => {
      cancelled = true
    }
  }, [id, key])

  const title = <h2 className="text-sm font-bold text-slate-900 dark:text-white">พอร์ตของ {lookOf(id).short}</h2>
  if (state?.key !== key) {
    return <section className={CARD}>{title}<p className="mt-2 text-xs text-slate-600 dark:text-slate-300">กำลังโหลด...</p></section>
  }
  if (!state.found) {
    return (
      <section role="alert" className="rounded-2xl border border-rose-200 dark:border-rose-300/40 bg-rose-50 dark:bg-rose-400/15 p-4 text-xs text-rose-800 dark:text-rose-300">
        {title}
        <p className="my-2">โหลดพอร์ตไม่สำเร็จ</p>
        <Button size="sm" variant="secondary" onClick={() => setAttempt((n) => n + 1)}>ลองใหม่</Button>
      </section>
    )
  }

  const { holdings, ordered, trades, cash, value, dividends, costs, stop_level_pct: stop, stop_sold_all: soldAll } = state.found
  const isWhole = all === id
  const aiNote = AI_NOTES[state.found.ai_status ?? '']
  const stocks = isWhole ? holdings : holdings.slice(0, SHOWN)
  const recent = isWhole ? trades : trades.slice(0, SHOWN)
  const showAll = <Button className="mt-2" size="sm" variant="ghost" onClick={() => setAll(id)}>แสดงทั้งหมด</Button>

  return (
    <section className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        {title}
        <p className="tabular-nums">
          {dollars(value)} · เงินสด {dollars(cash)} · ปันผลสะสม {dollars(dividends)} · ค่าซื้อขาย {dollars(costs)}
        </p>
      </div>
      {standing && <Effects row={standing} />}
      {state.found.kind !== 'benchmark' && (
        <Link to={`/arena/history?who=${id}`} className="mt-2 inline-block font-semibold text-sky-800 underline dark:text-sky-300">ทำไมถึงเลือกแบบนี้</Link>
      )}
      {state.found.kind === 'formula' && (
        <p className="mt-2 text-slate-600 dark:text-slate-300">
          สูตรนี้ใช้เฉพาะหลักคัดหุ้นรายตัว ผลที่นี่จึงไม่ได้บอกผลของแผนลงทุนทั้งแผน และผลไม่กี่เดือนยังมีโชคปนอยู่มาก จึงไม่ควรปรับสูตรตามผลรายเดือน
        </p>
      )}
      {aiNote && <p className="mt-2 text-slate-600 dark:text-slate-300">{aiNote}</p>}
      {stop != null && (
        <p className="mt-2 rounded-lg bg-amber-50 dark:bg-amber-400/15 px-3 py-2 font-semibold text-amber-900 dark:text-amber-200">
          ลงจากจุดสูงสุดถึง {stop.toFixed(0)}% ในรอบนี้ ระบบ{soldAll ? 'ขายหุ้นทั้งหมด' : 'ขายหุ้นครึ่งหนึ่ง'}ที่ราคาเปิดวันถัดไป
        </p>
      )}

      {ordered.length > 0 && (
        <div className="mt-3">
          <h3 className="font-bold text-slate-800 dark:text-slate-100">เลือกแล้ว รอราคาเปิด ({ordered.length} ตัว)</h3>
          <ul className="mt-1.5 grid gap-x-6 gap-y-1.5 mid:grid-cols-2">
            {ordered.slice(0, isWhole ? undefined : SHOWN).map((o) => (
              <li key={o.symbol}>
                <StockName {...o} link={o.symbol !== 'SPY'} />
                {o.reason && <span className="text-slate-600 dark:text-slate-300">{o.reason}</span>}
                <Cites cites={o.cites} />
              </li>
            ))}
          </ul>
          {!isWhole && ordered.length > SHOWN && showAll}
        </div>
      )}

      {holdings.length > 0 && (
        <table className="mt-3 w-full">
          <caption className="pb-1 text-left font-bold text-slate-800 dark:text-slate-100">หุ้นที่ถือ ({holdings.length} ตัว)</caption>
          <thead>
            <tr className="border-b border-edge dark:border-white/15 text-left text-[11px] text-slate-500 dark:text-slate-400">
              <th scope="col" className="py-1.5">หุ้น</th>
              <th scope="col" className={NUMBER}>น้ำหนัก</th>
              <th scope="col" className={`${NUMBER} hidden mid:table-cell`}>ราคา</th>
              <th scope="col" className={`${NUMBER} hidden mid:table-cell`}>มูลค่า</th>
            </tr>
          </thead>
          <tbody>
            {stocks.map((h) => (
              <tr key={h.symbol} className="border-b border-edge/60 dark:border-white/15 last:border-0">
                <th scope="row" className="py-2 text-left">
                  <StockName {...h} link={h.symbol !== 'SPY'} />
                  {h.reason && <span className="block font-normal text-slate-700 dark:text-slate-200">{h.reason}</span>}
                  <Cites cites={h.cites} />
                  {h.missing_sessions > 0 && <span className="text-[11px] font-semibold text-amber-800 dark:text-amber-300">ใช้ราคาเดิม ขาดราคา {h.missing_sessions} วัน</span>}
                </th>
                <td className={NUMBER}>{h.weight_pct.toFixed(1)}%</td>
                <td className={`${NUMBER} hidden mid:table-cell`}>{dollars(h.price, 2)}</td>
                <td className={`${NUMBER} hidden mid:table-cell`}>{dollars(h.value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {stocks.length < holdings.length && showAll}

      {trades.length > 0 && (
        <details className="mt-3">
          <summary className="cursor-pointer font-bold text-slate-800 dark:text-slate-100">รายการซื้อขายจำลอง ({trades.length})</summary>
          <ul className="mt-1.5 divide-y divide-edge/60 dark:divide-white/15">
            {recent.map((t) => (
              <li key={`${t.day}${t.symbol}${t.why}`} className="flex flex-wrap justify-between gap-x-4 py-1.5 tabular-nums">
                <span>
                  {shortDay(t.day)} · <strong className={t.side === 'buy' ? 'text-emerald-700 dark:text-emerald-300' : 'text-rose-700 dark:text-rose-300'}>{t.side === 'buy' ? 'ซื้อ' : 'ขาย'} {t.symbol}</strong>{' '}
                  {t.shares.toLocaleString('en-US', { maximumFractionDigits: 2 })} หุ้น ที่ {dollars(t.price, 2)}
                </span>
                <span className="text-slate-500 dark:text-slate-400">{WHY[t.why]}</span>
                {t.note && <span className="w-full text-slate-700 dark:text-slate-200">{t.note}</span>}
              </li>
            ))}
          </ul>
          {recent.length < trades.length && showAll}
        </details>
      )}
    </section>
  )
}
