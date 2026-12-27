import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../api/client'
import type { ArenaContestantDTO } from '../../api/types'
import { shortDay } from '../../lib/yearlyReport'
import { SECTORS } from '../screener/screenerLabels'
import Button from '../ui/Button'
import { dollars, lookOf, WHY } from './arenaLabels'

const SHOWN = 20
const NUMBER = 'px-2 py-2 text-right tabular-nums'

const sectorName = (sector: string | null | undefined): string => (sector ? ((SECTORS as Record<string, string>)[sector] ?? sector) : '')

function StockName({ symbol, name, sector, link }: { symbol: string; name: string; sector?: string | null | undefined; link: boolean }) {
  return (
    <>
      {link ? (
        <Link to={`/equity/${encodeURIComponent(symbol)}`} className="font-bold text-slate-900 hover:underline">{symbol}</Link>
      ) : (
        <span className="font-bold text-slate-900">{symbol}</span>
      )}
      <span className="block max-w-[14rem] truncate text-[11px] font-normal text-slate-500">{[name, sectorName(sector)].filter(Boolean).join(' · ')}</span>
    </>
  )
}

/** What one contestant holds and why. `version` changes when the books have moved. */
export default function ContestantPanel({ id, version }: { id: string; version: string }) {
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

  const title = <h2 className="text-sm font-bold text-slate-900">พอร์ตของ {lookOf(id).short}</h2>
  if (state?.key !== key) {
    return <section className="rounded-2xl border border-edge bg-white p-4">{title}<p className="mt-2 text-xs text-slate-600">กำลังโหลด...</p></section>
  }
  if (!state.found) {
    return (
      <section role="alert" className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
        {title}
        <p className="my-2">โหลดพอร์ตไม่สำเร็จ</p>
        <Button size="sm" variant="secondary" onClick={() => setAttempt((n) => n + 1)}>ลองใหม่</Button>
      </section>
    )
  }

  const { holdings, ordered, trades, cash, value, dividends, costs, stop_level_pct: stop, stop_sold_all: soldAll } = state.found
  const isWhole = all === id
  const stocks = isWhole ? holdings : holdings.slice(0, SHOWN)
  const recent = isWhole ? trades : trades.slice(0, SHOWN)
  const showAll = <Button className="mt-2" size="sm" variant="ghost" onClick={() => setAll(id)}>แสดงทั้งหมด</Button>

  return (
    <section className="rounded-2xl border border-edge bg-white p-4 text-xs text-slate-700">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        {title}
        <p className="tabular-nums">
          {dollars(value)} · เงินสด {dollars(cash)} · ปันผลสะสม {dollars(dividends)} · ค่าซื้อขาย {dollars(costs)}
        </p>
      </div>
      {stop != null && (
        <p className="mt-2 rounded-lg bg-amber-50 px-3 py-2 font-semibold text-amber-900">
          ลงจากจุดสูงสุดถึง {stop.toFixed(0)}% ในรอบนี้ ระบบ{soldAll ? 'ขายหุ้นทั้งหมด' : 'ขายหุ้นครึ่งหนึ่ง'}ที่ราคาเปิดวันถัดไป
        </p>
      )}

      {ordered.length > 0 && (
        <div className="mt-3">
          <h3 className="font-bold text-slate-800">เลือกแล้ว รอราคาเปิด ({ordered.length} ตัว)</h3>
          <ul className="mt-1.5 grid gap-x-6 gap-y-1.5 sm:grid-cols-2">
            {ordered.slice(0, isWhole ? undefined : SHOWN).map((o) => (
              <li key={o.symbol}>
                <StockName {...o} link={o.symbol !== 'SPY'} />
                {o.reason && <span className="text-slate-600">{o.reason}</span>}
              </li>
            ))}
          </ul>
          {!isWhole && ordered.length > SHOWN && showAll}
        </div>
      )}

      {holdings.length > 0 && (
        <table className="mt-3 w-full">
          <caption className="pb-1 text-left font-bold text-slate-800">หุ้นที่ถือ ({holdings.length} ตัว)</caption>
          <thead>
            <tr className="border-b border-edge text-left text-[11px] text-slate-500">
              <th scope="col" className="py-1.5">หุ้น</th>
              <th scope="col" className={NUMBER}>น้ำหนัก</th>
              <th scope="col" className={`${NUMBER} hidden sm:table-cell`}>ราคา</th>
              <th scope="col" className={`${NUMBER} hidden sm:table-cell`}>มูลค่า</th>
            </tr>
          </thead>
          <tbody>
            {stocks.map((h) => (
              <tr key={h.symbol} className="border-b border-edge/60 last:border-0">
                <th scope="row" className="py-2 text-left">
                  <StockName {...h} link={h.symbol !== 'SPY'} />
                  {h.reason && <span className="block font-normal text-slate-700">{h.reason}</span>}
                  {h.missing_sessions > 0 && <span className="text-[11px] font-semibold text-amber-800">ใช้ราคาเดิม ขาดราคา {h.missing_sessions} วัน</span>}
                </th>
                <td className={NUMBER}>{h.weight_pct.toFixed(1)}%</td>
                <td className={`${NUMBER} hidden sm:table-cell`}>{dollars(h.price, 2)}</td>
                <td className={`${NUMBER} hidden sm:table-cell`}>{dollars(h.value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {stocks.length < holdings.length && showAll}

      {trades.length > 0 && (
        <details className="mt-3">
          <summary className="cursor-pointer font-bold text-slate-800">รายการซื้อขายจำลอง ({trades.length})</summary>
          <ul className="mt-1.5 divide-y divide-edge/60">
            {recent.map((t) => (
              <li key={`${t.day}${t.symbol}${t.why}`} className="flex flex-wrap justify-between gap-x-4 py-1.5 tabular-nums">
                <span>
                  {shortDay(t.day)} · <strong className={t.side === 'buy' ? 'text-emerald-700' : 'text-rose-700'}>{t.side === 'buy' ? 'ซื้อ' : 'ขาย'} {t.symbol}</strong>{' '}
                  {t.shares.toLocaleString('en-US', { maximumFractionDigits: 2 })} หุ้น ที่ {dollars(t.price, 2)}
                </span>
                <span className="text-slate-500">{WHY[t.why]}</span>
              </li>
            ))}
          </ul>
          {recent.length < trades.length && showAll}
        </details>
      )}
    </section>
  )
}
