import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../api/client'
import type { StockBuzzDTO, TalkedAboutStockDTO } from '../../api/types'
import Button from '../ui/Button'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'
import SegmentedControl from '../ui/SegmentedControl'
import { RECIPES } from './screenerLabels'

const TAG = 'rounded-md border px-1.5 py-0.5 text-[11px] font-semibold'

function Row({ stock, most }: { stock: TalkedAboutStockDTO; most: number }) {
  const change = stock.change_pct
  return (
    <li className="grid grid-cols-[1.75rem_minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1.5 px-4 py-3 sm:grid-cols-[2rem_minmax(0,1fr)_12rem_5.5rem]">
      <span className="text-right font-mono text-xs tabular-nums text-slate-600">{stock.rank}</span>
      <div className="min-w-0">
        <Link
          to={`/equity/${encodeURIComponent(stock.symbol)}`}
          className="flex items-baseline gap-2 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
        >
          <span className="font-mono text-sm font-bold text-slate-900">{stock.symbol}</span>{' '}
          <span className="truncate text-xs text-slate-600">{stock.name}</span>
        </Link>
        <div className="mt-1 flex flex-wrap gap-1.5 empty:hidden">
          {stock.is_rising && <span className={`${TAG} border-amber-200 bg-amber-50 text-amber-900`}>เพิ่งพุ่ง</span>}
          {stock.is_trending && <span className={`${TAG} border-sky-200 bg-sky-50 text-sky-900`}>ติดกระแส Yahoo</span>}
          {stock.on_lists.length > 0 && (
            <span className={`${TAG} border-emerald-200 bg-emerald-50 text-emerald-900`}>
              ผ่านเกณฑ์{stock.on_lists.map((r) => RECIPES[r].label).join(', ')}
            </span>
          )}
          {!stock.in_screener && <span className={`${TAG} border-slate-200 bg-white text-slate-600`}>ไม่อยู่ในตัวสแกน</span>}
        </div>
      </div>
      <div className="col-start-2 sm:col-start-3">
        <div className="flex items-baseline justify-between gap-2 text-xs">
          <span className="font-bold tabular-nums text-slate-900">{stock.mentions.toLocaleString()} ครั้ง</span>
          <span className="tabular-nums text-slate-600">
            {stock.mentions_day_before == null ? 'วันก่อนไม่ติดรายชื่อ' : `วันก่อน ${stock.mentions_day_before.toLocaleString()}`}
          </span>
        </div>
        <div className="mt-1 h-1.5 rounded-full bg-slate-100" aria-hidden="true">
          <div className="h-full rounded-full bg-sky-600" style={{ width: `${Math.max(1, (stock.mentions / most) * 100)}%` }} />
        </div>
      </div>
      <span
        className={`col-start-3 row-start-1 text-right text-xs font-semibold tabular-nums sm:col-start-4 ${
          change == null || change === 0 ? 'text-slate-600' : change > 0 ? 'text-emerald-700' : 'text-rose-700'
        }`}
      >
        <span className="font-normal text-slate-600">ราคา</span>{' '}
        {change == null ? '–' : `${change > 0 ? '+' : ''}${change.toFixed(1)}%`}
      </span>
    </li>
  )
}

export default function BuzzTab() {
  const [buzz, setBuzz] = useState<StockBuzzDTO | 'failed' | null>(null)
  const [onlyRising, setOnlyRising] = useState(false)

  const load = useCallback(() => {
    let cancelled = false
    setBuzz(null)
    api
      .getStockBuzz()
      .then((result) => !cancelled && setBuzz(result))
      .catch(() => !cancelled && setBuzz('failed'))
    return () => {
      cancelled = true
    }
  }, [])
  useEffect(() => load(), [load])

  const ready = buzz && buzz !== 'failed' ? buzz : null
  const rising = ready?.stocks.filter((s) => s.is_rising) ?? []
  const shown = onlyRising ? rising : (ready?.stocks ?? [])
  const updated = ready && new Date(ready.updated_at).toLocaleString('th-TH', { dateStyle: 'medium', timeStyle: 'short' })

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-slate-900">หุ้นสหรัฐที่คนกำลังพูดถึง</h1>
          <p className="mt-0.5 max-w-prose text-xs text-slate-600">
            นับจาก Reddit ใน 24 ชั่วโมงล่าสุด ถูกพูดถึงมากไม่ได้แปลว่าน่าซื้อ และไม่มีผลกับอันดับของตัวสแกน
          </p>
        </div>
        {updated && <span className="text-xs text-slate-600">อัปเดต {updated}</span>}
      </header>

      {buzz === null && <TopLoadingRibbon label="กำลังนับหุ้นที่คนพูดถึง..." />}
      {buzz === 'failed' && (
        <div role="alert" className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-center text-sm text-rose-800">
          <p className="font-bold">โหลดรายชื่อไม่สำเร็จ</p>
          <p className="mt-1 text-xs">แหล่งข้อมูลอาจไม่พร้อมใช้งานชั่วคราว รอสัก 5 นาทีแล้วลองอีกครั้ง</p>
          <Button className="mt-3" size="sm" variant="secondary" onClick={load}>ลองใหม่</Button>
        </div>
      )}

      {ready && (
        <>
          {ready.is_old && (
            <p role="alert" className="text-xs font-semibold text-rose-700">อัปเดตล่าสุดไม่สำเร็จ กำลังแสดงรายชื่อของ {updated}</p>
          )}
          {!ready.trending_known && (
            <p className="text-xs font-semibold text-amber-900">อ่านรายชื่อจาก Yahoo ไม่ได้ รอบนี้จึงไม่มีป้าย "ติดกระแส Yahoo"</p>
          )}
          <span id="buzz-filter" className="sr-only">ตัวกรอง</span>
          <div className="flex">
            <SegmentedControl
              options={[
                { key: 'all', label: `พูดถึงมากสุด (${ready.stocks.length})` },
                { key: 'rising', label: `เพิ่งพุ่ง (${rising.length})` },
              ]}
              value={onlyRising ? 'rising' : 'all'}
              onChange={(v) => setOnlyRising(v === 'rising')}
              ariaLabelledby="buzz-filter"
            />
          </div>
          <p className="text-xs text-slate-600">
            {onlyRising
              ? 'ถูกพูดถึงอย่างน้อย 10 ครั้ง และเพิ่มเป็น 2 เท่าของวันก่อนขึ้นไป'
              : 'ตัวที่ถูกพูดถึงไม่ถึง 10 ครั้ง อันดับต่างกันเล็กน้อยไม่มีความหมาย'}
          </p>
          {shown.length === 0 ? (
            <p className="rounded-2xl border border-dashed border-edge bg-white p-8 text-center text-sm text-slate-600">ตอนนี้ไม่มีหุ้นที่เพิ่งพุ่ง</p>
          ) : (
            <ol className="divide-y divide-slate-100 rounded-2xl border border-edge bg-white">
              {shown.map((s) => <Row key={s.symbol} stock={s} most={ready.stocks[0]?.mentions ?? 1} />)}
            </ol>
          )}
          {ready.doubtful.length > 0 && (
            <p className="text-xs text-slate-600">
              ไม่นำมาจัดอันดับ เพราะชื่อย่อตรงกับคำทั่วไปหรือศัพท์เทรด: {ready.doubtful.map((s) => `${s.symbol} (${s.mentions})`).join(', ')}
            </p>
          )}
          <p className="text-xs text-slate-600">
            ข้อมูลจาก{' '}
            <a href="https://apewisdom.io" target="_blank" rel="noreferrer" className="font-semibold text-sky-800 underline">ApeWisdom</a>{' '}
            และ Yahoo Finance · ผู้ใช้ Reddit ส่วนใหญ่เป็นรายย่อยที่ใช้ภาษาอังกฤษ และหุ้นเล็กอาจถูกปั่นกระแสได้
          </p>
        </>
      )}
    </div>
  )
}
