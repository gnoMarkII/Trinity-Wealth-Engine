import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import type {
  ActualPortfolioStateDTO,
  AssetProfitDTO,
  LateNavDTO,
  YearlyProblemDTO,
  YearlyReportDTO,
  YearResultDTO,
} from '../../api/types'
import { usePageVisibility } from '../../hooks/usePageVisibility'
import {
  baht,
  lateNavTexts,
  moneyParts,
  periodOf,
  problemText,
  shortDay,
  signedBaht,
  signedPct,
  verdictOf,
} from '../../lib/yearlyReport'
import YearReturnChart from '../charts/YearReturnChart'
import Button from '../ui/Button'
import { RefreshIcon } from '../ui/AppIcons'

const POLL_MS = 3_000
const LISTED = 5
const PROFIT_COLOR = '#257de0'
const LOSS_COLOR = '#ec4647'
const PART_COLORS = { start: '#878787', bought: '#c2c2c2', profit: PROFIT_COLOR }
/** Such a portfolio has no yearly results, however often they are asked for. */
const NOT_MEASURED: YearlyProblemDTO['reason'][] = ['no_trades', 'statement']

interface Props {
  portfolioId: string
  active: boolean
  /** Any change to it, such as a new trade, reads the report again. */
  portfolio: ActualPortfolioStateDTO | null
  /** The years were worked out anew, and with them the profit of each day. */
  onRebuilt: () => void
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-sky-200 bg-panel px-6 py-16 text-center text-sm text-slate-600">
      {children}
    </div>
  )
}

interface UpdateProps {
  builtAt?: string | null
  busy: boolean
  failed: boolean
  onPress: () => void
}

function Update({ builtAt, busy, failed, onPress }: UpdateProps) {
  const lastTime = builtAt ? `คิดล่าสุด ${shortDay(builtAt)} ${builtAt.slice(11, 16)}` : ''
  return (
    <div className="inline-flex flex-wrap items-center justify-end gap-x-3 gap-y-1">
      <p role="status" className={`text-xs ${failed ? 'font-semibold text-rose-700' : 'text-slate-600'}`}>
        {failed ? 'สั่งอัปเดตไม่สำเร็จ ลองอีกครั้ง' : lastTime}
      </p>
      <Button variant="secondary" size="sm" onClick={onPress} disabled={busy}>
        <span className="flex items-center gap-1.5">
          <RefreshIcon className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} aria-hidden="true" />
          {busy ? 'กำลังอัปเดต' : 'อัปเดต'}
        </span>
      </Button>
    </div>
  )
}

function Tile({ title, value, children }: { title: string; value: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl bg-surface-strong px-4 py-3">
      <p className="text-xs text-slate-600">{title}</p>
      <p className="my-0.5 text-xl font-bold tabular-nums text-slate-900">{value}</p>
      <div className="text-xs tabular-nums text-slate-600">{children}</div>
    </div>
  )
}

function AssetList({ title, assets, largest, empty }: { title: string; assets: AssetProfitDTO[]; largest: number; empty: string }) {
  return (
    <div>
      <h3 className="mb-2 text-sm font-semibold text-slate-900">{title}</h3>
      {assets.length === 0 && <p className="text-xs text-slate-500">{empty}</p>}
      <ul>
        {assets.map(({ symbol, profit }) => (
          <li key={symbol} className="grid h-7 grid-cols-[8.5rem_minmax(0,1fr)_4rem] items-center gap-2 text-xs text-slate-700">
            <span className="truncate" title={symbol}>{symbol}</span>
            <span
              className="h-3 rounded-r"
              style={{
                width: `max(2px, ${(Math.abs(profit) / largest) * 100}%)`,
                background: profit < 0 ? LOSS_COLOR : PROFIT_COLOR,
              }}
            />
            <span className="text-right tabular-nums">{signedBaht(profit)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function YearDetails({ year, lateNavs }: { year: YearResultDTO; lateNavs: LateNavDTO[] }) {
  const realized = Math.round(year.realized)
  const parts = moneyParts(year)
  const best = year.assets.filter((a) => a.profit > 0).slice(0, LISTED)
  const worst = year.assets.filter((a) => a.profit < 0).slice(-LISTED).reverse()
  const largest = Math.max(best[0]?.profit ?? 0, -(worst[0]?.profit ?? 0))
  const indexGap = year.index_profit == null ? 0 : Math.round(year.index_profit) - Math.round(year.profit)

  return (
    <>
      <p aria-live="polite" className="text-base font-bold text-slate-900">{verdictOf(year)}</p>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <Tile title="กำไรทั้งปี (บาท)" value={signedBaht(year.profit)}>
          <p>ขายแล้ว {signedBaht(realized)}</p>
          <p>
            ยังไม่ขาย {year.start_value > 0 && 'เปลี่ยนจากต้นปี '}
            {signedBaht(Math.round(year.profit) - realized)}
          </p>
        </Tile>
        {year.index_profit != null && (
          <Tile title="ถ้าซื้อ S&P 500 แทน (บาท)" value={signedBaht(year.index_profit)}>
            {indexGap === 0 ? 'เท่ากับเรา' : `${indexGap > 0 ? 'มากกว่า' : 'น้อยกว่า'}เรา ${baht(indexGap)}`}
          </Tile>
        )}
        {year.held_pct != null && (
          <Tile title="ถ้าถือพอร์ตต้นปีเฉยๆ" value={signedPct(year.held_pct)}>
            เราทำได้ {signedPct(year.portfolio_pct)}
          </Tile>
        )}
      </div>

      <YearReturnChart year={year} />

      <div>
        <h3 className="mb-2 text-sm font-semibold text-slate-900">เงินในพอร์ตมาจากไหน</h3>
        <div aria-hidden="true" className="flex h-3.5 gap-0.5 overflow-hidden rounded-r">
          {parts.filter((part) => part.amount > 0).map((part) => (
            <span key={part.key} style={{ flex: `${part.amount} 1 0`, background: PART_COLORS[part.key] }} />
          ))}
        </div>
        <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs tabular-nums text-slate-600">
          {parts.map((part) => (
            <li key={part.key} className="flex items-center gap-1.5">
              {part.amount > 0 && <span className="h-2.5 w-2.5 rounded-sm" style={{ background: PART_COLORS[part.key] }} />}
              {part.amount < 0 && 'หัก '}
              {part.label} {baht(part.amount)}
            </li>
          ))}
          <li className="font-semibold text-slate-800">รวมเป็น {baht(year.end_value)} บาท</li>
        </ul>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <AssetList title="ตัวที่ทำกำไรมากที่สุด (บาท)" assets={best} largest={largest} empty="ไม่มีตัวที่กำไร" />
        <AssetList title="ตัวที่ขาดทุนมากที่สุด (บาท)" assets={worst} largest={largest} empty="ไม่มีตัวที่ขาดทุน" />
      </div>

      <div className="text-xs leading-relaxed text-slate-500">
        <p>
          คิดเป็นบาทที่ราคาปิด {shortDay(year.last_day)} {year.year} ไม่รวมเงินสดและปันผล ทั้งของเราและ S&amp;P 500
        </p>
        {lateNavTexts(lateNavs).map((text) => <p key={text}>{text}</p>)}
        <p>เปอร์เซ็นต์ไม่นับเงินที่ซื้อเพิ่มหรือขายออกเป็นผลตอบแทน จึงไม่เท่ากับกำไรหารมูลค่าต้นปี</p>
        {year.estimated_trades.length > 0 && <p>วันซื้อขาย {year.estimated_trades.join(', ')} ในปีนี้เป็นค่าประมาณ</p>}
      </div>
    </>
  )
}

/** What each calendar year earned, next to the S&P 500 and to leaving the portfolio alone. */
export default function PortfolioYearlyTab({ portfolioId, active, portfolio, onRebuilt }: Props) {
  const [report, setReport] = useState<YearlyReportDTO | null>(null)
  const [failed, setFailed] = useState<'load' | 'refresh' | null>(null)
  const [sending, setSending] = useState(false)
  const [chosen, setChosen] = useState<number | null>(null)
  const isVisible = usePageVisibility()
  const requestRef = useRef(0)
  const builtAtRef = useRef<string | null | undefined>(undefined)

  const ask = useCallback(async (request: 'load' | 'refresh') => {
    const id = ++requestRef.current
    try {
      const result = await (request === 'load' ? api.getYearlyReport(portfolioId) : api.refreshYearlyReport(portfolioId))
      if (requestRef.current !== id) return
      setReport(result)
      setFailed(null)
    } catch {
      if (requestRef.current === id) setFailed(request)
    }
  }, [portfolioId])

  const refresh = async () => {
    setSending(true)
    setFailed(null)
    await ask('refresh')
    setSending(false)
  }

  useEffect(() => {
    if (active) void ask('load')
  }, [active, ask, portfolio])

  const refreshing = report?.refreshing ?? false
  useEffect(() => {
    if (!refreshing || !active || !isVisible) return
    const timer = window.setInterval(() => void ask('load'), POLL_MS)
    return () => window.clearInterval(timer)
  }, [refreshing, active, isVisible, ask])

  useEffect(() => {
    if (!report) return
    const builtAt = report.built_at ?? null
    if (builtAtRef.current !== undefined && builtAtRef.current !== builtAt) onRebuilt()
    builtAtRef.current = builtAt
  }, [report, onRebuilt])

  if (!report) {
    if (!failed) return <Message><span className="animate-pulse">กำลังโหลดผลงานรายปี...</span></Message>
    return (
      <Message>
        <p className="mb-3">โหลดผลงานรายปีไม่สำเร็จ</p>
        <Button variant="secondary" size="sm" onClick={() => void ask('load')}>ลองใหม่</Button>
      </Message>
    )
  }

  const busy = sending || refreshing
  const update = (
    <Update builtAt={report.built_at} busy={busy} failed={failed === 'refresh'} onPress={() => void refresh()} />
  )

  const year = report.years.find((y) => y.year === chosen) ?? report.years[0]
  if (!year) {
    if (busy) return <Message>กำลังคิดผลงานรายปีครั้งแรก รอสักครู่</Message>
    return (
      <Message>
        <p>{report.problem ? problemText(report.problem) : 'รอราคาปิดวันแรกหลังการซื้อครั้งแรก แล้วผลงานจะแสดงที่นี่'}</p>
        {!(report.problem && NOT_MEASURED.includes(report.problem.reason)) && <div className="mt-3">{update}</div>}
      </Message>
    )
  }

  return (
    <section aria-label="ผลงานรายปี" className="space-y-5 rounded-2xl border border-sky-100 bg-panel p-4 shadow-sm sm:p-6">
      <div className="flex justify-end">{update}</div>

      {report.problem && (
        <p role="status" className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
          {problemText(report.problem)} ระหว่างนี้แสดงผลครั้งล่าสุดที่คิดได้
        </p>
      )}

      <div role="group" aria-label="เลือกปี" className="grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-3">
        {report.years.map((y) => {
          const selected = y.year === year.year
          return (
            <button
              key={y.year}
              type="button"
              aria-pressed={selected}
              onClick={() => setChosen(y.year)}
              className={`rounded-xl border px-4 py-3 text-left transition-colors ${
                selected ? 'border-flow-blue bg-sky-50' : 'border-sky-100 bg-white/70 hover:border-sky-300'
              }`}
            >
              <span className="block text-xs text-slate-600">
                <span className="font-bold text-slate-900">{y.year}</span> {periodOf(y)}
              </span>
              <span className={`my-0.5 block text-2xl font-bold tabular-nums ${selected ? 'text-sky-700' : 'text-slate-900'}`}>
                {signedPct(y.portfolio_pct)}
              </span>
              <span className="block text-xs tabular-nums text-slate-600">S&amp;P 500 {signedPct(y.index_pct)}</span>
            </button>
          )
        })}
      </div>

      <YearDetails year={year} lateNavs={year === report.years[0] ? report.late_navs : []} />
    </section>
  )
}
