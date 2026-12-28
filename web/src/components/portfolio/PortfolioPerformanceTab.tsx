import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../../api/client'
import type {
  ActualPortfolioStateDTO,
  AssetProfitDTO,
  LateNavDTO,
  YearlyProblemDTO,
  YearlyReportDTO,
} from '../../api/types'
import { usePageVisibility } from '../../hooks/usePageVisibility'
import { CHART_COLORS } from '../../lib/plotScale'
import {
  baht,
  indexInBaht,
  lateNavTexts,
  longDay,
  periodsOf,
  problemText,
  shortDay,
  signedBaht,
  signedPct,
  verdictOf,
  type Period,
} from '../../lib/yearlyReport'
import PeriodChart from '../charts/PeriodChart'
import Button from '../ui/Button'
import { RefreshIcon } from '../ui/AppIcons'
import PeriodTrading from './PeriodTrading'
import RecordedValues from './RecordedValues'

const POLL_MS = 3_000
const LISTED = 5
/** Such a portfolio has no returns, however often they are asked for. */
const NOT_MEASURED: YearlyProblemDTO['reason'][] = ['no_trades', 'statement']

interface Props {
  portfolioId: string
  active: boolean
  /** Any change to it, such as a new trade, reads the report again. */
  portfolio: ActualPortfolioStateDTO | null
}

function Message({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-sky-200 bg-panel px-6 py-16 text-center text-sm text-slate-600">
      {children}
    </div>
  )
}

interface UpdateProps {
  builtAt: string | null | undefined
  busy: boolean
  failed: boolean
  onPress: () => void
}

function Update({ builtAt, busy, failed, onPress }: UpdateProps) {
  const lastTime = builtAt ? `คิดล่าสุด ${shortDay(builtAt)} ${builtAt.slice(11, 16)}` : ''
  return (
    <div className="ml-auto inline-flex flex-wrap items-center justify-end gap-x-3 gap-y-1">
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

function Tile({ title, value, children }: { title: string; value: string; children: ReactNode }) {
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
                background: profit < 0 ? CHART_COLORS.loss : CHART_COLORS.ours,
              }}
            />
            <span className="text-right tabular-nums">{signedBaht(profit)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function PeriodDetails({ period, cashFrom, lateNavs }: { period: Period; cashFrom: string | null; lateNavs: LateNavDTO[] }) {
  const { result } = period
  const realized = Math.round(result.realized)
  const best = result.assets.filter((a) => a.profit > 0).slice(0, LISTED)
  const worst = result.assets.filter((a) => a.profit < 0).slice(-LISTED).reverse()
  const largest = Math.max(best[0]?.profit ?? 0, -(worst[0]?.profit ?? 0))
  const indexGap = result.index_profit == null ? 0 : Math.round(result.index_profit) - Math.round(result.profit)

  return (
    <>
      <div>
        <p aria-live="polite" className="text-base font-bold text-slate-900">{verdictOf(period)}</p>
        <p className="mt-0.5 text-xs tabular-nums text-slate-600">{indexInBaht(result)}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <Tile title="กำไร (บาท)" value={signedBaht(result.profit)}>
          <p>ขายแล้ว {signedBaht(realized)}</p>
          <p>
            ยังไม่ขาย {result.start_value > 0 && 'เปลี่ยนไป '}
            {signedBaht(Math.round(result.profit) - realized)}
          </p>
        </Tile>
        {result.index_profit != null && (
          <Tile title="ถ้าซื้อ S&P 500 แทน (บาท)" value={signedBaht(result.index_profit)}>
            {indexGap === 0 ? 'เท่ากับเรา' : `${indexGap > 0 ? 'มากกว่า' : 'น้อยกว่า'}เรา ${baht(indexGap)}`}
          </Tile>
        )}
        {result.held_pct != null && (
          <Tile title={`ถ้าถือ${period.startName}เฉยๆ`} value={signedPct(result.held_pct)}>
            เราทำได้ {signedPct(result.portfolio_pct)}
          </Tile>
        )}
      </div>

      <PeriodChart period={period} cashFrom={cashFrom} />

      <div className="grid gap-6 md:grid-cols-2">
        <AssetList title="ตัวที่ทำกำไรมากที่สุด (บาท)" assets={best} largest={largest} empty="ไม่มีตัวที่กำไร" />
        <AssetList title="ตัวที่ขาดทุนมากที่สุด (บาท)" assets={worst} largest={largest} empty="ไม่มีตัวที่ขาดทุน" />
      </div>

      <div className="text-xs leading-relaxed text-slate-500">
        <p>คิดเป็นบาทที่ราคาปิด {longDay(result.last_day)} ไม่รวมเงินสดและปันผล ทั้งของเราและ S&amp;P 500</p>
        {lateNavTexts(lateNavs).map((text) => <p key={text}>{text}</p>)}
        <p>เปอร์เซ็นต์ไม่นับเงินที่ซื้อเพิ่มหรือขายออกเป็นผลตอบแทน จึงไม่เท่ากับกำไรหารมูลค่าตอนเริ่ม</p>
        {period.key === 'start' && <p>ช่อง S&amp;P 500 แทน คิดต่อเนื่องจากวันแรก จึงไม่เท่ากับผลรวมของแต่ละปี</p>}
        {result.estimated_trades.length > 0 && <p>วันซื้อขาย {result.estimated_trades.join(', ')} ในช่วงนี้เป็นค่าประมาณ</p>}
      </div>

      <PeriodTrading result={result} />
    </>
  )
}

/** What the portfolio earned over the period chosen, next to the S&P 500 and to leaving it alone. */
export default function PortfolioPerformanceTab({ portfolioId, active, portfolio }: Props) {
  const [report, setReport] = useState<YearlyReportDTO | null>(null)
  const [failed, setFailed] = useState<'load' | 'refresh' | null>(null)
  const [sending, setSending] = useState(false)
  const [chosen, setChosen] = useState<string | null>(null)
  const isVisible = usePageVisibility()
  const requestRef = useRef(0)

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

  if (!report) {
    if (!failed) return <Message><span className="animate-pulse">กำลังโหลดผลงาน...</span></Message>
    return (
      <Message>
        <p className="mb-3">โหลดผลงานไม่สำเร็จ</p>
        <Button variant="secondary" size="sm" onClick={() => void ask('load')}>ลองใหม่</Button>
      </Message>
    )
  }

  const busy = sending || refreshing
  const { problem } = report
  const periods = periodsOf(report)
  const latestYear = String(report.years[0]?.year)
  const period = periods.find(({ key }) => key === chosen) ?? periods.find(({ key }) => key === latestYear)
  const endsOnLatestDay = period?.result.last_day === report.years[0]?.last_day
  const update = (
    <Update builtAt={report.built_at} busy={busy} failed={failed === 'refresh'} onPress={() => void refresh()} />
  )

  return (
    <section aria-label="ผลงาน" className="space-y-5 rounded-2xl border border-sky-100 bg-panel p-4 shadow-sm sm:p-6">
      {!period && (
        <div className="flex flex-wrap items-center gap-3">
          <p role="status" className="text-sm text-slate-700">
            {busy
              ? 'กำลังคิดผลงานครั้งแรก รอสักครู่'
              : problem
                ? problemText(problem)
                : 'รอราคาปิดวันแรกหลังการซื้อครั้งแรก แล้วผลงานจะแสดงที่นี่'}
          </p>
          {!busy && !(problem && NOT_MEASURED.includes(problem.reason)) && update}
        </div>
      )}

      {period && (
        <>
          <div className="flex">{update}</div>

          {problem && (
            <p role="status" className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
              {problemText(problem)} ระหว่างนี้แสดงผลครั้งล่าสุดที่คิดได้
            </p>
          )}

          <div role="group" aria-label="เลือกช่วง" className="grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-3">
            {periods.map(({ key, name, covers, result }) => {
              const selected = key === period.key
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => setChosen(key)}
                  className={`rounded-xl border px-4 py-3 text-left transition-colors ${
                    selected ? 'border-flow-blue bg-sky-50' : 'border-sky-100 bg-white/70 hover:border-sky-300'
                  }`}
                >
                  <span className="block text-xs text-slate-600">
                    <span className="font-bold text-slate-900">{name}</span> {covers}
                  </span>
                  <span className={`my-0.5 block text-2xl font-bold tabular-nums ${selected ? 'text-sky-700' : 'text-slate-900'}`}>
                    {signedPct(result.portfolio_pct)}
                  </span>
                  <span className="block text-xs tabular-nums text-slate-600">S&amp;P 500 {signedPct(result.index_pct)}</span>
                </button>
              )
            })}
          </div>

          <PeriodDetails
            period={period}
            cashFrom={report.cash_from ?? null}
            // Later NAVs only change results that end on the latest day
            lateNavs={endsOnLatestDay ? report.late_navs : []}
          />
        </>
      )}

      {!!report.not_counted?.length && (
        <p className="text-xs text-slate-600">
          ไม่รวมหุ้นสหกรณ์ ({report.not_counted.join(', ')}) ในผลตอบแทน กำไร มูลค่า และเงินฝากของช่วงข้างบน เพราะไม่มีราคาตลาดให้เทียบ
        </p>
      )}

      <RecordedValues
        portfolioId={portfolioId}
        portfolio={portfolio}
        after={period?.result.measured_from}
        // The closes of the latest day are recorded on the morning after it
        until={endsOnLatestDay ? undefined : period?.result.last_day}
        withChart={!period}
      />
    </section>
  )
}
