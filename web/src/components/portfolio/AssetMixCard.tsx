import { useMemo, useState } from 'react'
import type { ActualHoldingDTO, PerformanceSnapshotDTO } from '../../api/types'
import { COOP, COOP_NAME } from '../../lib/coop'
import { usePointed } from '../../hooks/usePointed'
import { useRecordedDays } from '../../hooks/useRecordedDays'
import { areaPath, type PlotScale, ticksFor } from '../../lib/plotScale'
import { isPvdHolding } from '../../lib/pvdPresentation'
import { baht, longDay, monthName } from '../../lib/yearlyReport'
import { BoxKey, Legend } from '../charts/Legend'
import TimePlot from '../charts/TimePlot'
import { TreemapChart, type TreemapItem } from '../charts/TreemapChart'
import ViewSwitch from '../ui/ViewSwitch'
import CyclicalHoldings from './CyclicalHoldings'

const VIEWS = [
  { key: 'now', label: 'ตอนนี้' },
  { key: 'history', label: 'ย้อนหลัง' },
] as const

/** Stacked in this order, which keeps neighbours apart for the colour-blind too. */
const CLASSES = [
  { key: 'Stock', name: 'หุ้น', color: '#257de0' },
  { key: 'Gold', name: 'ทอง', color: '#f59e0b' },
  { key: 'Fund', name: 'กองทุน', color: '#8b5cf6' },
  { key: 'Cash', name: 'เงินสด', color: '#0e9384' },
  { key: 'PVD', name: 'กองทุนสำรองเลี้ยงชีพ', color: '#64748b' },
  { key: COOP, name: COOP_NAME, color: '#be185d' },
]
const OTHER_COLORS = ['#db2777', '#65a30d', '#0f172a']
const nameOfClass = (key: string): string => CLASSES.find((known) => known.key === key)?.name ?? key
const TICKS = ticksFor([100], true)

type Breakdown = Record<string, number>
const sumOf = (breakdown: Breakdown): number => Object.values(breakdown).reduce((sum, value) => sum + value, 0)

/** Positions of the days that have a breakdown, split where days without one lie between. */
function runsOf(breakdowns: (Breakdown | null)[]): number[][] {
  const runs: number[][] = []
  breakdowns.forEach((breakdown, at) => {
    if (!breakdown) return
    const run = runs[runs.length - 1]
    if (run && run[run.length - 1] === at - 1) run.push(at)
    else runs.push([at])
  })
  return runs
}

function MixHistory({ rows }: { rows: PerformanceSnapshotDTO[] }) {
  const [pointed, onPoint] = usePointed(rows)
  const { days, breakdowns, classes, runs } = useMemo(() => {
    const found = rows.map(({ Asset_Class_Values_THB: values }) => (values && sumOf(values) > 0 ? values : null))
    const held = new Set(found.flatMap((breakdown) => Object.keys(breakdown ?? {}).filter((key) => breakdown![key]! > 0)))
    const others = [...held].filter((key) => !CLASSES.some((known) => known.key === key)).sort()
    return {
      days: rows.map((row) => row.Date),
      breakdowns: found,
      classes: [
        ...CLASSES.filter(({ key }) => held.has(key)),
        ...others.map((key, i) => ({ key, name: key, color: OTHER_COLORS[i % OTHER_COLORS.length]! })),
      ],
      runs: runsOf(found),
    }
  }, [rows])

  if (!runs.some((run) => run.length > 1)) {
    return <p className="text-xs text-slate-600">ยังไม่มีประวัติสัดส่วนให้แสดง ระบบบันทึกเพิ่มให้วันละครั้ง</p>
  }

  const at = pointed ?? days.length - 1
  const shown = breakdowns[at]
  const percentUpTo = (day: number, count: number) => {
    const breakdown = breakdowns[day]!
    return (classes.slice(0, count).reduce((sum, { key }) => sum + (breakdown[key] ?? 0), 0) / sumOf(breakdown)) * 100
  }
  const area = (run: number[], level: number, { x, y }: PlotScale) =>
    areaPath(
      run.map((day) => percentUpTo(day, level + 1)),
      run.map((day) => percentUpTo(day, level)),
      { x: (i) => x(run[i]!), y },
    )
  const cashFrom = rows.find((row) => row.Cash_Balance > 0)?.Date
  const warnings = rows.filter((row) => row.coverage_warning)

  return (
    <>
      <Legend>
        <li>{longDay(days[at]!)}</li>
        {classes.map(({ key, name, color }) => (
          <BoxKey key={key} color={color}>
            {name}
            {shown && ` ${(((shown[key] ?? 0) / sumOf(shown)) * 100).toFixed(1)}%`}
            {shown && pointed !== null && ` (${baht(shown[key] ?? 0)} บาท)`}
          </BoxKey>
        ))}
        {!shown && <li>ไม่มีข้อมูลสัดส่วนของวันนี้</li>}
      </Legend>
      <TimePlot
        label={`กราฟสัดส่วนสินทรัพย์ ${classes.map(({ name }) => name).join(' ')} ตั้งแต่ ${longDay(days[0]!)}`}
        days={days}
        ticks={TICKS}
        tickText={(tick) => `${tick}%`}
        pointed={pointed}
        onPoint={onPoint}
      >
        {(scale) =>
          classes.map(({ key, color }, level) => (
            <path key={key} d={runs.map((run) => area(run, level, scale)).join('')} fill={color} stroke="#ffffff" strokeWidth={1} vectorEffect="non-scaling-stroke" />
          ))
        }
      </TimePlot>
      {cashFrom && cashFrom > days[0]! && (
        <p className="mt-2 text-xs text-slate-600">
          ระบบเริ่มบันทึกเงินสดเมื่อ {monthName(cashFrom)} {cashFrom.slice(0, 4)}
        </p>
      )}
      {warnings.length > 0 && (
        <div className="mt-2 text-xs text-amber-800">
          <p>บางวันยอดรวมของแต่ละประเภทไม่ตรงกับมูลค่าพอร์ต</p>
          <ul>
            {warnings.slice(-3).map((row) => <li key={row.Date}>{`${longDay(row.Date)}: ${row.coverage_warning}`}</li>)}
          </ul>
        </div>
      )}
    </>
  )
}

interface Props {
  portfolioId: string
  holdings: ActualHoldingDTO[]
}

/** What the portfolio is made of, today or on every day recorded. */
export default function AssetMixCard({ portfolioId, holdings }: Props) {
  const [view, setView] = useState<(typeof VIEWS)[number]['key']>('now')
  const { rows, failed } = useRecordedDays(portfolioId, view === 'history', holdings)
  const items = useMemo(
    () =>
      holdings.map((holding): TreemapItem => ({
        id: holding.symbol,
        value: holding.market_value_thb ?? 0,
        group: nameOfClass(holding.asset_type),
        // The gain of a provident fund is known for the whole, not for its parts
        gain: isPvdHolding(holding) || holding.asset_type === 'Cash' ? null : (holding.unrealized_pnl_percent ?? null),
      })),
    [holdings],
  )

  return (
    <section aria-label="สัดส่วนสินทรัพย์" className="rounded-2xl border border-sky-100 bg-panel p-4 shadow-sm sm:p-6">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-base font-bold text-slate-900">สัดส่วนสินทรัพย์</h3>
        <ViewSwitch label="ช่วงเวลาของสัดส่วน" options={VIEWS} value={view} onChange={setView} />
      </div>
      {view === 'now' ? (
        <>
          <TreemapChart items={items} />
          <CyclicalHoldings holdings={holdings} />
        </>
      ) : rows ? (
        <MixHistory rows={rows} />
      ) : (
        <p role="status" className="text-xs text-slate-500">
          {failed ? 'โหลดประวัติสัดส่วนไม่สำเร็จ' : 'กำลังโหลด...'}
        </p>
      )}
    </section>
  )
}
