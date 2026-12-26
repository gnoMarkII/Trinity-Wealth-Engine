import { useMemo, useState } from 'react'
import { usePointed } from '../../hooks/usePointed'
import {
  CHART_COLORS,
  dayNamer,
  digitsFor,
  heightOf,
  isShort,
  monthLabels,
  severalYears,
  ticksFor,
  type Dash,
} from '../../lib/plotScale'
import { longDay, monthName, signedBaht, signedPct, type Period } from '../../lib/yearlyReport'
import ViewSwitch from '../ui/ViewSwitch'
import DailyProfit from './DailyProfit'
import { BoxKey, Legend, LineKey } from './Legend'
import TimePlot, { PlotFrame, PlotLine } from './TimePlot'
import ValueChart from './ValueChart'

const VIEWS = [
  { key: 'returns', label: 'ผลตอบแทน' },
  { key: 'value', label: 'มูลค่า' },
  { key: 'months', label: 'รายเดือน' },
  { key: 'days', label: 'รายวัน' },
] as const
type View = (typeof VIEWS)[number]['key']

interface Series<K extends string> {
  key: K
  name: string
  color: string
  width?: number
  dash?: Dash
}

const OURS = { key: 'portfolio_pct', name: 'พอร์ตเรา', color: CHART_COLORS.ours, width: 2.5 } as const
const INDEX = { key: 'index_pct', name: 'S&P 500', color: CHART_COLORS.index, dash: 'dashed' } as const
const HELD = { key: 'held_pct', name: 'ถือเฉยๆ', color: CHART_COLORS.held, dash: 'dotted' } as const
const BARS = [OURS, INDEX]

function Returns({ period: { name, result: { points, held_pct } } }: { period: Period }) {
  const [pointed, onPoint] = usePointed(points)
  const { days, lines, ticks } = useMemo(() => {
    const series: Series<'portfolio_pct' | 'index_pct' | 'held_pct'>[] = held_pct == null ? BARS : [...BARS, HELD]
    const filled = series.map((line) => ({ ...line, values: points.map((point) => point[line.key] ?? 0) }))
    return {
      days: points.map((point) => point.day),
      lines: filled,
      ticks: ticksFor(filled.flatMap((line) => line.values), true),
    }
  }, [points, held_pct])
  const at = pointed ?? points.length - 1
  const digits = digitsFor(ticks)

  return (
    <>
      <Legend>
        <li>{dayNamer(days)(days[at]!)}</li>
        {lines.map((line) => (
          <LineKey key={line.key} color={line.color} dash={line.dash}>
            {line.name} {signedPct(line.values[at]!)}
            {line.key === OURS.key && ` (${signedBaht(points[at]!.profit)} บาท)`}
          </LineKey>
        ))}
      </Legend>
      <TimePlot
        label={`กราฟผลตอบแทน ${name} ${lines.map((line) => `${line.name} ${signedPct(line.values[points.length - 1]!)}`).join(', ')}`}
        days={days}
        ticks={ticks}
        tickText={(tick) => signedPct(tick, digits)}
        pointed={pointed}
        onPoint={onPoint}
        dots={lines.map((line) => ({ color: line.color, value: line.values[at]! })).reverse()}
      >
        {(scale) =>
          lines.map(({ key, values, color, width, dash }) => (
            <PlotLine key={key} values={values} scale={scale} color={color} width={width} dash={dash} />
          ))
        }
      </TimePlot>
    </>
  )
}

function Months({ period: { name, result: { months } } }: { period: Period }) {
  const [pointed, onPoint] = usePointed(months)
  const { ticks, names, withYear } = useMemo(() => {
    const dates = months.map(({ month }) => month)
    const values = months.flatMap((month) => BARS.map(({ key }) => month[key]))
    return { ticks: ticksFor(values, true), names: monthLabels(dates), withYear: severalYears(dates) }
  }, [months])
  const shown = months[pointed ?? months.length - 1]!
  const y = heightOf(ticks)
  const digits = digitsFor(ticks)

  return (
    <>
      <Legend>
        <li>{monthName(shown.month)} {withYear && shown.month.slice(0, 4)}</li>
        {BARS.map((bar) => (
          <BoxKey key={bar.key} color={bar.color}>{bar.name} {signedPct(shown[bar.key])}</BoxKey>
        ))}
      </Legend>
      <PlotFrame
        label={`กราฟแท่งผลตอบแทนรายเดือน ${name}`}
        ticks={ticks}
        tickText={(tick) => signedPct(tick, digits)}
        names={names}
        onPoint={(place) => onPoint(place === null ? null : Math.min(months.length - 1, Math.floor(place * months.length)))}
      >
        <div className="absolute inset-0 flex">
          {months.map((month, i) => (
            <div key={month.month} className={`flex flex-1 justify-center gap-0.5 ${pointed === i ? 'bg-sky-100/60' : ''}`}>
              {BARS.map(({ key, color }) => (
                <div key={key} className="relative w-[34%] max-w-[18px]">
                  <div
                    className={`absolute inset-x-0 ${month[key] < 0 ? 'rounded-b' : 'rounded-t'}`}
                    style={{
                      top: Math.min(y(0), y(month[key])),
                      height: Math.max(1, Math.abs(y(month[key]) - y(0))),
                      background: color,
                    }}
                  />
                </div>
              ))}
            </div>
          ))}
        </div>
      </PlotFrame>
      <p className="mt-2 text-xs tabular-nums text-slate-600">
        ชนะ S&amp;P 500 {months.filter((month) => month.portfolio_pct > month.index_pct).length} จาก {months.length} เดือน
      </p>
      <table className="sr-only">
        <caption>ผลตอบแทนรายเดือน {name}</caption>
        <thead>
          <tr>
            <th scope="col">เดือน</th>
            {BARS.map((bar) => <th key={bar.key} scope="col">{bar.name}</th>)}
          </tr>
        </thead>
        <tbody>
          {months.map((month) => (
            <tr key={month.month}>
              <th scope="row">{monthName(month.month)} {month.month.slice(0, 4)}</th>
              {BARS.map((bar) => <td key={bar.key}>{signedPct(month[bar.key])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}

function Value({ result: { points }, cashFrom }: { result: Period['result']; cashFrom: string | null }) {
  const rows = useMemo(() => points.map(({ day, value, profit }) => ({ day, value, money: value - profit })), [points])
  const hasCash = cashFrom !== null && cashFrom <= points[0]!.day

  return (
    <>
      <ValueChart rows={rows} moneyName="เงินที่ใส่" profitName="กำไร" />
      <p className="mt-2 text-xs text-slate-600">
        ช่องว่างระหว่างสองเส้นคือกำไรของช่วงนี้ {hasCash && 'มูลค่ารวมเงินสดแล้ว'}
        {cashFrom !== null && !hasCash &&
          `ก่อน ${longDay(cashFrom)} ระบบยังไม่ได้บันทึกเงินสด เงินที่ขายแล้วรอซื้อจึงหายไปจากทั้งสองเส้น`}
      </p>
    </>
  )
}

interface Props {
  period: Period
  /** First day whose value includes cash, if any. */
  cashFrom: string | null
}

/** One period in four views; the view stays when another period is shown. */
export default function PeriodChart({ period, cashFrom }: Props) {
  const [chosen, setChosen] = useState<View>('returns')
  const short = isShort(period.result.points.map((point) => point.day))
  const view = short && chosen === 'months' ? 'returns' : chosen

  return (
    <div>
      <div className="mb-3">
        <ViewSwitch
          label="มุมมองกราฟ"
          options={short ? VIEWS.filter(({ key }) => key !== 'months') : VIEWS}
          value={view}
          onChange={setChosen}
        />
      </div>
      {view === 'returns' && <Returns period={period} />}
      {view === 'value' && <Value result={period.result} cashFrom={cashFrom} />}
      {view === 'months' && <Months period={period} />}
      {view === 'days' && <DailyProfit points={period.result.points} />}
    </div>
  )
}
