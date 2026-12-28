import { useMemo } from 'react'
import type { NetWorthMonthDTO } from '../../api/types'
import { usePointed } from '../../hooks/usePointed'
import { bahtTick, CHART_COLORS, heightOf, monthLabels, PLOT_HEIGHT, PLOT_WIDTH, ticksFor } from '../../lib/plotScale'
import { baht, longDay, monthName, signed } from '../../lib/yearlyReport'
import { Legend, LineKey } from '../charts/Legend'
import { PlotFrame, PlotLine } from '../charts/TimePlot'

const monthOf = (day: string): string => `${monthName(day)} ${day.slice(0, 4)}`
/** A net worth can be below zero. */
const net = (value: number): string => (Math.round(value) < 0 ? signed(value, baht(value)) : baht(value))

/** The net worth at each month's end, and what was owned when something is owed. */
export default function MonthlyChart({ months }: { months: NetWorthMonthDTO[] | null }) {
  if (!months) return <p className="text-sm text-slate-600">ตอนนี้อ่านยอดย้อนหลังไม่ได้ครบ จึงยังไม่แสดงกราฟ</p>
  if (months.length < 2) return <p className="text-sm text-slate-600">กราฟจะขึ้นเมื่อมียอดตั้งแต่ 2 เดือนขึ้นไป</p>
  return <Chart months={months} />
}

function Chart({ months }: { months: NetWorthMonthDTO[] }) {
  const [pointed, onPoint] = usePointed(months)
  const { lines, ticks, names } = useMemo(() => {
    const drawn = [{ color: CHART_COLORS.ours, values: months.map((m) => m.net_thb) }]
    if (months.some((m) => m.debts_thb > 0)) drawn.unshift({ color: CHART_COLORS.money, values: months.map((m) => m.assets_thb) })
    return { lines: drawn, ticks: ticksFor(drawn.flatMap((l) => l.values)), names: monthLabels(months.map((m) => m.day)) }
  }, [months])
  const last = months.length - 1
  const at = pointed ?? last
  const shown = months[at]!
  const place = (i: number) => (i + 0.5) / months.length
  const scale = { x: (i: number) => place(i) * PLOT_WIDTH, y: heightOf(ticks) }

  return (
    <>
      <Legend>
        <li>{at === last ? longDay(shown.day) : `สิ้นเดือน ${monthOf(shown.day)}`}</li>
        <LineKey color={CHART_COLORS.ours}>สุทธิ {net(shown.net_thb)}</LineKey>
        {lines.length > 1 && <LineKey color={CHART_COLORS.money} dash="dashed">ทรัพย์สิน {baht(shown.assets_thb)}</LineKey>}
      </Legend>
      <PlotFrame
        label={`กราฟยอดสุทธิรายเดือน จาก ${net(months[0]!.net_thb)} เป็น ${net(months[last]!.net_thb)} บาท`}
        ticks={ticks}
        tickText={(tick) => bahtTick(tick, ticks)}
        names={names}
        onPoint={(to) => onPoint(to === null ? null : Math.min(last, Math.floor(to * months.length)))}
      >
        <svg viewBox={`0 0 ${PLOT_WIDTH} ${PLOT_HEIGHT}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
          {lines.map(({ color, values }) => (
            <PlotLine key={color} values={values} scale={scale} color={color} width={2.5} dash={color === CHART_COLORS.ours ? 'solid' : 'dashed'} />
          ))}
        </svg>
        {months.map((m, i) => (
          <span
            key={m.day}
            className={`absolute -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white ${i === at ? 'h-3.5 w-3.5' : 'h-2.5 w-2.5'}`}
            style={{ left: `${place(i) * 100}%`, top: scale.y(m.net_thb), background: CHART_COLORS.ours }}
          />
        ))}
      </PlotFrame>
      {months.some((m) => m.started.length > 0) && (
        <ul className="mt-2 space-y-1 text-xs text-slate-600">
          {months.filter((m) => m.started.length > 0).map((m) => (
            <li key={m.day}>{monthOf(m.day)}: เริ่มนับ {m.started.join(', ')} ยอดที่ขยับจากรายการนี้ไม่ใช่กำไรหรือขาดทุน</li>
          ))}
        </ul>
      )}
      <table className="sr-only">
        <caption>ยอดสุทธิรายเดือน</caption>
        <thead>
          <tr>
            <th scope="col">เดือน</th>
            <th scope="col">สุทธิ</th>
            <th scope="col">ทรัพย์สิน</th>
            <th scope="col">หนี้สิน</th>
          </tr>
        </thead>
        <tbody>
          {months.map((m) => (
            <tr key={m.day}>
              <th scope="row">{monthOf(m.day)}</th>
              <td>{net(m.net_thb)}</td>
              <td>{baht(m.assets_thb)}</td>
              <td>{baht(m.debts_thb)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
