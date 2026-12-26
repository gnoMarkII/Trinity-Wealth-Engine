import { useMemo } from 'react'
import { usePointed } from '../../hooks/usePointed'
import { areaPath, bahtTick, CHART_COLORS, dayNamer, ticksFor } from '../../lib/plotScale'
import { baht, signedBaht } from '../../lib/yearlyReport'
import { Legend, LineKey } from './Legend'
import TimePlot, { PlotLine } from './TimePlot'

export interface ValueRow {
  day: string
  value: number
  /** What the value is held against. */
  money: number
}

interface Props {
  rows: ValueRow[]
  moneyName: string
  /** What the difference of the two is called. */
  profitName: string
}

/** The value of each day over the money behind it. */
export default function ValueChart({ rows, moneyName, profitName }: Props) {
  const [pointed, onPoint] = usePointed(rows)
  const { days, values, money, ticks } = useMemo(() => {
    const lines = { values: rows.map((row) => row.value), money: rows.map((row) => row.money) }
    return { ...lines, days: rows.map((row) => row.day), ticks: ticksFor([...lines.values, ...lines.money]) }
  }, [rows])
  const shown = rows[pointed ?? rows.length - 1]!

  return (
    <>
      <Legend>
        <li>{dayNamer(days)(shown.day)}</li>
        <LineKey color={CHART_COLORS.ours}>มูลค่า {baht(shown.value)}</LineKey>
        <LineKey color={CHART_COLORS.money} dash="dashed">{moneyName} {baht(shown.money)}</LineKey>
        <li>{profitName} {signedBaht(shown.value - shown.money)}</li>
      </Legend>
      <TimePlot
        label={`กราฟมูลค่าพอร์ตเทียบกับ${moneyName}`}
        days={days}
        ticks={ticks}
        tickText={(tick) => bahtTick(tick, ticks)}
        pointed={pointed}
        onPoint={onPoint}
        dots={[
          { color: CHART_COLORS.money, value: shown.money },
          { color: CHART_COLORS.ours, value: shown.value },
        ]}
      >
        {(scale) => (
          <>
            <path d={areaPath(values, money, scale)} fill={CHART_COLORS.ours} opacity={0.13} />
            <PlotLine values={money} scale={scale} color={CHART_COLORS.money} dash="dashed" />
            <PlotLine values={values} scale={scale} color={CHART_COLORS.ours} width={2.5} />
          </>
        )}
      </TimePlot>
    </>
  )
}
