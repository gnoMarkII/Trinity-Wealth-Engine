import { useMemo } from 'react'
import type { ArenaChartDTO, ArenaStandingDTO } from '../../api/types'
import { usePointed } from '../../hooks/usePointed'
import { areaPath, dayNamer, digitsFor, ticksFor } from '../../lib/plotScale'
import { signedPct } from '../../lib/yearlyReport'
import { BoxKey, Legend, LineKey } from '../charts/Legend'
import TimePlot, { PlotLine } from '../charts/TimePlot'
import { lookOf } from './arenaLabels'

const BAND_COLOR = 'light-dark(#cbd5e1, #64748b)'

export default function ArenaChart({ chart, standings }: { chart: ArenaChartDTO; standings: ArenaStandingDTO[] }) {
  const { days, random } = chart
  const [pointed, onPoint] = usePointed(days)
  const { lines, ticks } = useMemo(() => {
    const drawn = standings.map(({ id }) => ({ id, ...lookOf(id), values: chart.lines[id] ?? [] }))
    const all = [...drawn.flatMap((line) => line.values), ...(chart.random.low ?? []), ...(chart.random.high ?? [])]
    return { lines: drawn, ticks: ticksFor(all, true) }
  }, [chart, standings])
  const at = pointed ?? days.length - 1
  const digits = digitsFor(ticks)

  return (
    <>
      <Legend>
        <li>{dayNamer(days)(days[at]!)}</li>
        {lines.map((line) => (
          <LineKey key={line.id} color={line.ink} dash={line.dash}>
            {line.short} {signedPct(line.values[at]!)}
          </LineKey>
        ))}
        <BoxKey color={BAND_COLOR}>
          พอร์ตสุ่ม 80% ตรงกลาง {signedPct(random.low![at]!)} ถึง {signedPct(random.high![at]!)}
        </BoxKey>
      </Legend>
      <TimePlot
        label={`กราฟผลตอบแทนของสนาม ${lines.map((line) => `${line.short} ${signedPct(line.values[days.length - 1]!)}`).join(', ')}`}
        days={days}
        ticks={ticks}
        tickText={(tick) => signedPct(tick, digits)}
        pointed={pointed}
        onPoint={onPoint}
        dots={lines.map((line) => ({ color: line.ink, value: line.values[at]! })).reverse()}
      >
        {(scale) => (
          <>
            <path d={areaPath(random.high!, random.low!, scale)} fill={BAND_COLOR} opacity={0.45} />
            {[...lines].reverse().map((line) => (
              <PlotLine key={line.id} values={line.values} scale={scale} color={line.ink} width={line.width} dash={line.dash} />
            ))}
          </>
        )}
      </TimePlot>
    </>
  )
}
