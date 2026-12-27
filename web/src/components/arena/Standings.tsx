import type { ArenaStandingDTO } from '../../api/types'
import { signedPct } from '../../lib/yearlyReport'
import { dollars, lookOf, tone } from './arenaLabels'

interface Props {
  rows: ArenaStandingDTO[]
  selected: string | null
  onSelect: (id: string) => void
}

const NUMBER = 'px-2 py-2.5 text-right tabular-nums'
const WIDE = 'hidden lg:table-cell'
const MEDIUM = 'hidden sm:table-cell'

const points = (value: number | null | undefined) => (value == null ? '–' : signedPct(value).replace('%', ' จุด'))

export default function Standings({ rows, selected, onSelect }: Props) {
  return (
    <table className="w-full text-xs text-slate-700">
      <caption className="sr-only">อันดับผู้แข่งและตัวเทียบ</caption>
      <thead>
        <tr className="border-b border-edge text-left text-[11px] font-semibold text-slate-500">
          <th scope="col" className="w-8 py-2 pl-3">ที่</th>
          <th scope="col" className="px-2 py-2">ผู้แข่ง</th>
          <th scope="col" className={`${NUMBER} ${MEDIUM}`}>มูลค่า</th>
          <th scope="col" className={NUMBER}>ผลตอบแทน</th>
          <th scope="col" className={NUMBER}>เทียบ SPY</th>
          <th scope="col" className={`${NUMBER} ${MEDIUM}`}>รอบนี้</th>
          <th scope="col" className={`${NUMBER} ${WIDE}`}>ลงลึกสุด</th>
          <th scope="col" className={`${NUMBER} ${MEDIUM}`}>ชนะพอร์ตสุ่ม</th>
          <th scope="col" className={`${NUMBER} ${WIDE}`}>ค่าซื้อขาย</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const look = lookOf(row.id)
          const isPlayer = row.kind !== 'benchmark'
          return (
            <tr key={row.id} className={`border-b border-edge/60 last:border-0 ${selected === row.id ? 'bg-sky-50/80' : ''}`}>
              <td className="py-2.5 pl-3 font-bold tabular-nums text-slate-900">{row.place ?? ''}</td>
              <th scope="row" className="px-2 py-1 text-left font-semibold">
                <button
                  type="button"
                  onClick={() => onSelect(row.id)}
                  aria-pressed={selected === row.id}
                  className="flex min-h-9 flex-wrap items-center gap-x-2 gap-y-0.5 rounded text-left text-slate-900 hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-flow-cyan"
                >
                  <span aria-hidden="true" className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: look.color }} />
                  <span className={isPlayer ? '' : 'font-medium text-slate-600'}>{look.short}</span>
                  {!isPlayer && <span className="text-[11px] font-normal text-slate-500">ตัวเทียบ</span>}
                  {row.kind === 'formula' && row.behind_monkey && (
                    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-900">แพ้ลิงอยู่</span>
                  )}
                  {row.rounds_won > 0 && <span className="text-[11px] font-semibold text-slate-600">🏅 {row.rounds_won}</span>}
                </button>
              </th>
              <td className={`${NUMBER} ${MEDIUM}`}>{dollars(row.value)}</td>
              <td className={`${NUMBER} font-semibold ${tone(row.gain_pct)}`}>{signedPct(row.gain_pct)}</td>
              <td className={`${NUMBER} ${tone(row.excess_pct ?? 0)}`}>{points(row.excess_pct)}</td>
              <td className={`${NUMBER} ${MEDIUM}`}>{row.round_gain_pct == null ? '–' : signedPct(row.round_gain_pct)}</td>
              <td className={`${NUMBER} ${WIDE}`}>{signedPct(row.worst_fall_pct)}</td>
              <td className={`${NUMBER} ${MEDIUM}`}>{row.beats_random_pct == null ? '–' : `${row.beats_random_pct.toFixed(0)}%`}</td>
              <td className={`${NUMBER} ${WIDE}`}>{dollars(row.costs)}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
