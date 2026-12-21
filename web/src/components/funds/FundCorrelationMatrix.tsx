import type { FundPairwiseCorrelationDTO } from '../../api/types'

interface FundCorrelationMatrixProps {
  symbols: string[]
  correlations: FundPairwiseCorrelationDTO[]
  correlationWindow: string
}

function corrCellStyle(val: number | null | undefined): string {
  if (val == null) return 'bg-slate-100 text-slate-500'
  if (val >= 0.8) return 'bg-rose-100 text-rose-900'
  if (val >= 0.6) return 'bg-amber-100 text-amber-900'
  if (val >= 0.3) return 'bg-sky-50 text-sky-900'
  return 'bg-emerald-100 text-emerald-900'
}

export default function FundCorrelationMatrix({
  symbols,
  correlations,
  correlationWindow,
}: FundCorrelationMatrixProps) {
  const lookup = new Map<string, FundPairwiseCorrelationDTO>()
  for (const c of correlations) {
    lookup.set(`${c.symbol_a}::${c.symbol_b}`, c)
    lookup.set(`${c.symbol_b}::${c.symbol_a}`, c)
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-slate-900">
          สหสัมพันธ์รายสัปดาห์ (Weekly Correlation)
        </h3>
        <span className="text-[10px] font-mono text-slate-500">
          หน้าต่างข้อมูล: {correlationWindow} (ISO week)
        </span>
      </div>

      <div className="overflow-x-auto p-3">
        <table className="w-full text-xs border-collapse">
          <thead>
            <tr>
              <th className="p-2 text-left text-slate-500 font-semibold" aria-label="กองทุน" />
              {symbols.map((s) => (
                <th key={s} className="p-2 text-center font-mono font-bold text-slate-800 whitespace-nowrap">
                  {s}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {symbols.map((rowSym) => (
              <tr key={rowSym}>
                <td className="p-2 font-mono font-bold text-slate-800 whitespace-nowrap">{rowSym}</td>
                {symbols.map((colSym) => {
                  if (rowSym === colSym) {
                    return (
                      <td key={colSym} className="p-2 text-center font-mono text-slate-400 bg-slate-50 border border-white rounded">
                        1.00
                      </td>
                    )
                  }
                  const entry = lookup.get(`${rowSym}::${colSym}`)
                  const val = entry?.correlation ?? null
                  const title =
                    entry?.warning_th ??
                    (entry ? `คำนวณจาก ${entry.common_weeks} สัปดาห์ร่วมกัน` : 'ไม่มีข้อมูล')
                  return (
                    <td
                      key={colSym}
                      title={title}
                      className={`p-2 text-center font-mono font-bold border border-white rounded ${corrCellStyle(val)}`}
                    >
                      {val != null ? val.toFixed(2) : 'N/A'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
