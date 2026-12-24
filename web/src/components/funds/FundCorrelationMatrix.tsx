import { useState } from 'react'
import type { FundPairwiseCorrelationDTO } from '../../api/types'

export type FundPair = [string, string]

interface FundCorrelationMatrixProps {
  symbols: string[]
  correlations: FundPairwiseCorrelationDTO[]
  correlationWindow: string
  selected: FundPair | null
  onSelect: (pair: FundPair | null) => void
}

const samePair = (a: FundPair | null, b: FundPair) => !!a && a.includes(b[0]) && a.includes(b[1])

function meaning(value: number): string {
  if (value >= 0.8) return 'ขึ้นลงแทบพร้อมกัน ถือทั้งคู่จึงช่วยกระจายความเสี่ยงได้น้อย'
  if (value >= 0.6) return 'มักไปทางเดียวกัน ช่วยกระจายความเสี่ยงได้บ้าง'
  if (value >= 0.3) return 'ไปทางเดียวกันเป็นบางช่วง ช่วยกระจายความเสี่ยงได้พอควร'
  if (value > -0.3) return 'แทบไม่เกี่ยวข้องกัน ช่วยกระจายความเสี่ยงได้ดี'
  return 'มักสวนทางกัน ช่วยลดความผันผวนเมื่อถือคู่กัน'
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
  selected,
  onSelect,
}: FundCorrelationMatrixProps) {
  const [hovered, setHovered] = useState<FundPair | null>(null)
  const lookup = new Map<string, FundPairwiseCorrelationDTO>()
  for (const c of correlations) {
    lookup.set(`${c.symbol_a}::${c.symbol_b}`, c)
    lookup.set(`${c.symbol_b}::${c.symbol_a}`, c)
  }

  const shown = hovered ?? selected
  const shownEntry = shown ? lookup.get(`${shown[0]}::${shown[1]}`) : undefined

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
                  const pair: FundPair = [rowSym, colSym]
                  const isSelected = samePair(selected, pair)
                  return (
                    <td key={colSym} className="border border-white p-0">
                      <button
                        type="button"
                        aria-label={`${rowSym} กับ ${colSym} ${val != null ? val.toFixed(2) : 'ไม่มีข้อมูล'}`}
                        aria-pressed={isSelected}
                        onClick={() => onSelect(isSelected ? null : pair)}
                        onMouseEnter={() => setHovered(pair)}
                        onMouseLeave={() => setHovered(null)}
                        onFocus={() => setHovered(pair)}
                        onBlur={() => setHovered(null)}
                        className={`w-full cursor-pointer rounded p-2 text-center font-mono font-bold hover:ring-2 hover:ring-inset hover:ring-sky-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-sky-600 ${corrCellStyle(val)} ${isSelected ? 'ring-2 ring-inset ring-slate-800' : ''}`}
                      >
                        {val != null ? val.toFixed(2) : 'N/A'}
                      </button>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="min-h-14 border-t border-slate-100 px-4 py-2.5 text-xs text-slate-700" aria-live="polite">
        {!shown ? (
          <p className="text-slate-500">1 คือขึ้นลงพร้อมกันเสมอ 0 คือไม่เกี่ยวข้องกัน กดคู่กองทุนเพื่อดูสินทรัพย์ที่ถือซ้ำกัน</p>
        ) : (
          <>
            <p className="font-mono font-bold text-slate-900">{shown[0]} กับ {shown[1]}</p>
            <p>
              {shownEntry?.correlation != null
                ? `${meaning(shownEntry.correlation)} (คิดจาก ${shownEntry.common_weeks} สัปดาห์)`
                : (shownEntry?.warning_th ?? 'ไม่มีข้อมูล')}
            </p>
          </>
        )}
      </div>
    </div>
  )
}
