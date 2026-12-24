import type { FundOverlapItemDTO } from '../../api/types'
import type { FundPair } from './FundCorrelationMatrix'

interface FundOverlapPanelProps {
  symbols: string[]
  overlaps: FundOverlapItemDTO[]
  /** Show only what these two funds both hold. */
  pair: FundPair | null
  onClearPair: () => void
}

export default function FundOverlapPanel({ symbols: allSymbols, overlaps: allOverlaps, pair, onClearPair }: FundOverlapPanelProps) {
  const symbols = pair ?? allSymbols
  const overlaps = pair ? allOverlaps.filter((ov) => pair.every((s) => ov.weights_by_symbol?.[s] != null)) : allOverlaps
  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-slate-900">
          {pair ? `ที่ ${pair[0]} กับ ${pair[1]} ถือเหมือนกัน` : 'สินทรัพย์ที่ถือซ้ำซ้อน (Top Holdings Overlap)'}
        </h3>
        <span className="flex shrink-0 items-center gap-2 text-[10px] font-mono text-slate-500">
          {overlaps.length} รายการ
          {pair && (
            <button
              type="button"
              onClick={onClearPair}
              className="cursor-pointer rounded-md border border-slate-300 bg-white px-2 py-1 font-sans text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
            >
              ดูทุกกองทุน
            </button>
          )}
        </span>
      </div>

      {overlaps.length === 0 ? (
        <div className="px-4 py-8 text-center text-xs text-slate-500">
          {pair
            ? 'ไม่พบสินทรัพย์ที่ซ้ำกันในรายการหลักที่กองทุนเปิดเผย แต่อาจซ้ำกันในส่วนที่ไม่ได้เปิดเผย'
            : 'ไม่พบสินทรัพย์หลักที่ซ้ำกันในข้อมูล Top Holdings หรือยังไม่มีข้อมูลไส้ในของกองทุนที่เลือก'}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2 text-left font-bold text-slate-600">สินทรัพย์</th>
                {symbols.map((s) => (
                  <th key={s} className="px-3 py-2 text-right font-mono font-bold text-slate-800 whitespace-nowrap">
                    {s}
                  </th>
                ))}
                {/* Overlap is the least weight among all compared funds, so it says nothing about one pair. */}
                {!pair && <th className="px-4 py-2 text-right font-bold text-slate-600 whitespace-nowrap">Overlap</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {overlaps.map((ov, idx) => (
                <tr key={`${ov.ticker ?? ov.name}-${idx}`} className="hover:bg-slate-50/70">
                  <td className="px-4 py-2">
                    <div className="font-semibold text-slate-800">{ov.name}</div>
                    {ov.ticker && (
                      <div className="font-mono text-[10px] text-slate-500">{ov.ticker}</div>
                    )}
                  </td>
                  {symbols.map((s) => {
                    const w = ov.weights_by_symbol?.[s]
                    return (
                      <td key={s} className="px-3 py-2 text-right font-mono text-slate-700 whitespace-nowrap">
                        {w != null ? `${w.toFixed(2)}%` : '—'}
                      </td>
                    )
                  })}
                  {!pair && (
                    <td className="px-4 py-2 text-right font-mono font-bold text-amber-800 whitespace-nowrap">
                      {(ov.overlap_weight_pct ?? 0).toFixed(2)}%
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
