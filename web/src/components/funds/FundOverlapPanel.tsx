import type { FundOverlapItemDTO } from '../../api/types'

interface FundOverlapPanelProps {
  symbols: string[]
  overlaps: FundOverlapItemDTO[]
}

export default function FundOverlapPanel({ symbols, overlaps }: FundOverlapPanelProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 flex items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-slate-900">
          สินทรัพย์ที่ถือซ้ำซ้อน (Top Holdings Overlap)
        </h3>
        <span className="text-[10px] font-mono text-slate-500">{overlaps.length} รายการ</span>
      </div>

      {overlaps.length === 0 ? (
        <div className="px-4 py-8 text-center text-xs text-slate-500">
          ไม่พบสินทรัพย์หลักที่ซ้ำกันในข้อมูล Top Holdings หรือยังไม่มีข้อมูลไส้ในของกองทุนที่เลือก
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
                <th className="px-4 py-2 text-right font-bold text-slate-600 whitespace-nowrap">Overlap</th>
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
                  <td className="px-4 py-2 text-right font-mono font-bold text-amber-800 whitespace-nowrap">
                    {(ov.overlap_weight_pct ?? 0).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
