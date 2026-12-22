import type { FundCompareItemDTO } from '../../api/types'

interface FundCompareTableProps {
  funds: FundCompareItemDTO[]
  timeframe: string
  currencyWarning?: string | null
  alignedStartDate?: string | null
  alignedEndDate?: string | null
}

function fmtPct(v: number | null | undefined, signed = true): string {
  if (v == null || Number.isNaN(v)) return 'N/A'
  const prefix = signed && v > 0 ? '+' : ''
  return `${prefix}${v.toFixed(2)}%`
}

function fmtNum(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return 'N/A'
  return v.toFixed(2)
}

export default function FundCompareTable({
  funds,
  timeframe,
  currencyWarning = null,
  alignedStartDate = null,
  alignedEndDate = null,
}: FundCompareTableProps) {
  const dividendCaveats = funds.filter(
    (f) => f.dividend_data_quality !== 'COMPLETE' && f.caveat_message_th,
  )
  const hasDividendCaveat = dividendCaveats.length > 0
  const suppressReturnHighlight = Boolean(currencyWarning) || hasDividendCaveat

  type RowSpec = {
    key: string
    label: string
    direction: 'high_good' | 'low_good'
    isReturnOrSharpe: boolean
    get: (f: FundCompareItemDTO) => number | null | undefined
    format: (v: number | null | undefined) => string
  }

  const rows: RowSpec[] = [
    { key: 'ytd', label: 'YTD', direction: 'high_good', isReturnOrSharpe: true, get: (f) => f.returns?.return_ytd_pct, format: (v) => fmtPct(v) },
    { key: '1y', label: '1Y Return', direction: 'high_good', isReturnOrSharpe: true, get: (f) => f.returns?.return_1y_pct, format: (v) => fmtPct(v) },
    { key: '3y', label: '3Y CAGR', direction: 'high_good', isReturnOrSharpe: true, get: (f) => f.returns?.cagr_3y_pct, format: (v) => fmtPct(v) },
    { key: '5y', label: '5Y CAGR', direction: 'high_good', isReturnOrSharpe: true, get: (f) => f.returns?.cagr_5y_pct, format: (v) => fmtPct(v) },
    { key: 'vol', label: `Annualized Vol (${timeframe})`, direction: 'low_good', isReturnOrSharpe: false, get: (f) => f.risk?.annualized_vol_pct, format: (v) => fmtPct(v, false) },
    { key: 'mdd', label: `Max Drawdown (${timeframe})`, direction: 'high_good', isReturnOrSharpe: false, get: (f) => f.risk?.max_drawdown_pct, format: (v) => fmtPct(v, false) },
    { key: 'sharpe', label: `Sharpe Proxy (${timeframe})`, direction: 'high_good', isReturnOrSharpe: true, get: (f) => f.risk?.sharpe_proxy, format: (v) => fmtNum(v) },
  ]

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-bold text-slate-900">ตารางเปรียบเทียบผลตอบแทนและความเสี่ยง</h3>
        {alignedStartDate && alignedEndDate && (
          <span className="text-[10px] font-mono text-slate-500">
            ช่วงเทียบความเสี่ยงร่วมกัน: {alignedStartDate} – {alignedEndDate}
          </span>
        )}
      </div>

      {(currencyWarning || hasDividendCaveat) && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-[11px] font-medium text-amber-900 space-y-0.5">
          {currencyWarning && <div>{currencyWarning}</div>}
          {hasDividendCaveat && (
            <div>
              ข้อมูลเงินปันผลไม่ครบบางกองทุน — งดไฮไลต์ผู้ชนะในแถวผลตอบแทนและ Sharpe เพื่อไม่ให้เปรียบเทียบคลาดเคลื่อน
            </div>
          )}
          {dividendCaveats.map((f) => (
            <div key={f.symbol}>
              <span className="font-mono font-bold">{f.symbol}</span>: {f.caveat_message_th}
            </div>
          ))}
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="bg-slate-50 border-b border-slate-200">
            <tr>
              <th className="px-4 py-2.5 text-left font-bold text-slate-600">ตัวชี้วัด</th>
              {funds.map((f) => (
                <th key={f.symbol} className="px-4 py-2.5 text-right font-mono font-bold text-slate-900">
                  <div>{f.symbol}</div>
                  <div className="text-[10px] font-normal text-slate-500">
                    {f.currency}
                    {f.status !== 'OK' ? ` · ${f.status}` : ''}
                  </div>
                  <div className="text-[10px] font-sans font-normal text-slate-500">
                    {f.return_basis === 'TOTAL_RETURN' ? 'รวมปันผล' : 'ไม่รวมปันผล'}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.map((row) => {
              const vals = funds.map((f) => row.get(f))
              const numericVals = vals.filter((v): v is number => v != null && !Number.isNaN(v))
              const canHighlight =
                numericVals.length >= 2 && !(row.isReturnOrSharpe && suppressReturnHighlight)
              const bestVal = canHighlight
                ? row.direction === 'high_good'
                  ? Math.max(...numericVals)
                  : Math.min(...numericVals)
                : null
              const worstVal = canHighlight
                ? row.direction === 'high_good'
                  ? Math.min(...numericVals)
                  : Math.max(...numericVals)
                : null

              return (
                <tr key={row.key} className="hover:bg-slate-50/70">
                  <td className="px-4 py-2 font-medium text-slate-700 whitespace-nowrap">{row.label}</td>
                  {funds.map((f, idx) => {
                    const v = vals[idx]
                    const isBest = bestVal != null && worstVal !== bestVal && v === bestVal
                    const isWorst = worstVal != null && worstVal !== bestVal && v === worstVal
                    return (
                      <td
                        key={f.symbol}
                        className={`px-4 py-2 text-right font-mono font-semibold whitespace-nowrap ${
                          isBest
                            ? 'bg-emerald-50/80 text-emerald-800'
                            : isWorst
                              ? 'bg-rose-50/70 text-rose-800'
                              : 'text-slate-800'
                        }`}
                      >
                        {row.format(v)}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
