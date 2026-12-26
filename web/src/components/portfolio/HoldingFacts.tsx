import type { ActualHoldingDTO } from '../../api/types'
import { holdingCurrency } from '../../lib/holdingCurrency'

/** Zero is an answer (the company pays nothing); only a missing figure reads N/A. */
const percent = (value: number | null | undefined) => (value == null ? 'N/A' : `${value.toFixed(2)}%`)

export default function HoldingFacts({ holding: h }: { holding: ActualHoldingDTO }) {
  const sign = holdingCurrency(h) === 'USD' ? '$' : '฿'
  const updated = h.fundamentals_updated_at
    ? new Date(h.fundamentals_updated_at * 1000).toLocaleDateString('th-TH', { month: 'short', day: 'numeric' })
    : null
  const cap = h.market_cap_value
    ? `${sign}${(h.market_cap_value / 1e9).toLocaleString('en-US', { maximumFractionDigits: 1 })}B`
    : null

  return (
    <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-slate-500 tabular-nums">
      <span className="whitespace-nowrap">
        P/E <b className="font-mono text-slate-800">{h.pe_ratio ? `${h.pe_ratio.toFixed(1)}x` : 'N/A'}</b>
      </span>
      <span className="whitespace-nowrap">
        EPS <b className="font-mono text-slate-800">{h.eps == null ? 'N/A' : `${sign}${h.eps.toFixed(2)}`}</b>
      </span>
      <span className="whitespace-nowrap" title="ปันผลต่อปีเทียบกับราคาตอนนี้">
        ปันผล <b className="font-mono text-slate-800">{percent(h.dividend_yield)}</b>
      </span>
      <span className="whitespace-nowrap" title="ปันผลต่อปีเทียบกับต้นทุนที่ซื้อมา (Yield on Cost)">
        YoC <b className="font-mono text-slate-800">{percent(h.yield_on_cost)}</b>
      </span>
      {(cap || h.market_cap_tier) && (
        <span className="whitespace-nowrap">
          {h.market_cap_tier !== 'N/A' && h.market_cap_tier} {cap && <span className="font-mono">{cap}</span>}
        </span>
      )}
      {updated && <span className="whitespace-nowrap">ข้อมูล {updated}</span>}
    </div>
  )
}
