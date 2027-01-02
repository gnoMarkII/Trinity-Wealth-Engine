import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import type { ActualHoldingDTO } from '../../api/types'
import { useCyclicalHoldings } from '../../hooks/useCyclicalHoldings'
import { holdingMarket } from '../../lib/holdingCurrency'

function Names({ symbols }: { symbols: string[] }) {
  return symbols.map((symbol, i) => (
    <span key={symbol}>
      {i > 0 && ', '}
      <Link to={`/equity/${encodeURIComponent(symbol)}`} className="rounded py-1 font-semibold text-sky-800 underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45">
        {symbol}
      </Link>
    </span>
  ))
}

/** How much of the portfolio is in stocks whose profit comes and goes. Says nothing when none was found, because that
 * does not mean that there is none. */
export default function CyclicalHoldings({ holdings }: { holdings: ActualHoldingDTO[] }) {
  const { total, stocks } = useMemo(() => {
    const held = holdings.filter((h) => (h.market_value_thb ?? 0) > 0)
    return {
      total: held.reduce((sum, h) => sum + h.market_value_thb, 0),
      stocks: held
        .filter((h) => h.asset_type === 'Stock' && holdingMarket(h) === 'US')
        .sort((a, b) => b.market_value_thb - a.market_value_thb),
    }
  }, [holdings])
  const symbols = useMemo(() => stocks.map((h) => h.symbol).sort(), [stocks])
  const answer = useCyclicalHoldings(symbols)
  const cyclical = stocks.filter((h) => answer?.found[h.symbol])
  if (!answer || cyclical.length === 0) return null

  const percent = (cyclical.reduce((sum, h) => sum + h.market_value_thb, 0) / total) * 100
  const high = cyclical.map((h) => h.symbol).filter((symbol) => answer.found[symbol]!.earnings?.profit_now === 'above_usual')
  return (
    <div role="group" aria-label="หุ้นวัฏจักรในพอร์ต" className="mt-4 border-t border-sky-100 pt-3 text-sm leading-relaxed text-slate-800">
      <p>
        <span className="font-semibold">หุ้นวัฏจักร {percent.toFixed(1)}% ของพอร์ต</span> <Names symbols={cyclical.map((h) => h.symbol)} />
      </p>
      {high.length > 0 && (
        <p className="mt-1.5 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-amber-950">
          <span aria-hidden="true">⚠ </span>กำไรสูงกว่าปกติ: <Names symbols={high} /> · P/E อาจดูถูกเกินจริง
        </p>
      )}
      <p className="mt-1 text-xs text-slate-600">
        ดูจากหุ้นสหรัฐที่ถือตรง ไม่รวมหุ้นในกองทุน
        {answer.unread.length > 0 && ` · ยังอ่านงบไม่ได้: ${[...answer.unread].sort().join(', ')}`}
      </p>
    </div>
  )
}
