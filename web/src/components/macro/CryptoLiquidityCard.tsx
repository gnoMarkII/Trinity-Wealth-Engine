import React from 'react'
import type { CryptoMacroLiquidityDTO } from '../../api/types'
import { ContextTooltip } from './explainer/ContextTooltip'
import { TrafficLightSubtitle } from './explainer/TrafficLightSubtitle'

interface CryptoLiquidityCardProps {
  data: CryptoMacroLiquidityDTO | null
  loading?: boolean
  error?: string | null
  className?: string
}

function formatLimitationsBilingual(limitations: string): string {
  const lower = limitations.toLowerCase()
  if (lower.includes('macro liquidity proxy') && lower.includes('investment advice')) {
    return 'หมายเหตุ: ใช้เป็นตัวชี้วัดสภาพคล่องและความกล้าเสี่ยงระดับมหภาค (Macro Liquidity Proxy) เท่านั้น ไม่ใช่คำแนะนำซื้อขายสินทรัพย์รายตัว'
  }
  return limitations
}

export const CryptoLiquidityCard: React.FC<CryptoLiquidityCardProps> = ({
  data,
  loading = false,
  error = null,
  className = '',
}) => {
  if (loading) {
    return (
      <div className={`rounded-2xl border border-sky-100 bg-white/80 p-5 shadow-[0_8px_25px_rgba(14,165,233,0.06)] backdrop-blur-md animate-pulse ${className}`}>
        <div className="h-5 w-48 bg-sky-100/80 rounded mb-4" />
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-24 bg-slate-100/80 rounded-xl border border-slate-100" />
          ))}
        </div>
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className={`rounded-xl border border-amber-200 bg-amber-50 p-5 text-xs text-amber-900 ${className}`} role="status">
        Crypto Macro Liquidity: {error || 'ไม่มีข้อมูลสภาพคล่องสินทรัพย์ดิจิทัล'}
      </div>
    )
  }

  const isExpanding = data.liquidity_regime?.toLowerCase().includes('expan')
  const isContracting = data.liquidity_regime?.toLowerCase().includes('contract')
  const rawRegime = data.liquidity_regime || 'Neutral'

  const regimeBadge = isExpanding
    ? {
        bg: 'bg-emerald-50',
        text: 'text-emerald-800',
        border: 'border-emerald-200',
        label: `สภาพคล่องขยายตัว (${rawRegime})`,
        status: 'positive' as const,
        verdict: 'สภาพคล่องเงินสดในระบบกำลังขยายตัว: มีเม็ดเงินพร้อมไหลเข้าหนุนตลาดหุ้นและสินทรัพย์เสี่ยง',
      }
    : isContracting
      ? {
          bg: 'bg-rose-50',
          text: 'text-rose-800',
          border: 'border-rose-200',
          label: `สภาพคล่องหดตัว (${rawRegime})`,
          status: 'warning' as const,
          verdict: 'สภาพคล่องเงินสดในระบบกำลังหดตัว: นักลงทุนโลกเริ่มระวังตัว ไม่ควรรีบไล่ซื้อสินทรัพย์เสี่ยงสูง',
        }
      : {
          bg: 'bg-sky-50',
          text: 'text-sky-800',
          border: 'border-sky-200',
          label: `สภาพคล่องทรงตัว (${rawRegime})`,
          status: 'info' as const,
          verdict: 'สภาพคล่องโลกอยู่ในระดับทรงตัว: กระแสเงินสดเข้า-ออกสมดุล รอสัญญาณทิศทางใหม่',
        }

  const stableTotalB = data.stablecoin_total_usd ? (data.stablecoin_total_usd / 1e9).toFixed(1) : '—'
  const etfFlowM = data.etf_daily_net_inflow_usd != null ? (data.etf_daily_net_inflow_usd / 1e6).toFixed(1) : '—'
  const isEtfPositive = (data.etf_daily_net_inflow_usd ?? 0) >= 0

  return (
    <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/80 p-5 shadow-[0_8px_25px_rgba(14,165,233,0.06)] backdrop-blur-md ${className}`}>
      {/* Header */}
      <div className="mb-4 space-y-2 border-b border-sky-100/70 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <h3 className="basis-60 flex-1 min-w-0 text-base font-bold text-slate-900 tracking-tight flex flex-wrap items-center gap-2">
            <span>สภาพคล่องโลกและสินทรัพย์ดิจิทัล (Crypto Macro Liquidity Radar)</span>
            <ContextTooltip
              title="ปรอทวัดสภาพคล่องเงินสดใน Wall Street (Crypto Macro Liquidity)"
              whatIsIt="ตัวชี้วัดกระแสเงินสดส่วนเกินและเม็ดเงินสถาบัน Wall Street ที่ไหลเข้าสินทรัพย์ดิจิทัลผ่าน Bitcoin ETF และ Stablecoin"
              howToRead="เม็ดเงินไหลเข้าสุทธิ (ETF Net Inflow เป็นบวก) แปลว่านักลงทุนสถาบันกล้าได้กล้าเสียและสภาพคล่องในระบบสูง"
              impactOnMoney="สภาพคล่องที่สูงเป็นปัจจัยหนุนตลาดหุ้นและสินทรัพย์เสี่ยง หากเงินไหลออกต่อเนื่องควรระวังการปรับฐาน"
            />
            <span className="rounded-full bg-sky-100 text-sky-800 text-[11px] font-semibold px-2.5 py-0.5">
              ตัวชี้วัดสภาพคล่องโลก
            </span>
          </h3>

          <div className="flex flex-wrap items-center gap-2 max-w-full">
            <span className={`rounded-md border px-2.5 py-1 text-xs font-bold break-words ${regimeBadge.bg} ${regimeBadge.text} ${regimeBadge.border}`}>
              {regimeBadge.label}
            </span>
          </div>
        </div>

        <p className="text-xs text-slate-500">
          ตรวจวัดสภาพคล่องเงินสดในระบบ (Dry Powder) และความกล้าเสี่ยงของตลาดโลก ผ่านปริมาณ Stablecoin, สัดส่วน BTC/ทองคำ และยอดเข้า-ออก ETF สถาบัน
        </p>

        <TrafficLightSubtitle status={regimeBadge.status} text={regimeBadge.verdict} />
      </div>

      <p className="text-[11px] text-slate-500 mb-2">
        ข้อมูล ณ {data.as_of_date} • แหล่งข้อมูล: {data.source}
      </p>
      {data.is_stale && (
        <p role="status" className="text-xs text-amber-700 font-medium mb-2">
          ข้อมูลบางส่วนล้าสมัย: {data.stale_reason || 'รอข้อมูลล่าสุดจากผู้ให้บริการ'}
        </p>
      )}
      {data.limitations && (
        <p className="text-[11px] text-slate-500 mb-3">{formatLimitationsBilingual(data.limitations)}</p>
      )}

      {/* 4 Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* 1. Stablecoins Total */}
        <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-4 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
          <div className="text-[11px] font-semibold text-slate-600">
            เงินสด Stablecoins รวม <span className="font-normal text-slate-500">(Total USD Stablecoins)</span>
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="font-mono text-xl font-bold text-slate-900">
              ${stableTotalB}B
            </span>
            {data.stablecoin_change_30d_pct !== null && data.stablecoin_change_30d_pct !== undefined && (
              <span className={`font-mono text-xs font-semibold ${data.stablecoin_change_30d_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                {data.stablecoin_change_30d_pct >= 0 ? '+' : ''}{data.stablecoin_change_30d_pct.toFixed(2)}% (30 วัน)
              </span>
            )}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            รอบ 7 วัน (7d): {data.stablecoin_change_7d_pct !== null && data.stablecoin_change_7d_pct !== undefined ? `${data.stablecoin_change_7d_pct >= 0 ? '+' : ''}${data.stablecoin_change_7d_pct.toFixed(2)}%` : '—'}
          </div>
        </div>

        {/* 2. Bitcoin Spot Benchmark */}
        <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-4 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
          <div className="text-[11px] font-semibold text-slate-600">
            ราคาอ้างอิงบิตคอยน์ <span className="font-normal text-slate-500">(Bitcoin Spot)</span>
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="font-mono text-xl font-bold text-slate-900">
              ${data.btc_price_usd ? data.btc_price_usd.toLocaleString(undefined, { maximumFractionDigits: 0 }) : '—'}
            </span>
            {data.btc_change_24h_pct !== null && data.btc_change_24h_pct !== undefined && (
              <span className={`font-mono text-xs font-semibold ${data.btc_change_24h_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                {data.btc_change_24h_pct >= 0 ? '+' : ''}{data.btc_change_24h_pct.toFixed(2)}%
              </span>
            )}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            ผลตอบแทน 7 วัน (7d Return): {data.btc_change_7d_pct !== null && data.btc_change_7d_pct !== undefined ? `${data.btc_change_7d_pct >= 0 ? '+' : ''}${data.btc_change_7d_pct.toFixed(2)}%` : '—'}
          </div>
        </div>

        {/* 3. BTC / Gold Valuation Ratio */}
        <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-4 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
          <div className="text-[11px] font-semibold text-slate-600">
            สัดส่วน BTC เทียบทองคำ <span className="font-normal text-slate-500">(BTC / Gold Ratio)</span>
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-1.5">
            <span className="font-mono text-xl font-bold text-amber-600">
              {data.btc_gold_ratio ? `${data.btc_gold_ratio.toFixed(2)}x` : '—'}
            </span>
            <span className="text-[11px] text-slate-500">
              (1 BTC ต่อออนซ์ทอง)
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            ตัววัดความกล้าเสี่ยง (Risk-On Barometer)
          </div>
        </div>

        {/* 4. Spot BTC ETF Daily Net Inflow */}
        <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-4 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
          <div className="text-[11px] font-semibold text-slate-600">
            เงินสถาบันเข้า-ออก ETF <span className="font-normal text-slate-500">(US Spot BTC ETF)</span>
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className={`font-mono text-xl font-bold ${isEtfPositive ? 'text-emerald-600' : 'text-rose-600'}`}>
              {etfFlowM !== '—' ? `${isEtfPositive ? '+' : ''}$${etfFlowM}M` : '—'}
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            ยอดสุทธิรายวันของสถาบัน (Institutional Net Flow)
          </div>
        </div>
      </div>

      {/* Top Stablecoins Share Bar */}
      {data.top_stablecoins && data.top_stablecoins.length > 0 && (
        <div className="mt-4 pt-3 border-t border-sky-100/70">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 mb-2">
            <span>สัดส่วนเหรียญเงินสดหลักในระบบ (Top Stablecoins Market Share):</span>
            <span className="font-mono text-[11px] text-slate-500">ข้อมูลจาก DeFiLlama</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {data.top_stablecoins.slice(0, 5).map((s) => (
              <span
                key={s.symbol}
                className="inline-flex items-center gap-1.5 rounded-lg bg-white px-2.5 py-1 text-xs font-mono text-slate-700 border border-slate-200 shadow-sm"
              >
                <span className="font-bold text-sky-700">{s.symbol}</span>
                <span className="text-slate-600">
                  {s.circulating_usd ? `$${(s.circulating_usd / 1e9).toFixed(1)}B` : ''}
                </span>
                {s.market_share_pct && (
                  <span className="text-slate-500 text-[11px]">
                    ({s.market_share_pct}%)
                  </span>
                )}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
