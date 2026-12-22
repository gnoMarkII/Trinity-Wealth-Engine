import type { FundPerformanceDTO } from '../../api/types'

interface FundPerformanceCardsProps {
  data: FundPerformanceDTO
  compact?: boolean
}

function formatPct(val: number | null | undefined, signed = true): string {
  if (val == null || Number.isNaN(val)) return 'N/A'
  const prefix = signed && val > 0 ? '+' : ''
  return `${prefix}${val.toFixed(2)}%`
}

function pctToneClass(val: number | null | undefined): string {
  if (val == null || Number.isNaN(val)) return 'text-slate-500'
  if (val > 0) return 'text-emerald-700'
  if (val < 0) return 'text-rose-700'
  return 'text-slate-700'
}

export default function FundPerformanceCards({ data, compact = false }: FundPerformanceCardsProps) {
  const returns: NonNullable<FundPerformanceDTO['returns']> = data.returns ?? {}
  const risk: NonNullable<FundPerformanceDTO['risk']> = data.risk ?? { risk_free_rate_pct: 2.0 }
  const timeframe = data.timeframe ?? '3Y'
  const riskFreeRatePct = risk.risk_free_rate_pct ?? 2.0

  const returnItems: Array<{ label: string; value: number | null | undefined }> = [
    { label: '1M', value: returns.return_1m_pct },
    { label: '3M', value: returns.return_3m_pct },
    { label: '6M', value: returns.return_6m_pct },
    { label: 'YTD', value: returns.return_ytd_pct },
    { label: '1Y', value: returns.return_1y_pct },
    { label: '3Y CAGR', value: returns.cagr_3y_pct },
    { label: '5Y CAGR', value: returns.cagr_5y_pct },
  ]

  const isTotalReturn = data.return_basis === 'TOTAL_RETURN'
  const hasDividendGap = data.dividend_data_quality !== 'COMPLETE'
  const showInception = returns.since_inception_cagr_pct != null && !compact

  return (
    <div className={compact ? 'space-y-3' : 'space-y-4'}>
      {/* Provenance & Data Integrity Badges */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-semibold text-slate-700">
          {data.currency}
          {data.currency_source === 'INFERRED' ? ' (อนุมานจากชื่อ)' : ''}
        </span>
        {data.resolved_proxy_symbol && (
          <span className="rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-mono font-semibold text-sky-800">
            Proxy: {data.resolved_proxy_symbol}
            {data.resolution_source === 'PLAN_OVERRIDE'
              ? ' (Plan Override)'
              : data.resolution_source === 'BUILTIN_PVD'
                ? ' (Auto PVD)'
                : ''}
          </span>
        )}
        {data.is_stale && (
          <span
            role="status"
            className="rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 font-semibold text-amber-800"
          >
            ข้อมูล cache เก่า{data.fetched_at ? ` (${data.fetched_at.slice(0, 10)})` : ''}
          </span>
        )}
        {data.data_quality === 'LIMITED' && data.effective_start_date && (
          <span className="rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-semibold text-sky-800">
            ข้อมูลตั้งแต่ {data.effective_start_date}
          </span>
        )}
        {data.data_quality === 'INSUFFICIENT' && (
          <span className="rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 font-semibold text-amber-800">
            ข้อมูลไม่เพียงพอ ({data.observations} วัน)
          </span>
        )}
        {data.is_held_in_portfolio && (
          <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-800">
            ถืออยู่ในพอร์ต
            {data.portfolio_weight_pct != null ? ` ${data.portfolio_weight_pct.toFixed(2)}%` : ''}
          </span>
        )}
      </div>

      {/* Dividend Policy Warning Banner */}
      {hasDividendGap && data.caveat_message_th && (
        <div
          role="alert"
          className="rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900"
        >
          {data.caveat_message_th}
        </div>
      )}
      {!hasDividendGap && data.caveat_message_th && (
        <div
          role="note"
          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-[11px] font-medium text-slate-600"
        >
          {data.caveat_message_th}
        </div>
      )}

      {/* Latest NAV Snapshot */}
      <div className="flex flex-wrap items-baseline justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50/70 px-3.5 py-2.5">
        <div className="flex items-baseline gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            NAV ล่าสุด
          </span>
          <span className="font-mono text-base font-extrabold text-slate-900">
            {data.latest_nav != null ? data.latest_nav.toFixed(4) : 'N/A'}
          </span>
          <span className="text-[11px] font-medium text-slate-500">{data.currency}</span>
          {data.daily_percent_change != null && (
            <span className={`font-mono text-xs font-bold ${pctToneClass(data.daily_percent_change)}`}>
              {formatPct(data.daily_percent_change)}
            </span>
          )}
        </div>
        <span className="text-[11px] text-slate-500">
          {data.latest_nav_date ? `ณ วันที่ ${data.latest_nav_date}` : 'ไม่มีข้อมูลวันที่'}
        </span>
      </div>

      {/* Fixed-Horizon Trailing Returns */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-xs font-bold text-slate-800">ผลตอบแทนย้อนหลัง (Fixed Horizon)</h4>
          <span className="text-[10px] font-medium text-slate-500">
            {isTotalReturn ? 'รวมเงินปันผล (Total Return)' : 'คำนวณจาก NAV ไม่รวมเงินปันผล'}
          </span>
        </div>
        <div
          className={`grid gap-2 ${
            compact ? 'grid-cols-3 sm:grid-cols-4' : 'grid-cols-2 sm:grid-cols-4 lg:grid-cols-8'
          }`}
        >
          {returnItems.map((item) => (
            <div
              key={item.label}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-center shadow-sm"
            >
              <div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">
                {item.label}
              </div>
              <div className={`mt-0.5 font-mono text-xs font-extrabold ${pctToneClass(item.value)}`}>
                {formatPct(item.value)}
              </div>
            </div>
          ))}
          {showInception && (
            <div className="rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-center shadow-sm">
              <div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">
                จัดตั้ง (CAGR)
              </div>
              <div
                className={`mt-0.5 font-mono text-xs font-extrabold ${pctToneClass(
                  returns.since_inception_cagr_pct,
                )}`}
              >
                {formatPct(returns.since_inception_cagr_pct)}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Selected-Timeframe Risk Metrics */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-xs font-bold text-slate-800">
            ตัวชี้วัดความเสี่ยง (ช่วง {timeframe})
          </h4>
          {data.effective_start_date && data.effective_end_date && (
            <span className="text-[10px] font-mono text-slate-500">
              {data.effective_start_date} – {data.effective_end_date} ({data.observations} วัน)
            </span>
          )}
        </div>
        <div className={`grid gap-2 ${compact ? 'grid-cols-1 sm:grid-cols-3' : 'grid-cols-3'}`}>
          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">
              Annualized Vol ({timeframe})
            </div>
            <div className="mt-1 font-mono text-sm font-extrabold text-slate-900">
              {risk.annualized_vol_pct != null ? `${risk.annualized_vol_pct.toFixed(2)}%` : 'N/A'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">
              Max Drawdown ({timeframe})
            </div>
            <div className={`mt-1 font-mono text-sm font-extrabold ${pctToneClass(risk.max_drawdown_pct)}`}>
              {risk.max_drawdown_pct != null ? `${risk.max_drawdown_pct.toFixed(2)}%` : 'N/A'}
            </div>
            {risk.max_drawdown_peak_date && risk.max_drawdown_trough_date && (
              <div className="mt-0.5 text-[10px] font-mono text-slate-500">
                {risk.max_drawdown_peak_date} → {risk.max_drawdown_trough_date}
                {risk.recovery_days != null
                  ? risk.recovery_days === 0
                    ? ' (ไม่มี Drawdown)'
                    : ` · ฟื้นใน ${risk.recovery_days} วัน`
                  : ' · ยังไม่ฟื้น'}
              </div>
            )}
          </div>

          <div
            className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm"
            title={`คำนวณด้วยสมมติฐานอัตราดอกเบี้ยไร้ความเสี่ยง ${riskFreeRatePct.toFixed(2)}%`}
          >
            <div className="text-[11px] font-semibold text-slate-500">
              Sharpe Proxy ({timeframe})
            </div>
            <div className={`mt-1 font-mono text-sm font-extrabold ${pctToneClass(risk.sharpe_proxy)}`}>
              {risk.sharpe_proxy != null ? risk.sharpe_proxy.toFixed(2) : 'N/A'}
            </div>
            <div className="mt-0.5 text-[10px] text-slate-500">
              {timeframe === '3M' || timeframe === '6M' || timeframe === 'YTD'
                ? 'ใช้เฉพาะช่วง ≥ 1Y'
                : `สมมติฐาน Rf = ${riskFreeRatePct.toFixed(1)}%`}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
