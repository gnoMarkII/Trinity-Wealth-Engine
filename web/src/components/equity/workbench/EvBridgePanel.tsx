import type { DCFResultDTO, MarginMetricItemDTO, ReverseDCFResultDTO, ValuationSanityAuditDTO } from '../../../api/types'
import { formatLargeNum } from './types'

interface EvBridgePanelProps {
  reverseDcf?: ReverseDCFResultDTO | null
  dcf?: DCFResultDTO | null
  sanityAudit?: ValuationSanityAuditDTO | null
  dcfDiscrepancyWarning?: string | null
  invalidationReasons: string[]
  gaapOperatingMargin?: MarginMetricItemDTO | null
  marginBeforeSpecialItems?: MarginMetricItemDTO | null
  marginWithoutOneOffGain?: MarginMetricItemDTO | null
  nonGaapOperatingMargin?: MarginMetricItemDTO | null
  providerEbitMargin?: MarginMetricItemDTO | null
  valuationMarginSourceUsed?: string | null
  currency: string
}

export function EvBridgePanel({
  reverseDcf,
  dcf,
  sanityAudit,
  dcfDiscrepancyWarning,
  invalidationReasons,
  gaapOperatingMargin,
  marginBeforeSpecialItems,
  marginWithoutOneOffGain,
  nonGaapOperatingMargin,
  providerEbitMargin,
  valuationMarginSourceUsed,
  currency,
}: EvBridgePanelProps) {
  return (
    <>
      {/* 2. 📊 Enterprise to Equity Value Bridge (Visual Waterfall) */}
      {reverseDcf?.enterprise_value != null && (
        <div className="rounded-xl border border-edge/70 bg-surface/70 p-4 space-y-3 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-edge/40 pb-2">
            <div className="flex items-center gap-2">
              <span className="text-base">📊</span>
              <div>
                <span className="text-xs font-bold uppercase tracking-wider text-slate-800 block">
                  Enterprise to Equity Value Bridge (Visual Waterfall)
                </span>
                <span className="text-[11px] text-slate-500">
                  ขั้นตอนการเชื่อมโยงมูลค่าจาก PV of Explicit Cash Flows สู่ Enterprise Value และ Equity Value ต่อหุ้น
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 items-stretch text-xs">
            {/* Step 1: PV 5Y FCF */}
            <div className="rounded-lg border border-sky-100 bg-sky-50/40 p-2.5 flex flex-col justify-between">
              <span className="text-[11px] uppercase font-bold text-sky-800">1. PV 5Y FCF</span>
              <div className="my-1">
                <div className="text-sm font-extrabold text-slate-900 font-mono">
                  {formatLargeNum(reverseDcf.sum_pv_5y_fcf, currency)}
                </div>
                {reverseDcf.enterprise_value > 0 && reverseDcf.sum_pv_5y_fcf != null && (
                  <div className="text-[11px] text-sky-700 font-semibold font-mono">
                    ({((reverseDcf.sum_pv_5y_fcf / reverseDcf.enterprise_value) * 100).toFixed(1)}% of EV)
                  </div>
                )}
              </div>
              <span className="text-[11px] text-slate-500">Explicit Forecast</span>
            </div>

            {/* Step 2: PV Terminal Value */}
            <div className="rounded-lg border border-blue-100 bg-blue-50/40 p-2.5 flex flex-col justify-between">
              <span className="text-[11px] uppercase font-bold text-blue-800">(+) 2. PV Terminal Value</span>
              <div className="my-1">
                <div className="text-sm font-extrabold text-slate-900 font-mono">
                  {formatLargeNum(reverseDcf.terminal_value_pv, currency)}
                </div>
                {reverseDcf.enterprise_value > 0 && reverseDcf.terminal_value_pv != null && (
                  <div className="text-[11px] text-blue-700 font-semibold font-mono">
                    ({((reverseDcf.terminal_value_pv / reverseDcf.enterprise_value) * 100).toFixed(1)}% of EV
                    {reverseDcf.implied_exit_ebitda_multiple != null ? ` | ${reverseDcf.implied_exit_ebitda_multiple.toFixed(1)}x EBITDA` : ''})
                  </div>
                )}
              </div>
              <span className="text-[11px] text-slate-500">Perpetuity Horizon</span>
            </div>

            {/* Step 3: Enterprise Value */}
            <div className="rounded-lg border border-edge/70 bg-slate-100/70 p-2.5 flex flex-col justify-between">
              <span className="text-[11px] uppercase font-bold text-slate-700">(=) 3. Enterprise Value</span>
              <div className="my-1">
                <div className="text-sm font-extrabold text-slate-900 font-mono">
                  {formatLargeNum(reverseDcf.enterprise_value, currency)}
                </div>
                <div className="text-[11px] text-slate-500 font-semibold font-mono">
                  (100.0% Firm EV)
                </div>
              </div>
              <span className="text-[11px] text-slate-500">Operating Assets</span>
            </div>

            {/* Step 4: Net Cash / Debt */}
            <div className="rounded-lg border border-edge/70 bg-surface p-2.5 flex flex-col justify-between">
              <span className="text-[11px] uppercase font-bold text-slate-700">
                {(reverseDcf.net_cash_debt ?? 0) >= 0 ? '(+) 4. เงินสดสุทธิ (Net Cash)' : '(−) 4. หนี้สุทธิ (Net Debt)'}
              </span>
              <div className="my-1">
                <div className={`text-sm font-extrabold font-mono ${(reverseDcf.net_cash_debt ?? 0) >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {(reverseDcf.net_cash_debt ?? 0) >= 0 ? '+' : ''}
                  {formatLargeNum(reverseDcf.net_cash_debt != null ? Math.abs(reverseDcf.net_cash_debt) : null, currency)}
                </div>
                <div className="text-[11px] text-slate-500 font-semibold">
                  {(reverseDcf.net_cash_debt ?? 0) >= 0 ? 'Net Cash Position' : 'Net Debt Burden'}
                </div>
              </div>
              <span className="text-[11px] text-slate-500">Balance Sheet Net</span>
            </div>

            {/* Step 5: Equity Value & Implied Target */}
            <div className="rounded-lg border border-emerald-200 bg-emerald-50/50 p-2.5 flex flex-col justify-between col-span-2 sm:col-span-1">
              <span className="text-[11px] uppercase font-bold text-emerald-800">(=) 5. Equity Value</span>
              <div className="my-1">
                <div className="text-sm font-extrabold text-emerald-900 font-mono">
                  {formatLargeNum(reverseDcf.equity_value, currency)}
                </div>
                {reverseDcf.shares_outstanding != null && reverseDcf.shares_outstanding > 0 && (
                  <div className="text-[11px] text-emerald-700 font-semibold font-mono">
                    ÷ {formatLargeNum(reverseDcf.shares_outstanding, '').trim()} Shares
                  </div>
                )}
              </div>
              <span className="text-[11px] font-bold text-emerald-800">
                = {currency}{reverseDcf.target_price_12m != null ? reverseDcf.target_price_12m.toFixed(2) : (reverseDcf.intrinsic_value_today != null ? reverseDcf.intrinsic_value_today.toFixed(2) : '-')} / sh
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Valuation Sanity Audit & Exit Multiple Strip */}
      {sanityAudit && (sanityAudit.implied_exit_fcf_multiple != null || (sanityAudit.sanity_warnings && sanityAudit.sanity_warnings.length > 0)) && (
        <div className="rounded-xl border border-edge/60 bg-surface/50 p-3.5 space-y-2 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 text-slate-600 font-semibold">
            <span className="flex items-center gap-1.5">
              <span>🛡️ Valuation Health & Multiple Cross-Check</span>
              {sanityAudit.reliability_score != null && (
                <span className="text-[11px] px-1.5 py-0.5 rounded bg-slate-200 text-slate-700 font-bold">
                  Score: {sanityAudit.reliability_score}/100
                </span>
              )}
            </span>
            {sanityAudit.implied_exit_fcf_multiple != null && (
              <span className="text-slate-500 font-normal text-[11px]">
                Implied Exit Multiple: <strong className="text-slate-900">{sanityAudit.implied_exit_fcf_multiple}x FCF</strong>
                {sanityAudit.benchmark_sector_multiple != null && (
                  <span> (Sector Median: <strong>{sanityAudit.benchmark_sector_multiple}x</strong>)</span>
                )}
              </span>
            )}
          </div>
          {sanityAudit.sanity_warnings && sanityAudit.sanity_warnings.length > 0 && (
            <ul className="list-disc list-inside space-y-0.5 text-slate-600 text-[11px]">
              {sanityAudit.sanity_warnings.map((w: string, idx: number) => (
                <li key={idx} className={w.includes('Terminal Value') && sanityAudit.is_terminal_dependent ? 'text-amber-800 font-medium' : ''}>
                  {w}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {/* Discrepancy Warning Banner */}
      {dcfDiscrepancyWarning && (
        <div className="rounded-xl border border-amber-300 bg-amber-50/90 p-3.5 text-xs text-amber-900 flex items-start gap-2.5 shadow-sm">
          <span className="text-base">⚠️</span>
          <div>
            <div className="font-bold">Valuation Model Discrepancy Alert</div>
            <p className="mt-0.5 leading-relaxed">{dcfDiscrepancyWarning}</p>
          </div>
        </div>
      )}

      {/* Non-Actionable Valuation Model Banner with Dynamic Reason List */}
      {(reverseDcf?.is_actionable === false || dcf?.is_actionable === false) && (
        <div className="rounded-xl border border-amber-300 bg-amber-50/90 p-3.5 text-xs text-amber-900 flex items-start gap-2.5 shadow-sm">
          <span className="text-base">ℹ️</span>
          <div className="space-y-1">
            <div className="font-bold">Informational-Only Valuation Model (Non-Actionable)</div>
            <p className="leading-relaxed">
              แบบจำลองไม่ออกเป้าหมายราคา เพราะข้อมูลหรือสมมติฐานใช้ไม่ได้
            </p>
            {invalidationReasons.length > 0 && (
              <ul className="list-disc list-inside space-y-0.5 text-amber-950 font-medium">
                {invalidationReasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* 3-Tier Margin Provenance Strip */}
      {(gaapOperatingMargin || nonGaapOperatingMargin || providerEbitMargin) && (
        <div className="rounded-xl border border-edge/60 bg-surface/50 p-3.5 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 font-semibold">
            <span>🏷️ Operating Margin Provenance</span>
            {valuationMarginSourceUsed && (
              <span className="text-sky-700 text-[11px] font-bold">Used in DCF: {valuationMarginSourceUsed}</span>
            )}
          </div>
          <div className="grid grid-cols-[repeat(auto-fit,minmax(10rem,1fr))] gap-2.5 text-xs">
            {gaapOperatingMargin && (
              <div className="rounded-lg border border-edge/50 bg-white/70 p-2 space-y-0.5">
                <span className="text-[11px] text-slate-500 font-bold uppercase block">GAAP Operating Margin</span>
                <span className="text-sm font-extrabold text-slate-900">{gaapOperatingMargin.value_pct != null ? `${gaapOperatingMargin.value_pct.toFixed(1)}%` : 'N/A'}</span>
                <p className="text-[11px] text-slate-500">{gaapOperatingMargin.period_end} ({gaapOperatingMargin.source_provenance})</p>
              </div>
            )}
            {marginWithoutOneOffGain && (
              <div className="rounded-lg border border-edge/50 bg-white/70 p-2 space-y-0.5">
                <span className="text-[11px] text-slate-500 font-bold uppercase block">Without One-off Gain</span>
                <span className="text-sm font-extrabold text-slate-900">{marginWithoutOneOffGain.value_pct != null ? `${marginWithoutOneOffGain.value_pct.toFixed(1)}%` : 'N/A'}</span>
                <p className="text-[11px] text-slate-500">ไม่รวมกำไรครั้งเดียว ใช้ค่านี้คิดมูลค่า</p>
              </div>
            )}
            {marginBeforeSpecialItems && (
              <div className="rounded-lg border border-edge/50 bg-white/70 p-2 space-y-0.5">
                <span className="text-[11px] text-slate-500 font-bold uppercase block">Before Special Items</span>
                <span className="text-sm font-extrabold text-slate-700">{marginBeforeSpecialItems.value_pct != null ? `${marginBeforeSpecialItems.value_pct.toFixed(1)}%` : 'N/A'}</span>
                <p className="text-[11px] text-slate-500">ไม่รวมรายการพิเศษ เช่น ค่าคดีและค่าปรับโครงสร้าง ไม่ได้ใช้คิดมูลค่า</p>
              </div>
            )}
            {nonGaapOperatingMargin && (
              <div className="rounded-lg border border-edge/50 bg-white/70 p-2 space-y-0.5">
                <span className="text-[11px] text-slate-500 font-bold uppercase block">Non-GAAP Margin (Guidance)</span>
                <span className="text-sm font-extrabold text-blue-700">{nonGaapOperatingMargin.value_pct != null ? `${nonGaapOperatingMargin.value_pct.toFixed(1)}%` : 'N/A'}</span>
                <p className="text-[11px] text-slate-500">{nonGaapOperatingMargin.period_end} ({nonGaapOperatingMargin.source_provenance})</p>
              </div>
            )}
            {providerEbitMargin && (
              <div className="rounded-lg border border-edge/50 bg-white/70 p-2 space-y-0.5">
                <span className="text-[11px] text-slate-500 font-bold uppercase block">Provider EBIT Proxy</span>
                <span className="text-sm font-extrabold text-slate-700">{providerEbitMargin.value_pct != null ? `${providerEbitMargin.value_pct.toFixed(1)}%` : 'N/A'}</span>
                <p className="text-[11px] text-slate-500">{providerEbitMargin.source_provenance}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  )
}
