import type { ReverseDCFResultDTO } from '../../../api/types'

interface DualMethodPanelProps {
  reverseDcf?: ReverseDCFResultDTO | null
  targetPrice?: number | null
  currency: string
}

export function DualMethodPanel({ reverseDcf, targetPrice, currency }: DualMethodPanelProps) {
  return (
    <>
      {/* 1. ⚖️ Dual Valuation Method Comparison Bar */}
      {(targetPrice != null || reverseDcf?.target_price_exit_multiple_12m != null || reverseDcf?.intrinsic_value_exit_multiple != null) && (
        <div className="rounded-xl border border-sky-200/80 bg-gradient-to-br from-sky-50/50 via-white to-sky-50/20 p-4 space-y-2.5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-bold uppercase tracking-wider text-sky-900 border-b border-sky-100 pb-2">
            <span className="flex items-center gap-1.5">
              <span>⚖️</span>
              <span>Dual Valuation Method Comparison</span>
            </span>
            <span className="text-[11px] text-slate-500 font-normal normal-case hidden sm:inline">
              เปรียบเทียบราคาเป้าหมาย 12M ระหว่างวิธี Perpetuity Growth กับ Exit Multiple
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {/* Gordon Perpetuity Growth Model */}
            <div className="rounded-lg border border-sky-100 bg-white/95 p-3 space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-800">1. Perpetuity Growth DCF (Gordon Model)</span>
                <div className="flex items-center gap-1.5 font-mono">
                  <span className="text-[11px] text-slate-500">
                    g = {reverseDcf?.terminal_growth_pct != null ? `${reverseDcf.terminal_growth_pct.toFixed(1)}%` : '2.5%'}
                  </span>
                  {reverseDcf?.implied_exit_ebitda_multiple != null && (
                    <span
                      title={`Gordon Growth Terminal Value implies an exit multiple of ${reverseDcf.implied_exit_ebitda_multiple}x Year 5 EBITDA`}
                      className={`px-1.5 py-0.5 rounded text-[11px] font-bold border ${
                        reverseDcf.implied_exit_ebitda_multiple > 25
                          ? 'bg-rose-50 text-rose-700 border-rose-200'
                          : reverseDcf.implied_exit_ebitda_multiple > 18
                          ? 'bg-amber-50 text-amber-700 border-amber-200'
                          : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      }`}
                    >
                      Exit: {reverseDcf.implied_exit_ebitda_multiple.toFixed(1)}x EBITDA
                    </span>
                  )}
                </div>
              </div>
              <div className="flex items-baseline justify-between mt-1">
                <div className="flex items-baseline gap-1.5">
                  <span className="text-xl font-extrabold text-slate-900 font-mono">
                    {reverseDcf?.target_price_12m != null ? `${currency}${reverseDcf.target_price_12m.toFixed(2)}` : (targetPrice != null ? `${currency}${targetPrice.toFixed(2)}` : 'N/A')}
                  </span>
                  {reverseDcf?.intrinsic_value_today != null && (
                    <span className="text-[11px] text-slate-500 font-normal">
                      (Today: {currency}{reverseDcf.intrinsic_value_today.toFixed(2)})
                    </span>
                  )}
                </div>
                {reverseDcf?.upside_12m_pct != null && (
                  <span
                    className={`px-2 py-0.5 rounded-full text-xs font-bold border ${
                      reverseDcf.upside_12m_pct >= 15
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : reverseDcf.upside_12m_pct <= -15
                        ? 'bg-rose-50 text-rose-700 border-rose-200'
                        : 'bg-sky-50 text-sky-700 border-sky-200'
                    }`}
                  >
                    {reverseDcf.upside_12m_pct >= 0 ? '+' : ''}{reverseDcf.upside_12m_pct.toFixed(1)}%
                  </span>
                )}
              </div>

              {/* MoS Entry Price Target */}
              {reverseDcf?.mos_entry_price_today != null && (
                <div className="flex items-center justify-between pt-1.5 border-t border-sky-100/60 text-[11px]">
                  <span className="text-slate-500 font-medium">🎯 เกณฑ์ส่วนเผื่อปลอดภัย (15% MoS):</span>
                  <span className="font-mono font-bold text-slate-800 flex items-center gap-1.5">
                    {currency}{reverseDcf.mos_entry_price_today.toFixed(2)}
                    {reverseDcf.is_in_buy_zone ? (
                      <span className="px-1.5 py-0.5 rounded text-[11px] bg-emerald-100 text-emerald-800 font-bold border border-emerald-200">
                        ต่ำกว่าเกณฑ์ MoS 15%
                      </span>
                    ) : (
                      <span className="px-1.5 py-0.5 rounded text-[11px] bg-amber-100 text-amber-800 font-bold border border-amber-200">
                        Pullback -{reverseDcf.required_pullback_pct?.toFixed(0)}%
                      </span>
                    )}
                  </span>
                </div>
              )}
            </div>

            {/* Exit Multiple Method (cross-check / sensitivity) */}
            {(() => {
              const exitTarget =
                reverseDcf?.target_price_exit_multiple_12m != null
                  ? reverseDcf.target_price_exit_multiple_12m
                  : (reverseDcf?.intrinsic_value_exit_multiple != null
                    ? reverseDcf.intrinsic_value_exit_multiple * 1.08
                    : null)
              const primaryTarget = reverseDcf?.target_price_12m ?? reverseDcf?.intrinsic_value_today ?? null
              const isDivergent =
                exitTarget != null &&
                primaryTarget != null &&
                primaryTarget > 0 &&
                Math.abs(exitTarget - primaryTarget) / primaryTarget > 0.5
              const currentPrice = reverseDcf?.current_stock_price
              const exitUpside =
                exitTarget != null && currentPrice != null && currentPrice > 0
                  ? ((exitTarget - currentPrice) / currentPrice) * 100
                  : null
              return (
                <div className="rounded-lg border border-edge/60 bg-slate-50/70 p-2.5 space-y-1.5">
                  <div className="flex items-center justify-between text-xs gap-2">
                    <span className="font-medium text-slate-700">
                      Cross-check: Exit Multiple ({reverseDcf?.exit_multiple_used ?? 16.0}x EV/EBITDA) — การทดสอบความไว
                    </span>
                    <div className="flex items-center gap-1.5 font-mono shrink-0">
                      {reverseDcf?.implied_perpetual_growth_from_exit_pct != null && (
                        <span
                          title={`Exit Multiple of ${reverseDcf.exit_multiple_used}x EBITDA implies an equivalent perpetual growth rate of ${reverseDcf.implied_perpetual_growth_from_exit_pct}%`}
                          className="px-1.5 py-0.5 rounded text-[11px] font-semibold bg-slate-100 text-slate-600 border border-edge/60"
                        >
                          Implied g: {reverseDcf.implied_perpetual_growth_from_exit_pct.toFixed(1)}%
                        </span>
                      )}
                      <span className="text-[11px] text-slate-500">
                        {reverseDcf?.exit_multiple_used ?? 16.0}x EBITDA
                      </span>
                    </div>
                  </div>
                  <div className="flex items-baseline justify-between mt-0.5">
                    <div className="flex items-baseline gap-1.5">
                      <span className="text-base font-bold text-slate-700 font-mono">
                        {exitTarget != null ? `${currency}${exitTarget.toFixed(2)}` : 'N/A'}
                      </span>
                      {reverseDcf?.intrinsic_value_exit_multiple != null && (
                        <span className="text-[11px] text-slate-500 font-normal">
                          (Today: {currency}{reverseDcf.intrinsic_value_exit_multiple.toFixed(2)})
                        </span>
                      )}
                    </div>
                    {exitUpside != null && (
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-semibold border ${
                          isDivergent
                            ? 'bg-slate-100 text-slate-600 border-slate-300'
                            : exitUpside >= 15
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : exitUpside <= -15
                            ? 'bg-rose-50 text-rose-700 border-rose-200'
                            : 'bg-sky-50 text-sky-700 border-sky-200'
                        }`}
                      >
                        {exitUpside >= 0 ? '+' : ''}{exitUpside.toFixed(1)}%
                      </span>
                    )}
                  </div>
                  {isDivergent && (
                    <div className="rounded-md border border-amber-200 bg-amber-50/80 px-2.5 py-1.5 text-[11px] text-amber-800 leading-snug">
                      ⚠️ ห่างจากวิธีหลัก (Perpetuity Growth) เกิน 50% — ค่า Multiple อ้างอิงอาจไม่สะท้อนลักษณะธุรกิจนี้ ใช้ประกอบการตรวจสอบความไวเท่านั้น
                    </div>
                  )}
                </div>
              )
            })()}
          </div>
        </div>
      )}
    </>
  )
}
