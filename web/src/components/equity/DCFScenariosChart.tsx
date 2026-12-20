import React from 'react'
import type { DCFResultDTO, DCFScenarioDTO } from '../../api/types'

interface DCFScenariosChartProps {
  dcf: DCFResultDTO
  currencySymbol?: string
  dataQualityFlags?: string[]
}

export const DCFScenariosChart: React.FC<DCFScenariosChartProps> = ({
  dcf,
  currencySymbol = '$',
  dataQualityFlags,
}) => {
  const erpIsPolicyConstant = dataQualityFlags?.includes('erp_policy_constant:dcf') ?? false
  const erpIsStale = dataQualityFlags?.includes('erp_observable_stale:dcf') ?? false
  const erpRef = (dcf.observable_refs || []).find((r) => /damodaran|erp/i.test(r))
  const erpDateMatch = erpRef?.match(/\d{4}-\d{2}-\d{2}|\d{4}-\d{2}/)
  const erpSourceLabel = erpIsPolicyConstant
    ? 'ค่าคงที่นโยบาย'
    : erpRef
      ? `Damodaran${erpDateMatch ? ` (${erpDateMatch[0]})` : ''}`
      : null

  const scenarios = dcf.scenarios
    ? [
        { key: 'bear', label: 'Bear Case', barColor: 'bg-rose-500', data: dcf.scenarios.bear },
        { key: 'base', label: 'Base Case', barColor: 'bg-amber-500', data: dcf.scenarios.base },
        { key: 'bull', label: 'Bull Case', barColor: 'bg-emerald-500', data: dcf.scenarios.bull },
      ].filter((s): s is { key: string; label: string; barColor: string; data: DCFScenarioDTO & { target_price: number; upside_pct: number } } => s.data != null && s.data.target_price != null && s.data.upside_pct != null)
    : []

  if (scenarios.length === 0) {
    return (
      <div className="my-3 rounded-lg border border-edge/60 bg-surface/50 p-4 text-xs text-slate-500">
        Targets unavailable or suppressed due to non-actionable valuation model.
      </div>
    )
  }

  const maxPrice = Math.max(...scenarios.map(s => s.data.target_price), 1)

  return (
    <div className="space-y-4 my-3">
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-slate-500">
          <span>Scenarios Fair Value Today</span>
          <span>
            WACC: <strong className="text-slate-900 font-semibold">{dcf.wacc_pct ?? 'N/A'}%</strong> (Ke: {dcf.cost_of_equity_pct ?? 'N/A'}%, Kd: {dcf.cost_of_debt_pct ?? 'N/A'}%)
          </span>
        </div>
        {(dcf.erp_pct != null || erpSourceLabel) && (
          <div className="flex flex-wrap items-center justify-end gap-1.5 text-[11px] text-slate-500">
            <span>
              ERP: <strong className="text-slate-700 font-mono">{dcf.erp_pct != null ? `${dcf.erp_pct}%` : 'N/A'}</strong>
              {erpSourceLabel ? ` · ${erpSourceLabel}` : ''}
            </span>
            {(erpIsPolicyConstant || erpIsStale) && (
              <span className="px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-semibold">
                ⚠️ macro snapshot ยังไม่อัปเดต
              </span>
            )}
          </div>
        )}
      </div>

      <div className="space-y-3.5">
        {scenarios.map(sc => {
          const pct = Math.min(100, Math.max(10, (sc.data.target_price / maxPrice) * 100))
          return (
            <div key={sc.key} className="space-y-1.5">
              <div className="flex items-center justify-between text-sm">
                <span className="font-medium text-slate-700">{sc.label}</span>
                <div className="flex items-center gap-2">
                  <span className="font-bold text-slate-900">{currencySymbol}{sc.data.target_price}</span>
                  <span
                    className={`text-xs px-2 py-0.5 rounded-full font-semibold border ${
                      sc.data.upside_pct >= 0
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-rose-50 text-rose-700 border-rose-200'
                    }`}
                  >
                    {sc.data.upside_pct >= 0 ? '+' : ''}{sc.data.upside_pct}%
                  </span>
                </div>
              </div>
              <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden border border-slate-200/60">
                <div className={`h-2.5 rounded-full ${sc.barColor} transition-all duration-500`} style={{ width: `${pct}%` }} />
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
