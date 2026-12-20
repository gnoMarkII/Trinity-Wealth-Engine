import type { DCFResultDTO } from '../../../api/types'
import { BriefcasePortfolioIcon, CloseIcon } from '../../ui/AppIcons'
import { InPlaceDialog } from '../../ui/Modal'
import type { ReverseDcfProps } from './types'

interface WaccInspectorModalProps {
  isOpen: boolean
  onClose: () => void
  dcf?: DCFResultDTO | null
  reverseDcf?: ReverseDcfProps | null
}

export function WaccInspectorModal({ isOpen, onClose, dcf, reverseDcf }: WaccInspectorModalProps) {
  const isWaccModalOpen = isOpen
  const setIsWaccModalOpen = (open: boolean) => {
    if (!open) onClose()
  }
  return (
    <>
      {/* 5. WACC & Capital Structure Inspector Modal */}
      {isWaccModalOpen && (
        <InPlaceDialog
          titleId="wacc-inspector-modal-title"
          onClose={() => setIsWaccModalOpen(false)}
          backdropClassName="absolute inset-0 bg-slate-900/50 backdrop-blur-sm"
          panelClassName="bg-white rounded-2xl border border-edge/80 shadow-2xl max-w-lg w-full p-6 space-y-4"
        >
            <div className="flex items-center justify-between border-b border-edge/60 pb-3">
              <div className="flex items-center gap-2">
                <BriefcasePortfolioIcon className="h-4 w-4 text-section-accent shrink-0" />
                <h4 id="wacc-inspector-modal-title" className="font-bold text-slate-900 text-sm uppercase tracking-wider">
                  WACC & Capital Structure Decomposition
                </h4>
              </div>
              <button
                type="button"
                onClick={() => setIsWaccModalOpen(false)}
                aria-label="Close WACC Inspector"
                className="text-slate-500 hover:text-slate-700 p-1.5 rounded-lg hover:bg-slate-100 transition-colors"
              >
                <CloseIcon className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3 text-xs text-slate-600">
              <div className="rounded-lg bg-sky-50/70 p-3 border border-sky-100">
                <div className="text-[11px] font-bold text-sky-900 uppercase">WACC Formula & Components</div>
                <div className="font-mono text-slate-800 text-xs mt-1">
                  WACC = (E / V × K_e) + (D / V × K_d × (1 - t))
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded-lg border border-edge/50 bg-surface/50">
                  <span className="text-[11px] text-slate-500 uppercase font-bold block">Cost of Equity (K_e)</span>
                  <div className="text-base font-extrabold text-slate-900 font-mono mt-0.5">
                    {dcf?.cost_of_equity_pct != null ? `${dcf.cost_of_equity_pct.toFixed(2)}%` : 'N/A'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-1">
                    CAPM: R_f ({dcf?.risk_free_rate_pct ?? 4.25}%) + β × ERP ({dcf?.erp_pct ?? 5.5}%)
                  </div>
                </div>

                <div className="p-3 rounded-lg border border-edge/50 bg-surface/50">
                  <span className="text-[11px] text-slate-500 uppercase font-bold block">Cost of Debt (K_d)</span>
                  <div className="text-base font-extrabold text-slate-900 font-mono mt-0.5">
                    {dcf?.cost_of_debt_pct != null ? `${dcf.cost_of_debt_pct.toFixed(2)}%` : '5.00%'}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-1">
                    Effective after-tax borrowing cost
                  </div>
                </div>
              </div>

              {/* Credit Rating & Damodaran Spread Benchmark Card */}
              {(reverseDcf?.synthetic_credit_rating || dcf?.synthetic_credit_rating) && (
                <div className="rounded-xl border border-emerald-200/80 bg-gradient-to-br from-emerald-50/60 via-white to-emerald-50/30 p-3.5 space-y-2 shadow-sm">
                  <div className="flex items-center justify-between text-xs border-b border-emerald-100 pb-2">
                    <span className="font-bold text-emerald-950 flex items-center gap-1.5">
                      <span>💳</span>
                      <span>Damodaran Credit Rating Benchmark</span>
                    </span>
                    <span className="px-2 py-0.5 rounded font-mono font-bold text-xs bg-emerald-600 text-white shadow-sm">
                      {reverseDcf?.synthetic_credit_rating || dcf?.synthetic_credit_rating}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-xs pt-1">
                    <div>
                      <span className="text-[11px] text-slate-500 uppercase font-bold block">Interest Coverage (ICR)</span>
                      <span className="font-mono font-bold text-slate-800">
                        {(reverseDcf?.interest_coverage_ratio ?? dcf?.interest_coverage_ratio) != null
                          ? `${(reverseDcf?.interest_coverage_ratio ?? dcf?.interest_coverage_ratio)?.toFixed(1)}x`
                          : 'N/A (Net Cash)'}
                      </span>
                    </div>
                    <div>
                      <span className="text-[11px] text-slate-500 uppercase font-bold block">Spread over 10Y Yield</span>
                      <span className="font-mono font-bold text-emerald-700">
                        +{(reverseDcf?.credit_spread_bps ?? dcf?.credit_spread_bps ?? 60).toFixed(0)} bps
                      </span>
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-500 leading-tight">
                    อันดับความน่าเชื่อถือจำลองสะท้อนความสามารถในการชำระดอกเบี้ยจาก EBIT ตามเกณฑ์ Damodaran Coverage Table
                  </p>
                </div>
              )}

              <div className="rounded-lg border border-edge/50 bg-surface/70 p-3 flex items-center justify-between">
                <span className="font-semibold text-slate-700">Effective Blended WACC:</span>
                <span className="text-base font-extrabold text-sky-700 font-mono">
                  {dcf?.wacc_pct != null ? `${dcf.wacc_pct.toFixed(2)}%` : 'N/A'}
                </span>
              </div>
            </div>

            <div className="flex justify-end pt-2 border-t border-edge/40">
              <button
                type="button"
                onClick={() => setIsWaccModalOpen(false)}
                className="px-4 py-1.5 rounded-lg bg-sky-600 text-white font-semibold text-xs hover:bg-sky-700 transition-all"
              >
                ปิดหน้าต่าง
              </button>
            </div>
        </InPlaceDialog>
      )}
    </>
  )
}
