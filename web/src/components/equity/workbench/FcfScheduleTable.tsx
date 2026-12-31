import type { ExplicitFCFProjectionDTO, HistoricalFinancialItemDTO, ReverseDCFResultDTO } from '../../../api/types'
import { formatLargeNum } from './types'

interface FcfScheduleTableProps {
  hasScheduleData: boolean
  isScheduleOpen: boolean
  setIsScheduleOpen: (open: boolean) => void
  selectedScenarioKey: 'bear' | 'base' | 'bull'
  reverseDcf?: ReverseDCFResultDTO | null
  historical3Y: HistoricalFinancialItemDTO[]
  forecast5Y: ExplicitFCFProjectionDTO[]
  hasOpexBreakdown: boolean
  currency: string
}

export function FcfScheduleTable({
  hasScheduleData,
  isScheduleOpen,
  setIsScheduleOpen,
  selectedScenarioKey,
  reverseDcf,
  historical3Y,
  forecast5Y,
  hasOpexBreakdown,
  currency,
}: FcfScheduleTableProps) {
  return (
    <>
      {/* 3. 📅 3Y History Actuals | 5Y Staged Forecast FCF Schedule Table (8 Columns) */}
      {hasScheduleData && (
        <div className="rounded-xl border border-edge/70 bg-surface/60 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-base">📅</span>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-slate-800 block">
                    3Y History Actuals | 5Y Staged Forecast FCF Schedule Table
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[11px] font-bold border ${
                      selectedScenarioKey === 'bull'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : selectedScenarioKey === 'bear'
                        ? 'bg-rose-50 text-rose-700 border-rose-200'
                        : 'bg-sky-50 text-sky-700 border-sky-200'
                    }`}
                  >
                    Scenario: {selectedScenarioKey.toUpperCase()}
                  </span>
                </div>
                <span className="text-[11px] text-slate-500">
                  ตาราง 8 คอลัมน์แจกแจงงบจริง 3 ปี ย้อนหลัง และประมาณการกระแสเงินสด 5 ปี พร้อม Net CapEx และ ΔNWC
                </span>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setIsScheduleOpen(!isScheduleOpen)}
              className="text-xs font-semibold px-2.5 py-1 rounded-lg border border-edge/80 bg-white hover:bg-slate-50 text-sky-700 transition-all flex items-center gap-1 shadow-sm"
            >
              <span>{isScheduleOpen ? 'ย่อตารางงบ' : 'แสดงตารางงบกระแสเงินสด (8 คอลัมน์)'}</span>
              <span className="text-[11px]">{isScheduleOpen ? '▲' : '▼'}</span>
            </button>
          </div>

          {isScheduleOpen && (
            <div className="space-y-3 pt-1 animate-fade-in overflow-x-auto">
              <table className="w-full text-right border-collapse text-xs">
                <thead>
                  <tr className="border-b border-edge/60 bg-slate-50/70">
                    <th className="p-2 text-left text-[11px] font-bold text-slate-700 font-sans">
                      Financial Line Item
                    </th>
                    {/* 3 Historical Columns */}
                    {historical3Y.map((item, idx) => (
                      <th key={`hist-${idx}`} className="p-2 text-[11px] font-bold text-slate-600 bg-slate-100/70 font-mono">
                        {item.fiscal_year || `Year -${3 - idx}`}A
                        <span className="block text-[11px] font-normal text-slate-500">Actual</span>
                      </th>
                    ))}
                    {/* 5 Forecast Columns */}
                    {forecast5Y.map((f, idx) => (
                      <th key={`fore-${idx}`} className="p-2 text-[11px] font-bold text-sky-800 bg-sky-50/40 font-mono">
                        Year {f.year_index}E
                        <span className="block text-[11px] font-normal text-sky-600">Forecast</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-edge/30">
                  {/* Revenue */}
                  <tr className="hover:bg-slate-50/40">
                    <td className="p-2 text-left font-semibold text-slate-800">Revenue ({currency}M)</td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-700 bg-slate-50/30">
                        {formatLargeNum(h.revenue, currency)}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-900 font-medium">
                        {formatLargeNum(f.projected_revenue, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* Revenue Growth % */}
                  <tr className="hover:bg-slate-50/40 text-[11px]">
                    <td className="p-2 text-left text-slate-500 pl-4">└ YoY Revenue Growth (%)</td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                        {h.revenue_growth_pct != null ? `${h.revenue_growth_pct.toFixed(1)}%` : '-'}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-sky-700 font-semibold">
                        {f.projected_revenue_growth_pct != null ? `${f.projected_revenue_growth_pct.toFixed(1)}%` : '-'}
                      </td>
                    ))}
                  </tr>

                  {/* Functional OpEx Breakdown: Gross Profit, R&D, SG&A */}
                  {hasOpexBreakdown && (
                    <>
                      {/* Gross Profit */}
                      <tr className="hover:bg-slate-50/40 bg-slate-50/20 text-slate-800">
                        <td className="p-2 text-left font-semibold">Gross Profit</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono text-slate-700 bg-slate-50/30">
                            {h.gross_profit != null ? formatLargeNum(h.gross_profit, currency) : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-slate-900 font-medium">
                            {f.projected_gross_profit != null ? formatLargeNum(f.projected_gross_profit, currency) : '-'}
                          </td>
                        ))}
                      </tr>

                      {/* Gross Margin % */}
                      <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                        <td className="p-2 text-left pl-4">└ Gross Margin (%)</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                            {h.gross_margin_pct != null ? `${h.gross_margin_pct.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-slate-600">
                            {f.projected_gross_margin_pct != null ? `${f.projected_gross_margin_pct.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                      </tr>

                      {/* R&D Expense */}
                      <tr className="hover:bg-slate-50/40 text-slate-700">
                        <td className="p-2 text-left pl-4">(-) Research & Development (R&D)</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono text-slate-600 bg-slate-50/30">
                            {h.research_and_development != null ? formatLargeNum(h.research_and_development, currency) : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-slate-700">
                            {f.projected_rd != null ? formatLargeNum(f.projected_rd, currency) : '-'}
                          </td>
                        ))}
                      </tr>

                      {/* R&D % of Revenue */}
                      <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                        <td className="p-2 text-left pl-6">└ R&D % of Revenue</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono bg-slate-50/30">
                            {h.rd_pct_of_rev != null ? `${h.rd_pct_of_rev.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-sky-600">
                            {f.projected_rd_pct_of_rev != null ? `${f.projected_rd_pct_of_rev.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                      </tr>

                      {/* SG&A Expense */}
                      <tr className="hover:bg-slate-50/40 text-slate-700">
                        <td className="p-2 text-left pl-4">(-) SG&A Expenses</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono text-slate-600 bg-slate-50/30">
                            {h.selling_general_admin != null ? formatLargeNum(h.selling_general_admin, currency) : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-slate-700">
                            {f.projected_sga != null ? formatLargeNum(f.projected_sga, currency) : '-'}
                          </td>
                        ))}
                      </tr>

                      {/* SG&A % of Revenue */}
                      <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                        <td className="p-2 text-left pl-6">└ SG&A % of Revenue</td>
                        {historical3Y.map((h, i) => (
                          <td key={i} className="p-2 font-mono bg-slate-50/30">
                            {h.sga_pct_of_rev != null ? `${h.sga_pct_of_rev.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                        {forecast5Y.map((f, i) => (
                          <td key={i} className="p-2 font-mono text-sky-600">
                            {f.projected_sga_pct_of_rev != null ? `${f.projected_sga_pct_of_rev.toFixed(1)}%` : '-'}
                          </td>
                        ))}
                      </tr>
                    </>
                  )}

                  {/* EBIT */}
                  <tr className="hover:bg-slate-50/40">
                    <td className="p-2 text-left font-semibold text-slate-800">EBIT (Operating Profit)</td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-700 bg-slate-50/30">
                        {formatLargeNum(h.ebit, currency)}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-900 font-medium">
                        {formatLargeNum(f.projected_ebit, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* EBIT Margin % */}
                  <tr className="hover:bg-slate-50/40 text-[11px]">
                    <td className="p-2 text-left text-slate-500 pl-4">
                      └ EBIT Margin (%)
                      {reverseDcf?.is_mid_cycle_normalized && reverseDcf.normalized_mid_cycle_ebit_margin_pct != null && (
                        <span
                          className="ml-1 text-[11px] px-1 py-0.5 rounded bg-amber-100 text-amber-900 font-semibold border border-amber-200"
                          title="โมเดลปรับสมมติฐาน Operating Margin ทยอยลู่เข้าสู่ค่ากึ่งกลางวัฏจักร Mid-Cycle เพื่อป้องกันการประเมินมูลค่าสูงหรือต่ำเกินจริง"
                        >
                          Mid-Cycle ({reverseDcf.normalized_mid_cycle_ebit_margin_pct.toFixed(1)}%)
                        </span>
                      )}
                    </td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                        {h.ebit_margin_pct != null ? `${h.ebit_margin_pct.toFixed(1)}%` : '-'}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-sky-700 font-semibold">
                        {f.projected_ebit_margin_pct != null ? `${f.projected_ebit_margin_pct.toFixed(1)}%` : '-'}
                      </td>
                    ))}
                  </tr>

                  {/* EBITDA Row */}
                  <tr className="hover:bg-slate-50/40 bg-slate-50/20 font-medium">
                    <td className="p-2 text-left text-slate-800">
                      EBITDA (EBIT + D&A)
                    </td>
                    {historical3Y.map((h, i) => {
                      const histEbitda = h.ebit + (h.depreciation || 0)
                      return (
                        <td key={i} className="p-2 font-mono text-slate-800 bg-slate-50/30">
                          {formatLargeNum(histEbitda, currency)}
                        </td>
                      )
                    })}
                    {forecast5Y.map((f, i) => {
                      const projEbitda = f.projected_ebit + f.projected_depreciation
                      return (
                        <td key={i} className="p-2 font-mono text-slate-900 font-semibold">
                          {formatLargeNum(projEbitda, currency)}
                        </td>
                      )
                    })}
                  </tr>

                  {/* EBITDA Margin % */}
                  <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                    <td className="p-2 text-left pl-4">└ EBITDA Margin (%)</td>
                    {historical3Y.map((h, i) => {
                      const histEbitda = h.ebit + (h.depreciation || 0)
                      const margin = h.revenue > 0 ? (histEbitda / h.revenue) * 100 : null
                      return (
                        <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                          {margin != null ? `${margin.toFixed(1)}%` : '-'}
                        </td>
                      )
                    })}
                    {forecast5Y.map((f, i) => {
                      const projEbitda = f.projected_ebit + f.projected_depreciation
                      const margin = f.projected_revenue > 0 ? (projEbitda / f.projected_revenue) * 100 : null
                      return (
                        <td key={i} className="p-2 font-mono text-sky-700 font-semibold">
                          {margin != null ? `${margin.toFixed(1)}%` : '-'}
                        </td>
                      )
                    })}
                  </tr>

                  {/* Taxes */}
                  <tr className="hover:bg-slate-50/40 text-slate-600">
                    <td className="p-2 text-left pl-4">(-) Taxes</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-600">
                        {formatLargeNum(f.projected_ebit - f.projected_nopat, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* NOPAT */}
                  <tr className="hover:bg-slate-50/40 font-semibold text-slate-800 bg-slate-50/20">
                    <td className="p-2 text-left">(=) NOPAT (EBIT × (1 - t))</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-900">
                        {formatLargeNum(f.projected_nopat, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* Net CapEx */}
                  <tr className="hover:bg-slate-50/40 text-slate-600">
                    <td className="p-2 text-left pl-4">(-) Net CapEx (CapEx - D&A)</td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                        {h.capex != null && h.depreciation != null
                          ? formatLargeNum(Math.max(0, h.capex - h.depreciation), currency)
                          : (h.capex != null ? formatLargeNum(h.capex, currency) : '-')}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-600">
                        {formatLargeNum(f.projected_net_capex, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* CapEx / D&A Coverage Ratio & Lifecycle Phase */}
                  <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                    <td className="p-2 text-left pl-6" title="อัตราส่วนการลงทุนเทียบกับค่าเสื่อม: >1.5x ขยายกำลังผลิต, 0.85-1.3x รักษากำลังผลิต, <0.85x ชะลอลงทุน">
                      └ CapEx / D&A Coverage
                    </td>
                    {historical3Y.map((h, i) => {
                      const ratio = h.capex_to_depreciation_ratio ?? (h.capex != null && h.depreciation != null && h.depreciation > 0 ? Number((Math.abs(h.capex) / Math.abs(h.depreciation)).toFixed(2)) : null)
                      return (
                        <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">
                          {ratio != null ? (
                            <span className="flex items-center justify-end gap-1">
                              <span>{ratio.toFixed(2)}x</span>
                              <span
                                className={`text-[11px] px-1 rounded ${
                                  ratio >= 1.5
                                    ? 'bg-sky-50 text-sky-700'
                                    : ratio >= 0.85
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : 'bg-rose-50 text-rose-700 font-bold'
                                }`}
                              >
                                {ratio >= 1.5 ? 'Exp' : ratio >= 0.85 ? 'Maint' : 'Under'}
                              </span>
                            </span>
                          ) : '-'}
                        </td>
                      )
                    })}
                    {forecast5Y.map((f, i) => {
                      const ratio = f.capex_to_depreciation_ratio ?? (f.projected_capex > 0 && f.projected_depreciation > 0 ? Number((f.projected_capex / f.projected_depreciation).toFixed(2)) : null)
                      return (
                        <td key={i} className="p-2 font-mono text-slate-600">
                          {ratio != null ? (
                            <span className="flex items-center justify-end gap-1">
                              <span>{ratio.toFixed(2)}x</span>
                              <span
                                className={`text-[11px] px-1 rounded ${
                                  ratio >= 1.5
                                    ? 'bg-sky-50 text-sky-700'
                                    : ratio >= 0.85
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : 'bg-rose-50 text-rose-700 font-bold'
                                }`}
                              >
                                {ratio >= 1.5 ? 'Exp' : ratio >= 0.85 ? 'Maint' : 'Under'}
                              </span>
                            </span>
                          ) : '-'}
                        </td>
                      )
                    })}
                  </tr>

                  {/* Delta NWC */}
                  <tr className="hover:bg-slate-50/40 text-slate-600">
                    <td className="p-2 text-left pl-4">(-) ΔNWC (Change in Working Capital)</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-600">
                        {formatLargeNum(f.projected_delta_nwc, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* Reinvestment */}
                  <tr className="hover:bg-slate-50/40 text-slate-700">
                    <td className="p-2 text-left pl-4">(=) Total Reinvestment (Net CapEx + ΔNWC)</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-slate-700 font-semibold">
                        {formatLargeNum(f.projected_reinvestment_currency, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* UFCF */}
                  <tr className="hover:bg-slate-50/40 font-bold text-emerald-800 bg-emerald-50/20">
                    <td className="p-2 text-left">(=) Unlevered Free Cash Flow (UFCF)</td>
                    {historical3Y.map((h, i) => (
                      <td key={i} className="p-2 font-mono text-slate-700 bg-slate-50/30">
                        {h.fcf != null ? formatLargeNum(h.fcf, currency) : '-'}
                      </td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-emerald-900 font-extrabold">
                        {formatLargeNum(f.projected_fcf, currency)}
                      </td>
                    ))}
                  </tr>

                  {/* Mid-Year Discount Factor */}
                  <tr className="hover:bg-slate-50/40 text-[11px] text-slate-500">
                    <td className="p-2 text-left pl-4">(×) Mid-Year Discount Factor (t - 0.5)</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-sky-800 font-semibold">
                        {f.discount_factor != null ? f.discount_factor.toFixed(4) : '-'}
                      </td>
                    ))}
                  </tr>

                  {/* PV of FCF */}
                  <tr className="hover:bg-slate-50/40 font-bold text-sky-900 bg-sky-50/30 border-t border-edge/60">
                    <td className="p-2 text-left">(=) PV of Cash Flow ({currency}M)</td>
                    {historical3Y.map((_, i) => (
                      <td key={i} className="p-2 font-mono text-slate-500 bg-slate-50/30">-</td>
                    ))}
                    {forecast5Y.map((f, i) => (
                      <td key={i} className="p-2 font-mono text-sky-950 font-extrabold">
                        {formatLargeNum(f.pv_fcf, currency)}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </>
  )
}
