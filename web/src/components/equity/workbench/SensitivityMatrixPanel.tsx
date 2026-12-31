import type {
  MacroSensitivityCellDTO,
  MacroSensitivityMatrixDTO,
  OperatingSensitivityCellDTO,
  OperatingSensitivityMatrixDTO,
  SensitivityCellDTO,
  SensitivityMatrixDTO,
  SensitivitySummaryDTO,
} from '../../../api/types'

interface SensitivityMatrixPanelProps {
  hasAnySensitivity: boolean
  isSensitivityOpen: boolean
  setIsSensitivityOpen: (open: boolean) => void
  sensitivityTab: 'valuation' | 'operating' | 'macro'
  setSensitivityTab: (tab: 'valuation' | 'operating' | 'macro') => void
  selectedCell: {
    type: 'valuation' | 'operating' | 'macro'
    data: SensitivityCellDTO | OperatingSensitivityCellDTO | MacroSensitivityCellDTO
  } | null
  setSelectedCell: (
    cell: {
      type: 'valuation' | 'operating' | 'macro'
      data: SensitivityCellDTO | OperatingSensitivityCellDTO | MacroSensitivityCellDTO
    } | null
  ) => void
  valuationMatrix: SensitivityMatrixDTO | null
  operatingMatrix: OperatingSensitivityMatrixDTO | null
  macroMatrix: MacroSensitivityMatrixDTO | null
  sensitivitySummary?: SensitivitySummaryDTO | null
  currency: string
}

export function SensitivityMatrixPanel({
  hasAnySensitivity,
  isSensitivityOpen,
  setIsSensitivityOpen,
  sensitivityTab,
  setSensitivityTab,
  selectedCell,
  setSelectedCell,
  valuationMatrix,
  operatingMatrix,
  macroMatrix,
  sensitivitySummary,
  currency,
}: SensitivityMatrixPanelProps) {
  return (
    <>
      {/* 4. 📐 3-Dimensional Sensitivity Matrix Switcher (75 Cells Total) */}
      {hasAnySensitivity && (
        <div className="rounded-xl border border-edge/70 bg-surface/60 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-base">📐</span>
              <div>
                <span className="text-xs font-bold uppercase tracking-wider text-slate-800 block">
                  5×5 Valuation Sensitivity Matrix (3D Suite)
                </span>
                <span className="text-[11px] text-slate-500">
                  ทดสอบความทนทานต่อ Valuation (WACC vs g), Operating (Growth vs Margin), และ Macro Shock (Beta vs 10Y Yield) — 💡 ตัวช่วยดูว่าถ้าเศรษฐกิจเปลี่ยน มูลค่าหุ้นจะไปอยู่ตรงไหน
                </span>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setIsSensitivityOpen(!isSensitivityOpen)}
              className="text-xs font-semibold px-2.5 py-1 rounded-lg border border-edge/80 bg-white hover:bg-slate-50 text-sky-700 transition-all flex items-center gap-1 shadow-sm"
            >
              <span>{isSensitivityOpen ? 'ย่อตาราง' : 'แสดงตาราง Sensitivity (5×5)'}</span>
              <span className="text-[11px]">{isSensitivityOpen ? '▲' : '▼'}</span>
            </button>
          </div>

          {isSensitivityOpen && (
            <div className="space-y-3 pt-1 animate-fade-in">
              {/* 3 Sensitivity Dimension Tabs */}
              <div className="flex items-center gap-2 border-b border-edge/60 pb-2 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setSensitivityTab('valuation')
                    setSelectedCell(null)
                  }}
                  className={`px-3 py-1.5 rounded-lg font-bold transition-all ${
                    sensitivityTab === 'valuation'
                      ? 'bg-sky-600 text-white shadow-sm'
                      : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  1. Valuation (WACC vs g)
                </button>
                {operatingMatrix && (
                  <button
                    type="button"
                    onClick={() => {
                      setSensitivityTab('operating')
                      setSelectedCell(null)
                    }}
                    className={`px-3 py-1.5 rounded-lg font-bold transition-all ${
                      sensitivityTab === 'operating'
                        ? 'bg-sky-600 text-white shadow-sm'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    2. Operating (Growth vs Margin)
                  </button>
                )}
                {macroMatrix && (
                  <button
                    type="button"
                    onClick={() => {
                      setSensitivityTab('macro')
                      setSelectedCell(null)
                    }}
                    className={`px-3 py-1.5 rounded-lg font-bold transition-all ${
                      sensitivityTab === 'macro'
                        ? 'bg-sky-600 text-white shadow-sm'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    3. Macro Shock (Beta vs 10Y Yield)
                  </button>
                )}
              </div>

              {/* Tab 1: Valuation Sensitivity (WACC vs Terminal g) */}
              {sensitivityTab === 'valuation' && valuationMatrix && valuationMatrix.grid && valuationMatrix.grid.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-center border-collapse text-xs">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-[11px] text-slate-500 font-sans border-b border-edge/60 bg-slate-50/50">
                          WACC \ g
                        </th>
                        {(valuationMatrix.terminal_growth_values ?? []).map((g, idx) => (
                          <th
                            key={idx}
                            className="p-1.5 text-[11px] font-bold text-slate-700 border-b border-edge/60 bg-slate-50/50 font-mono"
                          >
                            {g.toFixed(1)}%
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {valuationMatrix.grid.map((row, rIdx) => {
                        const rowWacc = valuationMatrix.wacc_values?.[rIdx]
                        return (
                          <tr key={rIdx} className="border-b border-edge/30">
                            <td className="p-1.5 text-[11px] font-bold text-slate-700 bg-slate-50/50 text-right pr-2 font-mono">
                              {rowWacc != null ? `${rowWacc.toFixed(1)}%` : `Row ${rIdx}`}
                            </td>
                            {row.map((cell, cIdx) => {
                              const isSelected = selectedCell?.type === 'valuation' && selectedCell.data === cell
                              const bgClass =
                                cell.verdict === 'undervalued'
                                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                  : cell.verdict === 'overvalued'
                                  ? 'bg-rose-50 text-rose-800 border-rose-200'
                                  : cell.verdict === 'unavailable'
                                  ? 'bg-slate-100 text-slate-500 border-slate-200'
                                  : 'bg-sky-50 text-sky-800 border-sky-200'

                              return (
                                <td
                                  key={cIdx}
                                  onClick={() => setSelectedCell({ type: 'valuation', data: cell })}
                                  className={`p-1.5 cursor-pointer transition-all border ${bgClass} ${
                                    cell.is_base ? 'ring-2 ring-blue-500 bg-[#BDD7EE]/40 font-extrabold z-10' : ''
                                  } ${isSelected ? 'ring-2 ring-sky-500 scale-105' : 'hover:opacity-80'}`}
                                  title={`WACC: ${cell.wacc_pct}%, g: ${cell.terminal_growth_pct}% -> Target: ${currency}${cell.target_price} (${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct}%)${cell.is_base ? ' [Base Case Anchor]' : ''}`}
                                >
                                  <div className="text-[11px] font-bold leading-tight font-mono">
                                    {cell.target_price > 0 ? `${currency}${cell.target_price.toFixed(1)}` : 'N/A'}
                                  </div>
                                  <div className="text-[11px] opacity-75 leading-none mt-0.5 font-mono">
                                    {cell.target_price > 0 ? `${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct.toFixed(0)}%` : '-'}
                                  </div>
                                  {cell.is_base && (
                                    <div className="text-[11px] uppercase tracking-wider text-blue-700 font-sans font-bold mt-0.5">
                                      Base
                                    </div>
                                  )}
                                </td>
                              )
                            })}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Tab 2: Operating Sensitivity (Growth vs Margin) */}
              {sensitivityTab === 'operating' && operatingMatrix && operatingMatrix.grid && operatingMatrix.grid.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-center border-collapse text-xs">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-[11px] text-slate-500 font-sans border-b border-edge/60 bg-slate-50/50">
                          Growth \ Margin
                        </th>
                        {(operatingMatrix.margin_values ?? []).map((m, idx) => (
                          <th
                            key={idx}
                            className="p-1.5 text-[11px] font-bold text-slate-700 border-b border-edge/60 bg-slate-50/50 font-mono"
                          >
                            {m.toFixed(1)}%
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {operatingMatrix.grid.map((row, rIdx) => {
                        const rowGrowth = operatingMatrix.growth_values?.[rIdx]
                        return (
                          <tr key={rIdx} className="border-b border-edge/30">
                            <td className="p-1.5 text-[11px] font-bold text-slate-700 bg-slate-50/50 text-right pr-2 font-mono">
                              {rowGrowth != null ? `${rowGrowth.toFixed(1)}%` : `Row ${rIdx}`}
                            </td>
                            {row.map((cell, cIdx) => {
                              const isSelected = selectedCell?.type === 'operating' && selectedCell.data === cell
                              const bgClass =
                                cell.verdict === 'undervalued'
                                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                  : cell.verdict === 'overvalued'
                                  ? 'bg-rose-50 text-rose-800 border-rose-200'
                                  : cell.verdict === 'unavailable'
                                  ? 'bg-slate-100 text-slate-500 border-slate-200'
                                  : 'bg-sky-50 text-sky-800 border-sky-200'

                              return (
                                <td
                                  key={cIdx}
                                  onClick={() => setSelectedCell({ type: 'operating', data: cell })}
                                  className={`p-1.5 cursor-pointer transition-all border ${bgClass} ${
                                    cell.is_base ? 'ring-2 ring-blue-500 bg-[#BDD7EE]/40 font-extrabold z-10' : ''
                                  } ${isSelected ? 'ring-2 ring-sky-500 scale-105' : 'hover:opacity-80'}`}
                                  title={`Growth: ${cell.revenue_growth_pct}%, Margin: ${cell.ebit_margin_pct}% -> Target: ${currency}${cell.target_price} (${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct}%)${cell.is_base ? ' [Base Case Anchor]' : ''}`}
                                >
                                  <div className="text-[11px] font-bold leading-tight font-mono">
                                    {cell.target_price > 0 ? `${currency}${cell.target_price.toFixed(1)}` : 'N/A'}
                                  </div>
                                  <div className="text-[11px] opacity-75 leading-none mt-0.5 font-mono">
                                    {cell.target_price > 0 ? `${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct.toFixed(0)}%` : '-'}
                                  </div>
                                  {cell.is_base && (
                                    <div className="text-[11px] uppercase tracking-wider text-blue-700 font-sans font-bold mt-0.5">
                                      Base
                                    </div>
                                  )}
                                </td>
                              )
                            })}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Tab 3: Macro Shock Sensitivity (Beta vs 10Y Yield) */}
              {sensitivityTab === 'macro' && macroMatrix && macroMatrix.grid && macroMatrix.grid.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-center border-collapse text-xs">
                    <thead>
                      <tr>
                        <th className="p-1.5 text-[11px] text-slate-500 font-sans border-b border-edge/60 bg-slate-50/50">
                          Beta \ 10Y Yield
                        </th>
                        {(macroMatrix.yield_values ?? []).map((y, idx) => (
                          <th
                            key={idx}
                            className="p-1.5 text-[11px] font-bold text-slate-700 border-b border-edge/60 bg-slate-50/50 font-mono"
                          >
                            {y.toFixed(2)}%
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {macroMatrix.grid.map((row, rIdx) => {
                        const rowBeta = macroMatrix.beta_values?.[rIdx]
                        return (
                          <tr key={rIdx} className="border-b border-edge/30">
                            <td className="p-1.5 text-[11px] font-bold text-slate-700 bg-slate-50/50 text-right pr-2 font-mono">
                              {rowBeta != null ? `${rowBeta.toFixed(2)}β` : `Row ${rIdx}`}
                            </td>
                            {row.map((cell, cIdx) => {
                              const isSelected = selectedCell?.type === 'macro' && selectedCell.data === cell
                              const bgClass =
                                cell.verdict === 'undervalued'
                                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                                  : cell.verdict === 'overvalued'
                                  ? 'bg-rose-50 text-rose-800 border-rose-200'
                                  : cell.verdict === 'unavailable'
                                  ? 'bg-slate-100 text-slate-500 border-slate-200'
                                  : 'bg-sky-50 text-sky-800 border-sky-200'

                              return (
                                <td
                                  key={cIdx}
                                  onClick={() => setSelectedCell({ type: 'macro', data: cell })}
                                  className={`p-1.5 cursor-pointer transition-all border ${bgClass} ${
                                    cell.is_base ? 'ring-2 ring-blue-500 bg-[#BDD7EE]/40 font-extrabold z-10' : ''
                                  } ${isSelected ? 'ring-2 ring-sky-500 scale-105' : 'hover:opacity-80'}`}
                                  title={`Beta: ${cell.beta}, 10Y Yield: ${cell.risk_free_rate_pct}% (Eff. WACC: ${cell.effective_wacc_pct}%) -> Target: ${currency}${cell.target_price} (${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct}%)${cell.is_base ? ' [Base Case Anchor]' : ''}`}
                                >
                                  <div className="text-[11px] font-bold leading-tight font-mono">
                                    {cell.target_price > 0 ? `${currency}${cell.target_price.toFixed(1)}` : 'N/A'}
                                  </div>
                                  <div className="text-[11px] opacity-75 leading-none mt-0.5 font-mono">
                                    {cell.target_price > 0 ? `${cell.upside_pct >= 0 ? '+' : ''}${cell.upside_pct.toFixed(0)}%` : '-'}
                                  </div>
                                  {cell.is_base && (
                                    <div className="text-[11px] uppercase tracking-wider text-blue-700 font-sans font-bold mt-0.5">
                                      Base
                                    </div>
                                  )}
                                </td>
                              )
                            })}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Inspector for Clicked Cell */}
              {selectedCell && (
                <div className="p-2.5 rounded-lg border border-sky-200 bg-sky-50/70 text-xs flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-sky-950">🔍 Selected Scenario:</span>
                    {selectedCell.type === 'valuation' && (
                      <span className="text-slate-700">
                        WACC: <strong>{(selectedCell.data as SensitivityCellDTO).wacc_pct.toFixed(1)}%</strong> |
                        Terminal g: <strong>{(selectedCell.data as SensitivityCellDTO).terminal_growth_pct.toFixed(1)}%</strong>
                      </span>
                    )}
                    {selectedCell.type === 'operating' && (
                      <span className="text-slate-700">
                        Revenue Growth: <strong>{(selectedCell.data as OperatingSensitivityCellDTO).revenue_growth_pct.toFixed(1)}%</strong> |
                        EBIT Margin: <strong>{(selectedCell.data as OperatingSensitivityCellDTO).ebit_margin_pct.toFixed(1)}%</strong>
                      </span>
                    )}
                    {selectedCell.type === 'macro' && (
                      <span className="text-slate-700">
                        Beta: <strong>{(selectedCell.data as MacroSensitivityCellDTO).beta.toFixed(2)}</strong> |
                        10Y Yield: <strong>{(selectedCell.data as MacroSensitivityCellDTO).risk_free_rate_pct.toFixed(2)}%</strong>
                        (Effective WACC: <strong>{(selectedCell.data as MacroSensitivityCellDTO).effective_wacc_pct.toFixed(2)}%</strong>)
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 font-mono">
                    <span className="font-bold text-slate-900">
                      Target Price: {currency}{selectedCell.data.target_price.toFixed(2)}
                    </span>
                    <span className={`px-2 py-0.5 rounded-full font-bold text-[11px] ${
                      selectedCell.data.upside_pct >= 0 ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
                    }`}>
                      {selectedCell.data.upside_pct >= 0 ? '+' : ''}{selectedCell.data.upside_pct.toFixed(1)}%
                    </span>
                  </div>
                </div>
              )}

              {/* Sensitivity Summary Footer */}
              {sensitivitySummary && (
                <div className="flex flex-wrap items-center justify-between gap-2 p-2 rounded-lg bg-slate-100/70 text-[11px] text-slate-600 font-sans">
                  <div className="flex items-center gap-3">
                    <span>
                      ช่วงราคาประเมิน: <strong>{currency}{sensitivitySummary.min_target_price.toFixed(1)}</strong> ถึง <strong>{currency}{sensitivitySummary.max_target_price.toFixed(1)}</strong>
                    </span>
                    <span className="text-slate-500">|</span>
                    <span>
                      Upside Spread: <strong>{sensitivitySummary.min_upside_pct.toFixed(0)}%</strong> ถึง <strong>{sensitivitySummary.max_upside_pct.toFixed(0)}%</strong>
                    </span>
                  </div>
                  {sensitivitySummary.wacc_spread_pct?.length === 2 && sensitivitySummary.growth_spread_pct?.length === 2 && (
                    <div className="text-slate-500 text-[11px]">
                      WACC: {sensitivitySummary.wacc_spread_pct[0]}% - {sensitivitySummary.wacc_spread_pct[1]}% | g: {sensitivitySummary.growth_spread_pct[0]}% - {sensitivitySummary.growth_spread_pct[1]}%
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </>
  )
}
