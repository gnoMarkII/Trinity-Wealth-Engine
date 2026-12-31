import { useState } from 'react'
import ScenarioTargetSpreadBar from './ScenarioTargetSpreadBar'
import { DCFScenariosChart } from './DCFScenariosChart'
import { IllustrativeValueScale } from './explainer/IllustrativeValueScale'
import type {
  DCFResultDTO,
  PiotroskiBreakdownDTO,
  ReverseDCFResultDTO,
  MarginMetricItemDTO,
  DCFScenarioDTO,
  SensitivityCellDTO,
  OperatingSensitivityCellDTO,
  MacroSensitivityCellDTO,
  OperatingSensitivityMatrixDTO,
  MacroSensitivityMatrixDTO,
  SensitivityMatrixDTO,
} from '../../api/types'
import { formatImpliedGrowth } from './impliedGrowth'
import { BankValuePanel } from './workbench/BankValuePanel'
import { DualMethodPanel } from './workbench/DualMethodPanel'
import { EvBridgePanel } from './workbench/EvBridgePanel'
import { FcfScheduleTable } from './workbench/FcfScheduleTable'
import { SensitivityMatrixPanel } from './workbench/SensitivityMatrixPanel'
import { HealthForensicsPanel } from './workbench/HealthForensicsPanel'
import { WaccInspectorModal } from './workbench/WaccInspectorModal'
import {
  formatLargeNum,
  type CapitalQualityProps,
  type SectorKpisProps,
} from './workbench/types'

interface Props {
  reverseDcf?: ReverseDCFResultDTO | null
  dcf?: DCFResultDTO | null
  piotroski?: PiotroskiBreakdownDTO | null
  qualityMetrics?: CapitalQualityProps | null
  gaapOperatingMargin?: MarginMetricItemDTO | null
  marginBeforeSpecialItems?: MarginMetricItemDTO | null
  marginWithoutOneOffGain?: MarginMetricItemDTO | null
  nonGaapOperatingMargin?: MarginMetricItemDTO | null
  providerEbitMargin?: MarginMetricItemDTO | null
  valuationMarginSourceUsed?: string | null
  dcfDiscrepancyWarning?: string | null
  currency?: string
  netShareholderYieldPct?: number | null
  netBuybackYieldPct?: number | null
  dividendYieldPct?: number | null
  sectorKpis?: SectorKpisProps | null
  dataQualityFlags?: string[]
  /** Why there is no target, and which other value to read */
  noValueNote?: string | null
}

export default function ValuationWorkbenchCard({
  reverseDcf,
  dcf,
  piotroski,
  qualityMetrics,
  gaapOperatingMargin,
  marginBeforeSpecialItems,
  marginWithoutOneOffGain,
  nonGaapOperatingMargin,
  providerEbitMargin,
  valuationMarginSourceUsed,
  dcfDiscrepancyWarning,
  currency = '$',
  netShareholderYieldPct,
  netBuybackYieldPct,
  dividendYieldPct,
  sectorKpis,
  dataQualityFlags,
  noValueNote,
}: Props) {
  // Interactive Scenario Selection State (Bear, Base, Bull)
  const [selectedScenarioKey, setSelectedScenarioKey] = useState<'bear' | 'base' | 'bull'>('base')
  const [isWaccModalOpen, setIsWaccModalOpen] = useState(false)
  const [isScheduleOpen, setIsScheduleOpen] = useState(false)
  const [isSensitivityOpen, setIsSensitivityOpen] = useState(false)
  const [sensitivityTab, setSensitivityTab] = useState<'valuation' | 'operating' | 'macro'>('valuation')
  const [selectedCell, setSelectedCell] = useState<{
    type: 'valuation' | 'operating' | 'macro'
    data: SensitivityCellDTO | OperatingSensitivityCellDTO | MacroSensitivityCellDTO
  } | null>(null)

  // If no valuation data at all
  if (!reverseDcf && !dcf && !piotroski) return null

  const dcfScenariosList = dcf?.scenarios
    ? [
        { key: 'bear' as const, label: 'Bear Case', color: 'bg-rose-500', textCol: 'text-rose-700', bgCol: 'bg-rose-50 border-rose-200', data: dcf.scenarios.bear },
        { key: 'base' as const, label: 'Base Case', color: 'bg-sky-500', textCol: 'text-sky-700', bgCol: 'bg-sky-50 border-sky-200', data: dcf.scenarios.base },
        { key: 'bull' as const, label: 'Bull Case', color: 'bg-emerald-500', textCol: 'text-emerald-700', bgCol: 'bg-emerald-50 border-emerald-200', data: dcf.scenarios.bull },
      ].filter((s): s is { key: 'bear' | 'base' | 'bull'; label: string; color: string; textCol: string; bgCol: string; data: DCFScenarioDTO & { target_price: number; upside_pct: number } } => s.data != null && s.data.target_price != null && s.data.upside_pct != null)
    : []

  const scenarios = dcfScenariosList.length > 0
    ? dcfScenariosList
    : (reverseDcf?.target_price_12m != null
        ? [
            {
              key: 'bear' as const,
              label: 'Bear Case',
              color: 'bg-rose-500',
              textCol: 'text-rose-700',
              bgCol: 'bg-rose-50 border-rose-200',
              data: {
                target_price: reverseDcf.consensus_target_low ?? (reverseDcf.target_price_12m * 0.8),
                upside_pct: reverseDcf.current_stock_price
                  ? (((reverseDcf.consensus_target_low ?? (reverseDcf.target_price_12m * 0.8)) - reverseDcf.current_stock_price) / reverseDcf.current_stock_price) * 100
                  : -15.0,
                margin_of_safety_pct: -15.0,
                implied_exit_ebitda_multiple: reverseDcf.implied_exit_ebitda_multiple ? reverseDcf.implied_exit_ebitda_multiple * 0.85 : 10.0,
              },
            },
            {
              key: 'base' as const,
              label: 'Base Case (Perpetuity DCF)',
              color: 'bg-sky-500',
              textCol: 'text-sky-700',
              bgCol: 'bg-sky-50 border-sky-200',
              data: {
                target_price: reverseDcf.target_price_12m,
                upside_pct: reverseDcf.upside_12m_pct ?? (reverseDcf.current_stock_price ? ((reverseDcf.target_price_12m - reverseDcf.current_stock_price) / reverseDcf.current_stock_price) * 100 : 0),
                margin_of_safety_pct: reverseDcf.current_margin_of_safety_pct ?? reverseDcf.margin_of_safety_pct ?? 15.0,
                implied_exit_ebitda_multiple: reverseDcf.implied_exit_ebitda_multiple ?? 12.5,
              },
            },
            {
              key: 'bull' as const,
              label: 'Bull Case (Exit Multiple)',
              color: 'bg-emerald-500',
              textCol: 'text-emerald-700',
              bgCol: 'bg-emerald-50 border-emerald-200',
              data: {
                target_price: reverseDcf.target_price_exit_multiple_12m ?? reverseDcf.consensus_target_high ?? (reverseDcf.target_price_12m * 1.3),
                upside_pct: reverseDcf.current_stock_price
                  ? (((reverseDcf.target_price_exit_multiple_12m ?? reverseDcf.consensus_target_high ?? (reverseDcf.target_price_12m * 1.3)) - reverseDcf.current_stock_price) / reverseDcf.current_stock_price) * 100
                  : 45.0,
                margin_of_safety_pct: 35.0,
                implied_exit_ebitda_multiple: reverseDcf.exit_multiple_used ?? 20.0,
              },
            },
          ]
        : [])

  const activeScenarioItem = scenarios.find(s => s.key === selectedScenarioKey)
  const activeScenarioData = activeScenarioItem?.data

  const targetPrice = selectedScenarioKey === 'base' || !activeScenarioData
    ? reverseDcf?.target_price_12m
    : activeScenarioData.target_price

  const upside = selectedScenarioKey === 'base' || !activeScenarioData
    ? reverseDcf?.upside_12m_pct
    : activeScenarioData.upside_pct

  const verdict = (reverseDcf?.valuation_verdict && reverseDcf.valuation_verdict !== 'unavailable')
    ? reverseDcf.valuation_verdict
    : (reverseDcf?.status === 'unavailable' || !reverseDcf ? 'unavailable' : (upside != null ? (upside > 15 ? 'undervalued' : upside < -15 ? 'overvalued' : 'fairly_valued') : 'unavailable'))

  const maxScenarioPrice = scenarios.length > 0 ? Math.max(...scenarios.map(s => s.data.target_price), 1) : 100

  const ebitLabel = reverseDcf?.ebit_margin_source_tier === 'filing_authoritative' ? 'GAAP Operating Margin' : 'Reported EBIT Margin'
  const ebitMeta = reverseDcf?.ebit_margin_fiscal_period
    ? `${reverseDcf.ebit_margin_fiscal_period}${reverseDcf.ebit_margin_period_type ? `, ${reverseDcf.ebit_margin_period_type}` : ''}`
    : ''

  // A model that is switched off says why in a banner of its own
  const isSwitchedOff = reverseDcf?.is_actionable === false || dcf?.is_actionable === false
  const invalidationReasons = dcf?.invalidation_reasons || (reverseDcf?.actionability_reason ? [reverseDcf.actionability_reason] : [])

  const sanityAudit = reverseDcf?.valuation_sanity_audit || dcf?.valuation_sanity_audit
  const isMidYear = reverseDcf?.discounting_convention === 'mid_year' || dcf?.discounting_convention === 'mid_year'

  // Sensitivity Suite Integration (Valuation, Operating, Macro Shock)
  const matrixSet = reverseDcf?.sensitivity_matrices
  const valuationMatrix: SensitivityMatrixDTO | null =
    matrixSet?.valuation || reverseDcf?.sensitivity_matrix || dcf?.sensitivity_matrix || null
  const operatingMatrix: OperatingSensitivityMatrixDTO | null = matrixSet?.operating || null
  const macroMatrix: MacroSensitivityMatrixDTO | null = matrixSet?.macro || null
  const sensitivitySummary = reverseDcf?.sensitivity_summary || dcf?.sensitivity_summary
  const hasAnySensitivity = Boolean(valuationMatrix || operatingMatrix || macroMatrix)

  // 3Y Historical Actuals & 5Y Forecast Projections (Dynamic Multi-Scenario Flexing)
  const historical3Y = reverseDcf?.historical_financials_3y || []
  const forecast5Y = (
    reverseDcf?.explicit_forecast_5y_scenarios?.[selectedScenarioKey] ||
    reverseDcf?.explicit_forecast_5y ||
    []
  )
  const hasScheduleData = historical3Y.length > 0 || forecast5Y.length > 0
  const hasOpexBreakdown = forecast5Y.some(f => f.projected_rd != null || f.projected_sga != null || f.projected_gross_profit != null) || historical3Y.some(h => h.research_and_development != null || h.gross_profit != null)

  const latestCapexRatio =
    forecast5Y[forecast5Y.length - 1]?.capex_to_depreciation_ratio ??
    historical3Y[historical3Y.length - 1]?.capex_to_depreciation_ratio
  const latestLifecyclePhase =
    forecast5Y[forecast5Y.length - 1]?.reinvestment_lifecycle_phase ??
    historical3Y[historical3Y.length - 1]?.reinvestment_lifecycle_phase

  return (
    <div className="flow-panel rounded-2xl border border-edge/80 p-6 shadow-sm transition-all animate-card-in space-y-6">
      {/* Card Header: Title & Valuation Verdict Badge */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-edge/60 pb-4">
        <div>
          <div className="text-[11px] font-bold uppercase tracking-wider text-sky-700/80">
            Valuation & Quality Workbench
          </div>
          <h3 className="text-lg font-bold text-slate-900 flex items-center gap-2 mt-0.5">
            <span>🎯 5Y Reverse DCF & Expectations</span>
          </h3>
        </div>

        <div className="flex items-center gap-3">
          {/* Wall Street Consensus Target */}
          {reverseDcf?.consensus_target_price != null && (
            <div className="text-right border-r border-edge/60 pr-3 hidden sm:block">
              <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">Wall Street Consensus</div>
              <div className="flex items-center gap-1 font-bold text-sky-700 text-base sm:text-lg font-mono justify-end">
                <span>{currency}{reverseDcf.consensus_target_price.toFixed(2)}</span>
                {reverseDcf.analyst_count != null && (
                  <span className="text-[11px] text-slate-500 font-normal font-sans">({reverseDcf.analyst_count} analysts)</span>
                )}
              </div>
            </div>
          )}

          {/* Margin of Safety (MoS) Buy Target */}
          {reverseDcf?.mos_entry_price_today != null && (
            <div className="text-right border-r border-edge/60 pr-3 hidden sm:block">
              <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">ราคาต่ำกว่าเกณฑ์ MoS 15%</div>
              <div className="flex items-center gap-1.5 justify-end">
                <span className="font-mono text-slate-900 text-base sm:text-lg font-bold">{currency}{reverseDcf.mos_entry_price_today.toFixed(2)}</span>
                <span
                  className={`text-[11px] px-1.5 py-0.5 rounded font-bold border ${
                    reverseDcf.is_in_buy_zone
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : 'bg-amber-50 text-amber-700 border-amber-200'
                  }`}
                >
                  {reverseDcf.is_in_buy_zone ? '🟢 ต่ำกว่าเกณฑ์ MoS' : `-${reverseDcf.required_pullback_pct?.toFixed(0)}%`}
                </span>
              </div>
            </div>
          )}

          {/* Base = reverse-DCF 12M target; Bear/Bull = generic-DCF value today */}
          <div className="text-right">
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              {selectedScenarioKey === 'base'
                ? 'Reverse DCF 12M Target'
                : `DCF Fair Value Today (${selectedScenarioKey.toUpperCase()})`}
            </div>
            {targetPrice != null ? (
              <div className="flex items-center gap-2 justify-end">
                <span className="font-mono font-black text-xl sm:text-2xl text-slate-900 tracking-tight">
                  {currency}{targetPrice.toFixed(2)}
                </span>
                {upside != null && (
                  <span
                    className={`text-xs px-2 py-0.5 rounded-full font-bold border ${
                      upside >= 0
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-rose-50 text-rose-700 border-rose-200'
                    }`}
                  >
                    {upside >= 0 ? '+' : ''}{upside.toFixed(1)}%
                  </span>
                )}
              </div>
            ) : (
              <div className="font-bold text-slate-500 text-base justify-end">
                <span>Unavailable</span>
              </div>
            )}
          </div>

          <div className="flex flex-col items-end">
            <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-0.5">Reverse DCF Verdict (12M)</span>
            <span
              title="Reverse DCF 12M Valuation Verdict"
              className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border ${
                verdict === 'undervalued'
                  ? 'bg-emerald-50 text-emerald-700 border-emerald-200 shadow-sm'
                  : verdict === 'overvalued'
                  ? 'bg-rose-50 text-rose-700 border-rose-200 shadow-sm'
                  : verdict === 'fairly_valued'
                  ? 'bg-sky-50 text-sky-700 border-sky-200 shadow-sm'
                  : 'bg-slate-100 text-slate-600 border-slate-200 shadow-sm'
              }`}
            >
              {verdict.replace('_', ' ')}
            </span>

            {/* Reliability Tier & Mid-Year Badges */}
            {(isMidYear || (sanityAudit?.model_reliability_tier && sanityAudit.model_reliability_tier !== 'unavailable') || latestCapexRatio != null || reverseDcf?.company_archetype != null) && (
              <div className="flex flex-wrap items-center gap-1.5 mt-1 justify-end">
                {reverseDcf?.company_archetype && (
                  <span
                    title={
                      reverseDcf.archetype_rationale ||
                      `Company Archetype: ${reverseDcf.company_archetype}${
                        reverseDcf.is_mid_cycle_normalized
                          ? ` (Mid-Cycle Margin: ${reverseDcf.normalized_mid_cycle_ebit_margin_pct?.toFixed(1)}%)`
                          : ''
                      }`
                    }
                    className={`px-2 py-0.5 rounded text-[11px] font-bold border flex items-center gap-1 ${
                      reverseDcf.company_archetype === 'high_growth_tech'
                        ? 'bg-blue-50 text-blue-700 border-blue-200'
                        : reverseDcf.company_archetype === 'cyclical'
                        ? reverseDcf.is_mid_cycle_normalized
                          ? 'bg-amber-100 text-amber-900 border-amber-300 font-extrabold'
                          : 'bg-amber-50 text-amber-800 border-amber-200'
                        : reverseDcf.company_archetype === 'mature_cash_cow'
                        ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        : reverseDcf.company_archetype === 'turnaround'
                        ? 'bg-rose-50 text-rose-800 border-rose-200'
                        : 'bg-slate-100 text-slate-700 border-slate-200'
                    }`}
                  >
                    <span>
                      {reverseDcf.company_archetype === 'high_growth_tech' && '🚀 High-Growth Tech'}
                      {reverseDcf.company_archetype === 'cyclical' && (
                        reverseDcf.is_mid_cycle_normalized
                          ? `🔄 Cyclical (Mid-Cycle: ${reverseDcf.normalized_mid_cycle_ebit_margin_pct?.toFixed(1)}%)`
                          : '🔄 Cyclical'
                      )}
                      {reverseDcf.company_archetype === 'mature_cash_cow' && '🐄 Mature Cash Cow'}
                      {reverseDcf.company_archetype === 'turnaround' && '🛠️ Turnaround'}
                      {reverseDcf.company_archetype === 'general' && '🏢 Balanced Corporate'}
                    </span>
                  </span>
                )}
                {isMidYear && (
                  <span
                    title="Mid-Year Discounting Convention (t - 0.5): Reflects cash inflows occurring evenly throughout the year, removing ~3-5% downward bias."
                    className="px-2 py-0.5 rounded text-[11px] font-bold bg-sky-50 text-sky-700 border border-sky-200"
                  >
                    ⏱️ Mid-Year Convention
                  </span>
                )}
                {sanityAudit?.model_reliability_tier && sanityAudit.model_reliability_tier !== 'unavailable' && (
                  <span
                    title={`Reliability Score: ${sanityAudit.reliability_score ?? 'N/A'}/100. Terminal Value accounts for ${sanityAudit.terminal_value_pct_of_ev ?? 'N/A'}% of EV.`}
                    className={`px-2 py-0.5 rounded text-[11px] font-bold border flex items-center gap-1 ${
                      sanityAudit.model_reliability_tier === 'high'
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : sanityAudit.model_reliability_tier === 'moderate'
                        ? 'bg-amber-50 text-amber-700 border-amber-200'
                        : 'bg-rose-50 text-rose-700 border-rose-200'
                    }`}
                  >
                    <span>
                      {sanityAudit.model_reliability_tier === 'high'
                        ? '🟢 High Model Reliability'
                        : sanityAudit.model_reliability_tier === 'moderate'
                        ? '🟡 Moderate Quality'
                        : '🔴 Terminal Dependent (>85%)'}
                    </span>
                    {sanityAudit.terminal_value_pct_of_ev != null && (
                      <span className="font-normal opacity-80">(TV {sanityAudit.terminal_value_pct_of_ev}%)</span>
                    )}
                  </span>
                )}
                {sanityAudit?.implied_exit_ebitda_multiple != null && (
                  <span
                    title={`Implied Exit EV/EBITDA Multiple: ${sanityAudit.implied_exit_ebitda_multiple}x Year 5 EBITDA. Standard range: 8x-18x.`}
                    className={`px-2 py-0.5 rounded text-[11px] font-bold border flex items-center gap-1 ${
                      sanityAudit.implied_exit_ebitda_multiple > 25
                        ? 'bg-rose-50 text-rose-700 border-rose-200'
                        : sanityAudit.implied_exit_ebitda_multiple > 18
                        ? 'bg-amber-50 text-amber-700 border-amber-200'
                        : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    }`}
                  >
                    <span>📊 Exit: {sanityAudit.implied_exit_ebitda_multiple.toFixed(1)}x EBITDA</span>
                  </span>
                )}
                {latestCapexRatio != null && (
                  <span
                    title={`CapEx / D&A Ratio: ${latestCapexRatio.toFixed(2)}x. Reinvestment Phase: ${latestLifecyclePhase || 'N/A'}`}
                    className={`px-2 py-0.5 rounded text-[11px] font-bold border flex items-center gap-1 ${
                      latestCapexRatio >= 1.5
                        ? 'bg-sky-50 text-sky-700 border-sky-200'
                        : latestCapexRatio >= 0.85
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-rose-50 text-rose-700 border-rose-200'
                    }`}
                  >
                    <span>
                      🏗️ CapEx/D&A: {latestCapexRatio.toFixed(2)}x (
                      {latestCapexRatio >= 1.5 ? 'Expansion' : latestCapexRatio >= 0.85 ? 'Sustainable' : 'Underinvestment'}
                      )
                    </span>
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {noValueNote && !isSwitchedOff && (
        <p className="rounded-xl border border-edge/70 bg-surface/70 p-3.5 text-sm text-slate-700">
          <strong className="font-semibold text-slate-900">ทำไมไม่มีเป้าหมายราคา:</strong> {noValueNote}
        </p>
      )}
      {!isSwitchedOff && <BankValuePanel reverseDcf={reverseDcf} currency={currency} />}

      {/* Beginner Illustrative Value Scale (100-Baht Model) */}
      {reverseDcf?.current_stock_price != null && (reverseDcf.intrinsic_value_today != null || targetPrice != null) && (
        <IllustrativeValueScale
          currentPrice={reverseDcf.current_stock_price}
          intrinsicValue={reverseDcf.intrinsic_value_today ?? targetPrice!}
          currencySymbol={currency}
        />
      )}

      {/* Scenario Target Spread Bar (Bear vs Base vs Bull) */}
      {scenarios.length > 0 && (
        <ScenarioTargetSpreadBar
          scenarios={scenarios}
          selectedScenarioKey={selectedScenarioKey}
          onSelectScenario={setSelectedScenarioKey}
          currentPrice={reverseDcf?.current_stock_price}
          currency={currency}
        />
      )}

      <DualMethodPanel
        reverseDcf={reverseDcf}
        targetPrice={targetPrice}
        currency={currency}
      />

      <EvBridgePanel
        reverseDcf={reverseDcf}
        dcf={dcf}
        sanityAudit={sanityAudit}
        dcfDiscrepancyWarning={dcfDiscrepancyWarning}
        invalidationReasons={invalidationReasons}
        gaapOperatingMargin={gaapOperatingMargin}
        marginBeforeSpecialItems={marginBeforeSpecialItems}
        marginWithoutOneOffGain={marginWithoutOneOffGain}
        nonGaapOperatingMargin={nonGaapOperatingMargin}
        providerEbitMargin={providerEbitMargin}
        valuationMarginSourceUsed={valuationMarginSourceUsed}
        currency={currency}
      />

      {/* Main 2-Pane Workbench: Expectation Gap & Scenarios Visualizer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Pane: Expectation Gap & Reverse DCF Forensics (7 Cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider flex items-center gap-1.5">
            <span>📉 Market Expectation Gap Analysis</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            {/* Market Implied Growth */}
            <div className="rounded-xl border border-edge/60 bg-surface/70 p-4 transition-all hover:bg-surface hover:border-sky-300/80">
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500 font-medium block">Market Implied 5Y Growth</span>
                {reverseDcf?.base_revenue != null && (
                  <span
                    className="text-[11px] px-1.5 py-0.5 rounded bg-sky-50 font-semibold text-sky-700 border border-sky-200"
                    title={`Base Revenue: ${formatLargeNum(reverseDcf.base_revenue, currency)} (${reverseDcf.base_revenue_period_type ? reverseDcf.base_revenue_period_type.toUpperCase() : 'TTM'})`}
                  >
                    Base: {formatLargeNum(reverseDcf.base_revenue, currency)} ({reverseDcf.base_revenue_period_type ? reverseDcf.base_revenue_period_type.toUpperCase() : 'TTM'})
                  </span>
                )}
              </div>
              <div className="flex items-baseline gap-1 mt-1">
                <span className="text-2xl font-bold text-slate-900">
                  {formatImpliedGrowth(reverseDcf?.market_implied_growth_pct, reverseDcf?.solver_status)}
                </span>
                <span className="text-xs text-slate-500">CAGR</span>
              </div>
              <p className="text-[11px] text-slate-500 mt-1.5 leading-tight">
                อัตราเติบโตกระแสเงินสดแฝงที่ราคาตลาดปัจจุบัน Price-in ไว้
              </p>
            </div>

            {/* Market Implied Operating Margin with Reported Baseline */}
            <div className="rounded-xl border border-edge/60 bg-surface/70 p-4 transition-all hover:bg-surface hover:border-sky-300/80">
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500 font-medium block">Market Implied EBIT Margin</span>
                {reverseDcf?.reported_ebit_margin_pct != null && (
                  <span
                    className="text-[11px] px-1.5 py-0.5 rounded bg-slate-100 font-semibold text-slate-600 border border-slate-200"
                    title={`${ebitLabel}: ${reverseDcf.reported_ebit_margin_pct}% (${ebitMeta})`}
                  >
                    Base: {reverseDcf.reported_ebit_margin_pct.toFixed(1)}%
                  </span>
                )}
              </div>
              <div className="flex items-baseline gap-1 mt-1">
                <span className="text-2xl font-bold text-slate-900">
                  {reverseDcf?.market_implied_margin_pct != null
                    ? `${reverseDcf.market_implied_margin_pct.toFixed(1)}%`
                    : (reverseDcf?.reported_ebit_margin_pct != null ? `${reverseDcf.reported_ebit_margin_pct.toFixed(1)}%` : 'N/A')}
                </span>
                <span className="text-xs text-slate-500">
                  {reverseDcf?.market_implied_margin_pct != null ? 'Margin' : 'Base Margin'}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 mt-1.5 leading-tight">
                {ebitMeta ? `${ebitLabel} ${reverseDcf?.reported_ebit_margin_pct?.toFixed(1)}% (${ebitMeta})` : 'อัตรากำไรจากการดำเนินงานที่ตลาดคาดหวัง'}
              </p>
            </div>
          </div>

          {/* Intrinsic & Enterprise Value Breakdown */}
          {reverseDcf && (
            <div className="rounded-xl border border-edge/50 bg-surface-strong/40 p-3.5 space-y-2 text-xs">
              <div className="flex justify-between text-slate-600 border-b border-edge/30 pb-1.5">
                <span>มูลค่าพื้นฐาน ณ วันนี้ (Gordon Growth):</span>
                <span className="font-semibold text-slate-900">
                  {reverseDcf.intrinsic_value_today != null ? `${currency}${reverseDcf.intrinsic_value_today.toFixed(2)}` : 'N/A'}
                  {reverseDcf.target_price_12m != null && (
                    <span className="text-slate-500 font-normal ml-1">
                      (12M: {currency}{reverseDcf.target_price_12m.toFixed(2)})
                    </span>
                  )}
                </span>
              </div>
              {reverseDcf.intrinsic_value_at_peak_margin != null && (
                <div className="flex justify-between gap-3 text-slate-600 border-b border-edge/30 pb-1.5">
                  <span>ถ้าอัตรากำไรคงอยู่ที่จุดสูงสุดตลอดไป (ไม่ได้ใช้ตัดสิน):</span>
                  <span className="text-slate-500">{currency}{reverseDcf.intrinsic_value_at_peak_margin.toFixed(2)}</span>
                </div>
              )}
              {reverseDcf.intrinsic_value_exit_multiple != null && (
                <div className="flex justify-between text-slate-600 border-b border-edge/30 pb-1.5">
                  <span>มูลค่าพื้นฐาน ณ วันนี้ ({reverseDcf.exit_multiple_used || 25}x Exit Multiple):</span>
                  <span className="font-semibold text-sky-800">
                    {currency}{reverseDcf.intrinsic_value_exit_multiple.toFixed(2)}
                    {reverseDcf.target_price_exit_multiple_12m != null && (
                      <span className="text-slate-500 font-normal ml-1">
                        (12M: {currency}{reverseDcf.target_price_exit_multiple_12m.toFixed(2)})
                      </span>
                    )}
                  </span>
                </div>
              )}
              {(() => {
                const altModel = reverseDcf.alternative_valuation_model
                const altVal = reverseDcf.alternative_intrinsic_value
                const altUpside = reverseDcf.alternative_upside_12m_pct
                if (!altModel && altVal == null) return null

                const modelLabel = altModel === 'justified_pbv'
                  ? 'Justified P/BV (Financials)'
                  : altModel === 'ddm_yield_spread'
                  ? 'DDM Yield Spread (REIT)'
                  : (altModel || 'Alternative Sector Valuation')

                return (
                  <div className="flex justify-between text-slate-600 border-b border-edge/30 pb-1.5">
                    <span>{modelLabel}:</span>
                    <span className="font-semibold text-emerald-800">
                      {currency}{altVal != null ? altVal.toFixed(2) : 'N/A'}
                      {altUpside != null && (
                        <span className="text-emerald-700 font-bold ml-1">
                          ({altUpside >= 0 ? '+' : ''}{altUpside.toFixed(1)}%)
                        </span>
                      )}
                    </span>
                  </div>
                )
              })()}
              <div className="flex justify-between text-slate-600 border-b border-edge/30 pb-1.5">
                <span>Enterprise Value / Equity Value:</span>
                <span className="font-semibold text-slate-900">
                  {formatLargeNum(reverseDcf.enterprise_value, currency)} / {formatLargeNum(reverseDcf.equity_value, currency)}
                </span>
              </div>
              <div className="flex justify-between text-slate-600 border-b border-edge/30 pb-1.5">
                <span>{(reverseDcf.net_cash_debt ?? 0) >= 0 ? 'เงินสดสุทธิ (Net Cash):' : 'หนี้สุทธิ (Net Debt):'}</span>
                <span className={`font-semibold ${(reverseDcf.net_cash_debt ?? 0) >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {reverseDcf.net_cash_debt != null && reverseDcf.net_cash_debt >= 0 ? '+' : ''}
                  {formatLargeNum(reverseDcf.net_cash_debt != null ? Math.abs(reverseDcf.net_cash_debt) : null, currency)}
                </span>
              </div>
              <div className="flex justify-between text-slate-600">
                <span>PV of 5Y FCF / Terminal Value PV:</span>
                <span className="font-semibold text-slate-900">
                  {formatLargeNum(reverseDcf.sum_pv_5y_fcf, currency)} / {formatLargeNum(reverseDcf.terminal_value_pv, currency)}
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Right Pane: DCF Scenarios Visualizer (5 Cols) & Interactive Toggle */}
        <div className="lg:col-span-5 space-y-4">
          <div className="flex items-center justify-between text-xs font-semibold text-slate-500 uppercase tracking-wider">
            <span title="Generic 5Y FCF Growth Baseline Model">📊 DCF Scenarios Visualizer</span>
            <div className="flex items-center gap-1.5">
              {dcf?.wacc_pct != null && (
                <button
                  type="button"
                  onClick={() => setIsWaccModalOpen(true)}
                  className="text-sky-700 hover:text-sky-900 font-bold lowercase hover:underline cursor-pointer flex items-center gap-1"
                  title="คลิกเพื่อดูการแจกแจงส่วนประกอบ WACC (CAPM Decomposition)"
                >
                  <span>wacc {dcf.wacc_pct}%</span>
                  <span className="text-[11px]">ℹ️</span>
                </button>
              )}
            </div>
          </div>

          {/* Interactive Case Selector (Bear / Base / Bull Toggle) */}
          {scenarios.length > 0 && (
            <div className="flex items-center rounded-lg bg-slate-100 p-1 border border-edge/60 text-xs">
              <button
                type="button"
                onClick={() => setSelectedScenarioKey('bear')}
                className={`flex-1 py-1 px-2 rounded-md font-semibold transition-all ${
                  selectedScenarioKey === 'bear'
                    ? 'bg-white text-rose-700 shadow-sm border border-rose-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Bear
              </button>
              <button
                type="button"
                onClick={() => setSelectedScenarioKey('base')}
                className={`flex-1 py-1 px-2 rounded-md font-semibold transition-all ${
                  selectedScenarioKey === 'base'
                    ? 'bg-white text-sky-700 shadow-sm border border-sky-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Base
              </button>
              <button
                type="button"
                onClick={() => setSelectedScenarioKey('bull')}
                className={`flex-1 py-1 px-2 rounded-md font-semibold transition-all ${
                  selectedScenarioKey === 'bull'
                    ? 'bg-white text-emerald-700 shadow-sm border border-emerald-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Bull
              </button>
            </div>
          )}

          {scenarios.length > 0 ? (
            <div className="space-y-3 rounded-xl border border-edge/60 bg-surface/70 p-4">
              {scenarios.map(sc => {
                const pct = Math.min(100, Math.max(12, (sc.data.target_price / maxScenarioPrice) * 100))
                const isSelected = selectedScenarioKey === sc.key
                return (
                  <div
                    key={sc.key}
                    role="button"
                    tabIndex={0}
                    aria-label={`Select ${sc.label} scenario`}
                    aria-pressed={isSelected}
                    onClick={() => setSelectedScenarioKey(sc.key as 'bear' | 'base' | 'bull')}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        setSelectedScenarioKey(sc.key as 'bear' | 'base' | 'bull')
                      }
                    }}
                    className={`space-y-1 p-2 rounded-lg cursor-pointer transition-all ${
                      isSelected ? 'bg-sky-50/60 ring-1 ring-sky-300' : 'hover:bg-slate-50/60'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className={`font-medium ${isSelected ? 'text-slate-900 font-bold' : 'text-slate-700'}`}>
                        {sc.label}
                        {isSelected && <span className="ml-1 text-[11px] text-sky-700">(Active)</span>}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span className="font-bold text-slate-900">{currency}{typeof sc.data.target_price === 'number' ? sc.data.target_price.toFixed(2) : sc.data.target_price}</span>
                        <span className={`px-1.5 py-0.5 rounded text-[11px] font-bold border ${sc.bgCol} ${sc.textCol}`}>
                          {sc.data.upside_pct >= 0 ? '+' : ''}{typeof sc.data.upside_pct === 'number' ? sc.data.upside_pct.toFixed(1) : sc.data.upside_pct}%
                        </span>
                      </div>
                    </div>
                    <div className="w-full bg-slate-200/80 rounded-full h-2 overflow-hidden">
                      <div
                        className={`h-2 rounded-full ${sc.color} transition-all duration-500`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-edge p-5 text-center text-xs text-slate-500">
              ไม่มีข้อมูล Scenario Model
            </div>
          )}

          {dcf && (
            <div className="rounded-xl border border-edge/60 bg-surface/50 px-4 py-2">
              <DCFScenariosChart dcf={dcf} currencySymbol={currency} dataQualityFlags={dataQualityFlags} />
            </div>
          )}
        </div>
      </div>

      <FcfScheduleTable
        hasScheduleData={hasScheduleData}
        isScheduleOpen={isScheduleOpen}
        setIsScheduleOpen={setIsScheduleOpen}
        selectedScenarioKey={selectedScenarioKey}
        reverseDcf={reverseDcf}
        historical3Y={historical3Y}
        forecast5Y={forecast5Y}
        hasOpexBreakdown={hasOpexBreakdown}
        currency={currency}
      />

      <SensitivityMatrixPanel
        hasAnySensitivity={hasAnySensitivity}
        isSensitivityOpen={isSensitivityOpen}
        setIsSensitivityOpen={setIsSensitivityOpen}
        sensitivityTab={sensitivityTab}
        setSensitivityTab={setSensitivityTab}
        selectedCell={selectedCell}
        setSelectedCell={setSelectedCell}
        valuationMatrix={valuationMatrix}
        operatingMatrix={operatingMatrix}
        macroMatrix={macroMatrix}
        sensitivitySummary={sensitivitySummary}
        currency={currency}
      />

      <HealthForensicsPanel
        piotroski={piotroski}
        qualityMetrics={qualityMetrics}
        dividendYieldPct={dividendYieldPct}
        netBuybackYieldPct={netBuybackYieldPct}
        netShareholderYieldPct={netShareholderYieldPct}
        sectorKpis={sectorKpis}
      />

      <WaccInspectorModal
        isOpen={isWaccModalOpen}
        onClose={() => setIsWaccModalOpen(false)}
        dcf={dcf}
        reverseDcf={reverseDcf}
      />
    </div>
  )
}
