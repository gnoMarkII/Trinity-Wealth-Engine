import { useEffect, useState } from 'react'
import type {
  PvdPlanConstraintsDTO,
  PvdRecommendationResponseDTO,
  PvdSelectableFundDTO,
} from '../../../api/types'
import { TopLoadingRibbon } from '../../ui/FlowSkeleton'
import { formatBaht } from './pvdLabels'
import { PvdNotebookLMExport } from './PvdNotebookLMExport'

interface Props {
  portfolioId?: string
  constraints: PvdPlanConstraintsDTO
  funds: PvdSelectableFundDTO[]
  recommendation: PvdRecommendationResponseDTO | null
  viewMode?: 'quant' | 'ai'
  hasAiResult?: boolean
  isAiStale?: boolean
  quantBaselineWeights?: Record<string, number> | null
  loading: boolean
  aiLoading: boolean
  controlsDisabled?: boolean
  onUpdateConstraints: (next: PvdPlanConstraintsDTO) => Promise<void>
  onRunAiAssisted: (forceRefresh: boolean) => Promise<void>
  onChangeViewMode?: (mode: 'quant' | 'ai') => void
  onSimulateWhatIf: (customWeightsPct: Record<string, number>) => Promise<void>
  onResetWhatIf: () => Promise<void>
  onCopySuccess: (msg: string) => void
  onNotify?: (message: string, type: 'info' | 'success' | 'error') => void
  onInspectFund?: (fundCode: string) => void
}

const STRATEGY_OPTIONS = [
  {
    key: 'macro_tilted',
    label: 'Macro-Tilted',
    tagline: 'ปรับตามภาวะเศรษฐกิจ (Tactical Macro)',
    description:
      'ยึดแกนหลักเป็นฐาน แล้วปรับเอียงสัดส่วนตามภาวะเศรษฐกิจ (Macro Regime), กลุ่มอุตสาหกรรมนำตลาด และภูมิภาคเด่น ภายใต้กรอบ Core–Satellite',
  },
  {
    key: 'strategic_core',
    label: 'Strategic',
    tagline: 'ยึดสัดส่วนระยะยาว (Buy & Hold)',
    description:
      'ยึดเป้าระยะยาวจาก Investor Axis ตรงๆ โดยไม่เอียงตามรอบเศรษฐกิจ เน้นกอง Core โลกเป็นแกนหลัก คุมค่าธรรมเนียมและลดการสับเปลี่ยน',
  },
  {
    key: 'risk_parity',
    label: 'Risk-Parity',
    tagline: 'กระจายความเสี่ยงสมดุล (ERC Risk-Balanced)',
    description:
      'ลดสัดส่วนหุ้นลงและเพิ่มตราสารหนี้/ทองคำ พร้อมเกลี่ยน้ำหนักกองหุ้นด้วยหลัก Equal Risk Contribution (ERC) เพื่อคุมความผันผวนพอร์ตให้ต่ำลง',
  },
] as const

const ACTION_BADGES: Record<string, { label: string; cls: string }> = {
  SWITCH_OUT_EXCLUDED: { label: 'SWITCH OUT (0%)', cls: 'bg-rose-50 text-rose-700 border-rose-200' },
  EXCLUDED: { label: 'ไม่รวม (0%)', cls: 'bg-slate-100 text-slate-500 border-slate-200' },
  NEW_ADD: { label: 'เพิ่มกองใหม่', cls: 'bg-sky-50 text-sky-700 border-sky-200' },
  INCREASE: { label: 'เพิ่มสัดส่วน', cls: 'bg-emerald-50 text-emerald-700 border-emerald-200' },
  REDUCE: { label: 'ลดสัดส่วน', cls: 'bg-amber-50 text-amber-800 border-amber-200' },
  LOCKED: { label: 'ล็อกสัดส่วน', cls: 'bg-amber-50 text-amber-800 border-amber-200' },
  KEEP: { label: 'คงเดิม', cls: 'bg-slate-50 text-slate-600 border-slate-200' },
}

export default function PvdAllocationAdvisorPanel({
  portfolioId = 'default',
  constraints,
  funds,
  recommendation,
  viewMode = 'quant',
  hasAiResult = false,
  isAiStale = false,
  quantBaselineWeights = null,
  loading,
  aiLoading,
  controlsDisabled = false,
  onUpdateConstraints,
  onRunAiAssisted,
  onChangeViewMode,
  onSimulateWhatIf,
  onResetWhatIf,
  onCopySuccess,
  onNotify,
  onInspectFund,
}: Props) {
  const [showPlanRules, setShowPlanRules] = useState(false)
  const [showAllStrategies, setShowAllStrategies] = useState(false)
  const [showZeroWeightRows, setShowZeroWeightRows] = useState(false)
  const [showWhatIf, setShowWhatIf] = useState(false)
  const [activeSubTab, setActiveSubTab] = useState<'allocation' | 'lookthrough' | 'ai'>('allocation')
  const [draftWeights, setDraftWeights] = useState<Record<string, number> | null>(null)

  useEffect(() => {
    setDraftWeights(null)
  }, [recommendation?.state_hash, recommendation?.mode])

  const scope = constraints.default_scope ?? 'total_wealth'
  const strategy = constraints.default_strategy ?? 'macro_tilted'
  const activeStrategyInfo =
    STRATEGY_OPTIONS.find((item) => item.key === strategy) ?? STRATEGY_OPTIONS[0]
  const stepSize = constraints.step_size_pct ?? 1

  const recommendations = recommendation?.recommendations ?? []
  const displayWeights: Record<string, number> =
    draftWeights ?? recommendation?.existing_weights_pct ?? {}
  const weightSum = Object.values(displayWeights).reduce((s, v) => s + v, 0)
  const effectiveQuantWeights =
    quantBaselineWeights ?? recommendation?.quant_baseline_weights_pct ?? null
  const isAiView = recommendation?.mode === 'ai_assisted'
  const effectiveViewMode: 'quant' | 'ai' = isAiView ? 'ai' : viewMode

  const sortedPrimary = recommendations
    .filter(
      (r) =>
        (displayWeights[r.fund_code] ?? r.recommended_weight_pct) > 0 ||
        r.recommended_weight_pct > 0 ||
        (isAiView && (effectiveQuantWeights?.[r.fund_code] ?? 0) > 0) ||
        r.current_weight_pct > 0 ||
        r.selection_mode === 'lock' ||
        r.selection_mode === 'exclude' ||
        Boolean(r.ai_signal?.rationale) ||
        Boolean(draftWeights),
    )
    .slice()
    .sort(
      (a, b) =>
        (displayWeights[b.fund_code] ?? b.recommended_weight_pct) -
          (displayWeights[a.fund_code] ?? a.recommended_weight_pct) ||
        b.current_weight_pct - a.current_weight_pct ||
        a.fund_code.localeCompare(b.fund_code, 'en'),
    )
  const primaryCodeSet = new Set(sortedPrimary.map((r) => r.fund_code))
  const zeroWeightRecommendations = recommendations.filter((r) => !primaryCodeSet.has(r.fund_code))
  const visibleRecommendations = showZeroWeightRows
    ? [...sortedPrimary, ...zeroWeightRecommendations]
    : sortedPrimary
  const isWhatIfExpanded = showWhatIf || Boolean(draftWeights)

  const handleToggleExternalPortfolio = (extId: string, currentlyIncluded: boolean) => {
    const defaultIncludedIds = (recommendation?.available_external_portfolios ?? [])
      .filter((p) => p.included)
      .map((p) => p.portfolio_id)
    const currentSet = new Set(
      constraints.included_portfolio_ids === null || constraints.included_portfolio_ids === undefined
        ? defaultIncludedIds
        : constraints.included_portfolio_ids,
    )
    if (currentlyIncluded) {
      currentSet.delete(extId)
    } else {
      currentSet.add(extId)
    }
    void onUpdateConstraints({ ...constraints, included_portfolio_ids: Array.from(currentSet) })
  }

  const handleSliderChange = (code: string, rawVal: number) => {
    const snapped = Math.round(rawVal / stepSize) * stepSize
    const next: Record<string, number> = { ...displayWeights, [code]: snapped }
    const editableCodes = funds
      .filter((f) => (f.selection_mode ?? 'include') !== 'exclude' && f.fund_code !== code)
      .map((f) => f.fund_code)

    if (editableCodes.length === 0) {
      next[code] = 100
      setDraftWeights(next)
      return
    }

    const remaining = Math.max(0, 100 - snapped)
    const targetUnits = Math.round(remaining / stepSize)
    const rawOthers = editableCodes.map((c) => Math.max(0, next[c] ?? 0))
    const rawSum = rawOthers.reduce((s, v) => s + v, 0)

    const exactUnits = editableCodes.map((_, idx) =>
      rawSum > 0 ? ((rawOthers[idx] ?? 0) / rawSum) * targetUnits : targetUnits / editableCodes.length,
    )
    const floored = exactUnits.map((u) => Math.floor(u))
    const deficit = targetUnits - floored.reduce((s, v) => s + v, 0)
    const rankedIdx = editableCodes
      .map((_, idx) => idx)
      .sort((a, b) => (exactUnits[b] ?? 0) - (floored[b] ?? 0) - ((exactUnits[a] ?? 0) - (floored[a] ?? 0)))
    for (let i = 0; i < deficit; i += 1) {
      const pick = rankedIdx[i % rankedIdx.length]
      if (pick !== undefined) {
        floored[pick] = (floored[pick] ?? 0) + 1
      }
    }
    editableCodes.forEach((c, idx) => {
      next[c] = (floored[idx] ?? 0) * stepSize
    })
    funds
      .filter((f) => f.selection_mode === 'exclude')
      .forEach((f) => {
        next[f.fund_code] = 0
      })

    setDraftWeights(next)
  }

  const handleCopyPlan = () => {
    const lines = recommendations
      .filter((r) => (displayWeights[r.fund_code] ?? r.recommended_weight_pct) > 0)
      .sort(
        (a, b) =>
          (displayWeights[b.fund_code] ?? b.recommended_weight_pct) -
          (displayWeights[a.fund_code] ?? a.recommended_weight_pct),
      )
      .map(
        (r) =>
          `${r.fund_code} (${r.display_name}): ${displayWeights[r.fund_code] ?? r.recommended_weight_pct}%`,
      )
    const text = `แผนสัดส่วน PVD แนะนำ (รวม ${Math.round(weightSum)}%)\n${lines.join('\n')}`
    if (typeof navigator !== 'undefined' && navigator.clipboard) {
      void navigator.clipboard.writeText(text).catch(() => {})
    }
    onCopySuccess('คัดลอกสัดส่วนพร้อมกรอกเว็บธนาคารแล้ว')
  }

  const readiness = recommendation?.data_readiness
  const beforeExp = recommendation?.before_exposure
  const afterExp = recommendation?.after_exposure
  const beforeSectors = beforeExp?.sector_weights_pct ?? {}
  const afterSectors = afterExp?.sector_weights_pct ?? {}
  const beforeStocks = beforeExp?.top_stock_weights_pct ?? {}
  const afterStocks = afterExp?.top_stock_weights_pct ?? {}
  const allSectors = Array.from(new Set([...Object.keys(beforeSectors), ...Object.keys(afterSectors)]))
    .sort((a, b) => (afterSectors[b] ?? 0) - (afterSectors[a] ?? 0))
    .slice(0, 8)

  const topStocks = Object.entries(afterStocks)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)

  const aiSignalsList = Object.values(recommendation?.ai_signals ?? {})
  const isBusy = loading || aiLoading
  const isRecalculating = isBusy && recommendation !== null

  return (
    <div className="space-y-4 min-w-0">
      {/* Primary Control Bar (Progressive Disclosure) */}
      <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
        {/* Data Readiness Chips */}
        {readiness && (
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="font-semibold text-slate-500">ข้อมูลที่เชื่อม:</span>
            <span
              className={`rounded-md border px-2 py-0.5 ${
                readiness.has_investor_axis
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  : 'border-slate-200 bg-slate-50 text-slate-500'
              }`}
            >
              {readiness.has_investor_axis ? '✓' : '·'} Investor Axis
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 ${
                readiness.has_macro_strategy
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  : 'border-slate-200 bg-slate-50 text-slate-500'
              }`}
            >
              {readiness.has_macro_strategy ? '✓' : '·'} Macro
              {readiness.macro_regime ? ` (${readiness.macro_regime})` : ''}
            </span>
            <span className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-700">
              Look-Through {readiness.funds_with_look_through_count} กอง · NAV {readiness.funds_with_nav_history_count} กอง
            </span>
            {recommendation?.mode === 'ai_assisted' && (
              <span className="rounded-md border border-violet-200 bg-violet-50 px-2 py-0.5 font-semibold text-violet-800">
                AI Intel: Sidecars {readiness.equity_sidecars_matched_count} · Theses {readiness.theses_matched_count}
              </span>
            )}
          </div>
        )}

        {/* Everyday Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div className="flex flex-wrap items-center gap-2">
            {/* Scope Toggle */}
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-0.5 text-xs">
              <button
                type="button"
                disabled={controlsDisabled}
                onClick={() => void onUpdateConstraints({ ...constraints, default_scope: 'total_wealth' })}
                aria-pressed={scope === 'total_wealth'}
                className={`rounded-lg px-3 py-1.5 font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed ${
                  scope === 'total_wealth' ? 'bg-sky-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Total-Wealth
              </button>
              <button
                type="button"
                disabled={controlsDisabled}
                onClick={() => void onUpdateConstraints({ ...constraints, default_scope: 'standalone' })}
                aria-pressed={scope === 'standalone'}
                className={`rounded-lg px-3 py-1.5 font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed ${
                  scope === 'standalone' ? 'bg-sky-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Standalone PVD
              </button>
            </div>

            {/* Strategy Segmented */}
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-0.5 text-xs">
              {STRATEGY_OPTIONS.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  disabled={controlsDisabled}
                  title={`${item.label} — ${item.description}`}
                  onClick={() => void onUpdateConstraints({ ...constraints, default_strategy: item.key })}
                  aria-pressed={strategy === item.key}
                  className={`rounded-lg px-2.5 py-1.5 font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed ${
                    strategy === item.key ? 'bg-slate-900 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <PvdNotebookLMExport
              portfolioId={portfolioId}
              disabled={!recommendation?.is_valid}
              onNotify={onNotify}
            />
            <button
              type="button"
              onClick={() => setShowPlanRules((v) => !v)}
              aria-expanded={showPlanRules}
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
            >
              {showPlanRules ? 'ซ่อนตั้งค่าแผน' : 'ตั้งค่าแผน (Plan Rules)'}
            </button>
            <button
              type="button"
              onClick={() => void onRunAiAssisted(recommendation?.mode === 'ai_assisted')}
              disabled={aiLoading || loading || !recommendation?.is_valid}
              className="rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-3.5 py-1.5 text-xs font-bold text-white shadow-sm hover:opacity-95 disabled:opacity-50"
            >
              {aiLoading
                ? 'กำลังให้ AI วิเคราะห์ข้อมูลในระบบ...'
                : recommendation?.mode === 'ai_assisted'
                  ? 'อัปเดตผล AI ใหม่'
                  : 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน'}
            </button>
          </div>
        </div>

        {/* Active Strategy Explanation Bar */}
        <div className="rounded-xl border border-slate-100 bg-slate-50/75 px-3 py-2 text-xs text-slate-700">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-0.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="rounded-md bg-slate-900 px-1.5 py-0.5 text-[11px] font-semibold text-white">
                  {activeStrategyInfo.label}
                </span>
                <span className="font-semibold text-slate-900">{activeStrategyInfo.tagline}</span>
              </div>
              <p className="text-slate-600 leading-relaxed">{activeStrategyInfo.description}</p>
            </div>
            <button
              type="button"
              onClick={() => setShowAllStrategies((v) => !v)}
              aria-expanded={showAllStrategies}
              className="shrink-0 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            >
              {showAllStrategies ? 'ซ่อนคำอธิบาย' : 'เปรียบเทียบ 3 โหมด'}
            </button>
          </div>

          {showAllStrategies && (
            <div className="mt-2.5 grid grid-cols-1 gap-2 border-t border-slate-200/80 pt-2.5 sm:grid-cols-3">
              {STRATEGY_OPTIONS.map((item) => {
                const isActive = strategy === item.key
                return (
                  <div
                    key={item.key}
                    className={`rounded-lg border p-2.5 transition ${
                      isActive
                        ? 'border-slate-900 bg-white shadow-xs'
                        : 'border-slate-200 bg-white/70 text-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-bold text-slate-900">{item.label}</span>
                      {isActive && (
                        <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                          ใช้อยู่
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 text-[11px] font-semibold text-sky-700">{item.tagline}</div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{item.description}</p>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        {/* Selectable External Portfolios Checklist (when Total-Wealth) */}
        {scope === 'total_wealth' && (recommendation?.available_external_portfolios?.length ?? 0) > 0 && (
          <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2 text-xs">
            <span className="font-semibold text-slate-500">พอร์ตที่นับรวม:</span>
            {recommendation?.available_external_portfolios?.map((ext) => (
              <label
                key={ext.portfolio_id}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1"
              >
                <input
                  type="checkbox"
                  checked={ext.included}
                  disabled={controlsDisabled}
                  onChange={() => handleToggleExternalPortfolio(ext.portfolio_id, Boolean(ext.included))}
                  className="accent-sky-600 disabled:opacity-50"
                />
                <span className="font-medium text-slate-800">{ext.name}</span>
                <span className="font-mono text-[11px] text-slate-500">{formatBaht(ext.nav_thb)}</span>
              </label>
            ))}
          </div>
        )}

        {/* Secondary Plan Rules Drawer (Progressive Disclosure) */}
        {showPlanRules && (
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 border-t border-slate-100 pt-3 text-xs">
            <label className="space-y-1">
              <span className="text-slate-500">ระดับความเสี่ยง</span>
              <select
                value={constraints.risk_profile ?? 'axis'}
                disabled={controlsDisabled}
                onChange={(e) =>
                  void onUpdateConstraints({
                    ...constraints,
                    risk_profile: e.target.value as PvdPlanConstraintsDTO['risk_profile'],
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50"
              >
                <option value="axis">ตาม Investor Axis</option>
                <option value="conservative">Conservative (35/55/10)</option>
                <option value="balanced">Balanced (55/35/10)</option>
                <option value="growth">Growth (75/15/10)</option>
                <option value="aggressive">Aggressive (88/4/8)</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-500">Step Size</span>
              <select
                value={String(constraints.step_size_pct ?? 1)}
                disabled={controlsDisabled}
                onChange={(e) =>
                  void onUpdateConstraints({ ...constraints, step_size_pct: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50"
              >
                <option value="1">ทีละ 1%</option>
                <option value="5">ทีละ 5%</option>
                <option value="10">ทีละ 10%</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-500">ขั้นต่ำต่อกองที่ถือ</span>
              <select
                value={String(constraints.min_active_weight_pct ?? 5)}
                disabled={controlsDisabled}
                onChange={(e) =>
                  void onUpdateConstraints({ ...constraints, min_active_weight_pct: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50"
              >
                <option value="0">ไม่จำกัด</option>
                <option value="5">5%</option>
                <option value="10">10%</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-500">จำนวนกองสูงสุด</span>
              <select
                value={constraints.max_active_funds ? String(constraints.max_active_funds) : 'all'}
                disabled={controlsDisabled}
                onChange={(e) =>
                  void onUpdateConstraints({
                    ...constraints,
                    max_active_funds: e.target.value === 'all' ? null : Number(e.target.value),
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs disabled:opacity-50"
              >
                <option value="all">ไม่จำกัด</option>
                <option value="4">4 กอง</option>
                <option value="5">5 กอง</option>
                <option value="6">6 กอง</option>
              </select>
            </label>

            <label className="space-y-1">
              <span className="text-slate-500">เงินสมทบต่อเดือน (฿)</span>
              <input
                type="number"
                min={0}
                step={500}
                disabled={controlsDisabled}
                defaultValue={constraints.monthly_contribution_thb ?? 0}
                onBlur={(e) =>
                  void onUpdateConstraints({
                    ...constraints,
                    monthly_contribution_thb: Math.max(0, Number(e.target.value) || 0),
                  })
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs disabled:opacity-50"
              />
            </label>

            <label className="flex items-center gap-2 pt-5 cursor-pointer">
              <input
                type="checkbox"
                checked={constraints.use_macro_tilt ?? true}
                disabled={controlsDisabled}
                onChange={(e) =>
                  void onUpdateConstraints({ ...constraints, use_macro_tilt: e.target.checked })
                }
                className="accent-sky-600 disabled:opacity-50"
              />
              <span className="font-medium text-slate-700">ใช้ Macro Tilt</span>
            </label>
          </div>
        )}
      </section>

      {/* Errors / Warnings */}
      {(recommendation?.blocking_errors?.length ?? 0) > 0 && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800 space-y-1">
          {recommendation?.blocking_errors?.map((err) => (
            <div key={err}>⚠️ {err}</div>
          ))}
        </div>
      )}
      {(recommendation?.warnings?.length ?? 0) > 0 && (
        <div role="status" className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 space-y-1">
          {recommendation?.warnings?.map((warn) => (
            <div key={warn}>ℹ️ {warn}</div>
          ))}
        </div>
      )}

      {/* KPI Row */}
      {recommendation?.is_valid && (
        <div
          aria-busy={isRecalculating}
          className={`grid grid-cols-2 sm:grid-cols-4 gap-2.5 transition-opacity duration-200 ${
            isRecalculating ? 'opacity-55 animate-pulse' : ''
          }`}
        >
          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">Active Share / Drift</div>
            <div className="mt-0.5 font-mono text-base font-extrabold tabular-nums text-slate-900">
              {recommendation.active_share_pct.toFixed(1)}%
            </div>
            <div
              className={`mt-1 text-[11px] font-semibold ${
                recommendation.switch_recommended ? 'text-sky-700' : 'text-emerald-700'
              }`}
            >
              {recommendation.switch_recommended ? 'คุ้มสับเปลี่ยนเงินเดิม' : 'ปรับเฉพาะเงินส่งใหม่'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">ความผันผวน PVD (ปี)</div>
            <div className="mt-0.5 font-mono text-base font-extrabold tabular-nums text-slate-900">
              {afterExp?.pvd_volatility_pct.toFixed(1)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              เดิม {beforeExp?.pvd_volatility_pct.toFixed(1)}%
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">
              {scope === 'total_wealth' ? 'สินทรัพย์รวมทุกพอร์ต (หุ้น/หนี้/ทอง)' : 'สินทรัพย์เฉพาะ PVD (หุ้น/หนี้/ทอง)'}
            </div>
            <div className="mt-0.5 font-mono text-sm font-extrabold tabular-nums text-slate-900">
              {Math.round(afterExp?.equity_pct ?? 0)} / {Math.round(afterExp?.fixed_income_pct ?? 0)} /{' '}
              {Math.round(afterExp?.gold_pct ?? 0)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              ฐาน {formatBaht(afterExp?.total_evaluated_nav_thb ?? 0)} · {(afterExp?.effective_funds_count ?? 0).toFixed(1)} effective
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            <div className="text-[11px] font-semibold text-slate-500">ผลรวมสัดส่วน</div>
            <div className="mt-0.5 font-mono text-base font-extrabold tabular-nums text-emerald-700">
              {Math.round(weightSum)}%
            </div>
            <div
              className={`mt-1 text-[11px] font-semibold ${
                recommendation.mode === 'ai_assisted' ? 'text-violet-700' : 'text-slate-500'
              }`}
            >
              โหมด:{' '}
              {recommendation.mode === 'ai_assisted'
                ? 'AI-Assisted'
                : recommendation.mode === 'what_if'
                  ? 'What-If'
                  : 'Quant'}
            </div>
          </div>
        </div>
      )}

      {/* Main Output Card */}
      <section
        className={`relative overflow-hidden rounded-2xl border bg-white p-4 shadow-sm space-y-4 ${
          isAiView ? 'border-violet-200 ring-1 ring-violet-100' : 'border-slate-200'
        }`}
      >
        {isRecalculating && (
          <div className="-mx-4 -mt-4">
            <TopLoadingRibbon />
          </div>
        )}

        {/* Prominent Quant vs AI Comparison Switcher Bar */}
        {recommendation?.is_valid && onChangeViewMode && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50/80 px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-slate-600">มุมมองผลลัพธ์:</span>
              <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5">
                <button
                  type="button"
                  disabled={isRecalculating}
                  aria-pressed={effectiveViewMode === 'quant'}
                  onClick={() => onChangeViewMode('quant')}
                  className={`cursor-pointer rounded-md px-3 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                    effectiveViewMode === 'quant'
                      ? 'bg-sky-600 text-white shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  จัดสรรปกติ (Quant)
                </button>
                <button
                  type="button"
                  disabled={isRecalculating || aiLoading}
                  aria-pressed={effectiveViewMode === 'ai'}
                  onClick={() => onChangeViewMode('ai')}
                  className={`cursor-pointer inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold transition disabled:opacity-50 ${
                    effectiveViewMode === 'ai'
                      ? 'bg-violet-600 text-white shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <span>จัดสรรด้วย AI</span>
                  {hasAiResult && (
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                        effectiveViewMode === 'ai'
                          ? 'bg-white/20 text-white'
                          : 'bg-violet-100 text-violet-800'
                      }`}
                    >
                      บันทึกไว้แล้ว
                    </span>
                  )}
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                  effectiveViewMode === 'ai'
                    ? 'border-violet-200 bg-violet-50 text-violet-800'
                    : 'border-sky-200 bg-sky-50 text-sky-800'
                }`}
              >
                {effectiveViewMode === 'ai'
                  ? 'กำลังแสดง: จัดสรรด้วย AI (±5% Overlay)'
                  : 'กำลังแสดง: จัดสรรปกติ (Quant)'}
              </span>
              {isAiStale && effectiveViewMode === 'ai' && (
                <div className="flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] text-amber-800">
                  <span>เงื่อนไขแผนเปลี่ยนจากตอนรัน AI ล่าสุด</span>
                  <button
                    type="button"
                    disabled={aiLoading}
                    onClick={() => void onRunAiAssisted(true)}
                    className="cursor-pointer font-bold underline hover:text-amber-950"
                  >
                    อัปเดตผล AI ใหม่
                  </button>
                </div>
              )}
            </div>
          </div>
        )}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
          <div className="flex items-center gap-1 overflow-x-auto whitespace-nowrap text-xs">
            <button
              type="button"
              onClick={() => setActiveSubTab('allocation')}
              className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                activeSubTab === 'allocation' ? 'bg-sky-600 text-white' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              ตารางสัดส่วน &amp; What-If
            </button>
            <button
              type="button"
              onClick={() => setActiveSubTab('lookthrough')}
              className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                activeSubTab === 'lookthrough' ? 'bg-sky-600 text-white' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              Look-Through &amp; Overlap
            </button>
            <button
              type="button"
              onClick={() => setActiveSubTab('ai')}
              className={`rounded-lg px-3 py-1.5 font-semibold transition ${
                activeSubTab === 'ai' ? 'bg-sky-600 text-white' : 'text-slate-600 hover:bg-slate-50'
              }`}
            >
              AI Signals &amp; หลักฐาน
            </button>
          </div>

          <div className="flex items-center gap-2">
            {isRecalculating && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-2.5 py-1 text-[11px] font-semibold text-sky-700">
                <svg className="h-3.5 w-3.5 animate-spin text-sky-600" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
                </svg>
                <span>{aiLoading ? 'AI กำลังวิเคราะห์...' : 'กำลังคำนวณใหม่...'}</span>
              </span>
            )}
            {recommendation?.mode === 'what_if' && (
              <button
                type="button"
                disabled={isRecalculating}
                onClick={() => void onResetWhatIf()}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                คืนค่าแนะนำ
              </button>
            )}
            <button
              type="button"
              onClick={handleCopyPlan}
              disabled={!recommendation?.is_valid || isRecalculating}
              className="rounded-lg bg-slate-900 px-3 py-1 text-xs font-bold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              คัดลอกสัดส่วน
            </button>
          </div>
        </div>

        {isBusy && !recommendation ? (
          <div className="space-y-3 py-4">
            <TopLoadingRibbon label="กำลังคำนวณสัดส่วนและ Look-Through PVD..." />
            <div className="space-y-2.5 pt-1">
              {Array.from({ length: 4 }).map((_, idx) => (
                <div key={idx} className="h-10 w-full rounded-xl animate-shimmer" />
              ))}
            </div>
          </div>
        ) : !recommendation?.is_valid ? (
          <div className="py-6 text-center text-xs text-slate-500">
            กรุณาตรวจสอบรายการกองทุนและข้อกำหนดด้านบนเพื่อคำนวณสัดส่วน
          </div>
        ) : (
          <div className="relative" aria-busy={isRecalculating}>
            {isRecalculating && (
              <div className="absolute inset-0 z-10 flex items-center justify-center rounded-xl bg-white/55 backdrop-blur-[1.5px]">
                <div className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white/95 px-4 py-2.5 text-xs font-bold text-sky-800 shadow-md">
                  <svg className="h-4 w-4 animate-spin text-sky-600" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
                  </svg>
                  <span>
                    {aiLoading
                      ? 'กำลังให้ AI วิเคราะห์ข้อมูลและคำนวณสัดส่วนใหม่...'
                      : 'กำลังคำนวณสัดส่วนและ Look-Through ใหม่...'}
                  </span>
                </div>
              </div>
            )}
            <div
              className={
                isRecalculating
                  ? 'opacity-45 pointer-events-none select-none transition-opacity duration-200'
                  : 'transition-opacity duration-200'
              }
            >
              {activeSubTab === 'allocation' ? (
          <div className="space-y-4">
            <p className="rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs text-slate-700">
              {recommendation.switch_reason}
            </p>

            {recommendation.mode === 'ai_assisted' && (recommendation.ai_summary || aiSignalsList.length > 0) && (
              <div className="rounded-xl border border-violet-200 bg-violet-50/75 px-4 py-3 text-xs text-violet-950 space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 font-bold text-violet-900">
                    <svg
                      className="h-4 w-4 shrink-0 text-violet-600"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M12 3l1.912 5.813a2 2 0 001.275 1.275L21 12l-5.813 1.912a2 2 0 00-1.275 1.275L12 21l-1.912-5.813a2 2 0 00-1.275-1.275L3 12l5.813-1.912a2 2 0 001.275-1.275L12 3z" />
                    </svg>
                    <span>เหตุผลสรุปจากการวิเคราะห์ด้วย AI</span>
                  </div>
                  {aiSignalsList.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setActiveSubTab('ai')}
                      className="cursor-pointer rounded-lg border border-violet-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-violet-800 hover:bg-violet-100"
                    >
                      ดูสัญญาณและหลักฐานรายกอง ({aiSignalsList.length} กอง) →
                    </button>
                  )}
                </div>
                {recommendation.ai_summary && (
                  <p className="text-[13px] leading-relaxed text-violet-950">{recommendation.ai_summary}</p>
                )}
              </div>
            )}

            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-[13px]">
                <thead className="border-b border-slate-200 text-xs text-slate-500">
                  <tr>
                    <th className="py-2.5 pr-2 font-semibold">กองทุน</th>
                    <th className="px-2 py-2.5 text-right font-semibold">เดิม</th>
                    <th className="px-2 py-2.5 text-right font-semibold">แนะนำ (สะสมเดิม)</th>
                    <th className="px-2 py-2.5 text-right font-semibold">เงินส่งใหม่/ด.</th>
                    <th className="px-2 py-2.5 text-right font-semibold">ปรับ (฿)</th>
                    <th className="py-2.5 pl-2 font-semibold">Action &amp; ที่มา</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {visibleRecommendations.map((rec) => {
                    const shownWeight = displayWeights[rec.fund_code] ?? rec.recommended_weight_pct
                    const quantBase = effectiveQuantWeights?.[rec.fund_code]
                    const aiDelta =
                      isAiView && quantBase !== undefined ? Math.round((shownWeight - quantBase) * 100) / 100 : null
                    const badge = ACTION_BADGES[rec.action_code] ?? {
                      label: rec.action_code,
                      cls: 'bg-slate-50 text-slate-600 border-slate-200',
                    }
                    return (
                      <tr
                        key={rec.fund_code}
                        className={`hover:bg-slate-50/80 transition-colors ${
                          rec.selection_mode === 'exclude' ? 'opacity-60' : ''
                        }`}
                      >
                        <td className="py-3 pr-2 align-top">
                          {onInspectFund ? (
                            <button
                              type="button"
                              onClick={() => onInspectFund(rec.fund_code)}
                              title={`คลิกเพื่อดูไส้ในกองทุน ${rec.fund_code}`}
                              className="cursor-pointer font-mono text-[13px] font-bold text-slate-900 hover:text-sky-700 hover:underline text-left"
                            >
                              {rec.fund_code}
                            </button>
                          ) : (
                            <div className="font-mono text-[13px] font-bold text-slate-900">{rec.fund_code}</div>
                          )}
                          <div className="max-w-[240px] truncate text-xs text-slate-500">
                            {rec.display_name}
                          </div>
                          {rec.dividend_note && (
                            <div
                              title={rec.dividend_note}
                              className="mt-1 inline-block rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[11px] font-medium text-amber-800"
                            >
                              {rec.return_basis === 'TOTAL_RETURN' ? 'ข้อมูลปันผลอาจไม่ครบ' : 'ผลตอบแทนไม่รวมปันผล'}
                            </div>
                          )}
                        </td>
                        <td className="px-2 py-3 align-top text-right font-mono tabular-nums text-slate-600">
                          {rec.current_weight_pct}%
                        </td>
                        <td className="px-2 py-3 align-top text-right font-mono tabular-nums">
                          {isAiView ? (
                            <div className="space-y-0.5">
                              <div className="font-extrabold text-violet-900">AI {shownWeight}%</div>
                              {quantBase !== undefined && (
                                <div className="flex items-center justify-end gap-1 text-[11px]">
                                  <span className="text-slate-500">ปกติ {quantBase}%</span>
                                  {aiDelta !== null && (
                                    <span
                                      className={`rounded px-1 py-0.5 text-[10px] font-bold ${
                                        aiDelta > 0
                                          ? 'bg-emerald-50 text-emerald-700'
                                          : aiDelta < 0
                                            ? 'bg-rose-50 text-rose-700'
                                            : 'bg-slate-100 text-slate-600'
                                      }`}
                                    >
                                      {aiDelta > 0 ? `+${aiDelta}%` : aiDelta < 0 ? `${aiDelta}%` : 'เท่าเดิม'}
                                    </span>
                                  )}
                                </div>
                              )}
                            </div>
                          ) : (
                            <>
                              <span className="font-extrabold text-slate-900">{shownWeight}%</span>
                              {quantBase !== undefined && quantBase !== shownWeight && (
                                <div className="text-[11px] text-violet-700">Quant {quantBase}%</div>
                              )}
                            </>
                          )}
                        </td>
                        <td className="px-2 py-3 align-top text-right font-mono tabular-nums font-semibold text-sky-700">
                          {rec.monthly_dca_weight_pct}%
                        </td>
                        <td
                          className={`px-2 py-3 align-top text-right font-mono tabular-nums ${
                            rec.delta_value_thb > 0
                              ? 'text-emerald-700'
                              : rec.delta_value_thb < 0
                                ? 'text-rose-700'
                                : 'text-slate-400'
                          }`}
                        >
                          {rec.delta_value_thb === 0 ? '—' : formatBaht(rec.delta_value_thb, true)}
                        </td>
                        <td className="py-3 pl-2 align-top">
                          <span
                            className={`inline-block rounded border px-1.5 py-0.5 text-[11px] font-bold ${badge.cls}`}
                          >
                            {badge.label}
                          </span>
                          <div className="mt-1 text-xs text-slate-600">{rec.attribution.summary_reason}</div>
                          {rec.ai_signal?.rationale && (
                            <div className="mt-1.5 rounded-md border border-violet-200/70 bg-violet-50/80 px-2.5 py-1.5 text-xs leading-relaxed text-violet-900 space-y-1">
                              <div>
                                <span className="font-semibold">AI:</span> {rec.ai_signal.rationale}
                              </div>
                              {((rec.ai_signal.evidence_refs?.length ?? 0) > 0 ||
                                (rec.ai_signal.risk_flags?.length ?? 0) > 0) && (
                                <div className="flex flex-wrap gap-1 text-[11px]">
                                  {(rec.ai_signal.evidence_refs ?? []).map((ev) => (
                                    <span
                                      key={ev}
                                      className="rounded border border-violet-200 bg-white px-1.5 py-0.5 text-violet-800"
                                    >
                                      อ้างอิง: {ev}
                                    </span>
                                  ))}
                                  {(rec.ai_signal.risk_flags ?? []).map((rf) => (
                                    <span
                                      key={rf}
                                      className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-amber-800"
                                    >
                                      ระวัง: {rf}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            {zeroWeightRecommendations.length > 0 && (
              <div className="flex justify-center pt-1">
                <button
                  type="button"
                  onClick={() => setShowZeroWeightRows((v) => !v)}
                  aria-expanded={showZeroWeightRows}
                  className="cursor-pointer rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 hover:text-slate-900 transition-colors"
                >
                  {showZeroWeightRows
                    ? `ซ่อนกองทุน 0% (${zeroWeightRecommendations.length} กอง)`
                    : `แสดงกองทุนที่ไม่ได้เลือก (0%) อีก ${zeroWeightRecommendations.length} กอง`}
                </button>
              </div>
            )}

            {/* Interactive What-If Sliders (Collapsible) */}
            <div className="border-t border-slate-100 pt-3 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-xs font-bold text-slate-800">ทดลองปรับสัดส่วนเอง (What-If Sliders)</div>
                  <div className="text-[11px] text-slate-500">
                    เลื่อนปรับน้ำหนักแล้วกดปุ่มเพื่อจำลอง Look-Through และความเสี่ยงจริงจาก Backend
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {draftWeights && (
                    <>
                      <button
                        type="button"
                        onClick={() => setDraftWeights(null)}
                        className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
                      >
                        ยกเลิก
                      </button>
                      <button
                        type="button"
                        onClick={() => void onSimulateWhatIf(draftWeights)}
                        className="cursor-pointer rounded-lg bg-sky-600 px-3 py-1 text-xs font-bold text-white hover:bg-sky-700"
                      >
                        จำลอง Look-Through (What-If)
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    onClick={() => setShowWhatIf((v) => !v)}
                    aria-expanded={isWhatIfExpanded}
                    className="cursor-pointer rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                  >
                    {isWhatIfExpanded ? 'ซ่อน Sliders' : 'เปิด Sliders'}
                  </button>
                </div>
              </div>

              {isWhatIfExpanded && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                  {funds
                    .filter((f) => (f.selection_mode ?? 'include') !== 'exclude')
                    .map((f) => {
                      const w = displayWeights[f.fund_code] ?? 0
                      return (
                        <div
                          key={f.fund_code}
                          className="rounded-xl border border-slate-200 bg-slate-50/70 p-2.5 space-y-1"
                        >
                          <div className="flex items-center justify-between text-xs">
                            <span className="truncate font-mono font-bold text-slate-800">{f.fund_code}</span>
                            <span className="font-mono font-extrabold tabular-nums text-slate-900">{w}%</span>
                          </div>
                          <input
                            type="range"
                            aria-label={`What-If ${f.fund_code}`}
                            min={0}
                            max={100}
                            step={stepSize}
                            value={w}
                            onChange={(e) => handleSliderChange(f.fund_code, Number(e.target.value))}
                            className="w-full accent-sky-600"
                          />
                        </div>
                      )
                    })}
                </div>
              )}
            </div>
          </div>
        ) : activeSubTab === 'lookthrough' ? (
          <div className="space-y-4">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <h3 className="font-bold text-slate-900">True Sector Exposure (ก่อนปรับ → หลังปรับ)</h3>
                <span className="text-slate-500">
                  มูลค่ารวมที่ประเมิน: {formatBaht(afterExp?.total_evaluated_nav_thb ?? 0)}
                </span>
              </div>
              {allSectors.map((sec) => {
                const bVal = beforeSectors[sec] ?? 0
                const aVal = afterSectors[sec] ?? 0
                const diff = aVal - bVal
                const crowded = afterExp?.crowded_sectors?.includes(sec)
                return (
                  <div key={sec} className="space-y-1 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-700">
                        {sec}{' '}
                        {crowded && <span className="text-amber-700 font-bold">(เกินเกณฑ์ 30%)</span>}
                      </span>
                      <span className="font-mono tabular-nums">
                        <span className="text-slate-400">{bVal.toFixed(1)}%</span> →{' '}
                        <strong className={crowded ? 'text-amber-700' : 'text-slate-900'}>
                          {aVal.toFixed(1)}%
                        </strong>{' '}
                        <span className={diff < 0 ? 'text-emerald-700' : 'text-sky-700'}>
                          ({diff >= 0 ? '+' : ''}
                          {diff.toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full ${crowded ? 'bg-amber-500' : 'bg-sky-500'}`}
                        style={{ width: `${Math.min(100, Math.max(0, aVal))}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>

            <div className="border-t border-slate-100 pt-3 space-y-2">
              <h3 className="text-xs font-bold text-slate-900">Top Overlapped Stocks (สัดส่วนถือครองจริง)</h3>
              {topStocks.length === 0 ? (
                <p className="text-xs text-slate-500">ยังไม่มีข้อมูลหุ้นรายตัวซ้ำซ้อนในสัดส่วนนี้</p>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  {topStocks.map(([ticker, pct]) => {
                    const prev = beforeStocks[ticker] ?? 0
                    const d = pct - prev
                    return (
                      <div
                        key={ticker}
                        className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs"
                      >
                        <span className="font-mono font-bold text-slate-900">{ticker}</span>
                        <span className="font-mono tabular-nums">
                          <span className="text-slate-400">{prev.toFixed(1)}%</span> →{' '}
                          <strong>{pct.toFixed(1)}%</strong>{' '}
                          <span className={d < 0 ? 'text-emerald-700' : 'text-slate-600'}>
                            ({d >= 0 ? '+' : ''}
                            {d.toFixed(1)}%)
                          </span>
                        </span>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-3 text-xs">
            {recommendation.ai_summary ? (
              <div className="rounded-xl border border-violet-200 bg-violet-50/60 p-3 text-slate-800 space-y-1">
                <div className="font-bold text-violet-900">สรุปการวิเคราะห์จากข้อมูลในระบบ (AI-Assisted)</div>
                <p className="leading-relaxed">{recommendation.ai_summary}</p>
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-4 text-center space-y-2">
                <p className="text-slate-600">
                  ตอนนี้แสดงผลจาก <strong>Quant Baseline</strong> — กดปุ่มด้านบนเพื่อดึง Macro Report, Equity Sidecars, Theses และ News Digest มาช่วยปรับสัดส่วน (จำกัด ±5% ต่อกอง แล้วคำนวณปิดยอด 100% ด้วย Python Decimal)
                </p>
                <button
                  type="button"
                  onClick={() => void onRunAiAssisted(false)}
                  disabled={aiLoading}
                  className="rounded-lg bg-violet-600 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-violet-700"
                >
                  ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน
                </button>
              </div>
            )}

            {aiSignalsList.length > 0 && (
              <div className="space-y-2">
                {aiSignalsList.map((sig) => (
                  <div key={sig.fund_code} className="rounded-xl border border-slate-200 bg-white p-3 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono font-bold text-slate-900">{sig.fund_code}</span>
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`rounded px-2 py-0.5 font-mono font-bold ${
                            (sig.conviction_tilt_pct ?? 0) > 0
                              ? 'bg-emerald-50 text-emerald-700'
                              : (sig.conviction_tilt_pct ?? 0) < 0
                                ? 'bg-rose-50 text-rose-700'
                                : 'bg-slate-100 text-slate-600'
                          }`}
                        >
                          Tilt {(sig.conviction_tilt_pct ?? 0) >= 0 ? '+' : ''}
                          {sig.conviction_tilt_pct ?? 0}%
                        </span>
                        <span className="rounded border border-slate-200 px-2 py-0.5 text-[11px] text-slate-600">
                          FX: {sig.fx_alignment}
                        </span>
                      </div>
                    </div>
                    {sig.rationale && <p className="text-slate-700 leading-relaxed">{sig.rationale}</p>}
                    {(sig.evidence_refs?.length ?? 0) > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {sig.evidence_refs?.map((ref) => (
                          <span
                            key={ref}
                            className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600"
                          >
                            {ref}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
            </div>
          </div>
        )}
      </section>
    </div>
  )
}
