import React, { useState } from 'react'
import type { MacroDashboardDTO, TreasuryYieldCurveDTO } from '../../../api/types'
import { getReportAgeInfo } from '../../../lib/reportAge'
import { isIndicatorStale } from '../../../lib/macroFreshness'
import { ContextTooltip } from '../explainer/ContextTooltip'
import { SafetyShieldBanner } from '../explainer/SafetyShieldBanner'
import {
  AlertTriangleIcon,
  BoltStrategyIcon,
  BulbIcon,
  CompassIcon,
  CpuIcon,
  RefreshIcon,
  SunIcon,
  TargetIcon,
} from '../../ui/AppIcons'

interface AiBriefingCardProps {
  aiData: MacroDashboardDTO | null
  yieldCurve?: TreasuryYieldCurveDTO | null
  aiLoading?: boolean
  aiError?: string | null
  onUpdateMacro?: () => void
  updating?: boolean
  onNavigateToAiTab?: () => void
  compact?: boolean
}

interface RegimeWeatherInfo {
  weatherKind: 'goldilocks' | 'reflation' | 'stagflation' | 'recession' | 'transition'
  weatherName: string
  ruleOfThumb: string
  bgClass: string
  borderClass: string
  textClass: string
}

function getRegimeWeather(regimeStr: string): RegimeWeatherInfo {
  const lower = (regimeStr || '').toLowerCase()
  if (lower.includes('goldilocks') || lower.includes('expansion')) {
    return {
      weatherKind: 'goldilocks',
      weatherName: 'แดดออกแจ่มใส (Goldilocks)',
      ruleOfThumb:
        'ยุคทองของหุ้น: เศรษฐกิจโต เงินเฟ้อต่ำ เป็นมิตรต่อตลาดหุ้น ทยอยสะสมหุ้นเติบโตและสินทรัพย์เสี่ยงได้เต็มที่',
      bgClass: 'bg-emerald-50/70',
      borderClass: 'border-emerald-200/80',
      textClass: 'text-emerald-950',
    }
  }
  if (lower.includes('reflation')) {
    return {
      weatherKind: 'reflation',
      weatherName: 'แดดออกมีลมหนาว (Reflation)',
      ruleOfThumb:
        'เศรษฐกิจฟื้นแต่ของเริ่มแพง: หุ้นยังไปได้แต่ห้ามไล่ราคาของแพง ทยอยเก็บหุ้นถูก (เช่น หุ้นไทย) ถือเงินสดสำรอง 20% รับมือความผันผวน',
      bgClass: 'bg-amber-50/70',
      borderClass: 'border-amber-200/80',
      textClass: 'text-amber-950',
    }
  }
  if (lower.includes('stagflation')) {
    return {
      weatherKind: 'stagflation',
      weatherName: 'พายุเศรษฐกิจ (Stagflation)',
      ruleOfThumb:
        'ของแพงแต่เศรษฐกิจแย่: ห้ามทุ่มหุ้นเด็ดขาด โยกเงินไปพักที่ทองคำ พันธบัตรระยะสั้น และถือเงินสดเป็นเกราะกำบัง',
      bgClass: 'bg-rose-50/70',
      borderClass: 'border-rose-200/80',
      textClass: 'text-rose-950',
    }
  }
  if (lower.includes('recession') || lower.includes('slowdown')) {
    return {
      weatherKind: 'recession',
      weatherName: 'ฝนตกหนัก (Recession)',
      ruleOfThumb:
        'เศรษฐกิจหดตัว: ดอกเบี้ยกำลังจะลง ตลาดหุ้นเสี่ยงสูง พันธบัตรรัฐบาลระยะยาวและเงินสดคือที่หลบภัยที่ดีที่สุด',
      bgClass: 'bg-blue-50/70',
      borderClass: 'border-blue-200/80',
      textClass: 'text-blue-950',
    }
  }
  return {
    weatherKind: 'transition',
    weatherName: 'สภาวะผสมผสาน (Transition)',
    ruleOfThumb: 'จัดสรรตามรอบ กระจายความเสี่ยงในสินทรัพย์คุณภาพ และถือเงินสดสำรองเพื่อความยืดหยุ่น',
    bgClass: 'bg-sky-50/70',
    borderClass: 'border-sky-200/80',
    textClass: 'text-sky-950',
  }
}

function renderRegimeWeatherIcon(kind: RegimeWeatherInfo['weatherKind']): React.ReactNode {
  switch (kind) {
    case 'goldilocks':
      return <SunIcon className="h-5 w-5 text-emerald-700" />
    case 'reflation':
      return <SunIcon className="h-5 w-5 text-amber-600" />
    case 'stagflation':
    case 'recession':
      return <AlertTriangleIcon className="h-5 w-5 text-rose-600" />
    default:
      return <CompassIcon className="h-5 w-5 text-sky-700" />
  }
}

function getConvictionExplanation(level: string): { label: string; dotClass: string; note: string; detail: string } {
  const lower = (level || '').toLowerCase()
  if (lower.includes('high')) {
    return {
      label: 'สูง (ข้อมูลสอดคล้องกันมั่นใจ)',
      dotClass: 'bg-emerald-500',
      note: 'ข้อมูลเชิงปริมาณและมุมมองสอดคล้องกันสูงมาก ทยอยเข้าลงทุนตามแผนได้',
      detail: 'ตัวเลขเศรษฐกิจ ข้อมูลเชิงปริมาณ และทิศทางนโยบายชี้ไปในทางเดียวกันอย่างชัดเจน',
    }
  }
  if (lower.includes('low')) {
    return {
      label: 'ระมัดระวัง (ข้อมูลขัดแย้ง)',
      dotClass: 'bg-rose-500',
      note: 'ข้อมูลมีความขัดแย้งสูง ควรถือเงินสดรอความชัดเจน',
      detail: 'ตัวชี้วัดเศรษฐกิจมีความผันผวนสูงและทิศทางยังไม่นิ่ง ไม่ควรเร่งรีบเข้าซื้อ',
    }
  }
  return {
    label: 'ปานกลาง (กระจายความเสี่ยง)',
    dotClass: 'bg-amber-500',
    note: 'ตลาดก้ำกึ่ง ห้ามทุ่มเงินก้อนเดียว ให้กระจายความเสี่ยงและทยอยสะสม',
    detail: 'มีทั้งปัจจัยบวกและปัจจัยกดดันคละกัน ควรแบ่งเงินเป็นไม้ๆ ทยอยลงทุนตามรอบ',
  }
}

function extractNumericIndicator(aiData: MacroDashboardDTO | null, patterns: string[]): number | null {
  const inds = aiData?.dashboard_indicators ?? []
  for (const ind of inds) {
    if (isIndicatorStale(ind)) continue // a stale reading must not drive the briefing
    const hay = `${ind.indicator_id} ${ind.label} ${ind.series_key || ''}`.toLowerCase()
    if (patterns.some((p) => hay.includes(p))) {
      const m = String(ind.display_value || '').replace(/,/g, '').match(/-?\d+(\.\d+)?/)
      if (m) {
        const val = Number(m[0])
        if (Number.isFinite(val)) return val
      }
    }
  }
  return null
}

function buildDynamicInvalidationInfo(
  aiData: MacroDashboardDTO,
  yieldCurve?: TreasuryYieldCurveDTO | null
): {
  message: string
  statusBadge: string
  isAlert: boolean
} {
  const primaryScenario = (aiData.risk_scenarios ?? []).find(
    (s) => s && typeof s.trigger_to_activate === 'string' && s.trigger_to_activate.trim().length > 0
  )

  const live10y = yieldCurve?.yields?.find((y) => y.maturity === '10 Yr')?.yield_percent ?? null
  const snap10y = extractNumericIndicator(aiData, ['^tnx', '10-year treasury', 'us_10y'])
  const current10y = live10y ?? snap10y
  const currentVix = extractNumericIndicator(aiData, ['^vix', 'vix fear', 'vix'])

  const isYieldBreached = current10y !== null && current10y >= 5.25
  const isVixBreached = currentVix !== null && currentVix >= 25.0
  const isAlert = isYieldBreached || isVixBreached

  const readings: string[] = []
  if (current10y !== null) readings.push(`10Y = ${current10y.toFixed(2)}%`)
  if (currentVix !== null) readings.push(`VIX = ${currentVix.toFixed(1)}`)
  const readingSuffix = readings.length > 0 ? ` (${readings.join(' | ')})` : ''

  const statusBadge = isAlert
    ? `เข้าเกณฑ์ระวัง${readingSuffix}`
    : readings.length > 0
      ? `ยังอยู่ในกรอบปลอดภัย${readingSuffix}`
      : 'เฝ้าติดตามเงื่อนไขรอบนี้'

  if (primaryScenario) {
    const mitigation = primaryScenario.mitigation_strategy
      ? ` → แผนรับมือ: ${primaryScenario.mitigation_strategy}`
      : ''
    return {
      message: `${primaryScenario.tail_risk ? `${primaryScenario.tail_risk}: ` : ''}${primaryScenario.trigger_to_activate}${mitigation}`,
      statusBadge,
      isAlert,
    }
  }

  return {
    message:
      'หาก US 10Y Yield พุ่งทะลุ 5.25% หรือ VIX Index พุ่งเกิน 25.0 จุด แปลว่าตลาดหลุดกรอบและเข้าสู่ภาวะตื่นตระหนก ให้ระงับการซื้อสินทรัพย์เสี่ยงทันทีและเพิ่มเงินสดสำรองเป็น 40%',
    statusBadge,
    isAlert,
  }
}

export const AiBriefingCard: React.FC<AiBriefingCardProps> = ({
  aiData,
  yieldCurve = null,
  aiLoading = false,
  aiError = null,
  onUpdateMacro,
  updating = false,
  onNavigateToAiTab,
  compact = false,
}) => {
  const [isExpanded, setIsExpanded] = useState(false)
  const [localExpandedFromCompact, setLocalExpandedFromCompact] = useState(false)

  // 1. Loading State
  if (aiLoading) {
    return (
      <div className="rounded-2xl border border-sky-200/80 bg-gradient-to-r from-sky-50/60 via-white to-slate-50/60 p-5 shadow-sm animate-pulse">
        <div className="flex items-center justify-between pb-3 border-b border-sky-100">
          <div className="h-6 w-48 bg-sky-200/60 rounded-md" />
          <div className="h-5 w-28 bg-slate-200/60 rounded-full" />
        </div>
        <div className="mt-4 space-y-2.5">
          <div className="h-4 w-3/4 bg-slate-200/60 rounded" />
          <div className="h-4 w-1/2 bg-slate-200/60 rounded" />
        </div>
      </div>
    )
  }

  // 2. Empty / No Data / Error State
  if (!aiData) {
    return (
      <div className="rounded-2xl border border-dashed border-amber-300/80 bg-amber-50/40 p-5 sm:p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-blue-50 text-section-accent border border-blue-200/80">
                <CpuIcon className="h-4 w-4" />
              </span>
              <h2 className="text-base font-bold text-slate-900 tracking-tight">
                AI Executive Briefing (สรุปสภาวะเศรษฐกิจมหภาค)
              </h2>
            </div>
            <p className="text-xs text-slate-600 max-w-xl">
              {aiError ||
                'ยังไม่มีรายงานบทวิเคราะห์สภาวะเศรษฐกิจและการจัดสรรสินทรัพย์ในคลัง คุณสามารถสั่งการให้ Agent วิเคราะห์ข้อมูลล่าสุดได้ทันที'}
            </p>
          </div>

          {onUpdateMacro && (
            <button
              type="button"
              onClick={onUpdateMacro}
              disabled={updating}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-section-accent px-4 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-blue-900 disabled:opacity-50 transition-all shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              {updating ? (
                <RefreshIcon className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <BoltStrategyIcon className="h-3.5 w-3.5" />
              )}
              <span>{updating ? 'กำลังสั่งงาน...' : 'เริ่มวิเคราะห์ภาวะเศรษฐกิจ (AI Run)'}</span>
            </button>
          )}
        </div>
      </div>
    )
  }

  const ageInfo = getReportAgeInfo(aiData.evaluated_at)
  const themes = aiData.focus_themes ?? []
  const weather = getRegimeWeather(aiData.overall_regime)
  const conviction = getConvictionExplanation(aiData.conviction_level || 'MEDIUM')
  const invalidation = buildDynamicInvalidationInfo(aiData, yieldCurve)

  // 2.5 Auto-Compact 1-row Context Summary Bar on Tabs 2-4 (unless locally expanded)
  if (compact && !localExpandedFromCompact) {
    return (
      <div
        aria-label="แถบสรุปภาวะเศรษฐกิจแบบย่อ"
        className="flow-panel rounded-2xl border border-edge bg-surface-1 backdrop-blur-md px-4 py-2.5 shadow-sm flex flex-wrap items-center justify-between gap-2.5"
      >
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-white border border-sky-200/80 shadow-sm shrink-0">
            {renderRegimeWeatherIcon(weather.weatherKind)}
          </span>
          <div className="flex flex-wrap items-center gap-2 text-xs min-w-0">
            <span className="font-bold text-slate-900">สภาพอากาศ: {weather.weatherName}</span>
            <span className="hidden sm:inline text-slate-300">•</span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-[11px] font-semibold text-slate-700">
              <span className={`h-1.5 w-1.5 rounded-full ${conviction.dotClass}`} />
              <span>ความมั่นใจ: {conviction.label}</span>
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                invalidation.isAlert
                  ? 'border-rose-200 bg-rose-50 text-rose-800'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-800'
              }`}
            >
              <span>{invalidation.isAlert ? '🚨' : '🛡️'}</span>
              <span>{invalidation.statusBadge}</span>
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setLocalExpandedFromCompact(true)}
            className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-xs font-semibold text-section-accent hover:bg-sky-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          >
            ขยายดูสรุปเต็ม ▼
          </button>
          {onUpdateMacro && (
            <button
              type="button"
              onClick={onUpdateMacro}
              disabled={updating}
              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-sky-50 disabled:opacity-50 transition-colors"
              title="สั่ง AI เริ่มวิเคราะห์ภาพรวมเศรษฐกิจรอบใหม่"
            >
              <RefreshIcon className={updating ? 'h-3 w-3 animate-spin' : 'h-3 w-3'} />
              <span className="hidden md:inline">{updating ? 'กำลังสั่ง...' : 'อัปเดตบทวิเคราะห์'}</span>
            </button>
          )}
        </div>
      </div>
    )
  }

  // 3. Full Executive Briefing Card
  return (
    <div className="flow-panel rounded-2xl border border-edge bg-surface-1 backdrop-blur-md p-5 sm:p-6 shadow-sm space-y-4">
      {/* Top Header Row: Title, Scope, Age & Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b border-edge/70">
        <div className="flex items-center gap-2.5 basis-64 flex-1 min-w-0">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-50 text-section-accent border border-blue-200/80 shadow-sm shrink-0">
            <CpuIcon className="h-5 w-5" />
          </span>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-bold text-slate-900 tracking-tight">
                AI Executive Briefing
              </h2>
              <span className="hidden sm:inline-block text-[11px] font-medium text-slate-500">
                (สรุปสภาวะเศรษฐกิจมหภาค)
              </span>
            </div>
            <p className="text-[11px] text-slate-500">
              อ่านสรุปนี้เพื่อเข้าใจภาพรวมเศรษฐกิจและกรอบจัดเงินก้อนใหม่ใน 1 นาที
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 max-w-full">
          {compact && localExpandedFromCompact && (
            <button
              type="button"
              onClick={() => setLocalExpandedFromCompact(false)}
              className="rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50 transition-colors"
            >
              ย่อกลับเป็นแถบ 1 บรรทัด ▲
            </button>
          )}

          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold shadow-sm ${ageInfo.badgeClass}`}
            title={ageInfo.detail}
          >
            <span className={`h-2 w-2 rounded-full ${ageInfo.dotClass}`} />
            <span>{ageInfo.label}</span>
          </div>

          {onUpdateMacro && (
            <button
              type="button"
              onClick={onUpdateMacro}
              disabled={updating}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-section-accent shadow-sm hover:bg-sky-50 hover:border-sky-300 transition-all disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
              title="สั่ง AI เริ่มวิเคราะห์ภาพรวมเศรษฐกิจรอบใหม่"
            >
              <RefreshIcon className={updating ? 'h-3.5 w-3.5 animate-spin' : 'h-3.5 w-3.5'} />
              <span>{updating ? 'กำลังสั่ง...' : 'อัปเดตบทวิเคราะห์'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Key Diagnostic Badges: Regime, Conviction & Horizon */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-sky-50/80 px-3 py-1.5 text-xs font-semibold text-sky-950 shadow-sm">
          <span>สภาวะเศรษฐกิจหลัก: {aiData.overall_regime}</span>
          <ContextTooltip
            title="สภาวะเศรษฐกิจมหภาค (Macro Regime)"
            whatIsIt="สภาวะการเติบโตของเศรษฐกิจและเงินเฟ้อในปัจจุบัน แบ่งเป็น 4 แบบหลัก: Goldilocks, Reflation, Stagflation, Recession"
            howToRead="ดูว่าเศรษฐกิจกำลังเติบโตหรือชะลอ และเงินเฟ้อกำลังลดหรือเร่ง เพื่อเลือกประเภทสินทรัพย์ที่ได้เปรียบในวัฏจักรนี้"
            impactOnMoney="บอกว่าเราควรเน้นถือหุ้นเติบโต, หุ้นถูก, ทองคำ, พันธบัตร หรือควรเก็บเงินสดรอจังหวะ"
          />
        </div>

        {aiData.conviction_level && (
          <div className="inline-flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-1.5 text-xs font-semibold text-amber-950 shadow-sm">
            <span>Conviction: {aiData.conviction_level}</span>
            <ContextTooltip
              title="ระดับความมั่นใจของบทวิเคราะห์ (Conviction Level)"
              whatIsIt="ระดับความสอดคล้องกันระหว่างตัวเลขสถิติเชิงปริมาณ (Quantitative) และมุมมองนโยบายเศรษฐกิจ (Narrative)"
              howToRead="HIGH = มั่นใจสูง ทิศทางตรงกัน, MEDIUM = ก้ำกึ่ง ทยอยกระจายความเสี่ยง, LOW = ข้อมูลขัดแย้ง ควรถือเงินสด"
              impactOnMoney="MEDIUM หมายถึง 'ห้ามทุ่มเงินก้อนเดียว ให้แบ่งไม้ทยอยสะสมและกระจายความเสี่ยง'"
            />
          </div>
        )}

        {aiData.time_horizon && (
          <div className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white/90 px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm">
            <CompassIcon className="h-3.5 w-3.5 text-slate-500" />
            <span>กรอบเวลา: {aiData.time_horizon}</span>
          </div>
        )}
      </div>

      {/* Regime Weather Metaphor + Actionable Rule of Thumb */}
      <div
        className={`rounded-xl border p-3.5 space-y-2 ${weather.bgClass} ${weather.borderClass} ${weather.textClass}`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-3 basis-56 flex-1 min-w-0">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-white/85 border border-white shadow-sm shrink-0">
              {renderRegimeWeatherIcon(weather.weatherKind)}
            </span>
            <span className="font-bold text-xs uppercase tracking-wider min-w-0">
              สภาพอากาศเศรษฐกิจ: {weather.weatherName}
            </span>
          </div>
          <div className="inline-flex max-w-full flex-wrap items-center gap-1.5 text-[11px] font-semibold bg-white/85 border border-slate-200/80 rounded-lg px-2.5 py-1 text-slate-700">
            <span>ความมั่นใจ:</span>
            <span className={`h-2 w-2 rounded-full ${conviction.dotClass}`} />
            <span className="text-amber-800 font-bold">{conviction.label}</span>
          </div>
        </div>
        <p className="text-xs font-medium opacity-95 flex items-start gap-1.5 leading-relaxed">
          <BulbIcon className="h-3.5 w-3.5 shrink-0 mt-0.5" />
          <span className="min-w-0 flex-1">
            <span className="font-bold">สูตรจำสำหรับเงินของคุณ:</span> &ldquo;{weather.ruleOfThumb}&rdquo;
          </span>
        </p>
      </div>

      {/* Pure Executive Summary: Core Thesis */}
      <div className="surface-inset rounded-xl p-4 space-y-3">
        {aiData.conviction_rationale && (
          <div>
            <div className="text-xs font-bold text-slate-900 mb-1.5 flex items-center justify-between gap-2 flex-wrap">
              <span className="flex items-center gap-1.5">
                <TargetIcon className="h-3.5 w-3.5 text-section-accent shrink-0" />
                <span>สรุปข้อวินิจฉัยและเหตุผลหลัก (Core Thesis):</span>
              </span>
              {onNavigateToAiTab && compact && (
                <button
                  type="button"
                  onClick={onNavigateToAiTab}
                  className="text-[11px] font-semibold text-section-accent hover:text-blue-900 hover:underline flex items-center gap-1 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded"
                >
                  <span>กลับไปดูแผนจัดเงิน 100 บาทในแท็บสรุป</span>
                  <span>↓</span>
                </button>
              )}
            </div>
            <p
              className={`text-xs sm:text-[13px] leading-relaxed text-slate-700 ${
                !isExpanded ? 'line-clamp-3' : ''
              }`}
            >
              {aiData.conviction_rationale}
            </p>
            {aiData.conviction_rationale.length > 200 && (
              <button
                type="button"
                onClick={() => setIsExpanded(!isExpanded)}
                className="mt-1 text-xs font-semibold text-section-accent hover:text-blue-900 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded"
              >
                {isExpanded ? 'ย่อข้อความ ▲' : 'อ่านต่อ ▼'}
              </button>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-200/70">
          {themes.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-semibold text-slate-500 mr-1">ธีมหลัก (Themes):</span>
              {themes.map((theme) => (
                <span
                  key={theme}
                  className="rounded-md border border-sky-200/80 bg-white px-2.5 py-0.5 text-xs font-medium text-sky-900 shadow-sm"
                >
                  #{theme}
                </span>
              ))}
            </div>
          )}

          {aiData.quant_narrative_alignment && (
            <p className="text-[11px] text-slate-500">
              ความสอดคล้องเชิงปริมาณและมุมมอง:{' '}
              <span className="font-semibold text-slate-700">{aiData.quant_narrative_alignment}</span>
            </p>
          )}
        </div>
      </div>

      {/* Dynamic Invalidation Trigger Bar (Bound to risk_scenarios & live 10Y/VIX) */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-end gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono font-semibold ${
              invalidation.isAlert
                ? 'border-rose-200 bg-rose-50 text-rose-800'
                : 'border-emerald-200 bg-emerald-50 text-emerald-800'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${invalidation.isAlert ? 'bg-rose-500' : 'bg-emerald-500'}`}
            />
            <span>สถานะตอนนี้: {invalidation.statusBadge}</span>
          </span>
        </div>
        <SafetyShieldBanner type="invalidation" customMessage={invalidation.message} />
      </div>
    </div>
  )
}
