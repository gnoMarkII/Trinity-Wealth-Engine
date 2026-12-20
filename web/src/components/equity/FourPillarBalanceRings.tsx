import React from 'react'
import { ContextTooltip } from '../macro/explainer/ContextTooltip'
import { formatSetupReasonLabel } from '../../lib/stageLabels'

export interface PillarItem {
  id: string
  title: string
  score: number | null
  displayScore?: string
  maxScore?: number
  weightText: string
  weightBadgeType?: 'normal' | 'reweighted' | 'excluded' | 'timing'
  drivers: string
  statusColor?: 'emerald' | 'sky' | 'indigo' | 'amber' | 'rose' | 'zinc'
  isExcluded?: boolean
}


const PILLAR_EXPLAINERS: Record<string, {
  subtitle: string
  tooltip: {
    title: string
    what: string
    normalBenchmark: string
    decisionImpact: string
  }
}> = {
  'pillar-1-fundamental': {
    subtitle: '🏢 คุณภาพธุรกิจ & สุขภาพงบการเงิน',
    tooltip: {
      title: 'Pillar 1: Fundamental Quality (คุณภาพพื้นฐาน)',
      what: 'วัดความแข็งแกร่งของงบการเงิน ความสามารถในการทำกำไร (Operating Margin), คุณภาพกระแสเงินสด (FCF) และคะแนนตรวจสุขภาพการเงิน 9 ด่าน (Piotroski F-Score)',
      normalBenchmark: 'คะแนน > 70 ถือว่าพื้นฐานยอดเยี่ยม ป้อมปราการแกร่ง; ต่ำกว่า 40 ควรระวังความเสี่ยงด้านงบการเงิน',
      decisionImpact: 'หากพื้นฐานอ่อนแอ แม้ราคาจะลดลงมาเยอะก็ไม่ควรซื้อ เพราะอาจเป็นกับดักมูลค่า (Value Trap)',
    },
  },
  'pillar-2-guidance': {
    subtitle: '🎯 แนวโน้มกำไร & คำสัญญาผู้บริหาร',
    tooltip: {
      title: 'Pillar 2: Guidance & Expectations (ความคาดหวัง)',
      what: 'วัดความน่าเชื่อถือของผู้บริหารในการทำผลงานตามเป้า (Say-Do Ratio) และทิศทางการปรับประมาณการกำไรของนักวิเคราะห์สถาบัน (Consensus Revisions)',
      normalBenchmark: 'คะแนน > 60 แปลว่านักวิเคราะห์เริ่มปรับเป้ากำไรขึ้น; ถ้าคะแนนต่ำแปลว่าผลงานแย่กว่าเป้าต่อเนื่อง',
      decisionImpact: 'เป็นแรงขับเคลื่อนราคาหุ้นระยะสั้นถึงกลาง หุ้นที่ถูกปรับเป้ากำไรขึ้นต่อเนื่องมัก Outperform ตลาด',
    },
  },
  'pillar-3-valuation': {
    subtitle: '🏷️ ความถูกแพง & ส่วนเผื่อความปลอดภัย',
    tooltip: {
      title: 'Pillar 3: Valuation Margin (ความถูกแพง)',
      what: 'ประเมินมูลค่าแท้จริงผ่านแบบจำลองคิดลดกระแสเงินสด (DCF) และวิเคราะห์ย้อนกลับว่าราคาปัจจุบันตลาดคาดหวังการเติบโตเท่าใด (Reverse DCF Hurdle)',
      normalBenchmark: 'มี Margin of Safety อย่างน้อย 15-20% (ราคาตลาดต่ำกว่ามูลค่าแท้จริง)',
      decisionImpact: 'บอกแต้มต่อของการลงทุน อย่าซื้อหุ้นดีในราคาที่แพงเกินไปจนไม่มีส่วนเผื่อความปลอดภัย',
    },
  },
  'pillar-4-tactical': {
    subtitle: '⚡ จังหวะเวลา & รอยเท้าสถาบัน',
    tooltip: {
      title: 'Pillar 4: Tactical Execution (จังหวะเวลา)',
      what: 'วิเคราะห์ช่วงวงจรราคาหุ้น (Stage 1-4), แนวรับแนวต้าน, รายการซื้อขายของผู้บริหาร (Insider Form 4), และกระแสเงินสถาบัน (Smart Money)',
      normalBenchmark: 'Stage 2 ขาขึ้น พร้อมสัญญาณผู้บริหารซื้อสุทธิ = จังหวะเปิดสถานะที่ได้เปรียบสูงสุด',
      decisionImpact: 'ช่วยกำหนดจังหวะเข้าซื้อ (Timing) และจุดตัดขาดทุน (Stop Loss) เพื่อไม่ให้ติดดอยนาน',
    },
  },
}

export interface FourPillarBalanceRingsProps {
  fundamentalScore?: number | null
  guidanceScore?: number | null
  valuationScore?: number | null
  executionReadiness?: number | null
  isReweighted?: boolean
  reweightingMetadata?: {
    excluded_pillars?: string[]
    weights_used?: Record<string, number>
    reason?: string
  } | null
  hasAnalystRevisionOnly?: boolean
  executionBreakdown?: {
    stage?: number
    setup?: number | null
    insider?: number
    setup_reason?: string | null
  } | null
  managementCredibilityScore?: number | null
  dataQualityFlags?: string[]
  onViewEarningsCall?: () => void
  className?: string
}

function getRingColors(score: number | null, isExcluded: boolean) {
  if (isExcluded) {
    return {
      stroke: '#a1a1aa', // zinc-400
      glow: 'rgba(161, 161, 170, 0.2)',
      text: 'text-slate-600',
      badgeBg: 'bg-slate-100 text-slate-700 border-slate-200',
    }
  }
  if (score == null) {
    return {
      stroke: '#94a3b8', // slate-400
      glow: 'rgba(148, 163, 184, 0.2)',
      text: 'text-slate-500',
      badgeBg: 'bg-slate-100 text-slate-600 border-slate-200',
    }
  }
  if (score >= 70) {
    return {
      stroke: '#10b981', // emerald-500
      glow: 'rgba(16, 185, 129, 0.25)',
      text: 'text-emerald-700',
      badgeBg: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    }
  }
  if (score >= 50) {
    return {
      stroke: '#0284c7', // sky-600
      glow: 'rgba(2, 132, 199, 0.25)',
      text: 'text-sky-700',
      badgeBg: 'bg-sky-50 text-sky-800 border-sky-200',
    }
  }
  if (score >= 35) {
    return {
      stroke: '#f59e0b', // amber-500
      glow: 'rgba(245, 158, 11, 0.25)',
      text: 'text-amber-700',
      badgeBg: 'bg-amber-50 text-amber-800 border-amber-200',
    }
  }
  return {
    stroke: '#f43f5e', // rose-500
    glow: 'rgba(244, 63, 94, 0.25)',
    text: 'text-rose-700',
    badgeBg: 'bg-rose-50 text-rose-800 border-rose-200',
  }
}

export const FourPillarBalanceRings: React.FC<FourPillarBalanceRingsProps> = ({
  fundamentalScore,
  guidanceScore,
  valuationScore,
  executionReadiness,
  isReweighted,
  reweightingMetadata,
  hasAnalystRevisionOnly,
  executionBreakdown,
  managementCredibilityScore,
  dataQualityFlags,
  onViewEarningsCall,
  className = '',
}) => {
  const isValuationExcluded = isReweighted || (reweightingMetadata?.excluded_pillars?.includes('valuation') ?? false)
  const weightsUsed = reweightingMetadata?.weights_used
  const fmtWeight = (key: string, fallbackPct: number): string => {
    const raw = weightsUsed?.[key]
    if (raw == null) return `${fallbackPct}%`
    const pct = raw <= 1 ? Math.round(raw * 100) : Math.round(raw)
    return `${pct}%`
  }

  const hasCredPenalty = dataQualityFlags?.includes('management_credibility_penalty:scorecard') ?? false
  const hasCredLowConf = dataQualityFlags?.includes('management_credibility_low_confidence:scorecard') ?? false
  const showCredibility = managementCredibilityScore != null || hasCredPenalty || hasCredLowConf

  // Execution score scaled to 100 for consistent visualization (readiness is 0-10 in DTO)
  const executionScore100 = executionReadiness != null ? Math.round(executionReadiness * 10) : null

  const pillars: PillarItem[] = [
    {
      id: 'pillar-1-fundamental',
      title: 'Pillar 1: Fundamental',
      score: fundamentalScore ?? null,
      displayScore: fundamentalScore != null ? fundamentalScore.toFixed(1) : 'N/A',
      maxScore: 100,
      weightText: isReweighted ? `${fmtWeight('fundamental', 55)} Wt (Reweighted)` : 'Inv 40% · Biz 55%',
      weightBadgeType: isReweighted ? 'reweighted' : 'normal',
      drivers: 'งบการเงิน, FCF Quality, Piotroski F-Score',
      isExcluded: false,
    },
    {
      id: 'pillar-2-guidance',
      title: hasAnalystRevisionOnly ? 'Pillar 2: Analyst Revisions' : 'Pillar 2: Guidance & Revisions',
      score: guidanceScore ?? null,
      displayScore: guidanceScore != null ? guidanceScore.toFixed(1) : 'N/A',
      maxScore: 100,
      weightText: isReweighted ? `${fmtWeight('expectations', 45)} Wt (Reweighted)` : 'Inv 30% · Biz 45%',
      weightBadgeType: isReweighted ? 'reweighted' : 'normal',
      drivers: hasAnalystRevisionOnly
        ? 'Analyst Revisions & Management Credibility'
        : 'Analyst Revisions, Guidance & Credibility',
      isExcluded: false,
    },
    {
      id: 'pillar-3-valuation',
      title: 'Pillar 3: Valuation Margin',
      score: isValuationExcluded ? null : (valuationScore ?? null),
      displayScore: isValuationExcluded
        ? 'Info'
        : (valuationScore != null ? valuationScore.toFixed(1) : 'N/A'),
      maxScore: 100,
      weightText: isValuationExcluded ? '0% (Excluded)' : 'Inv 30% · Biz 0%',
      weightBadgeType: isValuationExcluded ? 'excluded' : 'normal',
      drivers: isValuationExcluded
        ? 'Macro Anomaly (ERP ≤ 0 / Ke < Rf)'
        : '12M DCF Upside & Reverse DCF Hurdle',
      isExcluded: isValuationExcluded,
    },
    {
      id: 'pillar-4-tactical',
      title: 'Tactical Execution',
      score: executionScore100,
      displayScore: executionScore100 != null ? `${executionScore100}` : 'N/A',
      maxScore: 100,
      weightText: 'Timing & Risk Gate',
      weightBadgeType: 'timing',
      drivers: executionBreakdown?.stage
        ? `Stage score ${executionBreakdown.stage}/100 (${formatSetupReasonLabel(executionBreakdown.setup_reason)})`
        : 'Stage Setup, S/R Levels, SEC Flow',
      isExcluded: false,
    },
  ]

  // SVG circular dimensions
  const radius = 34
  const strokeWidth = 5.5
  const circumference = 2 * Math.PI * radius

  return (
    <div className={`my-5 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4 ${className}`} data-testid="four-pillar-rings">
      {pillars.map((pillar) => {
        const ringColor = getRingColors(pillar.score, pillar.isExcluded ?? false)
        const normalizedPct = pillar.isExcluded
          ? 0
          : pillar.score != null
          ? Math.min(100, Math.max(0, pillar.score))
          : 0
        const strokeDashoffset = circumference - (normalizedPct / 100) * circumference

        return (
          <div
            key={pillar.id}
            data-testid={`pillar-card-${pillar.id}`}
            className="group relative flex flex-col justify-between rounded-xl border border-edge/70 bg-surface/80 p-4 transition-all duration-200 hover:border-sky-300 hover:shadow-md hover:bg-surface"
          >
            {/* Top row: Title & Weight Badge with ContextTooltip */}
            <div className="flex items-start justify-between gap-2 mb-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="text-xs font-semibold text-slate-800 tracking-tight leading-snug truncate">
                  {pillar.title}
                </span>
                {PILLAR_EXPLAINERS[pillar.id] ? (
                  <ContextTooltip
                    title={PILLAR_EXPLAINERS[pillar.id]!.tooltip.title}
                    whatIsIt={PILLAR_EXPLAINERS[pillar.id]!.tooltip.what}
                    howToRead={PILLAR_EXPLAINERS[pillar.id]!.tooltip.normalBenchmark}
                    impactOnMoney={PILLAR_EXPLAINERS[pillar.id]!.tooltip.decisionImpact}
                  />
                ) : null}
              </div>
              <span
                className={`shrink-0 inline-flex items-center text-[11px] font-bold px-2 py-0.5 rounded-full border ${
                  pillar.weightBadgeType === 'reweighted'
                    ? 'bg-sky-50 text-sky-800 border-sky-300'
                    : pillar.weightBadgeType === 'excluded'
                    ? 'bg-amber-50 text-amber-800 border-amber-300'
                    : pillar.weightBadgeType === 'timing'
                    ? 'bg-sky-50 text-blue-800 border-sky-200'
                    : 'bg-slate-100 text-slate-700 border-slate-200'
                }`}
              >
                {pillar.weightText}
              </span>
            </div>

            {/* Plain-Language Subtitle for Beginners */}
            {PILLAR_EXPLAINERS[pillar.id] ? (
              <div className="text-[11px] font-medium text-sky-800/80 mb-2 truncate">
                {PILLAR_EXPLAINERS[pillar.id]!.subtitle}
              </div>
            ) : null}

            {/* Middle: SVG Ring & Giant Score */}
            <div className="flex items-center gap-4 my-1">
              <div className="relative shrink-0 w-20 h-20 flex items-center justify-center">
                <svg className="w-20 h-20 -rotate-90 transform" viewBox="0 0 84 84">
                  {/* Background Track */}
                  <circle
                    cx="42"
                    cy="42"
                    r={radius}
                    stroke="currentColor"
                    strokeWidth={strokeWidth}
                    fill="transparent"
                    className="text-slate-100"
                  />
                  {/* Animated Progress Ring */}
                  {!pillar.isExcluded && (
                    <circle
                      cx="42"
                      cy="42"
                      r={radius}
                      stroke={ringColor.stroke}
                      strokeWidth={strokeWidth}
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeDashoffset}
                      strokeLinecap="round"
                      fill="transparent"
                      className="transition-all duration-700 ease-out"
                      style={{
                        filter: `drop-shadow(0 0 3px ${ringColor.glow})`,
                      }}
                    />
                  )}
                  {pillar.isExcluded && (
                    <circle
                      cx="42"
                      cy="42"
                      r={radius}
                      stroke="#d4d4d8"
                      strokeWidth={strokeWidth}
                      strokeDasharray="4 4"
                      fill="transparent"
                    />
                  )}
                </svg>

                {/* Score Number Centered inside Ring */}
                <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
                  <span className={`text-lg font-black tracking-tight ${ringColor.text}`}>
                    {pillar.displayScore}
                  </span>
                  {!pillar.isExcluded && pillar.score != null && (
                    <span className="text-[11px] font-semibold text-slate-500 -mt-0.5">/ 100</span>
                  )}
                </div>
              </div>

              {/* Score Assessment Summary */}
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-1.5 mb-1">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: ringColor.stroke }}
                  />
                  <span className="text-xs font-bold text-slate-900 truncate">
                    {pillar.isExcluded
                      ? 'Macro Excluded'
                      : pillar.score == null
                      ? 'No Data'
                      : pillar.score >= 70
                      ? 'Strong Conviction'
                      : pillar.score >= 50
                      ? 'Moderate'
                      : pillar.score >= 35
                      ? 'Cautious'
                      : 'High Risk'}
                  </span>
                </div>
                <div className="text-[11px] text-slate-500 line-clamp-2 leading-relaxed">
                  {pillar.drivers}
                </div>
              </div>
            </div>

            {/* Pillar 2 Management Credibility strip */}
            {pillar.id === 'pillar-2-guidance' && showCredibility && (
              <div className="mt-2 rounded-lg border border-edge/50 bg-slate-50/70 px-2.5 py-1.5 text-[11px] flex flex-wrap items-center justify-between gap-1.5">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-slate-600 font-medium">
                    ความน่าเชื่อถือผู้บริหาร:{' '}
                    <strong className="font-mono text-slate-900">
                      {managementCredibilityScore != null ? `${managementCredibilityScore.toFixed(0)}/100` : 'N/A'}
                    </strong>
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-semibold border ${
                      hasCredPenalty
                        ? 'bg-rose-50 text-rose-700 border-rose-200'
                        : hasCredLowConf
                        ? 'bg-slate-100 text-slate-600 border-slate-200'
                        : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    }`}
                  >
                    {hasCredPenalty ? 'หักคะแนน' : hasCredLowConf ? 'หลักฐานน้อย' : 'ไม่หักคะแนน'}
                  </span>
                </div>
                {onViewEarningsCall && (
                  <button
                    type="button"
                    onClick={onViewEarningsCall}
                    className="text-sky-700 hover:text-sky-900 font-semibold hover:underline"
                  >
                    ดู Earnings Call →
                  </button>
                )}
              </div>
            )}

            {/* Bottom: Subtle Status Indicator Bar */}
            <div className="mt-2.5 pt-2 border-t border-edge/40 flex items-center justify-between text-[11px] text-slate-500">
              <span>{pillar.isExcluded ? 'Status: Fenced' : 'Pillar Contribution'}</span>
              <span className="font-semibold text-slate-600">
                {pillar.isExcluded
                  ? 'Non-binding'
                  : pillar.score != null
                  ? `${Math.round(normalizedPct)}% of max`
                  : 'N/A'}
              </span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export default FourPillarBalanceRings
