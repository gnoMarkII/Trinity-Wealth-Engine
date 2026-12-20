import React from 'react'
import { formatPriceStageLabel } from '../../lib/stageLabels'

export interface ThesisFalsifierDTO {
  falsifier_id: string
  metric_name: string
  condition: string
  threshold_value?: number | null
  source_basis?: string
  source_ref?: string | null
  source_quote?: string | null
  narrative_explanation: string
}

export interface PiotroskiBreakdownDTO {
  f_score?: number | null
  profitability_points?: number
  leverage_liquidity_points?: number
  operating_efficiency_points?: number
  is_eligible: boolean
  exclusion_reason?: string | null
  status: string
}

export interface ReverseDCFDTO {
  target_price_12m?: number | null
  upside_12m_pct?: number | null
  intrinsic_value_today?: number | null
  market_implied_growth_pct?: number | null
  market_implied_margin_pct?: number | null
  solver_status?: string
  status: string
  is_eligible: boolean
  exclusion_reason?: string | null
}

export interface TacticalSetupDTO {
  price_stage?: string
  current_price?: number
  atr_14?: number | null
  key_support_level?: number | null
  key_resistance_level?: number | null
  buy_zone_min?: number | null
  buy_zone_max?: number | null
  invalidation_stop_loss?: number | null
  tactical_target_price?: number | null
  tactical_risk_reward_ratio?: number | null
  horizon_timeframe?: string
  status: string
}

export interface InsiderConvictionDTO {
  status: string
  data_status: string
  open_market_p_count_90d?: number
  open_market_p_value_usd?: number
  c_suite_p_count?: number
  open_market_s_count_90d?: number
  open_market_s_value_usd?: number
  insider_buy_range_min?: number | null
  insider_buy_range_max?: number | null
}

export interface DeterministicScorecardDTO {
  core_conviction_score: number
  execution_readiness_score: number
  action_stance: 'ACCUMULATE_NOW' | 'ACCUMULATE_ON_DIP' | 'BREAKOUT_BUY' | 'HOLD_WAIT' | 'REDUCE' | 'INSUFFICIENT_DATA'
  fundamental_quality_score: number | null
  guidance_expectation_score: number | null
  valuation_margin_score: number | null
  coverage_pct: number
  usable_coverage_pct?: number
  verified_coverage_pct?: number
  applicable_pillars_count: number
}

import { EvidenceProvenanceDrawer, type AnalysisEvidenceSnapshotDTO } from './EvidenceProvenanceDrawer'
import { formatPiotroskiScore, piotroskiGroupPoints } from './piotroskiFormat'
import { formatImpliedGrowth } from './impliedGrowth'

interface InstitutionalThesisCardProps {
  scorecard?: DeterministicScorecardDTO | null
  piotroski?: PiotroskiBreakdownDTO | null
  reverseDcf?: ReverseDCFDTO | null
  tactical?: TacticalSetupDTO | null
  insider?: InsiderConvictionDTO | null
  falsifiers?: ThesisFalsifierDTO[] | null
  evidenceSnapshot?: AnalysisEvidenceSnapshotDTO | null
  currencySymbol?: string
  compactFalsifiersHref?: string
}

const STANCE_CONFIG: Record<
  string,
  { label: string; color: string; bg: string; border: string; desc: string }
> = {
  ACCUMULATE_NOW: {
    label: 'ACCUMULATE NOW',
    color: 'text-emerald-700',
    bg: 'bg-emerald-50',
    border: 'border-emerald-200',
    desc: 'High fundamental conviction & optimal execution timing (Within Buy Zone / Stage 2).',
  },
  ACCUMULATE_ON_DIP: {
    label: 'ACCUMULATE ON DIP',
    color: 'text-sky-700',
    bg: 'bg-sky-50',
    border: 'border-sky-200',
    desc: 'Strong fundamental quality, but price is extended. Wait for pullback into Buy Zone.',
  },
  BREAKOUT_BUY: {
    label: 'BREAKOUT BUY',
    color: 'text-blue-700',
    bg: 'bg-blue-50',
    border: 'border-blue-200',
    desc: 'Positive fundamental tailwinds with Stage 2 Momentum Breakout confirmed.',
  },
  HOLD_WAIT: {
    label: 'HOLD & WAIT',
    color: 'text-amber-700',
    bg: 'bg-amber-50',
    border: 'border-amber-200',
    desc: 'Fairly valued or mixed fundamentals. Hold existing position and await catalysts.',
  },
  REDUCE: {
    label: 'REDUCE / EXIT',
    color: 'text-rose-700',
    bg: 'bg-rose-50',
    border: 'border-rose-200',
    desc: 'Weak fundamental forensics, deteriorating guidance, or valuation overextension.',
  },
  INSUFFICIENT_DATA: {
    label: 'INSUFFICIENT DATA',
    color: 'text-slate-600',
    bg: 'bg-slate-100',
    border: 'border-slate-200',
    desc: 'Data coverage is below 60% threshold for institutional evaluation.',
  },
}

export const InstitutionalThesisCard: React.FC<InstitutionalThesisCardProps> = ({
  scorecard,
  piotroski,
  reverseDcf,
  tactical,
  insider,
  falsifiers,
  evidenceSnapshot,
  currencySymbol = '$',
  compactFalsifiersHref,
}) => {
  if (!scorecard) return null

  const fallbackStance = STANCE_CONFIG.INSUFFICIENT_DATA || {
    label: 'INSUFFICIENT DATA',
    color: 'text-slate-600',
    bg: 'bg-slate-100',
    border: 'border-slate-200',
    desc: 'Data coverage is below 60% threshold for institutional evaluation.',
  }
  const stance = STANCE_CONFIG[scorecard.action_stance] || fallbackStance

  return (
    <div className="flow-panel rounded-2xl border border-edge/80 p-6 shadow-sm transition-all animate-card-in">
      {/* Header & Action Stance */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 border-b border-edge/60 pb-5">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-sky-700">Institutional Thesis</span>
            <span
              title={`Usable Coverage: ${scorecard.usable_coverage_pct ?? scorecard.coverage_pct}% | Verified Coverage: ${scorecard.verified_coverage_pct ?? scorecard.coverage_pct}%`}
              className="rounded-full bg-surface border border-edge px-2 py-0.5 text-[11px] font-medium text-slate-500"
            >
              Coverage: {scorecard.usable_coverage_pct ?? scorecard.coverage_pct}%
              {scorecard.verified_coverage_pct != null && scorecard.verified_coverage_pct !== (scorecard.usable_coverage_pct ?? scorecard.coverage_pct) && (
                <span className="text-slate-500 ml-1">(Verified: {scorecard.verified_coverage_pct}%)</span>
              )}
            </span>
          </div>
          <h3 className="mt-1 text-xl font-bold text-slate-900">4-Pillars Investment Committee Engine</h3>
        </div>

        {/* Action Stance Badge */}
        <div className={`rounded-xl border px-4 py-2.5 ${stance.bg} ${stance.border}`}>
          <div className="flex items-center gap-2">
            <div className={`h-2.5 w-2.5 rounded-full ${stance.color.replace('text-', 'bg-')} animate-pulse`} />
            <span className={`text-sm font-extrabold tracking-wide ${stance.color}`}>{stance.label}</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-600 max-w-xs leading-snug">{stance.desc}</p>
        </div>
      </div>

      {/* Dual Scores Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 my-6">
        {/* Core Conviction Score */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Core Conviction Score</span>
            <span className="text-xs text-sky-700 font-medium">Fundamental + Guidance + Valuation</span>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-slate-900">{scorecard.core_conviction_score.toFixed(1)}</span>
            <span className="text-sm font-medium text-slate-500">/ 10.0</span>
          </div>
          <div className="mt-3 h-2 w-full rounded-full bg-slate-200/80 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-500 transition-all duration-500"
              style={{ width: `${Math.min(100, scorecard.core_conviction_score * 10)}%` }}
            />
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2 text-[11px] text-slate-600 font-medium">
            <div>Quality: <span className="font-bold text-slate-900">{scorecard.fundamental_quality_score ?? 'N/A'}</span></div>
            <div>Guidance: <span className="font-bold text-slate-900">{scorecard.guidance_expectation_score ?? 'N/A'}</span></div>
            <div>Valuation: <span className="font-bold text-slate-900">{scorecard.valuation_margin_score ?? 'N/A'}</span></div>
          </div>
        </div>

        {/* Execution Readiness Score */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Execution Readiness</span>
            <span className="text-xs text-sky-700 font-medium">Technicals + S/R + Form 4</span>
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-slate-900">{scorecard.execution_readiness_score.toFixed(1)}</span>
            <span className="text-sm font-medium text-slate-500">/ 10.0</span>
          </div>
          <div className="mt-3 h-2 w-full rounded-full bg-slate-200/80 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-sky-500 to-teal-500 transition-all duration-500"
              style={{ width: `${Math.min(100, scorecard.execution_readiness_score * 10)}%` }}
            />
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 text-[11px] text-slate-600 font-medium">
            <div>Stage: <span className="font-bold text-slate-900">{formatPriceStageLabel(tactical?.price_stage)}</span></div>
            <div>Tactical R:R: <span className="font-bold text-slate-900">{tactical?.tactical_risk_reward_ratio ? `${tactical.tactical_risk_reward_ratio}:1` : 'N/A'}</span></div>
          </div>
        </div>
      </div>

      {/* 4 Pillars Summary Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 my-4">
        {/* Pillar 1: Piotroski */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-3.5">
          <div className="text-[11px] font-medium text-slate-500">Piotroski F-Score</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-xl font-bold text-slate-900">
              {piotroski?.is_eligible ? formatPiotroskiScore(piotroski as unknown as Record<string, unknown>) : 'N/A'}
            </span>
            <span className="text-[11px] uppercase text-slate-500 font-medium">
              {piotroski?.status === 'not_applicable' ? 'Exempt' : piotroski?.status}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500 leading-tight">
            {piotroski?.exclusion_reason || `Prof: ${piotroskiGroupPoints(piotroski as unknown as Record<string, unknown>, 'profitability')}/4 | Lev: ${piotroskiGroupPoints(piotroski as unknown as Record<string, unknown>, 'leverage_liquidity')}/3 | Eff: ${piotroskiGroupPoints(piotroski as unknown as Record<string, unknown>, 'operating_efficiency')}/2`}
          </p>
        </div>

        {/* Pillar 2: Reverse DCF */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-3.5">
          <div className="text-[11px] font-medium text-slate-500">เป้ามูลค่า 12M (DCF) & Implied Growth</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-xl font-bold text-slate-900">
              {reverseDcf?.target_price_12m ? `${currencySymbol}${reverseDcf.target_price_12m}` : 'N/A'}
            </span>
            {reverseDcf?.upside_12m_pct !== undefined && reverseDcf?.upside_12m_pct !== null && (
              <span className={`text-xs font-bold ${reverseDcf.upside_12m_pct >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                {reverseDcf.upside_12m_pct >= 0 ? `+${reverseDcf.upside_12m_pct}%` : `${reverseDcf.upside_12m_pct}%`}
              </span>
            )}
          </div>
          <p className="mt-1 text-[11px] text-slate-500 leading-tight">
            Market Implied Growth: <span className="font-bold text-slate-800">{formatImpliedGrowth(reverseDcf?.market_implied_growth_pct, reverseDcf?.solver_status)}</span>
          </p>
        </div>

        {/* Pillar 3: Tactical Setup */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-3.5">
          <div className="text-[11px] font-medium text-slate-500">Optimal Buy Zone</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-base font-bold text-slate-900">
              {tactical?.buy_zone_min && tactical?.buy_zone_max ? `${currencySymbol}${tactical.buy_zone_min} - ${currencySymbol}${tactical.buy_zone_max}` : 'N/A'}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500 leading-tight">
            Stop: <span className="font-semibold text-rose-700">{tactical?.invalidation_stop_loss ? `${currencySymbol}${tactical.invalidation_stop_loss}` : 'N/A'}</span> | เป้าเทรด 1-3M (Tactical): <span className="font-semibold text-emerald-700">{tactical?.tactical_target_price ? `${currencySymbol}${tactical.tactical_target_price}` : 'N/A'}</span>
          </p>
        </div>

        {/* Pillar 4: Form 4 Insider */}
        <div className="rounded-xl border border-edge/60 bg-surface/80 p-3.5">
          <div className="text-[11px] font-medium text-slate-500">SEC Form 4 Conviction</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-base font-bold text-slate-900 uppercase">
              {insider?.status?.replace('_', ' ') || 'N/A'}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500 leading-tight">
            Code P Buys: <span className="font-bold text-slate-800">{insider?.open_market_p_count_90d || 0}</span> (C-Suite: {insider?.c_suite_p_count || 0})
          </p>
        </div>
      </div>

      {/* Thesis Falsifiers (Kill-Switches) */}
      {falsifiers && falsifiers.length > 0 && (
        compactFalsifiersHref ? (
          <div className="mt-5 rounded-xl border border-rose-200/80 bg-rose-50/50 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <span className="text-rose-700 font-bold shrink-0">🛑 Thesis Falsifiers ({falsifiers.length}):</span>
              <span className="text-slate-700 truncate">
                {falsifiers[0]?.metric_name}: <strong className="text-rose-700">{falsifiers[0]?.condition}</strong>
              </span>
            </div>
            <a
              href={compactFalsifiersHref}
              className="text-rose-700 hover:text-rose-900 font-semibold whitespace-nowrap hover:underline"
            >
              ดูครบทุกข้อ (Tier 5) ↓
            </a>
          </div>
        ) : (
          <div className="mt-6 rounded-xl border border-rose-200 bg-rose-50/70 p-4">
            <div className="flex items-center gap-2 text-rose-800 text-xs font-bold uppercase tracking-wider">
              <span>🛑 Thesis Falsifiers & Invalidation Criteria</span>
            </div>
            <div className="mt-3 space-y-2.5">
              {falsifiers.map((f) => (
                <div key={f.falsifier_id} className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2 border-b border-rose-200/60 pb-2 last:border-0 last:pb-0">
                  <div>
                    <div className="text-xs font-semibold text-slate-900">
                      {f.metric_name}: <span className="text-rose-700 font-bold">{f.condition}</span>
                    </div>
                    <div className="text-[11px] text-slate-600 mt-0.5">{f.narrative_explanation}</div>
                  </div>
                {f.source_ref && (
                  <div className="text-[11px] font-mono text-slate-500 shrink-0">
                    Ref: {f.source_ref}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
        )
      )}

      {/* Manifest-Level Evidence Provenance (Phase 0-5) */}
      <EvidenceProvenanceDrawer snapshot={evidenceSnapshot} />
    </div>
  )
}
