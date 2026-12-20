import { useState } from 'react'
import type { AtomicMarketSnapshotDTO, EarningsCallNoteItem, DeterministicScorecardDTO } from '../../api/types'

export interface ScorecardProps extends Omit<Partial<DeterministicScorecardDTO>, 'action_stance'> {
  action_stance?: string
  macro_alignment_status?: 'tailwind' | 'neutral' | 'headwind' | string
  macro_headwind_penalty?: number | null
}

export interface PortfolioContextProp {
  is_held: boolean
  portfolio_id?: string
  units?: number
  avg_cost?: number | null
  unrealized_pnl_pct?: number | null
  current_weight_pct?: number | null
  bucket_id?: string | null
  position_action_hint?: string | null
}

export interface ThesisDeltaProp {
  previous_analysis_date: string
  price_change_pct?: number | null
  conviction_score_delta?: number | null
  previous_action_stance?: string | null
  current_action_stance?: string | null
  target_price_change_pct?: number | null
  f_score_delta?: number | null
  breached_falsifiers?: string[]
}
import PriceSpectrumGauge from './PriceSpectrumGauge'
import FourPillarBalanceRings from './FourPillarBalanceRings'
import { ContextTooltip } from '../macro/explainer/ContextTooltip'
import {
  AlertTriangleIcon,
  BookOpenIcon,
  BriefcasePortfolioIcon,
  CpuIcon,
  MicStageIcon,
  RefreshIcon,
  ScaleIcon,
  ShieldCheckIcon,
  TargetIcon,
} from '../ui/AppIcons'

export interface Props {
  scorecard: ScorecardProps | null | undefined
  baseCaseSummary?: string
  narrativeAnalysis?: string
  latestEarningsCall?: EarningsCallNoteItem | null
  atomicSnapshot?: AtomicMarketSnapshotDTO | null
  currentPrice?: number | null
  portfolioContext?: PortfolioContextProp | null
  thesisDelta?: ThesisDeltaProp | null
  onViewEarningsCall?: () => void
  onOpenProvenance?: () => void
  hasProvenance?: boolean
  reverseDcf?: any
  tactical?: any
  currencySymbol?: string
  dataQualityFlags?: string[]
}

import { getStanceBadgeStyle } from './executiveThesisHelpers'

export default function ExecutiveThesisHero({
  scorecard,
  baseCaseSummary,
  narrativeAnalysis,
  latestEarningsCall,
  atomicSnapshot,
  currentPrice,
  portfolioContext,
  thesisDelta,
  onViewEarningsCall,
  onOpenProvenance,
  hasProvenance = false,
  reverseDcf,
  tactical,
  currencySymbol = '$',
  dataQualityFlags,
}: Props) {
  const [isNarrativeExpanded, setIsNarrativeExpanded] = useState(false)
  const stanceInfo = getStanceBadgeStyle(scorecard?.action_stance)
  const conviction = scorecard?.core_conviction_score
  const readiness = scorecard?.execution_readiness_score
  const resolvedPrice =
    atomicSnapshot?.analysis_price ??
    currentPrice ??
    tactical?.current_price ??
    null

  return (
    <div className="flow-panel rounded-2xl border border-edge/80 p-6 shadow-sm transition-all animate-card-in space-y-6">
      {/* Infographic 1: Valuation & Tactical Execution Spectrum Gauge */}
      {resolvedPrice != null && (
        <PriceSpectrumGauge
          currentPrice={resolvedPrice}
          targetPrice12m={reverseDcf?.target_price_12m}
          upside12mPct={reverseDcf?.upside_12m_pct}
          intrinsicValue={reverseDcf?.intrinsic_value_today}
          buyZoneMin={tactical?.buy_zone_min}
          buyZoneMax={tactical?.buy_zone_max}
          isInBuyZone={tactical?.is_in_buy_zone}
          stopLoss={tactical?.invalidation_stop_loss}
          currency={currencySymbol}
          actionStance={scorecard?.action_stance || 'HOLD_WAIT'}
          stanceReason={scorecard?.action_stance_reason}
        />
      )}
      {/* Top Header: Stance Hero & Summary Badges */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-edge/60 pb-5">
        <div className="flex flex-wrap items-center gap-3">
          {resolvedPrice == null && (
            <div className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full border text-xs font-bold tracking-wider uppercase ${stanceInfo.bg}`}>
              <span className={`w-2.5 h-2.5 rounded-full ${stanceInfo.dot} animate-pulse`} />
              <span>{stanceInfo.label}</span>
            </div>
          )}

          <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface border border-edge/70 text-xs font-medium text-slate-700">
            <span className="text-slate-500">Business Conviction:</span>
            <span className="font-mono tabular-nums font-bold text-slate-900">
              {scorecard?.business_conviction_score != null
                ? `${scorecard.business_conviction_score.toFixed(1)} / 10`
                : (conviction != null ? `${conviction.toFixed(1)} / 10` : 'N/A')}
            </span>
            <ContextTooltip
              title="Business Conviction (ความเชื่อมั่นทางธุรกิจ)"
              what="คะแนนความแข็งแกร่งของตัวธุรกิจ ประเมินจากคุณภาพพื้นฐานงบการเงิน (55%) และความน่าเชื่อถือในการทำตามสัญญาของผู้บริหาร (45%)"
              normalBenchmark="> 7.0 ถือว่าธุรกิจแข็งแกร่งมาก ป้อมปราการสูง; ต่ำกว่า 5.0 ควรระวังความเสี่ยง"
              decisionImpact="ใช้ตอบคำถามว่า 'บริษัทนี้เป็นกิจการที่ดีน่าถือครองหรือไม่' โดยยังไม่นำราคาตลาดมาคิด"
            />
          </div>

          <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface border border-edge/70 text-xs font-medium text-slate-700">
            <span className="text-slate-500">Investment Conviction:</span>
            <span className="font-mono tabular-nums font-bold text-slate-900">
              {scorecard?.investment_conviction_score != null
                ? `${scorecard.investment_conviction_score.toFixed(1)} / 10`
                : 'N/A (Informational Valuation)'}
            </span>
            <ContextTooltip
              title="Investment Conviction (ความน่าลงทุน)"
              what="คะแนนความน่าซื้อ วัดจากคุณภาพธุรกิจ (40%) + ความคาดหวังผลประกอบการ (30%) + ส่วนเผื่อความปลอดภัยของราคาประเมินมูลค่า (30%)"
              normalBenchmark="> 7.5 ถือว่าทั้งพื้นฐานและราคาอยู่ในจุดที่น่าเข้าลงทุนมาก"
              decisionImpact="เป็นตัวชี้นำหลักว่าควรซื้อ ถือ หรือชะลอการลงทุน โดยรวมมิติมูลค่าและความถูกแพงไว้แล้ว"
            />
          </div>

          <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-surface border border-edge/70 text-xs font-medium text-slate-700">
            <span className="text-slate-500">Execution Readiness:</span>
            <span className="font-mono tabular-nums font-bold text-slate-900">{readiness != null ? `${readiness.toFixed(1)} / 10` : 'N/A'}</span>
            <ContextTooltip
              title="Execution Readiness (ความพร้อมของจังหวะเวลา)"
              what="ความพร้อมเชิงเทคนิคและกระแสเงินทุน วัดจากวงจรราคาหุ้น 4 สเตจ, แนวรับแนวต้าน และการเคลื่อนไหวของผู้บริหาร (Insider Buying)"
              normalBenchmark="Stage 2 พร้อม Setup ดี = คะแนน 8-10 (จังหวะเปิดสถานะที่ได้เปรียบสูงสุด)"
              decisionImpact="ตอบคำถามว่า 'ควรเคาะซื้อเดี๋ยวนี้เลย หรือควรตั้งรับรอตอนราคาย่อตัวลงมา'"
            />
          </div>

          {/* Macro Regime Alignment Badge */}
          {scorecard?.macro_alignment_status && (
            <div
              className={`flex items-center gap-1.5 px-3 py-1 rounded-full border text-xs font-medium ${
                scorecard.macro_alignment_status === 'tailwind'
                  ? 'bg-emerald-500/10 text-emerald-800 border-emerald-300'
                  : scorecard.macro_alignment_status === 'headwind'
                  ? 'bg-rose-500/10 text-rose-800 border-rose-300'
                  : 'bg-slate-100 text-slate-700 border-slate-200'
              }`}
              title={
                scorecard.macro_alignment_status === 'headwind' && scorecard.macro_headwind_penalty
                  ? `Macro Regime Headwind (Penalty: -${scorecard.macro_headwind_penalty} pts applied to Conviction)`
                  : `Macro Regime Alignment: ${scorecard.macro_alignment_status.toUpperCase()}`
              }
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  scorecard.macro_alignment_status === 'tailwind'
                    ? 'bg-emerald-500'
                    : scorecard.macro_alignment_status === 'headwind'
                    ? 'bg-rose-500'
                    : 'bg-slate-400'
                }`}
              />
              <span className="capitalize font-semibold">{scorecard.macro_alignment_status} Macro</span>
              {scorecard.macro_headwind_penalty ? (
                <span className="font-mono tabular-nums text-[11px] text-rose-600 font-bold">(-{scorecard.macro_headwind_penalty})</span>
              ) : null}
            </div>
          )}

          {resolvedPrice == null && atomicSnapshot?.analysis_price != null ? (
            <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-sky-50/60 border border-sky-200 text-xs font-medium text-sky-800" title={`Price Source: ${atomicSnapshot.price_source} | Session: ${atomicSnapshot.market_session_status || 'closed'}`}>
              <span className="text-sky-600 font-normal">Analysis close:</span>
              <span className="font-mono tabular-nums font-bold">{currencySymbol}{atomicSnapshot.analysis_price.toFixed(2)}</span>
              <span className="font-mono text-[11px] text-sky-500">({atomicSnapshot.analysis_price_as_of})</span>
            </div>
          ) : resolvedPrice == null && currentPrice != null ? (
            <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-sky-50/60 border border-sky-200 text-xs font-medium text-sky-800">
              <span className="text-sky-600 font-normal">Price:</span>
              <span className="font-mono tabular-nums font-bold">{currencySymbol}{currentPrice.toFixed(2)}</span>
            </div>
          ) : null}

          {resolvedPrice == null && scorecard?.action_stance_reason && (
            <span className="text-xs text-slate-500 italic max-w-md truncate">
              {scorecard.action_stance_reason}
            </span>
          )}
        </div>

        {hasProvenance && onOpenProvenance && (
          <button
            onClick={onOpenProvenance}
            className="self-start sm:self-auto text-xs font-semibold px-3 py-1.5 rounded-xl border border-sky-200 bg-sky-50/80 text-section-accent hover:bg-sky-100 flex items-center gap-1.5 transition-colors shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            title="ตรวจสอบ SHA-256 CAS Evidence Manifest"
          >
            <ShieldCheckIcon className="h-3.5 w-3.5" />
            <span>Evidence Provenance</span>
          </button>
        )}
      </div>

      {/* Mismatch & Stale & Reweighting Alert Banners */}
      {atomicSnapshot?.price_sync_status === 'quote_ohlcv_mismatch' && (
        <div className="mt-4 rounded-xl border border-amber-300 bg-amber-50/90 p-3 text-xs text-amber-900 flex items-start gap-2 shadow-sm">
          <AlertTriangleIcon className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <span className="font-bold">Price Synchronization Alert:</span> Live quote differs from unadjusted OHLCV Close. Analysis is strictly anchored to EOD Close ({atomicSnapshot.latest_ohlcv_close != null ? `${currencySymbol}${atomicSnapshot.latest_ohlcv_close.toFixed(2)}` : 'N/A'} as of {atomicSnapshot.latest_ohlcv_date}).
          </div>
        </div>
      )}

      {atomicSnapshot?.data_freshness_status && atomicSnapshot.data_freshness_status !== 'fresh' && (
        <div className="mt-3 rounded-xl border border-amber-300 bg-amber-50/90 p-3 text-xs text-amber-900 flex items-center justify-between shadow-sm">
          <div className="flex items-center gap-2">
            <RefreshIcon className="h-3.5 w-3.5 text-amber-700 shrink-0" />
            <span>
              <strong>Data Freshness Notice:</strong> OHLCV data is delayed by <strong>{atomicSnapshot.missing_trading_sessions || 1} trading session(s)</strong> (Latest: {atomicSnapshot.actual_latest_session_date || atomicSnapshot.latest_ohlcv_date}, Expected: {atomicSnapshot.expected_latest_session_date || 'Latest Session'}) — Active buy stances disabled.
            </span>
          </div>
          <span className="px-2 py-0.5 rounded bg-amber-200 text-amber-900 text-[11px] font-bold uppercase">
            {atomicSnapshot.data_freshness_status.replace('_', ' ')}
          </span>
        </div>
      )}

      {scorecard?.reweighting_metadata && (
        <div className="mt-3 rounded-xl border border-sky-200 bg-sky-50/75 p-3 text-xs text-sky-950 flex items-center justify-between shadow-sm">
          <div className="flex items-center gap-2">
            <ScaleIcon className="h-4 w-4 text-section-accent shrink-0" />
            <span>
              <strong>Scorecard Reweighted:</strong> {scorecard.reweighting_metadata.reason || 'Valuation non-actionable'} — Weighting dynamically adjusted to Fundamental{' '}
              <strong>
                {scorecard.reweighting_metadata.weights_used?.fundamental != null
                  ? `${scorecard.reweighting_metadata.weights_used.fundamental <= 1 ? Math.round(scorecard.reweighting_metadata.weights_used.fundamental * 100) : Math.round(scorecard.reweighting_metadata.weights_used.fundamental)}%`
                  : '55%'}
              </strong>{' '}
              / Expectations{' '}
              <strong>
                {scorecard.reweighting_metadata.weights_used?.expectations != null
                  ? `${scorecard.reweighting_metadata.weights_used.expectations <= 1 ? Math.round(scorecard.reweighting_metadata.weights_used.expectations * 100) : Math.round(scorecard.reweighting_metadata.weights_used.expectations)}%`
                  : '45%'}
              </strong>.
            </span>
          </div>
          <span className="px-2 py-0.5 rounded bg-sky-100 text-sky-900 text-[11px] font-bold uppercase">
            Decontaminated
          </span>
        </div>
      )}

      {/* Breached Falsifiers Banner */}
      {thesisDelta?.breached_falsifiers && thesisDelta.breached_falsifiers.length > 0 && (
        <div className="mt-3 rounded-xl border border-rose-300 bg-rose-50/90 p-3 text-xs text-rose-900 flex items-start gap-2 shadow-sm">
          <AlertTriangleIcon className="h-4 w-4 text-rose-600 shrink-0 mt-0.5" />
          <div>
            <span className="font-bold">Thesis Invalidation Alert (Breached Falsifiers):</span>
            <ul className="list-disc list-inside mt-1 space-y-0.5">
              {thesisDelta.breached_falsifiers.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* Portfolio Context & Thesis Evolution Row */}
      {(portfolioContext?.is_held || thesisDelta) && (
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* Portfolio Position Context */}
          {portfolioContext?.is_held ? (
            <div className="rounded-xl border border-sky-200 bg-sky-50/60 p-3 flex items-center justify-between text-xs text-sky-950 shadow-sm">
              <div className="flex items-center gap-2.5">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-white border border-sky-200 text-section-accent shrink-0">
                  <BriefcasePortfolioIcon className="h-4 w-4" />
                </span>
                <div>
                  <div className="font-bold flex items-center gap-2">
                    <span>Portfolio Holding</span>
                    <span className="text-[11px] px-2 py-0.5 rounded-full bg-sky-100 text-sky-800 font-semibold border border-sky-200">
                      {(() => {
                        const hint = (portfolioContext.position_action_hint || '').toUpperCase()
                        if (hint === 'WAIT_DO_NOT_ENTER' || hint === 'HOLD_WAIT') return 'ถือต่อ — ยังไม่เพิ่ม'
                        if (hint === 'ACCUMULATE' || hint === 'BUY' || hint === 'ADD_ON_DIP') return 'ทยอยสะสมเพิ่มได้'
                        if (hint === 'REDUCE' || hint === 'TRIM' || hint === 'TAKE_PROFIT') return 'พิจารณาทยอยลดสัดส่วน'
                        if (hint === 'EXIT' || hint === 'SELL' || hint === 'CUT_LOSS') return 'พิจารณาลด/ปิดสถานะ'
                        return portfolioContext.position_action_hint?.replace(/_/g, ' ') || 'HELD'
                      })()}
                    </span>
                  </div>
                  <div className="font-mono tabular-nums text-[11px] text-sky-800/80 mt-0.5">
                    {portfolioContext.units != null ? Number(portfolioContext.units.toFixed(4)).toLocaleString('en-US', { maximumFractionDigits: 4 }) : 'N/A'} units @ {portfolioContext.avg_cost != null ? `${currencySymbol}${portfolioContext.avg_cost.toFixed(2)}` : 'N/A'} • Weight: {portfolioContext.current_weight_pct != null ? `${portfolioContext.current_weight_pct.toFixed(1)}%` : 'N/A'}
                  </div>
                </div>
              </div>
              {portfolioContext.unrealized_pnl_pct != null && (
                <div className={`font-mono tabular-nums font-bold text-sm ${portfolioContext.unrealized_pnl_pct >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {portfolioContext.unrealized_pnl_pct >= 0 ? '+' : ''}{portfolioContext.unrealized_pnl_pct.toFixed(1)}%
                </div>
              )}
            </div>
          ) : (
            <div className="rounded-xl border border-edge/60 bg-surface/60 p-3 flex items-center gap-2 text-xs text-slate-500 shadow-sm">
              <BriefcasePortfolioIcon className="h-4 w-4 text-slate-500 shrink-0" />
              <span>No current position in active portfolio ({portfolioContext?.position_action_hint?.replace(/_/g, ' ') || 'Not Held'}).</span>
            </div>
          )}

          {/* Thesis Evolution Delta */}
          {thesisDelta && (
            <div className="rounded-xl border border-edge/80 bg-surface/80 p-3 flex items-center justify-between text-xs text-slate-800 shadow-sm">
              <div className="flex items-center gap-2.5">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-white border border-edge text-section-accent shrink-0">
                  <RefreshIcon className="h-4 w-4" />
                </span>
                <div>
                  <div className="font-bold text-slate-900 flex items-center gap-1.5">
                    <span>Thesis Delta</span>
                    <span className="font-mono text-[11px] text-slate-500 font-normal">vs {thesisDelta.previous_analysis_date}</span>
                  </div>
                  <div className="font-mono tabular-nums text-[11px] text-slate-600 mt-0.5 flex items-center gap-3">
                    {thesisDelta.price_change_pct != null && (
                      <span>Price: <strong className={thesisDelta.price_change_pct >= 0 ? 'text-emerald-700' : 'text-rose-700'}>{thesisDelta.price_change_pct >= 0 ? '+' : ''}{thesisDelta.price_change_pct.toFixed(1)}%</strong></span>
                    )}
                    {thesisDelta.conviction_score_delta != null && (
                      <span>Conviction: <strong className={thesisDelta.conviction_score_delta >= 0 ? 'text-emerald-700' : 'text-rose-700'}>{thesisDelta.conviction_score_delta >= 0 ? '+' : ''}{thesisDelta.conviction_score_delta.toFixed(1)}</strong></span>
                    )}
                    {thesisDelta.f_score_delta != null && thesisDelta.f_score_delta !== 0 && (
                      <span>F-Score: <strong>{thesisDelta.f_score_delta >= 0 ? '+' : ''}{thesisDelta.f_score_delta}</strong></span>
                    )}
                  </div>
                </div>
              </div>
              {thesisDelta.current_action_stance && (
                <span className="text-[11px] font-bold px-2 py-0.5 rounded border border-edge bg-surface text-slate-700">
                  {thesisDelta.previous_action_stance ? `${thesisDelta.previous_action_stance} ➔ ` : ''}{thesisDelta.current_action_stance}
                </span>
              )}
            </div>
          )}
        </div>
      )}

      {/* Infographic 3: 4-Pillar Scorecard SVG Circular Progress Rings */}
      <FourPillarBalanceRings
        fundamentalScore={scorecard?.fundamental_quality_score}
        guidanceScore={scorecard?.guidance_expectation_score}
        valuationScore={scorecard?.valuation_margin_score}
        executionReadiness={readiness}
        isReweighted={Boolean(scorecard?.reweighting_metadata)}
        reweightingMetadata={scorecard?.reweighting_metadata}
        hasAnalystRevisionOnly={scorecard?.management_guidance_score == null && scorecard?.analyst_expectations_score != null}
        executionBreakdown={scorecard?.execution_score_breakdown}
        managementCredibilityScore={scorecard?.management_credibility_score}
        dataQualityFlags={dataQualityFlags}
        onViewEarningsCall={onViewEarningsCall}
      />

      {/* AI Synthesis & Narrative Analysis Block */}
      <div className="space-y-4 pt-1">
        {(baseCaseSummary || narrativeAnalysis) && (
          <div className="surface-inset rounded-xl p-5 space-y-3.5 shadow-sm">
            <div className="flex items-center justify-between border-b border-edge/60 pb-2.5">
              <div className="flex items-center gap-2">
                <CpuIcon className="h-4 w-4 text-section-accent shrink-0" />
                <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                  AI Synthesis &amp; Core Narrative (บทวิเคราะห์เจาะลึกโดย AI)
                </span>
              </div>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-sky-100 text-sky-900 font-bold border border-sky-200">
                AI Sourced
              </span>
            </div>

            {baseCaseSummary && (
              <div className="space-y-1">
                <span className="text-[11px] font-bold text-slate-600 uppercase tracking-wider flex items-center gap-1.5">
                  <TargetIcon className="h-3.5 w-3.5 text-section-accent shrink-0" />
                  <span>Base Case Summary</span>
                  <span className="font-normal text-slate-500">(สมมติฐานหลัก)</span>
                </span>
                <p className="text-[14px] leading-relaxed text-slate-800 whitespace-pre-line">
                  {baseCaseSummary}
                </p>
              </div>
            )}

            {narrativeAnalysis && (
              <div className="space-y-1.5 pt-2 border-t border-edge/40">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-bold text-slate-600 uppercase tracking-wider flex items-center gap-1.5">
                    <BookOpenIcon className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                    <span>In-Depth Narrative Analysis (การสังเคราะห์ข้อมูลเชิงคุณภาพและข่าวสาร):</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => setIsNarrativeExpanded(!isNarrativeExpanded)}
                    className="text-[11px] font-semibold text-section-accent hover:text-blue-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded"
                  >
                    {isNarrativeExpanded ? '▲ ย่อบทวิเคราะห์' : '▼ ขยายอ่านบทวิเคราะห์เต็ม'}
                  </button>
                </div>
                <div className={`prose prose-sm max-w-none text-slate-800 leading-relaxed whitespace-pre-line text-[13px] ${isNarrativeExpanded ? '' : 'line-clamp-4'}`}>
                  {narrativeAnalysis}
                </div>
              </div>
            )}
          </div>
        )}

        {latestEarningsCall && (
          <div className="rounded-xl bg-gradient-to-r from-sky-50/70 via-surface to-panel border border-sky-200/80 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 shadow-sm">
            <div className="flex items-start gap-3">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-white border border-sky-200 text-section-accent shrink-0 mt-0.5">
                <MicStageIcon className="h-4 w-4" />
              </span>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold text-slate-900">Earnings Call Highlights ({latestEarningsCall.period})</span>
                  <span className="px-2 py-0.5 rounded bg-sky-100 text-sky-900 text-[11px] font-bold">AI Sourced</span>
                </div>
                <p className="text-xs text-slate-600 line-clamp-2 mt-1">
                  {latestEarningsCall.highlights.replace(/^[#\s*-]+/gm, '').slice(0, 180)}...
                </p>
              </div>
            </div>
            {onViewEarningsCall && (
              <button
                onClick={onViewEarningsCall}
                className="self-end sm:self-center px-3 py-1.5 rounded-lg bg-section-accent hover:bg-blue-900 text-white text-xs font-semibold whitespace-nowrap transition-colors shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
              >
                ดูฉบับเต็ม →
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
