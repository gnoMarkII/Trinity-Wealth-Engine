import React, { useState } from 'react'
import type {
  MacroDashboardDTO,
  MarketBreadthDTO,
  MarketValuationDTO,
  ThaiFundFlowDTO,
  ThaiHardDataSnapshotDTO,
  ThaiPublicDebtDTO,
  ThaiRetailGoldDTO,
  ThaiYieldCurveDTO,
} from '../../../api/types'
import { DivergingFlowBar } from './DivergingFlowBar'
import { BreadthStackedBar } from './BreadthStackedBar'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import { StaleDataBanner } from './StaleDataBanner'
import { isSyncedAfterEvaluation } from '../../../lib/macroFreshness'
import { ThaiHardDataUpdateModal } from './ThaiHardDataUpdateModal'
import { ContextTooltip } from '../explainer/ContextTooltip'
import { TrafficLightSubtitle } from '../explainer/TrafficLightSubtitle'
import { SectionGuideHeader } from '../explainer/SectionGuideHeader'
import { formatCadenceLabel, formatSpreadDual } from '../explainer/macroFormatters'

interface ThailandMacroSectionProps {
  flow: ThaiFundFlowDTO | null
  gold: ThaiRetailGoldDTO | null
  valuation: MarketValuationDTO | null
  breadth: MarketBreadthDTO | null
  thaiYieldCurve?: ThaiYieldCurveDTO | null
  thaiPublicDebt?: ThaiPublicDebtDTO | null
  thaiHardData?: ThaiHardDataSnapshotDTO | null
  syncingHardData?: boolean
  onSyncHardData?: () => void
  onHardDataUpdated?: (snapshot: ThaiHardDataSnapshotDTO) => void
  aiData?: MacroDashboardDTO | null
  globalPolicyRates?: { as_of_date?: string; spreads_vs_bot_repo?: Record<string, number | null> } | null
  aiLoading?: boolean
  aiError?: string | null
  loading?: boolean
  error?: string | null
}

function formatThb(val: number | null | undefined): string {
  if (val === null || val === undefined || isNaN(val)) return '—'
  return val.toLocaleString('th-TH', { minimumFractionDigits: 0, maximumFractionDigits: 0 })
}

export const ThailandMacroSection: React.FC<ThailandMacroSectionProps> = ({
  flow,
  gold,
  valuation,
  breadth,
  thaiYieldCurve: liveThaiYieldCurve = null,
  thaiPublicDebt: liveThaiPublicDebt = null,
  thaiHardData = null,
  syncingHardData = false,
  onSyncHardData,
  onHardDataUpdated,
  aiData = null,
  loading = false,
  error = null,
}) => {
  const [updateModalOpen, setUpdateModalOpen] = useState(false)
  const [selectedSeriesId, setSelectedSeriesId] = useState<string>('TH_REAL_GDP')

  const thAssessment = aiData?.regional_assessments?.Thailand
  const thState = thAssessment?.economic_state ?? thAssessment?.state ?? 'Unknown'
  const fiscalHealth = thAssessment?.fiscal_health
  const registry = aiData?.observable_registry

  // Public Debt resolution (Live MOF -> AI fiscal_health -> registry)
  const debtObs =
    registry?.['obs_th_debt_to_gdp_mof']?.is_valid === false ? null : registry?.['obs_th_debt_to_gdp_mof']
  const debtTotalObs =
    registry?.['obs_th_public_debt_mof']?.is_valid === false ? null : registry?.['obs_th_public_debt_mof']
  const resolvedDebtToGdp =
    liveThaiPublicDebt?.debt_to_gdp_pct !== undefined && liveThaiPublicDebt?.debt_to_gdp_pct !== null
      ? liveThaiPublicDebt.debt_to_gdp_pct
      : fiscalHealth?.debt_to_gdp_pct !== undefined && fiscalHealth?.debt_to_gdp_pct !== null
        ? fiscalHealth.debt_to_gdp_pct
        : debtObs?.value != null
          ? parseFloat(String(debtObs.value))
          : null
  const resolvedPublicDebtMb =
    liveThaiPublicDebt?.total_debt_thb !== undefined && liveThaiPublicDebt?.total_debt_thb !== null
      ? liveThaiPublicDebt.total_debt_thb / 1e6
      : fiscalHealth?.public_debt_million_thb !== undefined && fiscalHealth?.public_debt_million_thb !== null
        ? fiscalHealth.public_debt_million_thb
        : debtTotalObs?.value != null
          ? parseFloat(String(debtTotalObs.value).replace(/,/g, ''))
          : null
  const statLimit = fiscalHealth?.statutory_limit_pct ?? 70.0
  const debtObsDate = liveThaiPublicDebt?.reporting_month || debtObs?.observed_at || debtTotalObs?.observed_at
  const isDebtSnapshotFallback =
    liveThaiPublicDebt == null && (resolvedDebtToGdp !== null || resolvedPublicDebtMb !== null)
  const isDebtStale = Boolean(liveThaiPublicDebt?.is_stale)

  // ThaiBMA Yield Curve resolution
  const aiYieldCurve = (thAssessment as { thai_yield_curve?: { yield_2y?: number; yield_10y?: number; spread_10y_2y_bps?: number } } | undefined)?.thai_yield_curve
  const y2Obs = registry?.['obs_th_gov_yield_2y']?.is_valid === false ? null : registry?.['obs_th_gov_yield_2y']
  const y10Obs = registry?.['obs_th_gov_yield_10y']?.is_valid === false ? null : registry?.['obs_th_gov_yield_10y']
  const spreadObs =
    registry?.['obs_th_gov_10y_2y_spread']?.is_valid === false ? null : registry?.['obs_th_gov_10y_2y_spread']

  const liveY2 = liveThaiYieldCurve?.yields?.find((y) => y.tenor === '2Y')?.yield_percent ?? null
  const liveY10 = liveThaiYieldCurve?.yields?.find((y) => y.tenor === '10Y')?.yield_percent ?? null
  const liveSpread = liveThaiYieldCurve?.spread_10y_2y_bps ?? null

  const resolvedY2 =
    liveY2 ?? aiYieldCurve?.yield_2y ?? (y2Obs?.value != null ? parseFloat(String(y2Obs.value)) : null)
  const resolvedY10 =
    liveY10 ?? aiYieldCurve?.yield_10y ?? (y10Obs?.value != null ? parseFloat(String(y10Obs.value)) : null)
  const resolvedSpread =
    liveSpread ??
    aiYieldCurve?.spread_10y_2y_bps ??
    (spreadObs?.value != null ? parseFloat(String(spreadObs.value)) : null)
  const yieldCurveObsDate = liveThaiYieldCurve?.observation_date || spreadObs?.observed_at || y10Obs?.observed_at
  const hasLiveThaiYield = liveY2 !== null || liveY10 !== null || liveSpread !== null
  const isThaiYieldFallback =
    !hasLiveThaiYield && (resolvedY2 !== null || resolvedY10 !== null || resolvedSpread !== null)
  const isThaiYieldStale = Boolean(liveThaiYieldCurve?.is_stale)

  // Primary 4 Hard Data cards (Real GDP, Headline CPI, Core CPI, MPI)
  const coreHardRecords = (thaiHardData?.records ?? []).filter((r) =>
    ['TH_REAL_GDP', 'TH_CPI_YOY', 'TH_CORE_CPI_YOY', 'TH_MPI_YOY'].includes(r.series_id)
  )
  const hardDataComplete = thaiHardData?.is_hard_data_complete === true
  // The regime comes from the last macro evaluation; the hard-data cards below may be newer.
  const stateEvaluatedDate = aiData?.evaluated_at ? aiData.evaluated_at.slice(0, 10) : null
  const stateOutdated = isSyncedAfterEvaluation(thaiHardData?.last_synced_at, aiData?.evaluated_at)
  const thDataGaps = (thAssessment?.data_gaps ?? []).filter((g) => typeof g === 'string' && g.trim().length > 0)

  // Verified latest Settrade snapshot fallback (strictly secondary to live provider feeds!)
  const thMarketStance = aiData?.thailand_market_stance
  const setSnapshotDate =
    aiData?.dashboard_indicators?.find((ind) => ind.indicator_id.startsWith('obs_set_'))?.observed_at ||
    (aiData?.evaluated_at ? aiData.evaluated_at.slice(0, 10) : undefined)

  const hasLiveFlow = Boolean(flow && flow.investors && flow.investors.length > 0)
  const fallbackInvestors: ThaiFundFlowDTO['investors'] = []
  if (!hasLiveFlow && thMarketStance?.investor_flow) {
    const inv = thMarketStance.investor_flow
    const entries: Array<[string, number | null | undefined]> = [
      ['นักลงทุนต่างชาติ (Foreign)', inv.foreign_net_mb],
      ['สถาบันในประเทศ (Institution)', inv.institution_net_mb],
      ['บัญชีบริษัทหลักทรัพย์ (Proprietary)', inv.prop_net_mb],
      ['นักลงทุนในประเทศ (Retail)', inv.retail_net_mb],
    ]
    for (const [label, mb] of entries) {
      if (typeof mb === 'number' && Number.isFinite(mb)) {
        fallbackInvestors.push({
          investor_type: label,
          buy_value: 0,
          sell_value: 0,
          net_value: mb * 1_000_000,
        })
      }
    }
  }
  const isFlowFallback = !hasLiveFlow && fallbackInvestors.length > 0
  const effectiveFlow: ThaiFundFlowDTO | null = hasLiveFlow
    ? flow
    : isFlowFallback
      ? {
          market: 'SET',
          as_of: setSnapshotDate || '',
          total_value: 0,
          source: 'Settrade (อ้างอิงรายงาน)',
          is_stale: true,
          investors: fallbackInvestors,
        }
      : null

  const hasLiveValuation = Boolean(
    valuation &&
      ((valuation.pe_ratio != null && valuation.pe_ratio > 0) ||
        (valuation.pbv_ratio != null && valuation.pbv_ratio > 0) ||
        (valuation.dividend_yield != null && valuation.dividend_yield > 0))
  )
  const stanceVal = thMarketStance?.valuation
  const hasSnapshotValuation = Boolean(
    !hasLiveValuation &&
      stanceVal &&
      ((typeof stanceVal.pe_ratio === 'number' && stanceVal.pe_ratio > 0) ||
        (typeof stanceVal.pbv_ratio === 'number' && stanceVal.pbv_ratio > 0) ||
        (typeof stanceVal.dividend_yield === 'number' && stanceVal.dividend_yield > 0))
  )
  const isValuationFallback = hasSnapshotValuation
  const effectiveValuation: MarketValuationDTO | null = hasLiveValuation
    ? valuation
    : isValuationFallback
      ? {
          market: 'SET',
          as_of: setSnapshotDate || '',
          pe_ratio: stanceVal?.pe_ratio ?? null,
          pbv_ratio: stanceVal?.pbv_ratio ?? null,
          dividend_yield: stanceVal?.dividend_yield ?? null,
          turnover_ratio: null,
          market_cap: null,
          source: 'Settrade (อ้างอิงรายงาน)',
          is_stale: true,
        }
      : valuation

  const fallbackBreadthAdRatio = !breadth ? (thMarketStance?.market_breadth?.advance_decline_ratio ?? null) : null
  const hasSettradeFallback =
    isFlowFallback ||
    isValuationFallback ||
    (fallbackBreadthAdRatio != null && Number.isFinite(fallbackBreadthAdRatio))

  const openUpdateFor = (seriesId: string) => {
    setSelectedSeriesId(seriesId)
    setUpdateModalOpen(true)
  }

  return (
    <div className="space-y-6">
      {/* 1. Keyless Thailand Hard Data Panel (Official MOC/OIE/NESDC Auto-Sync + Release Updater) */}
      <div className="rounded-2xl border border-sky-100 bg-white/95 p-5 shadow-sm space-y-4">
        <div className="space-y-2 border-b border-slate-100 pb-3">
          <div className="flex flex-wrap items-start justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 basis-64 flex-1 min-w-0">
              <h2 className="text-base font-bold text-slate-900 tracking-tight">
                🇹🇭 ตัวชี้วัดเศรษฐกิจจริงของไทย (Thailand Hard Data)
              </h2>
              {hardDataComplete ? (
                <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-bold text-emerald-800">
                  ✓ ข้อมูลหลักครบ (GDP + CPI สด)
                </span>
              ) : thState === 'Unknown' ? (
                <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-bold text-amber-900">
                  รออัปเดตตัวเลขประกาศล่าสุด (ไม่ใช้ค่าจำลอง)
                </span>
              ) : null}
              {thState !== 'Unknown' && (
                <span
                  data-testid="thai-regime-badge"
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-bold ${
                    stateOutdated
                      ? 'border-amber-200 bg-amber-50 text-amber-900'
                      : 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  }`}
                >
                  สถานะเศรษฐกิจไทย: {thState}
                  {stateEvaluatedDate ? ` (ประเมิน ${stateEvaluatedDate})` : ''}
                </span>
              )}
              <ContextTooltip
                title="ตัวชี้วัดเศรษฐกิจจริงของไทย (Thailand Hard Data)"
                whatIsIt="ตัวเลขเศรษฐกิจอย่างเป็นทางการของไทย ได้แก่ GDP (สศช.), เงินเฟ้อทั่วไปและเงินเฟ้อพื้นฐาน (ก.พาณิชย์ สำรองด้วย BIS) และ MPI (สศอ.) ซิงก์อัตโนมัติจากหน่วยงานต้นทาง"
                howToRead="ป้ายสีเขียว = ข้อมูลยังอยู่ในกรอบความสด, ป้ายสีเหลือง = เกินรอบรายงาน กดซิงก์อัตโนมัติหรือบันทึกเลขประกาศล่าสุดได้ทันที"
                impactOnMoney="ช่วยให้ AI และนักลงทุนประเมินเศรษฐกิจไทยจากข้อมูลทางการจริงโดยไม่เดาค่า"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {onSyncHardData && (
                <button
                  type="button"
                  onClick={onSyncHardData}
                  disabled={syncingHardData}
                  className="rounded-xl border border-sky-200 bg-sky-50/80 px-3 py-1.5 text-xs font-semibold text-sky-900 shadow-sm hover:bg-sky-100 disabled:opacity-50 transition-colors"
                >
                  {syncingHardData ? 'กำลังซิงก์...' : 'ซิงก์อัตโนมัติ (Keyless)'}
                </button>
              )}
              <button
                type="button"
                onClick={() => openUpdateFor('TH_REAL_GDP')}
                className="rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50 transition-colors"
              >
                อัปเดตตัวเลขประกาศทางการ
              </button>
            </div>
          </div>

          {stateOutdated && thState !== 'Unknown' && (
            <p role="status" className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-900">
              สถานะเศรษฐกิจนี้มาจากรายงานก่อนซิงก์ข้อมูลไทยรอบล่าสุด — รันประเมิน Macro ใหม่เพื่อให้สถานะตรงกับตัวเลขด้านล่าง
            </p>
          )}
          {thDataGaps.length > 0 && (
            <p className="text-[11px] text-amber-900">
              <span className="font-semibold">ข้อมูลที่ขาดในการให้คะแนน:</span> {thDataGaps.join(', ')}
            </p>
          )}

          <p className="text-xs text-slate-500 leading-relaxed">
            <span className="font-semibold text-slate-700">ดูเพื่ออะไร:</span> เช็กการเติบโต GDP และเงินเฟ้อจริงของไทย
            <span className="mx-1.5 text-slate-300">•</span>
            <span className="font-semibold text-slate-700">ซิงก์แบบ Keyless:</span> ระบบดึงจากหน่วยงานต้นทางเองเมื่อข้อมูลเก่ากว่า 24 ชม. ถ้าแหล่งใดล่มจะคงค่าเดิมไว้ และบันทึกเลขประกาศเองได้
            <span className="mx-1.5 text-slate-300">•</span>
            <span className="font-semibold text-slate-700">ซิงก์ล่าสุด:</span>{' '}
            {thaiHardData?.last_synced_at ? new Date(thaiHardData.last_synced_at).toLocaleString('th-TH') : 'ยังไม่เคยซิงก์'}
          </p>
        </div>

        {coreHardRecords.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            {coreHardRecords.map((rec) => {
              const isVerified = rec.is_verified && rec.status === 'verified'
              const isStale = rec.status === 'stale'
              return (
                <div
                  key={rec.series_id}
                  className="min-w-0 overflow-hidden rounded-xl border border-slate-200/80 bg-slate-50/75 p-3.5 flex flex-col justify-between space-y-2"
                >
                  <div className="flex flex-wrap items-start justify-between gap-1.5">
                    <span className="font-semibold text-slate-800 leading-snug break-words min-w-0">{rec.thai_label}</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold shrink-0 ${
                        isVerified
                          ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                          : isStale
                            ? 'border-amber-200 bg-amber-50 text-amber-900'
                            : 'border-slate-200 bg-white text-slate-600'
                      }`}
                    >
                      {isVerified ? 'สด' : isStale ? 'เกินรอบ' : 'รอข้อมูล'}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-baseline justify-between gap-1.5">
                    <span className="font-mono text-xl font-extrabold tabular-nums text-slate-900">
                      {rec.value !== null && rec.value !== undefined ? `${rec.value.toFixed(2)}%` : '—'}
                    </span>
                    {rec.prev !== null && rec.prev !== undefined && (
                      <span className="text-[11px] font-mono text-slate-500">
                        งวดก่อน {rec.prev.toFixed(2)}%
                      </span>
                    )}
                  </div>

                  <div className="text-[11px] text-slate-500 space-y-1 border-t border-slate-200/70 pt-2">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span>{formatCadenceLabel(rec.frequency)}</span>
                      <span className="font-mono">
                        {rec.period || rec.observed_at || 'ยังไม่มีข้อมูล'}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="truncate">
                        {rec.sync_mode === 'keyless_auto' ? 'ซิงก์อัตโนมัติ (แหล่งทางการ)' : 'ประกาศทางการ สศช./พณ.'}
                      </span>
                      {rec.editable && !isVerified && (
                        <button
                          type="button"
                          onClick={() => openUpdateFor(rec.series_id)}
                          className="font-semibold text-sky-700 hover:underline shrink-0"
                        >
                          อัปเดต
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        ) : (
          <div className="rounded-xl border border-amber-200/80 bg-amber-50/60 p-3.5 text-xs text-amber-950">
            สถานะเศรษฐกิจไทย: ยังประเมินไม่ได้ (รอข้อมูล GDP จาก สศช. และ CPI จากกระทรวงพาณิชย์ — กด &ldquo;ซิงก์อัตโนมัติ (Keyless)&rdquo; หรือ &ldquo;อัปเดตตัวเลขประกาศทางการ&rdquo; ด้านบนได้ทันที)
          </div>
        )}
      </div>

      {error && (
        <div
          className={`rounded-xl border p-4 text-xs ${
            hasSettradeFallback
              ? 'border-amber-200 bg-amber-50/80 text-amber-950'
              : 'border-rose-200 bg-rose-50 text-rose-700'
          }`}
        >
          ⚠️ {error}
          {hasSettradeFallback && (
            <span>
              {' '}
              — ระบบแสดงตัวเลข Settrade ล่าสุดที่ยืนยันแล้วจากรายงาน ณ{' '}
              <strong className="font-mono">{setSnapshotDate || 'ล่าสุด'}</strong> ทดแทนชั่วคราว
            </span>
          )}
        </div>
      )}

      {/* 2. Thai Stock Market & Physical Gold (Single Unified Set — ZERO Duplication!) */}
      <div className="space-y-4">
        <SectionGuideHeader
          title="ชีพจรตลาดหุ้นไทยและทองคำรายวัน (SET & GTA)"
          whatText="ดูแรงซื้อขายต่างชาติ ความกว้างตลาด ความถูกแพงของดัชนี SET และราคาทองคำแท่งไทยในชุดเดียว"
          whyText="ช่วยตอบว่าวันนี้ตลาดไทยถูกหรือแพง ใครกำลังซื้อ-ขาย และราคาทองในประเทศอยู่ระดับไหน"
        />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          <DivergingFlowBar flow={effectiveFlow} isFallback={isFlowFallback} loading={loading} />
          <BreadthStackedBar
            breadth={breadth}
            fallbackAdRatio={thMarketStance?.market_breadth?.advance_decline_ratio ?? null}
            fallbackSentiment={thMarketStance?.market_breadth?.sentiment ?? null}
            fallbackAsOf={setSnapshotDate ?? null}
            loading={loading}
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          {/* SET Market Valuation Card */}
          <div className="min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm">
            <div className="space-y-2 border-b border-sky-100/70 pb-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
                  <h3 className="font-bold text-slate-900 text-sm tracking-tight flex flex-wrap items-center gap-2">
                    <span>SET Market Valuation (ความถูกแพงตลาดหุ้นไทย)</span>
                    <span className="font-mono text-[11px] bg-slate-100 text-slate-600 font-semibold px-2 py-0.5 rounded">
                      {effectiveValuation?.market || 'SET'}
                    </span>
                  </h3>
                  <ContextTooltip
                    title="ระดับการประเมินมูลค่าตลาดหุ้นไทย (SET Valuation)"
                    whatIsIt="อัตราส่วนความถูกแพงของดัชนี SET ได้แก่ P/E (ราคาต่อกำไร) และ Dividend Yield (เงินปันผล)"
                    howToRead="P/E ต่ำกว่า 15 เท่า และ Dividend Yield สูงกว่า 3.5% สะท้อนว่าตลาดอยู่ในโซนไม่แพงและมีส่วนเผื่อความปลอดภัย"
                    impactOnMoney="เป็นจังหวะทยอยสะสมหุ้นไทยพื้นฐานดีที่ปันผลสม่ำเสมอสำหรับเงินลงทุนระยะยาว"
                  />
                </div>
                <SourceProvenanceBadge
                  origin="provider"
                  sourceName={isValuationFallback ? 'Settrade (อ้างอิงรายงาน)' : (effectiveValuation?.source || 'Settrade')}
                  observedAt={effectiveValuation?.as_of}
                  compact
                />
              </div>
              <p className="text-xs text-slate-500">
                อัตราส่วนราคาต่อกำไร มูลค่าทางบัญชี และเงินปันผลเฉลี่ยของตลาดหุ้นไทย
              </p>
              {effectiveValuation?.pe_ratio != null && effectiveValuation.pe_ratio > 0 && (
                <TrafficLightSubtitle
                  status={effectiveValuation.pe_ratio <= 16 ? 'positive' : 'neutral'}
                  text={
                    effectiveValuation.pe_ratio <= 16
                      ? `SET Valuation ไม่แพง (P/E ${effectiveValuation.pe_ratio.toFixed(2)}x): ราคาหุ้นเทียบกำไรอยู่ในระดับสมเหตุสมผล มีปันผลรองรับ`
                      : `SET P/E อยู่ที่ ${effectiveValuation.pe_ratio.toFixed(2)}x: ควรเลือกคัดหุ้นรายตัวที่งบแข็งแรง`
                  }
                />
              )}
            </div>

            {isValuationFallback && (
              <div className="mt-3 rounded-xl border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900">
                อ้างอิงจากรายงานล่าสุด ณ{' '}
                <span className="font-mono font-semibold">{setSnapshotDate || 'ล่าสุด'}</span> (Settrade
                สดขัดข้องชั่วคราว — แสดงค่า P/E, P/BV, Dividend Yield ที่ยืนยันแล้ว)
              </div>
            )}

            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">SET P/E Ratio</span>
                <span className="font-mono text-xl font-extrabold text-slate-900 mt-0.5 block">
                  {effectiveValuation?.pe_ratio != null && effectiveValuation.pe_ratio > 0
                    ? `${effectiveValuation.pe_ratio.toFixed(2)}x`
                    : 'รอข้อมูล'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block">ราคาต่อกำไรสุทธิ</span>
              </div>

              <div className="rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">SET P/BV Ratio</span>
                <span className="font-mono text-xl font-extrabold text-slate-900 mt-0.5 block">
                  {effectiveValuation?.pbv_ratio != null && effectiveValuation.pbv_ratio > 0
                    ? `${effectiveValuation.pbv_ratio.toFixed(2)}x`
                    : 'รอข้อมูล'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block">ราคาต่อมูลค่าทางบัญชี</span>
              </div>

              <div className="rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">Dividend Yield</span>
                <span className="font-mono text-xl font-extrabold text-emerald-700 mt-0.5 block">
                  {effectiveValuation?.dividend_yield != null && effectiveValuation.dividend_yield > 0
                    ? `${effectiveValuation.dividend_yield.toFixed(2)}%`
                    : 'รอข้อมูล'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block">อัตราเงินปันผลตอบแทน</span>
              </div>

              <div className="rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">Turnover Ratio</span>
                <span className="font-mono text-xl font-extrabold text-slate-700 mt-0.5 block">
                  {effectiveValuation?.turnover_ratio != null && effectiveValuation.turnover_ratio > 0
                    ? `${effectiveValuation.turnover_ratio.toFixed(2)}%`
                    : 'รอข้อมูล'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block">อัตราการหมุนเวียนซื้อขาย</span>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap justify-between gap-1.5 text-[11px] text-slate-500 border-t border-slate-100 pt-2 font-mono">
              <span>Market Cap รวม:</span>
              <span className="font-semibold text-slate-700">
                {effectiveValuation?.market_cap && effectiveValuation.market_cap > 0
                  ? `${(effectiveValuation.market_cap / 1e12).toFixed(2)} ล้านล้านบาท`
                  : 'รอข้อมูล'}
              </span>
            </div>
          </div>

          {/* GTA Retail Physical Gold Card */}
          <div className="min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm">
            <div className="space-y-1.5 border-b border-sky-100/70 pb-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
                  <h3 className="font-bold text-slate-900 text-sm tracking-tight flex flex-wrap items-center gap-2">
                    <span>ราคาทองคำแท่งและรูปพรรณ (GTA Physical Gold)</span>
                    {gold?.revision && (
                      <span className="font-mono text-[11px] bg-amber-100 text-amber-800 font-semibold px-2 py-0.5 rounded">
                        รอบที่ {gold.revision}
                      </span>
                    )}
                  </h3>
                  <ContextTooltip
                    title="ราคาทองคำแท่งสมาคมค้าทองคำ (GTA Physical Gold)"
                    whatIsIt="ราคาประกาศทางการของทองคำแท่งแท้ 96.5% โดยสมาคมค้าทองคำแห่งประเทศไทย"
                    howToRead="ราคาในไทยคำนวณจาก Gold Spot โลกคูณค่าเงินบาท หากบาทอ่อนค่าจะช่วยพยุงราคาทองในประเทศ"
                    impactOnMoney="ดูควบคู่กับค่าเงินบาทในแท็บความเชื่อมโยง US–TH เพื่อจับจังหวะสะสม"
                  />
                </div>
                <SourceProvenanceBadge
                  origin="provider"
                  sourceName={gold?.is_stale ? 'GTA Thailand (ข้อมูลสำรอง)' : 'GTA Thailand'}
                  observedAt={gold?.announced_at}
                  compact
                />
              </div>
              <p className="text-xs text-slate-500">
                ราคาซื้อขายทองคำแท้ 96.5% ตามประกาศสมาคมค้าทองคำแห่งประเทศไทย
              </p>
            </div>

            <StaleDataBanner
              isStale={gold?.is_stale}
              reason={gold?.stale_reason}
              observedAt={gold?.announced_at}
              sourceLabel="สมาคมค้าทองคำ (GTA)"
              className="mt-3"
            />

            <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl bg-amber-50/70 p-3.5 border border-amber-200/80">
                <span className="font-bold text-amber-900 text-xs block mb-1">ทองคำแท่ง (96.5%)</span>
                <div className="flex items-baseline justify-between">
                  <span className="text-slate-600">ขายออก:</span>
                  <span className="font-mono text-lg font-extrabold text-amber-800">
                    {formatThb(gold?.bar?.sell)} <span className="text-xs font-normal text-slate-500">THB</span>
                  </span>
                </div>
                <div className="flex items-baseline justify-between mt-1 text-slate-600">
                  <span>รับซื้อ:</span>
                  <span className="font-mono font-bold text-slate-800">{formatThb(gold?.bar?.buy)} THB</span>
                </div>
                <div className="mt-2 text-[11px] text-amber-800/80 font-mono border-t border-amber-200/60 pt-1">
                  ส่วนต่างซื้อขาย: {gold?.bar?.sell && gold?.bar?.buy ? `${gold.bar.sell - gold.bar.buy} THB/บาททอง` : '—'}
                </div>
              </div>

              <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-100">
                <span className="font-bold text-slate-800 text-xs block mb-1">ทองรูปพรรณ (96.5%)</span>
                <div className="flex items-baseline justify-between">
                  <span className="text-slate-600">ขายออก:</span>
                  <span className="font-mono text-lg font-extrabold text-slate-900">
                    {formatThb(gold?.ornament?.sell)} <span className="text-xs font-normal text-slate-500">THB</span>
                  </span>
                </div>
                <div className="flex items-baseline justify-between mt-1 text-slate-600">
                  <span>ฐานภาษีรับซื้อ:</span>
                  <span className="font-mono font-bold text-slate-800">{formatThb(gold?.ornament?.buy)} THB</span>
                </div>
                <div className="mt-2 text-[11px] text-slate-500 border-t border-slate-200/60 pt-1">
                  รวมค่ากำเหน็จมาตรฐานสมาคมฯ
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 3. Thai Sovereign Fiscal Health & Bond Yield Curve (2-Col Clean Grouping) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
        {/* Thai Sovereign Fiscal Health */}
        <div className="min-w-0 overflow-hidden rounded-2xl border border-slate-200 bg-white/95 p-5 shadow-sm space-y-4">
          <div className="space-y-2 border-b border-slate-100 pb-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
                <h3 className="text-sm font-bold text-slate-900 tracking-tight">
                  🏛️ ความยั่งยืนทางการคลังและหนี้สาธารณะ (MOF)
                </h3>
                <ContextTooltip
                  title="หนี้สาธารณะต่อ GDP ของไทย"
                  whatIsIt="สัดส่วนหนี้สินรวมของรัฐบาลไทยเทียบกับขนาดเศรษฐกิจ (GDP) เทียบกับเพดานกฎหมาย 70%"
                  howToRead="ยิ่งต่ำกว่า 70% แปลว่ารัฐบาลยังมีพื้นที่ทางการคลังในการกระตุ้นเศรษฐกิจ"
                  impactOnMoney="หากใกล้หรือทะลุเพดานอาจกดดันอันดับเครดิตประเทศและดอกเบี้ยพันธบัตรระยะยาว"
                />
              </div>
              <SourceProvenanceBadge
                origin="provider"
                sourceName={
                  isDebtSnapshotFallback
                    ? 'MOF (อ้างอิงรายงาน)'
                    : isDebtStale
                      ? 'MOF (ข้อมูลสำรอง/ล้าสมัย)'
                      : liveThaiPublicDebt?.source || 'กระทรวงการคลัง (MOF)'
                }
                observedAt={debtObsDate}
                compact
              />
            </div>
            <p className="text-xs text-slate-500">
              ข้อมูลจากสำนักงานบริหารหนี้สาธารณะ กระทรวงการคลัง (สบน.)
            </p>
            {resolvedDebtToGdp !== null && (
              <TrafficLightSubtitle
                status={resolvedDebtToGdp <= statLimit ? 'positive' : 'danger'}
                text={
                  resolvedDebtToGdp <= statLimit
                    ? `วินัยการคลังอยู่ในกรอบ (${resolvedDebtToGdp.toFixed(2)}% ≤ เพดาน ${statLimit.toFixed(0)}%)`
                    : `หนี้สาธารณะเกินเพดานกฎหมาย (${resolvedDebtToGdp.toFixed(2)}% > ${statLimit.toFixed(0)}%)`
                }
              />
            )}
          </div>

          {(isDebtSnapshotFallback || isDebtStale) && (
            <div
              role="status"
              className="rounded-xl border border-amber-200/80 bg-amber-50/75 px-3 py-2 text-[11px] text-amber-900 leading-relaxed"
            >
              {isDebtSnapshotFallback ? (
                <>
                  อ้างอิงจากรายงานล่าสุด ณ <span className="font-mono font-semibold">{debtObsDate || 'ล่าสุด'}</span>{' '}
                  (ฟีดสด สบน./MOF ขัดข้องชั่วคราว)
                </>
              ) : (
                <>
                  ข้อมูลสำรอง/เกินรอบความสด ณ <span className="font-mono font-semibold">{debtObsDate || 'ล่าสุด'}</span>
                  {liveThaiPublicDebt?.stale_reason ? ` — ${liveThaiPublicDebt.stale_reason}` : ' (เว็บ สบน./MOF ขัดข้องชั่วคราวหรือยังไม่ประกาศงวดใหม่)'}
                </>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-100">
              <span className="text-[11px] text-slate-500 block">หนี้สาธารณะต่อ GDP</span>
              <span
                className={`font-mono text-xl font-extrabold mt-0.5 block ${
                  resolvedDebtToGdp !== null && resolvedDebtToGdp <= statLimit
                    ? 'text-emerald-700'
                    : resolvedDebtToGdp !== null
                      ? 'text-rose-700'
                      : 'text-slate-700'
                }`}
              >
                {resolvedDebtToGdp !== null ? `${resolvedDebtToGdp.toFixed(2)}%` : 'รอข้อมูล MOF'}
              </span>
              <span className="text-[11px] text-slate-500 mt-1 block">เพดานกฎหมาย ≤ {statLimit.toFixed(0)}%</span>
            </div>

            <div className="rounded-xl bg-slate-50 p-3.5 border border-slate-100">
              <span className="text-[11px] text-slate-500 block">ยอดหนี้คงค้างรวม</span>
              <span className="font-mono text-xl font-extrabold text-slate-900 mt-0.5 block">
                {resolvedPublicDebtMb !== null ? `${(resolvedPublicDebtMb / 1e6).toFixed(2)} ลล.` : 'รอข้อมูล MOF'}
              </span>
              <span className="text-[11px] text-slate-500 mt-1 block">หน่วย: ล้านล้านบาท</span>
            </div>
          </div>

          {debtObsDate && (
            <div className="flex items-center justify-between text-[11px] text-slate-500 border-t border-slate-100 pt-2 font-mono">
              <span>งวดข้อมูล สบน. (MOF):</span>
              <span className="font-semibold text-slate-700">{debtObsDate}</span>
            </div>
          )}
        </div>

        {/* Thai Government Bond Yield Curve (ThaiBMA) */}
        <div className="min-w-0 overflow-hidden rounded-2xl border border-slate-200 bg-white/95 p-5 shadow-sm space-y-4">
          <div className="space-y-2 border-b border-slate-100 pb-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
                <h3 className="text-sm font-bold text-slate-900 tracking-tight">
                  📈 เส้นผลตอบแทนพันธบัตรรัฐบาลไทย (ThaiBMA)
                </h3>
                <ContextTooltip
                  title="ผลตอบแทนพันธบัตรรัฐบาลไทย (2Y vs 10Y)"
                  whatIsIt="ดอกเบี้ยพันธบัตรรัฐบาลไทยระยะสั้น 2 ปี เทียบกับระยะยาว 10 ปี"
                  howToRead="หาก 10Y สูงกว่า 2Y (Spread เป็นบวก) = เส้นชันปกติ ไม่มีสัญญาณถดถอย"
                  impactOnMoney="ใช้เทียบกับดอกเบี้ยเงินฝากและกองทุนตราสารหนี้ไทย"
                />
              </div>
              <SourceProvenanceBadge
                origin="provider"
                sourceName={
                  isThaiYieldFallback
                    ? 'ThaiBMA (อ้างอิงรายงาน)'
                    : isThaiYieldStale
                      ? 'ThaiBMA (ข้อมูลสำรอง)'
                      : 'สมาคมตลาดตราสารหนี้ไทย (ThaiBMA)'
                }
                observedAt={yieldCurveObsDate}
                compact
              />
            </div>
            <p className="text-xs text-slate-500">
              อัตราผลตอบแทนอ้างอิงจากสมาคมตลาดตราสารหนี้ไทย (ThaiBMA)
            </p>
            {resolvedSpread !== null && (
              <TrafficLightSubtitle
                status={resolvedSpread > 0 ? 'positive' : 'danger'}
                text={
                  resolvedSpread > 0
                    ? `เส้นพันธบัตรไทยชันปกติ (${formatSpreadDual(resolvedSpread)}): ไม่เกิดสัญญาณกลับหัว`
                    : `เส้นพันธบัตรไทยกลับหัว (${formatSpreadDual(resolvedSpread)}): สะท้อนตลาดกังวลเศรษฐกิจชะลอ`
                }
              />
            )}
          </div>

          {(isThaiYieldFallback || isThaiYieldStale) && (
            <div
              role="status"
              className="rounded-xl border border-amber-200/80 bg-amber-50/75 px-3 py-2 text-[11px] text-amber-900 leading-relaxed"
            >
              {isThaiYieldFallback ? (
                <>
                  อ้างอิงจากรายงานล่าสุด ณ <span className="font-mono font-semibold">{yieldCurveObsDate || 'ล่าสุด'}</span>{' '}
                  (ฟีดสด ThaiBMA ขัดข้องชั่วคราว)
                </>
              ) : (
                <>
                  ข้อมูลสำรอง/เกินรอบความสด ณ{' '}
                  <span className="font-mono font-semibold">{yieldCurveObsDate || 'ล่าสุด'}</span>
                  {liveThaiYieldCurve?.stale_reason ? ` — ${liveThaiYieldCurve.stale_reason}` : ''}
                </>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
            <div className="rounded-xl bg-slate-50 p-3 border border-slate-100 min-w-0">
              <span className="text-[11px] text-slate-500 block">พันธบัตร 2 ปี</span>
              <span className="font-mono text-lg font-extrabold text-slate-900 mt-0.5 block">
                {resolvedY2 !== null ? `${resolvedY2.toFixed(2)}%` : '—'}
              </span>
            </div>

            <div className="rounded-xl bg-slate-50 p-3 border border-slate-100 min-w-0">
              <span className="text-[11px] text-slate-500 block">พันธบัตร 10 ปี</span>
              <span className="font-mono text-lg font-extrabold text-slate-900 mt-0.5 block">
                {resolvedY10 !== null ? `${resolvedY10.toFixed(2)}%` : '—'}
              </span>
            </div>

            <div className="rounded-xl bg-slate-50 p-3 border border-slate-100 min-w-0">
              <span className="text-[11px] text-slate-500 block">ส่วนต่าง 10Y–2Y</span>
              <span
                className={`font-mono text-sm font-extrabold mt-0.5 block break-words ${
                  resolvedSpread !== null && resolvedSpread > 0
                    ? 'text-emerald-700'
                    : resolvedSpread !== null && resolvedSpread < 0
                      ? 'text-rose-700'
                      : 'text-slate-700'
                }`}
              >
                {formatSpreadDual(resolvedSpread)}
              </span>
            </div>
          </div>

          {yieldCurveObsDate && (
            <div className="flex items-center justify-between text-[11px] text-slate-500 border-t border-slate-100 pt-2 font-mono">
              <span>ข้อมูล ณ (ThaiBMA):</span>
              <span className="font-semibold text-slate-700">{yieldCurveObsDate}</span>
            </div>
          )}
        </div>
      </div>

      {/* Official Release Updater Modal */}
      <ThaiHardDataUpdateModal
        isOpen={updateModalOpen}
        onClose={() => setUpdateModalOpen(false)}
        records={thaiHardData?.records ?? []}
        initialSeriesId={selectedSeriesId}
        onSaved={(snap) => onHardDataUpdated?.(snap)}
      />
    </div>
  )
}
