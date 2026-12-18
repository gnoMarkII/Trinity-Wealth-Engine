import React, { useState } from 'react'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import { StaleDataBanner } from './StaleDataBanner'
import { PolicyRateComparisonBar } from '../../charts/PolicyRateComparisonBar'
import { TrafficLightSubtitle } from '../explainer/TrafficLightSubtitle'
import { formatSpreadDual } from '../explainer/macroFormatters'

interface RateItem {
  country: string
  rate_value?: number
  rateValue?: number
  rate_type?: string
  rateType?: string
  effective_date?: string
  effectiveDate?: string
  previous_rate?: number
  currency?: string
}

interface FedBotRatePairProps {
  ratesData: any
  loading?: boolean
  error?: string | null
  className?: string
}

export const FedBotRatePair: React.FC<FedBotRatePairProps> = ({
  ratesData,
  loading = false,
  error = null,
  className = '',
}) => {
  const [showAllGlobal, setShowAllGlobal] = useState(false)

  if (loading) {
    return (
      <div className={`rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm animate-pulse ${className}`}>
        <div className="h-6 w-48 bg-slate-200 rounded mb-4" />
        <div className="h-32 bg-slate-100 rounded-xl" />
      </div>
    )
  }

  if (error || !ratesData || !Array.isArray(ratesData.rates)) {
    return (
      <div className={`rounded-2xl border border-amber-200 bg-amber-50/60 p-5 text-xs text-amber-900 ${className}`}>
        <div className="font-bold flex items-center gap-1.5">
          <span>⚠️</span>
          <span>Central Bank Policy Rates: ไม่สามารถโหลดข้อมูลได้</span>
        </div>
        <p className="mt-1 text-slate-600">{error || 'ไม่มีข้อมูลอัตราดอกเบี้ยนโยบายจาก BIS'}</p>
      </div>
    )
  }

  const rates: RateItem[] = ratesData.rates || []
  const usRate = rates.find((r) => r.country === 'US')
  const thRate = rates.find((r) => r.country === 'TH')

  const usVal = typeof usRate?.rate_value === 'number' ? usRate.rate_value : typeof usRate?.rateValue === 'number' ? usRate.rateValue : null
  const thVal = typeof thRate?.rate_value === 'number' ? thRate.rate_value : typeof thRate?.rateValue === 'number' ? thRate.rateValue : null

  // Spread from backend dictionary (DO NOT recalculate in UI)
  const spreadVsBot = ratesData.spreads_vs_bot_repo?.['US']
  const effectiveDateUs = usRate?.effective_date || usRate?.effectiveDate || '—'
  const effectiveDateTh = thRate?.effective_date || thRate?.effectiveDate || '—'
  const isStale = Boolean(ratesData.is_stale) || rates.some((r) => Boolean((r as { is_stale?: boolean }).is_stale))

  return (
    <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm ${className}`}>
      {/* Header & Provenance */}
      <div className="space-y-1.5 border-b border-sky-100/70 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <h3 className="basis-56 flex-1 min-w-0 font-bold text-slate-900 text-sm tracking-tight flex flex-wrap items-center gap-2">
            <span>Fed Funds vs BoT 1D Repo (Policy Rate Spread)</span>
          </h3>

          <SourceProvenanceBadge
            origin="provider"
            sourceName={isStale ? 'BIS (ข้อมูลสำรอง)' : 'BIS (Central Banks)'}
            observedAt={ratesData.as_of_date}
            compact
          />
        </div>
        <p className="text-xs text-slate-500">
          เปรียบเทียบอัตราดอกเบี้ยนโยบายสหรัฐฯ กับไทย พร้อมส่วนต่างคำนวณจากระบบ
        </p>
      </div>

      <StaleDataBanner
        isStale={isStale}
        observedAt={ratesData.as_of_date}
        sourceLabel="BIS"
        className="mt-3"
      />

      {/* Paired Two-Rate Comparison */}
      <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
        {/* US Fed Rate */}
        <div className="min-w-0 rounded-xl bg-slate-50 p-3.5 border border-slate-100">
          <div className="flex flex-wrap items-center justify-between gap-1 text-xs mb-1">
            <span className="font-semibold text-slate-800 flex items-center gap-1.5">
              <span>🇺🇸</span>
              <span>Fed Funds Rate</span>
            </span>
            <span className="font-mono text-[11px] text-slate-500">US Fed</span>
          </div>
          <div className="font-mono text-2xl font-extrabold text-slate-900">
            {usVal !== null ? `${usVal.toFixed(2)}%` : 'ไม่มีข้อมูล'}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {usRate?.rate_type || usRate?.rateType || 'Fed Funds Target Range'}
          </div>
          <div className="text-[11px] text-slate-500 font-mono">
            มีผล: {effectiveDateUs}
          </div>
        </div>

        {/* Spread Box */}
        <div className="min-w-0 rounded-xl bg-sky-50/80 p-3.5 border border-sky-200/80 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-1 text-xs mb-1">
              <span className="font-semibold text-sky-900">ส่วนต่าง (US – TH Spread)</span>
            </div>
            <div className="font-mono text-lg sm:text-xl font-extrabold text-sky-900">
              {spreadVsBot !== undefined && spreadVsBot !== null
                ? formatSpreadDual(spreadVsBot)
                : 'ไม่มีข้อมูล'}
            </div>
          </div>
          <div className="text-[11px] text-sky-800 mt-2">
            ส่วนต่างผลตอบแทนที่ดึงดูดหรือกดดันเงินทุนเคลื่อนย้ายระหว่างประเทศ
          </div>
        </div>

        {/* TH BoT Rate */}
        <div className="min-w-0 rounded-xl bg-slate-50 p-3.5 border border-slate-100">
          <div className="flex flex-wrap items-center justify-between gap-1 text-xs mb-1">
            <span className="font-semibold text-slate-800 flex items-center gap-1.5">
              <span>🇹🇭</span>
              <span>BoT 1-Day Repo</span>
            </span>
            <span className="font-mono text-[11px] text-slate-500">ธปท. (BOT)</span>
          </div>
          <div className="font-mono text-2xl font-extrabold text-sky-700">
            {thVal !== null ? `${thVal.toFixed(2)}%` : 'ไม่มีข้อมูล'}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {thRate?.rate_type || thRate?.rateType || 'BOT 1-Day Bilateral Repo'}
          </div>
          <div className="text-[11px] text-slate-500 font-mono">
            มีผล: {effectiveDateTh}
          </div>
        </div>
      </div>

      {/* Plain-Thai Verdict for Policy Rate Spread */}
      {typeof spreadVsBot === 'number' && (
        <div className="mt-3">
          <TrafficLightSubtitle
            status={spreadVsBot >= 200 ? 'warning' : spreadVsBot <= 100 ? 'positive' : 'info'}
            text={
              spreadVsBot >= 200
                ? `สหรัฐฯ ให้ดอกเบี้ยสูงกว่าไทย ${formatSpreadDual(spreadVsBot)}: เงินดอลลาร์ยังมีแรงดึงดูดสูง กดดันค่าเงินบาทและเงินต่างชาติในระยะสั้น`
                : spreadVsBot > 0
                  ? `สหรัฐฯ ให้ดอกเบี้ยสูงกว่าไทย ${formatSpreadDual(spreadVsBot)}: ส่วนต่างอยู่ในระดับปานกลาง`
                  : `ดอกเบี้ยไทยไม่ต่ำกว่าสหรัฐฯ (${formatSpreadDual(spreadVsBot)}): ลดแรงกดดันเงินทุนไหลออก`
            }
          />
        </div>
      )}

      {/* Accordion Toggle for all BIS jurisdictions */}
      <div className="mt-4 border-t border-slate-100 pt-3">
        <button
          type="button"
          onClick={() => setShowAllGlobal(!showAllGlobal)}
          className="flex items-center justify-between w-full text-xs font-semibold text-slate-700 hover:text-sky-700 transition-colors p-1"
        >
          <span className="flex items-center gap-1.5">
            <span>🌐</span>
            <span>{showAllGlobal ? 'ซ่อน' : 'ดู'} อัตราดอกเบี้ยธนาคารกลาง {rates.length} ประเทศทั่วโลก (BIS Board)</span>
          </span>
          <span className="font-mono text-[11px] text-slate-500">{showAllGlobal ? '▲' : '▼'}</span>
        </button>

        {showAllGlobal && (
          <div className="mt-3 pt-2">
            <PolicyRateComparisonBar
              rates={rates as any}
              spreadsVsBotRepo={ratesData.spreads_vs_bot_repo}
              botRepoRate={thVal ?? undefined}
            />
          </div>
        )}
      </div>
    </div>
  )
}
