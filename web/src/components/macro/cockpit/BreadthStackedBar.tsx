import React from 'react'
import type { MarketBreadthDTO } from '../../../api/types'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import { ContextTooltip } from '../explainer/ContextTooltip'
import { TrafficLightSubtitle } from '../explainer/TrafficLightSubtitle'
import { formatBreadthPlain } from '../explainer/macroFormatters'

interface BreadthStackedBarProps {
  breadth: MarketBreadthDTO | null
  fallbackAdRatio?: number | null
  fallbackSentiment?: string | null
  fallbackAsOf?: string | null
  loading?: boolean
  error?: string | null
  className?: string
}

export const BreadthStackedBar: React.FC<BreadthStackedBarProps> = ({
  breadth,
  fallbackAdRatio = null,
  fallbackSentiment = null,
  fallbackAsOf = null,
  loading = false,
  error = null,
  className = '',
}) => {
  if (loading) {
    return (
      <div className={`rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm animate-pulse ${className}`}>
        <div className="h-6 w-48 bg-slate-200 rounded mb-4" />
        <div className="h-32 bg-slate-100 rounded-xl" />
      </div>
    )
  }

  if (error || !breadth) {
    if (fallbackAdRatio != null && Number.isFinite(fallbackAdRatio)) {
      const isBullish = fallbackAdRatio >= 1.2 || fallbackSentiment?.toLowerCase() === 'bullish'
      const isBearish = fallbackAdRatio <= 0.8 || fallbackSentiment?.toLowerCase() === 'bearish'
      const status = isBullish ? 'positive' : isBearish ? 'warning' : 'neutral'
      const ratioText = `${fallbackAdRatio.toFixed(2)}x`
      const plainLabel = isBullish
        ? `หุ้นส่วนใหญ่ปรับขึ้น (${ratioText}): แรงซื้อกระจายตัวดีทั่วตลาด`
        : isBearish
          ? `หุ้นส่วนใหญ่ปรับลง (${ratioText}): แรงขายกดดันกระจายหลายกลุ่ม`
          : `ตลาดแกว่งตัวสมดุล (${ratioText}): หุ้นขึ้นและลงใกล้เคียงกัน`

      return (
        <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm ${className}`}>
          <div className="space-y-2 border-b border-sky-100/70 pb-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
                <h3 className="font-bold text-slate-900 text-sm tracking-tight flex flex-wrap items-center gap-2">
                  <span>SET Market Breadth (ความกว้างตลาด)</span>
                  <span className="font-mono text-[11px] bg-slate-100 text-slate-600 font-semibold px-2 py-0.5 rounded">
                    SET
                  </span>
                </h3>
                <ContextTooltip
                  title="ความกว้างตลาดหุ้นไทย (Market Breadth / A/D Ratio)"
                  whatIsIt="อัตราส่วนจำนวนหุ้นที่ราคาขึ้นเทียบกับหุ้นที่ราคาลงทั้งกระดาน (Advance / Decline)"
                  howToRead="เกิน 1.2x = หุ้นส่วนใหญ่ขึ้นกระจายตัวดี, ต่ำกว่า 0.8x = หุ้นส่วนใหญ่ถูกขายกดดัน"
                  impactOnMoney="ช่วยเช็กว่าดัชนีขึ้นจริงทั้งตลาด หรือแค่ลากหุ้นใหญ่ไม่กี่ตัว"
                />
              </div>

              <SourceProvenanceBadge
                origin="provider"
                sourceName="Settrade (อ้างอิงรายงาน)"
                observedAt={fallbackAsOf || undefined}
                compact
              />
            </div>

            <p className="text-xs text-slate-500">
              สัดส่วนจำนวนหุ้นที่ราคาขึ้น เสมอตัว และปรับลงทั้งตลาด
            </p>

            <TrafficLightSubtitle status={status} text={plainLabel} />
          </div>

          <div className="mt-3 rounded-xl border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900">
            อ้างอิงจากรายงานล่าสุด ณ <span className="font-mono font-semibold">{fallbackAsOf || 'ล่าสุด'}</span>{' '}
            (Settrade สดขัดข้องชั่วคราว — แสดงค่า A/D Ratio ที่ยืนยันแล้ว)
          </div>

          <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2">
            <div className="text-xs text-slate-600">สัดส่วนหุ้นขึ้นต่อหุ้นลง (A/D Ratio):</div>
            <div className="flex items-baseline gap-1.5 font-mono">
              <span className="text-xl font-extrabold text-slate-900">{ratioText}</span>
              <span
                className={`text-[11px] font-bold uppercase rounded px-1.5 py-0.5 ${
                  isBullish
                    ? 'bg-emerald-100 text-emerald-800'
                    : isBearish
                      ? 'bg-rose-100 text-rose-800'
                      : 'bg-slate-100 text-slate-700'
                }`}
              >
                {isBullish ? 'Bullish Breadth' : isBearish ? 'Bearish Breadth' : 'Neutral'}
              </span>
            </div>
          </div>

          <p className="mt-3 rounded-xl border border-slate-200/80 bg-slate-50 px-3 py-2.5 text-[11px] text-slate-600 leading-relaxed">
            จำนวนหุ้นขึ้น / เสมอ / ลง รายตัว (Gainers / Unchanged / Losers) จะกลับมาแสดงอัตโนมัติเมื่อฟีดสด Settrade
            กลับมาเชื่อมต่อได้ปกติ (ระบบไม่จำลองจำนวนหุ้นรายตัว)
          </p>
        </div>
      )
    }

    return (
      <div className={`rounded-2xl border border-amber-200 bg-amber-50/60 p-5 text-xs text-amber-900 ${className}`}>
        <div className="font-bold flex items-center gap-1.5">
          <span>⚠️</span>
          <span>SET Market Breadth: ไม่สามารถโหลดข้อมูลได้</span>
        </div>
        <p className="mt-1 text-slate-600">{error || 'ไม่มีข้อมูลการกระจายตัวของราคาหุ้นจาก Settrade'}</p>
      </div>
    )
  }

  const gainers = typeof breadth.gainers === 'number' ? breadth.gainers : 0
  const losers = typeof breadth.losers === 'number' ? breadth.losers : 0
  const unchanged = typeof breadth.unchanged === 'number' ? breadth.unchanged : 0
  const total = gainers + losers + unchanged

  if (total === 0) {
    return (
      <div className={`rounded-2xl border border-amber-200/80 bg-amber-50/60 p-5 text-xs text-amber-900 ${className}`}>
        <div className="font-bold flex items-center gap-1.5">
          <span>⏳</span>
          <span>SET Market Breadth: อยู่ระหว่างรอเชื่อมต่อข้อมูลความกว้างตลาด</span>
        </div>
        <p className="mt-1 text-slate-600">
          ยังไม่มีข้อมูลสัดส่วนหุ้นขึ้น/ตกรายวันจากตลาดหลักทรัพย์แห่งประเทศไทย (SET)
        </p>
      </div>
    )
  }

  const gainPct = (gainers / total) * 100
  const unchPct = (unchanged / total) * 100
  const lossPct = (losers / total) * 100
  const breadthInfo = formatBreadthPlain(gainers, losers)
  const adRatio = breadthInfo.ratioText

  return (
    <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm ${className}`}>
      {/* Header & Provenance */}
      <div className="space-y-2 border-b border-sky-100/70 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 basis-52 flex-1 min-w-0">
            <h3 className="font-bold text-slate-900 text-sm tracking-tight flex flex-wrap items-center gap-2">
              <span>SET Market Breadth (ความกว้างตลาด)</span>
              <span className="font-mono text-[11px] bg-slate-100 text-slate-600 font-semibold px-2 py-0.5 rounded">
                {breadth.market || 'SET'}
              </span>
            </h3>
            <ContextTooltip
              title="ความกว้างตลาดหุ้นไทย (Market Breadth / A/D Ratio)"
              whatIsIt="อัตราส่วนจำนวนหุ้นที่ราคาขึ้นเทียบกับหุ้นที่ราคาลงทั้งกระดาน (Advance / Decline)"
              howToRead="เกิน 1.2x = หุ้นส่วนใหญ่ขึ้นกระจายตัวดี, ต่ำกว่า 0.8x = หุ้นส่วนใหญ่ถูกขายกดดัน"
              impactOnMoney="ช่วยเช็กว่าดัชนีขึ้นจริงทั้งตลาด หรือแค่ลากหุ้นใหญ่ไม่กี่ตัว"
            />
          </div>

          <SourceProvenanceBadge
            origin="provider"
            sourceName="Settrade"
            observedAt={breadth.as_of}
            compact
          />
        </div>

        <p className="text-xs text-slate-500">
          สัดส่วนจำนวนหุ้นที่ราคาขึ้น เสมอตัว และปรับลงทั้งตลาด
        </p>

        <TrafficLightSubtitle
          status={breadthInfo.status}
          text={breadthInfo.plainLabel}
        />
      </div>

      {/* A/D Ratio metric */}
      <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-xs text-slate-600">
          สัดส่วนหุ้นขึ้นต่อหุ้นลง (A/D Ratio):
        </div>
        <div className="flex items-baseline gap-1.5 font-mono">
          <span className="text-xl font-extrabold text-slate-900">{adRatio}</span>
          <span className={`text-[11px] font-bold uppercase rounded px-1.5 py-0.5 ${
            losers > 0 && gainers / losers >= 1.2
              ? 'bg-emerald-100 text-emerald-800'
              : losers > 0 && gainers / losers <= 0.8
              ? 'bg-rose-100 text-rose-800'
              : 'bg-slate-100 text-slate-700'
          }`}>
            {losers > 0 && gainers / losers >= 1.2 ? 'Bullish Breadth' : losers > 0 && gainers / losers <= 0.8 ? 'Bearish Breadth' : 'Neutral'}
          </span>
        </div>
      </div>

      {/* 100% Stacked Bar */}
      <div className="mt-3">
        <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100 flex shadow-inner">
          <div
            style={{ width: `${gainPct}%` }}
            className="bg-emerald-500 transition-all duration-500"
            title={`บวก: ${gainers} ตัว (${gainPct.toFixed(1)}%)`}
          />
          <div
            style={{ width: `${unchPct}%` }}
            className="bg-slate-300 transition-all duration-500"
            title={`เสมอ: ${unchanged} ตัว (${unchPct.toFixed(1)}%)`}
          />
          <div
            style={{ width: `${lossPct}%` }}
            className="bg-rose-500 transition-all duration-500"
            title={`ลบ: ${losers} ตัว (${lossPct.toFixed(1)}%)`}
          />
        </div>
      </div>

      {/* Breakdown counters */}
      <div className="mt-3 grid grid-cols-3 gap-2 text-center text-xs">
        <div className="rounded-lg bg-emerald-50/70 p-2 border border-emerald-100">
          <span className="text-[11px] text-emerald-800 block">ขึ้น (Gainers)</span>
          <span className="font-mono text-base font-extrabold text-emerald-700">{gainers}</span>
          <span className="text-[11px] text-slate-500 block font-mono">({gainPct.toFixed(1)}%)</span>
        </div>
        <div className="rounded-lg bg-slate-50 p-2 border border-slate-100">
          <span className="text-[11px] text-slate-600 block">เสมอ (Unchanged)</span>
          <span className="font-mono text-base font-extrabold text-slate-700">{unchanged}</span>
          <span className="text-[11px] text-slate-500 block font-mono">({unchPct.toFixed(1)}%)</span>
        </div>
        <div className="rounded-lg bg-rose-50/70 p-2 border border-rose-100">
          <span className="text-[11px] text-rose-800 block">ลง (Losers)</span>
          <span className="font-mono text-base font-extrabold text-rose-700">{losers}</span>
          <span className="text-[11px] text-slate-500 block font-mono">({lossPct.toFixed(1)}%)</span>
        </div>
      </div>
    </div>
  )
}
