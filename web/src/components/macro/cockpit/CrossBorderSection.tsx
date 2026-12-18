import React from 'react'
import { FedBotRatePair } from './FedBotRatePair'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import type {
  GlobalPolicyRatesResponseDTO,
  MacroDashboardDTO,
  ThaiFundFlowDTO,
  ThaiRetailGoldDTO,
  TreasuryYieldCurveDTO,
} from '../../../api/types'
import { SafetyShieldBanner } from '../explainer/SafetyShieldBanner'
import { SectionGuideHeader } from '../explainer/SectionGuideHeader'
import { isIndicatorStale } from '../../../lib/macroFreshness'
import { TrafficLightSubtitle } from '../explainer/TrafficLightSubtitle'
import { formatSpreadDual } from '../explainer/macroFormatters'

interface CrossBorderSectionProps {
  globalPolicyRates: Partial<GlobalPolicyRatesResponseDTO> | null
  yieldCurve: TreasuryYieldCurveDTO | null
  flow: ThaiFundFlowDTO | null
  gold?: ThaiRetailGoldDTO | null
  aiData?: MacroDashboardDTO | null
  loadingPolicy?: boolean
  errorPolicy?: string | null
}

function findIndicatorEntry(
  aiData: MacroDashboardDTO | null | undefined,
  patterns: string[]
): { value: number | null; observedAt: string | null } {
  const inds = aiData?.dashboard_indicators ?? []
  for (const p of patterns) {
    const needle = p.toLowerCase()
    for (const ind of inds) {
      if (isIndicatorStale(ind)) continue // never feed a stale reading into cross-border math
      const hay = `${ind.indicator_id} ${ind.label} ${ind.series_key || ''}`.toLowerCase()
      if (hay.includes(needle)) {
        const m = String(ind.display_value || '').replace(/,/g, '').match(/-?\d+(\.\d+)?/)
        if (m) {
          const val = Number(m[0])
          if (Number.isFinite(val)) return { value: val, observedAt: ind.observed_at || null }
        }
      }
    }
  }
  const reg = aiData?.observable_registry
  if (reg) {
    const entries = Object.entries(reg)
    for (const p of patterns) {
      const needle = p.toLowerCase()
      for (const [k, item] of entries) {
        if (!item || isIndicatorStale(item)) continue
        const hay = `${k} ${item.observable_id || ''} ${item.canonical_name || ''}`.toLowerCase()
        if (hay.includes(needle)) {
          const m = String(item.value ?? '').replace(/,/g, '').match(/-?\d+(\.\d+)?/)
          if (m) {
            const val = Number(m[0])
            if (Number.isFinite(val)) return { value: val, observedAt: item.observed_at || null }
          }
        }
      }
    }
  }
  return { value: null, observedAt: null }
}

export const CrossBorderSection: React.FC<CrossBorderSectionProps> = ({
  globalPolicyRates,
  yieldCurve,
  flow,
  gold = null,
  aiData = null,
  loadingPolicy = false,
  errorPolicy = null,
}) => {
  const foreignRow = flow?.investors?.find(
    (i) => i.investor_type.toLowerCase().includes('foreign') || i.investor_type.includes('ต่างชาติ')
  )
  const liveForeignNet = foreignRow?.net_value
  const hasLiveForeignNet = liveForeignNet != null && Number.isFinite(liveForeignNet)
  const fallbackForeignMb = aiData?.thailand_market_stance?.investor_flow?.foreign_net_mb
  const hasFallbackForeignNet =
    !hasLiveForeignNet && fallbackForeignMb != null && Number.isFinite(fallbackForeignMb)
  const foreignNetMb = hasLiveForeignNet
    ? liveForeignNet / 1e6
    : hasFallbackForeignNet
      ? fallbackForeignMb
      : null
  const hasForeignNet = foreignNetMb !== null
  const foreignNetMil = hasForeignNet ? foreignNetMb.toFixed(1) : null
  const isForeignBuy = hasForeignNet && foreignNetMb > 0
  const isForeignSell = hasForeignNet && foreignNetMb < 0

  const liveUs10y = yieldCurve?.yields?.find((y) => y.maturity === '10 Yr')?.yield_percent ?? null
  const fallbackUs10y = findIndicatorEntry(aiData, ['^tnx', '10-year treasury', 'us_10y'])
  const us10y = liveUs10y ?? fallbackUs10y.value
  const isUs10yFallback = liveUs10y === null && fallbackUs10y.value !== null

  const liveSpread10y2y = yieldCurve?.spread_10y_2y_bps ?? null
  const fallbackSpreadEntry = findIndicatorEntry(aiData, ['t10y2y', '10y-2y'])
  const spread10y2y =
    liveSpread10y2y ?? (fallbackSpreadEntry.value !== null ? Math.round(fallbackSpreadEntry.value * 100) : null)
  const isSpreadFallback = liveSpread10y2y === null && fallbackSpreadEntry.value !== null

  const aiSnapshotDate = aiData?.evaluated_at ? aiData.evaluated_at.slice(0, 10) : null
  const us10yFallbackDate = fallbackUs10y.observedAt || fallbackSpreadEntry.observedAt || aiSnapshotDate

  // Live / snapshot USD/THB, Gold Spot & GTA Thai Gold Bar
  const usdThbEntry = findIndicatorEntry(aiData, ['thb=x', 'usd/thb', 'thb_x'])
  const goldSpotEntry = findIndicatorEntry(aiData, ['gc=f', 'gold futures', 'gold spot'])
  const usdThb = usdThbEntry.value
  const goldSpotUsd = goldSpotEntry.value
  const gtaBarSell = gold?.bar?.sell ?? aiData?.thailand_market_stance?.physical_gold?.bar_sell_thb ?? null
  const isGtaGoldFallback = gold?.bar?.sell == null && gtaBarSell !== null
  const impliedThaiGold =
    usdThb !== null && goldSpotUsd !== null
      ? Math.round((goldSpotUsd * usdThb * 0.965 * 15.244) / 31.1035)
      : null
  const thaiGoldPremium =
    impliedThaiGold !== null && gtaBarSell !== null ? Math.round(gtaBarSell - impliedThaiGold) : null

  return (
    <div className="space-y-6">
      {/* 1. Policy Rate Spread (Fed vs BoT) */}
      <div className="space-y-3">
        <SectionGuideHeader
          title="อัตราดอกเบี้ยนโยบายและส่วนต่าง (Fed vs กนง.)"
          whatText="เทียบดอกเบี้ยมาตรฐานของสหรัฐฯ กับไทยเพื่อดูทิศทางแรงดึงเงินทุนข้ามประเทศ"
          whyText="ถ้าสหรัฐฯ สูงกว่าไทยมาก ดอลลาร์มักแข็งและกดดันค่าเงินบาทกับหุ้นไทย"
          tooltip={{
            title: 'ส่วนต่างอัตราดอกเบี้ย Fed vs BoT (Policy Rate Spread)',
            whatIsIt: 'ส่วนต่างระหว่างอัตราดอกเบี้ยนโยบายของสหรัฐฯ (Fed Funds) กับธนาคารแห่งประเทศไทย (กนง. 1D Repo)',
            howToRead: 'เมื่อสหรัฐฯ ให้ดอกเบี้ยสูงกว่าไทยมาก (Spread เป็นบวกกว้าง) เงินทุนทั่วโลกมักไหลไปพักในดอลลาร์ ทำให้บาทมีแนวโน้มอ่อนค่า',
            impactOnMoney: 'คนไทยที่ซื้อหุ้นต่างประเทศควรดูนโยบาย Hedge ค่าเงิน แต่บาทอ่อนจะช่วยพยุงราคาทองคำแท่งไทย',
          }}
        />

        {/* Single canonical FX Safety Shield on the Cross-Border tab */}
        <SafetyShieldBanner
          type="fx_hedge"
          customMessage="คำแนะนำค่าเงินสำหรับคนไทย: เมื่อลงทุนในสินทรัพย์ต่างประเทศในช่วงที่ดอกเบี้ยสหรัฐฯ สูงกว่าไทยและค่าเงินผันผวน แนะนำเลือกลงทุนผ่านกองทุนที่มีนโยบายป้องกันความเสี่ยงอัตราแลกเปลี่ยน (Hedge FX) เพื่อไม่ให้กำไรจากหุ้นถูกค่าเงินบาทกลืนหายไป"
        />

        <FedBotRatePair
          ratesData={globalPolicyRates}
          loading={loadingPolicy}
          error={errorPolicy}
        />
      </div>

      {/* 2. Capital Flow Transmission & Live Gold FX Mechanism */}
      <div className="space-y-3">
        <SectionGuideHeader
          title="ช่องทางส่งผ่านเงินทุน ค่าเงินบาท และกลไกทองคำไทย"
          whatText="เชื่อมดอกเบี้ยพันธบัตรสหรัฐฯ กับแรงซื้อขายต่างชาติใน SET และแปลงราคาทองโลกเป็นทองไทยด้วยค่าเงินบาทจริง"
          whyText="ช่วยให้เห็นทันทีว่าวันนี้ 'ทองโลก' หรือ 'ค่าเงินบาท' กำลังเป็นตัวขับเคลื่อนราคาทองในไทย"
        />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          {/* Card 1: US Yield vs Thai Foreign Flow */}
          <div className="min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
              <h3 className="text-sm font-semibold text-slate-900 min-w-0">
                US 10Y Yield vs Foreign SET Flow
              </h3>
              <SourceProvenanceBadge origin="deterministic" compact />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="min-w-0 rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">US 10Y Benchmark</span>
                <span className="font-mono text-xl font-extrabold text-slate-900 mt-0.5 block">
                  {us10y !== undefined && us10y !== null ? `${us10y.toFixed(2)}%` : '—'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block font-mono">
                  {spread10y2y !== null && spread10y2y !== undefined
                    ? `10Y-2Y: ${formatSpreadDual(spread10y2y)}`
                    : 'ฐานดอกเบี้ยโลก'}
                </span>
                {(isUs10yFallback || isSpreadFallback) && (
                  <span className="mt-1 inline-flex items-center rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                    อ้างอิงรายงานล่าสุด{us10yFallbackDate ? ` (${us10yFallbackDate})` : ''}
                  </span>
                )}
              </div>

              <div className="min-w-0 rounded-xl bg-slate-50 p-3 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">SET Foreign Net Flow</span>
                <span
                  className={`font-mono text-xl font-extrabold mt-0.5 block ${
                    isForeignBuy
                      ? 'text-emerald-700'
                      : isForeignSell
                        ? 'text-rose-600'
                        : 'text-slate-500'
                  }`}
                >
                  {foreignNetMil !== null ? `${isForeignBuy ? '+' : ''}${foreignNetMil} M` : '—'}
                </span>
                <span className="text-[11px] text-slate-500 mt-1 block">ยอดซื้อขายสุทธิต่างชาติ (ลบ.)</span>
                {hasFallbackForeignNet && (
                  <span className="mt-1 inline-flex items-center rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                    อ้างอิงรายงานล่าสุด{aiSnapshotDate ? ` (${aiSnapshotDate})` : ''}
                  </span>
                )}
              </div>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed bg-sky-50/50 p-2.5 rounded-xl border border-sky-100">
              💡 <strong>กลไกส่งผ่าน:</strong> เมื่อ Yield พันธบัตรสหรัฐฯ ปรับตัวสูงขึ้น ดอลลาร์มีแนวโน้มแข็งค่า ส่งผลให้เกิดแรงกดดันเงินทุนไหลออกจากตลาดเกิดใหม่ (EM Outflow) รวมถึงตลาดหุ้นไทย
            </p>
          </div>

          {/* Card 2: Live Gold Spot × USD/THB vs GTA Thai Gold */}
          <div className="min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/90 p-5 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
              <h3 className="text-sm font-semibold text-slate-900 min-w-0">
                ทองคำโลก × ค่าเงินบาท → ทองคำแท่งไทย (FX Mechanism)
              </h3>
              <SourceProvenanceBadge origin="deterministic" compact />
            </div>

            {/* Live Numbers Plugged Into the Equation */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
              <div className="min-w-0 rounded-xl bg-slate-50 p-2.5 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">1. ทองคำโลก</span>
                <span className="font-mono text-sm font-extrabold text-slate-900 mt-0.5 block">
                  {goldSpotUsd !== null ? `$${goldSpotUsd.toLocaleString(undefined, { maximumFractionDigits: 0 })}` : '—'}
                </span>
                <span className="text-[11px] text-slate-500">USD/oz</span>
              </div>

              <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">2. ค่าเงินบาท</span>
                <span className="font-mono text-sm font-extrabold text-sky-900 mt-0.5 block">
                  {usdThb !== null ? `${usdThb.toFixed(2)} ฿` : '—'}
                </span>
                <span className="text-[11px] text-slate-500">USD/THB</span>
              </div>

              <div className="rounded-xl bg-slate-50 p-2.5 border border-slate-100">
                <span className="text-[11px] text-slate-500 block">3. ราคาตามสูตร</span>
                <span className="font-mono text-sm font-extrabold text-slate-800 mt-0.5 block">
                  {impliedThaiGold !== null ? `${impliedThaiGold.toLocaleString('th-TH')} ฿` : '—'}
                </span>
                <span className="text-[11px] text-slate-500">96.5% โดยประมาณ</span>
              </div>

              <div className="min-w-0 rounded-xl bg-amber-50/70 p-2.5 border border-amber-200/80">
                <span className="text-[11px] text-amber-900 font-semibold block">4. สมาคมฯ จริง</span>
                <span className="font-mono text-sm font-extrabold text-amber-800 mt-0.5 block">
                  {gtaBarSell !== null ? `${gtaBarSell.toLocaleString('th-TH')} ฿` : '—'}
                </span>
                <span className="text-[11px] text-amber-800/80 block">
                  {thaiGoldPremium !== null
                    ? `ส่วนต่าง ${thaiGoldPremium >= 0 ? '+' : ''}${thaiGoldPremium.toLocaleString('th-TH')} ฿`
                    : 'GTA ขายออก'}
                </span>
                {isGtaGoldFallback && (
                  <span className="mt-1 inline-flex items-center rounded border border-amber-300 bg-amber-100/80 px-1.5 py-0.5 text-[10px] font-semibold text-amber-950">
                    อ้างอิงรายงานล่าสุด{aiSnapshotDate ? ` (${aiSnapshotDate})` : ''}
                  </span>
                )}
              </div>
            </div>

            {usdThb !== null && (
              <TrafficLightSubtitle
                status={usdThb >= 35 ? 'warning' : usdThb <= 32.5 ? 'info' : 'neutral'}
                text={
                  usdThb >= 35
                    ? `บาทอ่อน (${usdThb.toFixed(2)} ฿): ค่าเงินบาทกำลังช่วยพยุงราคาทองคำแท่งในไทยให้สูงกว่าตลาดโลก`
                    : usdThb <= 32.5
                      ? `บาทแข็ง (${usdThb.toFixed(2)} ฿): ค่าเงินบาทแข็งอาจทำให้ราคาทองไทยขึ้นช้ากว่าทองโลก`
                      : `ค่าเงินบาทสมดุล (${usdThb.toFixed(2)} ฿): ราคาทองไทยเคลื่อนไหวสอดคล้องกับราคาทองโลก`
                }
              />
            )}

            <div className="text-xs text-slate-600 space-y-1.5">
              <code className="font-mono text-[11px] text-amber-900 block bg-amber-50/60 p-2 rounded-lg border border-amber-200/80">
                ราคาไทย = (Gold Spot × USD/THB × 0.965 × 15.244 / 31.1035) + Premium
              </code>
              <p className="text-[11px] leading-relaxed text-slate-500">
                ราคาทองคำแท่ง 96.5% ในไทยขึ้นกับทั้งราคาทองโลกและอัตราแลกเปลี่ยน USD/THB พร้อมกัน
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
