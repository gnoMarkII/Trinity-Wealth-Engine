import type { PiotroskiBreakdownDTO } from '../../../api/types'
import CapitalAllocationYieldMeter from '../CapitalAllocationYieldMeter'
import { ContextTooltip } from '../../macro/explainer/ContextTooltip'
import { formatPiotroskiScore } from '../piotroskiFormat'
import type { CapitalQualityProps, SectorKpisProps } from './types'

interface HealthForensicsPanelProps {
  piotroski?: PiotroskiBreakdownDTO | null
  qualityMetrics?: CapitalQualityProps | null
  dividendYieldPct?: number | null
  netBuybackYieldPct?: number | null
  netShareholderYieldPct?: number | null
  sectorKpis?: SectorKpisProps | null
}

export function HealthForensicsPanel({
  piotroski,
  qualityMetrics,
  dividendYieldPct,
  netBuybackYieldPct,
  netShareholderYieldPct,
  sectorKpis,
}: HealthForensicsPanelProps) {
  return (
    <>
      {/* Forensic Footer: Piotroski F-Score & Capital Quality Strip */}
      {(piotroski || qualityMetrics || netShareholderYieldPct != null) && (
        <div className="rounded-xl border border-sky-200/80 bg-gradient-to-r from-sky-50/70 via-surface to-panel p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-200/50 pb-2">
            <div className="flex items-center gap-2">
              <span className="text-base">🩺</span>
              <span className="text-xs font-bold uppercase tracking-wider text-sky-900">
                Financial Health & Forensics (Piotroski & Capital Quality)
              </span>
              <ContextTooltip
                title="Piotroski F-Score & Capital Quality"
                what="คะแนนตรวจสุขภาพการเงิน 9 ด้าน ครอบคลุมการทำกำไร (Profitability), หนี้สิน/สภาพคล่อง (Leverage), และประสิทธิภาพดำเนินงาน (Operating Efficiency)"
                normalBenchmark="คะแนนเต็ม 9; คะแนน 7-9 = สุขภาพการเงินแกร่งมาก; ต่ำกว่า 3 = เสี่ยงมีปัญหาสภาพคล่องหรือความเสี่ยงสูง"
                decisionImpact="ช่วยคัดกรองไม่ให้เราซื้อ 'หุ้นเน่าราคาถูก (Value Trap)' ที่ตัวเลข P/E ดูถูกแต่กิจการกำลังแย่ลง"
              />
            </div>

            {piotroski?.f_score != null && (
              <div className="flex items-center gap-1.5">
                <span className="text-xs text-slate-600 font-medium">Piotroski F-Score:</span>
                <span className="px-2.5 py-0.5 rounded-full bg-sky-100 text-sky-800 text-xs font-bold border border-sky-200">
                  {formatPiotroskiScore(piotroski)}
                </span>
                <span className="text-[11px] text-slate-500 font-semibold uppercase">
                  ({piotroski.status || 'AVAILABLE'})
                </span>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs">
            {/* ROIC */}
            <div className="bg-surface/80 rounded-lg p-2.5 border border-edge/40">
              <span className="text-slate-500 block text-[11px] uppercase">ROIC (ผลตอบแทนลงทุน)</span>
              <span className="font-bold text-slate-900 text-sm">
                {qualityMetrics?.roic_pct != null ? `${qualityMetrics.roic_pct}%` : 'N/A'}
              </span>
            </div>

            {/* FCF Margin */}
            <div className="bg-surface/80 rounded-lg p-2.5 border border-edge/40">
              <span className="text-slate-500 block text-[11px] uppercase">FCF Margin (กระแสเงินสด)</span>
              <span className="font-bold text-slate-900 text-sm">
                {qualityMetrics?.fcf_margin_pct != null ? `${qualityMetrics.fcf_margin_pct}%` : 'N/A'}
              </span>
            </div>

            {/* FCF Yield */}
            <div className="bg-surface/80 rounded-lg p-2.5 border border-edge/40">
              <span className="text-slate-500 block text-[11px] uppercase">FCF Yield / Mcap</span>
              <span className="font-bold text-slate-900 text-sm">
                {qualityMetrics?.fcf_yield_pct != null ? `${qualityMetrics.fcf_yield_pct}%` : 'N/A'}
              </span>
            </div>

            {/* OCF to Net Income */}
            <div className="bg-surface/80 rounded-lg p-2.5 border border-edge/40">
              <span className="text-slate-500 block text-[11px] uppercase">OCF / Net Income Quality</span>
              <span className="font-bold text-slate-900 text-sm">
                {qualityMetrics?.ocf_to_net_income != null ? `${qualityMetrics.ocf_to_net_income}x` : 'N/A'}
              </span>
            </div>
          </div>

          {/* Infographic 6: Capital Allocation & Shareholder Yield Meter */}
          {(netShareholderYieldPct != null || netBuybackYieldPct != null || dividendYieldPct != null) && (
            <CapitalAllocationYieldMeter
              dividendYieldPct={dividendYieldPct ?? ((netShareholderYieldPct != null && netBuybackYieldPct != null) ? Math.max(0, Number((netShareholderYieldPct - netBuybackYieldPct).toFixed(2))) : (netShareholderYieldPct ?? 0))}
              buybackYieldPct={netBuybackYieldPct}
              netShareholderYieldPct={netShareholderYieldPct}
              fcfYieldPct={qualityMetrics?.fcf_yield_pct}
            />
          )}
        </div>
      )}

      {/* Sector-Specific Operating KPIs */}
      {sectorKpis?.status === 'available' && sectorKpis.kpis && sectorKpis.kpis.length > 0 && (
        <div className="rounded-xl border border-sky-200/80 bg-gradient-to-r from-sky-50/70 via-surface to-panel p-4 space-y-3">
          <div className="flex items-center justify-between border-b border-sky-200/50 pb-2">
            <div className="flex items-center gap-2">
              <span className="text-base">🏭</span>
              <span className="text-xs font-bold uppercase tracking-wider text-sky-900">
                Sector Operating KPIs ({sectorKpis.sector_name || sectorKpis.sector || 'Industry Baseline'})
              </span>
            </div>
            {sectorKpis.sector_health_score != null && (
              <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-sky-100 text-sky-800 border border-sky-200">
                Health Score: {sectorKpis.sector_health_score}/100
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
            {sectorKpis.kpis.map((k, idx) => (
              <div key={idx} className="bg-surface/80 rounded-lg p-2.5 border border-edge/40">
                <div className="flex items-center justify-between gap-1.5">
                  <span className="text-slate-500 block text-[11px] uppercase truncate" title={k.definition || k.name}>
                    {k.name}
                  </span>
                  {k.period_basis && k.period_basis !== 'unknown' && (
                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 text-[10px] font-bold uppercase shrink-0 border border-edge/50">
                      {k.period_basis}
                    </span>
                  )}
                </div>
                <div className="flex items-baseline justify-between mt-1">
                  <span className="font-bold text-slate-900 text-sm">
                    {k.value != null ? `${k.value}${k.unit ? (k.unit === 'percent' || k.unit === '%' ? '%' : ` ${k.unit}`) : ''}` : 'N/A'}
                  </span>
                  {k.benchmark && (
                    <span className="text-[11px] text-slate-500 font-medium">
                      {k.benchmark}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </>
  )
}
