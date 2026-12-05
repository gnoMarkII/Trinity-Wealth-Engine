import React from 'react'
import type { CommodityVolSnapshotDTO } from '../../api/types'
import { ContextTooltip } from './explainer/ContextTooltip'
import { StaleDataBanner } from './cockpit/StaleDataBanner'

interface CommodityVolCardProps {
  indices: CommodityVolSnapshotDTO[]
  className?: string
}

const REGIME_BADGE_STYLE: Record<string, { bg: string; text: string; border: string; label: string }> = {
  complacent: { bg: 'bg-emerald-50', text: 'text-emerald-800', border: 'border-emerald-200', label: 'นิ่งมาก (Complacent)' },
  normal: { bg: 'bg-sky-50', text: 'text-sky-800', border: 'border-sky-200', label: 'ปกติ (Normal)' },
  elevated: { bg: 'bg-amber-50', text: 'text-amber-800', border: 'border-amber-200', label: 'แกว่งสูง (Elevated)' },
  extreme_panic: { bg: 'bg-rose-50', text: 'text-rose-800', border: 'border-rose-200', label: 'ผันผวนแรง (Extreme Panic)' },
}

const SYMBOL_THAI_LABEL: Record<string, string> = {
  GVZ: 'ทองคำ',
  VXSLV: 'แร่เงิน',
  OVX: 'น้ำมันดิบ',
}

export const CommodityVolCard: React.FC<CommodityVolCardProps> = ({ indices, className = '' }) => {
  if (!indices || indices.length === 0) return null
  const staleIndices = indices.filter((idx) => idx.is_stale)

  return (
    <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/80 p-5 shadow-[0_8px_25px_rgba(14,165,233,0.06)] backdrop-blur-md ${className}`}>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-sky-100/70 pb-3">
        <div>
          <h3 className="text-base font-bold text-slate-900 tracking-tight flex flex-wrap items-center gap-2">
            <span>เรดาร์ความผันผวนสินค้าโภคภัณฑ์ (Commodity Volatility Radar)</span>
            <ContextTooltip
              title="ดัชนีความผันผวนสินค้าโภคภัณฑ์ (GVZ / OVX / VXSLV)"
              whatIsIt="ดัชนีวัดความคาดหวังความผันผวน 30 วันล่วงหน้า (VIX ของสินค้าโภคภัณฑ์) จาก CBOE เช่น GVZ = ทองคำ, OVX = น้ำมันดิบ"
              howToRead="ค่าปกติของ GVZ อยู่แถว 15–20 หากพุ่งเกิน 30 แปลว่าตลาดตกใจกลัววิกฤตสงครามหรือเงินเฟ้ออย่างรุนแรง"
              impactOnMoney="ช่วงที่ความผันผวนต่ำ (Complacent/Normal) เป็นจังหวะที่ดีในการสะสมทองคำประกันความเสี่ยง ไม่ควรรอให้พุ่งแล้วค่อยไล่ซื้อ"
            />
            <span className="rounded-full bg-sky-100 text-sky-800 text-[11px] font-semibold px-2.5 py-0.5">
              ความผันผวน 30 วัน (CBOE IV)
            </span>
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            วัดความเหวี่ยงตัวล่วงหน้า 30 วันของ ทองคำ (GVZ), แร่เงิน (VXSLV) และน้ำมันดิบ (OVX) เทียบสถิติรอบ 1 ปี (52W Percentile)
          </p>
        </div>
      </div>

      <StaleDataBanner
        isStale={staleIndices.length > 0}
        reason={staleIndices.find((i) => i.stale_reason)?.stale_reason}
        observedAt={staleIndices[0]?.close_date}
        sourceLabel={`Cboe (${staleIndices.map((i) => i.index_symbol).join(', ')})`}
        className="mb-3"
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {indices.map((idx) => {
          const regime = (idx.regime_label ? REGIME_BADGE_STYLE[idx.regime_label] : undefined) || {
            bg: 'bg-slate-100',
            text: 'text-slate-700',
            border: 'border-slate-200',
            label: idx.regime_label || 'N/A',
          }

          const changePts = idx.change_1d_points !== null && idx.change_1d_points !== undefined
            ? `${idx.change_1d_points >= 0 ? '+' : ''}${idx.change_1d_points.toFixed(2)} pts`
            : 'N/A'

          const thaiAsset = SYMBOL_THAI_LABEL[idx.index_symbol?.toUpperCase()]

          return (
            <div
              key={idx.index_symbol}
              className="rounded-xl border border-slate-100 bg-slate-50/80 p-4 transition-all duration-150 hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="text-sm font-bold text-slate-900">
                  {thaiAsset ? `${thaiAsset} ` : ''}
                  <span className="font-mono text-slate-600">{thaiAsset ? `(${idx.index_symbol})` : idx.index_symbol}</span>
                </span>
                <span className={`rounded-md border px-2 py-0.5 text-[11px] font-bold ${regime.bg} ${regime.text} ${regime.border}`}>
                  {regime.label}
                </span>
              </div>

              <div className="mt-1 text-[11px] text-slate-500 truncate" title={idx.underlying_instrument}>
                {idx.underlying_instrument}
              </div>

              <div className="mt-3 flex items-baseline justify-between gap-2">
                <div>
                  <span className="font-mono text-2xl font-bold text-slate-900">
                    {typeof idx.implied_volatility === 'number' && !isNaN(idx.implied_volatility)
                      ? `${idx.implied_volatility.toFixed(2)}%`
                      : 'N/A'}
                  </span>
                  <span className="ml-1 text-[11px] font-semibold text-slate-500">IV</span>
                </div>
                <div className={`font-mono text-xs font-semibold ${
                  (idx.change_1d_points ?? 0) >= 0 ? 'text-rose-600' : 'text-emerald-600'
                }`}>
                  {changePts}
                </div>
              </div>

              <div className="mt-3 flex items-center justify-between border-t border-slate-200/80 pt-2 text-[11px]">
                <span className="text-slate-500">เทียบสถิติรอบ 1 ปี (52W):</span>
                <span className="font-mono font-bold text-sky-700">
                  {idx.percentile_52w !== null && idx.percentile_52w !== undefined
                    ? `${idx.percentile_52w.toFixed(1)}%`
                    : 'N/A (< 100d)'}
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-slate-500 mt-1">
                <span>ข้อมูลปิด ณ (Close):</span>
                <span className="inline-flex items-center gap-1.5 font-mono">
                  {idx.is_stale && (
                    <span className="rounded border border-amber-200 bg-amber-50 px-1 py-0.5 font-sans text-[10px] font-semibold text-amber-900">
                      ข้อมูลสำรอง
                    </span>
                  )}
                  <span>{idx.close_date}</span>
                </span>
              </div>
            </div>
          )
        })}
      </div>

      <div className="mt-3 text-[11px] text-slate-500 flex items-start gap-1.5">
        <span className="shrink-0">ℹ️</span>
        <span>
          วัดความคาดหวังความผันผวนล่วงหน้า 30 วันจากออปชัน ETF (GLD, SLV, USO — Implied Volatility) และจัดระดับสถานะเทียบกับสถิติย้อนหลัง 52 สัปดาห์ (52-Week Percentile)
        </span>
      </div>
    </div>
  )
}
