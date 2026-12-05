import React from 'react'
import { ContextTooltip } from './explainer/ContextTooltip'
import { TrafficLightSubtitle } from './explainer/TrafficLightSubtitle'
import { StaleDataBanner } from './cockpit/StaleDataBanner'

export interface TraderClassUI {
  class_name: string
  long_contracts: number
  short_contracts: number
  net_contracts: number
  change_long?: number
  change_short?: number
  pct_of_oi_long?: number
  pct_of_oi_short?: number
}

export interface MetalsCotCardProps {
  commodity: string
  commodityCode: string
  asOfDate: string // Tuesday
  publishedAt: string // Friday
  openInterest: number
  netManagedMoney: number
  percentile52w: number
  managedMoney: TraderClassUI
  swapDealers: TraderClassUI
  producerMerchant: TraderClassUI
  otherReportables?: TraderClassUI
  isStale?: boolean
  className?: string
}

function formatTraderClassBilingual(name: string): string {
  const lower = (name || '').toLowerCase()
  if (lower.includes('managed money')) return 'กองทุนเก็งกำไร (Managed Money)'
  if (lower.includes('swap')) return 'ดีลเลอร์/สถาบัน (Swap Dealers)'
  if (lower.includes('producer') || lower.includes('merchant')) return 'ผู้ผลิต/เหมืองทอง (Producer/Merchant)'
  return name
}

export const MetalsCotCard: React.FC<MetalsCotCardProps> = ({
  commodity,
  asOfDate,
  publishedAt,
  openInterest,
  netManagedMoney,
  percentile52w = 50,
  managedMoney,
  swapDealers,
  producerMerchant,
  isStale = false,
  className = '',
}) => {
  const safeNetMm = typeof netManagedMoney === 'number' && !isNaN(netManagedMoney) ? netManagedMoney : 0
  const isMmBullish = safeNetMm > 0
  const safePercentile = typeof percentile52w === 'number' && !isNaN(percentile52w) ? percentile52w : 0
  const safeOi = typeof openInterest === 'number' && !isNaN(openInterest) ? openInterest : 0

  const crowdingHint =
    safePercentile >= 85
      ? 'แออัดมาก (ระวังแรงขายทำกำไร)'
      : safePercentile <= 30
        ? 'ยังไม่แออัด (ยังมีพื้นที่ซื้อเพิ่ม)'
        : 'ระดับปานกลาง'

  const verdictStatus = !isMmBullish ? 'warning' : safePercentile >= 85 ? 'warning' : 'positive'
  const verdictText = !isMmBullish
    ? 'กองทุนเก็งกำไรถือฝั่งขายสุทธิ (Net Short): แรงเก็งกำไรระยะสั้นยังกดดันราคาทองคำ'
    : safePercentile >= 85
      ? `กองทุนถือฝั่งซื้อหนาแน่นมาก (52W Percentile ${safePercentile.toFixed(1)}%): เสี่ยงผันผวนจากแรงขายทำกำไร ไม่ควรไล่ราคา`
      : `กองทุนเก็งกำไรถือฝั่งซื้อสุทธิ (52W Percentile ${safePercentile.toFixed(1)}%): ภาพรวมยังเป็นบวกและ${crowdingHint}`

  return (
    <div
      className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/80 p-5 shadow-[0_8px_25px_rgba(14,165,233,0.06)] backdrop-blur-md ${className}`}
    >
      {/* Header */}
      <div className="space-y-2 border-b border-sky-100/60 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 basis-56 flex-1 min-w-0">
            <h3 className="font-semibold text-slate-900 tracking-tight">
              สถานะกองทุนทองคำโลก — {commodity.toUpperCase()} Futures Positioning (CFTC COT)
            </h3>
            <ContextTooltip
              title="เรดาร์ส่องไพ่เฮดจ์ฟันด์โลก (CFTC COT Report)"
              whatIsIt="รายงานทางการสหรัฐฯ เปิดเผยสถานะสัญญาซื้อขายล่วงหน้า (Futures) ของกองทุนเก็งกำไรระดับโลกในทองคำ"
              howToRead="ดู Net Managed Money: ฝั่ง Long ชนะ แปลว่ากองทุนมองขึ้น ถ้า Percentile 52w เกิน 85–90% แปลว่าเปิด Long แน่นมาก อาจใกล้จุดกลับตัว"
              impactOnMoney="ช่วยให้เราไม่ไปไล่ซื้อทองคำตอนที่กองทุนทั่วโลกกำลังจ้องทำกำไร"
            />
            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
              รายงานรายสัปดาห์ CFTC
            </span>
            {isStale && (
              <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
                ข้อมูลสำรอง
              </span>
            )}
          </div>

          {/* Date Separation (Tuesday as_of vs Friday published) */}
          <div className="max-w-full">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                As of: {asOfDate} (Tue)
              </span>
              <span className="rounded-md bg-sky-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-700">
                Pub: {publishedAt} (Fri)
              </span>
            </div>
          </div>
        </div>

        <p className="text-xs text-slate-500">
          สถานะสัญญาซื้อขายล่วงหน้าทองคำตลาดโลก (CME / NYMEX) จำแนกตามกลุ่มผู้เล่น
        </p>

        <TrafficLightSubtitle status={verdictStatus} text={verdictText} />
      </div>

      {/* Plain-Thai Scope Note */}
      <StaleDataBanner
        isStale={isStale}
        observedAt={asOfDate}
        sourceLabel="CFTC"
        className="mt-3"
      />

      <div className="mt-3 flex items-start gap-2 rounded-lg bg-slate-50 p-2 text-[11px] text-slate-600 border border-slate-200/70">
        <span className="font-bold text-slate-700 shrink-0">หมายเหตุ:</span>
        <span>
          รายงานนี้แสดงสถานะสัญญาซื้อขายล่วงหน้า (Futures/Options) ไม่ใช่ปริมาณทองคำแท่งในคลัง โดยแยกกองทุนเก็งกำไร (Managed Money) ออกจากดีลเลอร์และผู้ผลิตชัดเจน
        </span>
      </div>

      {/* Key Metric Highlights */}
      <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
        {/* Net Managed Money */}
        <div className="rounded-xl bg-slate-50/80 p-3 border border-slate-100 min-w-0">
          <span className="text-[11px] font-semibold text-slate-600 block">
            สถานะสุทธิกองทุนเก็งกำไร <span className="font-normal text-slate-500">(Managed Money Net)</span>
          </span>
          <p
            className={`font-mono text-xl font-extrabold mt-0.5 ${
              isMmBullish ? 'text-emerald-600' : 'text-rose-600'
            }`}
          >
            {isMmBullish ? `+${safeNetMm.toLocaleString()}` : safeNetMm.toLocaleString()}
          </p>
          <span className="text-[11px] text-slate-500">
            ซื้อ (Long) {(managedMoney?.long_contracts ?? 0).toLocaleString()} • ขาย (Short){' '}
            {(managedMoney?.short_contracts ?? 0).toLocaleString()}
          </span>
        </div>

        {/* 52-Week Percentile */}
        <div className="rounded-xl bg-slate-50/80 p-3 border border-slate-100 min-w-0">
          <span className="text-[11px] font-semibold text-slate-600 block">
            ความแออัดรอบ 1 ปี <span className="font-normal text-slate-500">(52-Week Percentile)</span>
          </span>
          <p className="font-mono text-xl font-extrabold text-sky-800 mt-0.5">
            {safePercentile.toFixed(1)}%
          </p>
          <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-200">
            <div
              className="h-full rounded-full bg-sky-600 transition-all duration-500"
              style={{ width: `${Math.min(100, Math.max(0, safePercentile))}%` }}
            />
          </div>
          <span className="mt-1 block text-[11px] text-slate-500">{crowdingHint}</span>
        </div>

        {/* Total Open Interest */}
        <div className="rounded-xl bg-slate-50/80 p-3 border border-slate-100 min-w-0">
          <span className="text-[11px] font-semibold text-slate-600 block">
            สัญญาคงค้างรวม <span className="font-normal text-slate-500">(Total Open Interest)</span>
          </span>
          <p className="font-mono text-xl font-extrabold text-slate-900 mt-0.5">
            {safeOi.toLocaleString()}
          </p>
          <span className="text-[11px] text-slate-500">จำนวนสัญญาตลาดโลก (CME Contracts)</span>
        </div>
      </div>

      {/* Disaggregated Breakdown Table */}
      <div className="mt-4">
        <h4 className="text-xs font-bold text-slate-700 mb-2">
          จำแนกตามกลุ่มผู้เล่นในตลาด <span className="font-normal text-slate-500">(Disaggregated Trader Classes)</span>
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-100 text-[11px] font-bold text-slate-500">
                <th className="pb-1.5 font-semibold">กลุ่มผู้เล่น (Trader Category)</th>
                <th className="pb-1.5 font-semibold text-right">ซื้อ (Longs)</th>
                <th className="pb-1.5 font-semibold text-right">ขาย (Shorts)</th>
                <th className="pb-1.5 font-semibold text-right">สุทธิ (Net)</th>
                <th className="pb-1.5 font-semibold text-right">เพิ่ม/ลดซื้อ</th>
                <th className="pb-1.5 font-semibold text-right">เพิ่ม/ลดขาย</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {[
                managedMoney || { class_name: 'Managed Money', long_contracts: 0, short_contracts: 0, net_contracts: 0 },
                swapDealers || { class_name: 'Swap Dealers', long_contracts: 0, short_contracts: 0, net_contracts: 0 },
                producerMerchant || { class_name: 'Producer / Merchant', long_contracts: 0, short_contracts: 0, net_contracts: 0 },
              ].map((cls) => {
                const net = cls?.net_contracts ?? 0
                const isNetPos = net >= 0
                return (
                  <tr key={cls.class_name} className="hover:bg-slate-50/60 transition-colors">
                    <td className="py-2 text-slate-800 font-medium font-sans">
                      {formatTraderClassBilingual(cls.class_name)}
                    </td>
                    <td className="py-2 text-right text-slate-700">
                      {(cls.long_contracts ?? 0).toLocaleString()}
                    </td>
                    <td className="py-2 text-right text-slate-700">
                      {(cls.short_contracts ?? 0).toLocaleString()}
                    </td>
                    <td
                      className={`py-2 text-right font-bold ${
                        isNetPos ? 'text-emerald-600' : 'text-rose-600'
                      }`}
                    >
                      {isNetPos ? `+${net.toLocaleString()}` : net.toLocaleString()}
                    </td>
                    <td className="py-2 text-right text-slate-500">
                      {cls.change_long !== undefined ? cls.change_long.toLocaleString() : '—'}
                    </td>
                    <td className="py-2 text-right text-slate-500">
                      {cls.change_short !== undefined ? cls.change_short.toLocaleString() : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
