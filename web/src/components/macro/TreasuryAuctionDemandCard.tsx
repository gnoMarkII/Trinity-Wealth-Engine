import React, { useState } from 'react'
import type { AuctionDemandSnapshotDTO } from '../../api/types'
import { ContextTooltip } from './explainer/ContextTooltip'
import { TrafficLightSubtitle } from './explainer/TrafficLightSubtitle'
import { StaleDataBanner } from './cockpit/StaleDataBanner'

interface TreasuryAuctionDemandCardProps {
  demandNote?: AuctionDemandSnapshotDTO | null
  demandBill?: AuctionDemandSnapshotDTO | null
  className?: string
}

export const TreasuryAuctionDemandCard: React.FC<TreasuryAuctionDemandCardProps> = ({
  demandNote,
  demandBill,
  className = '',
}) => {
  const [selectedTab, setSelectedTab] = useState<'Note' | 'Bill'>('Note')
  const activeDemand = selectedTab === 'Note' ? demandNote : demandBill

  if (!demandNote && !demandBill) return null

  const btc = activeDemand?.latest_bid_to_cover_ratio
  const priorMean = activeDemand?.prior_mean_bid_to_cover
  const delta = activeDemand?.demand_delta

  return (
    <div className={`min-w-0 overflow-hidden rounded-2xl border border-sky-100 bg-white/80 p-5 shadow-[0_8px_25px_rgba(14,165,233,0.06)] backdrop-blur-md ${className}`}>
      <div className="mb-4 space-y-2 border-b border-sky-100/70 pb-3">
        <div className="flex flex-wrap items-start justify-between gap-2.5">
          <h3 className="basis-60 flex-1 min-w-0 text-base font-bold text-slate-900 tracking-tight flex flex-wrap items-center gap-2">
            <span>ผลประมูลพันธบัตรสหรัฐฯ (US Treasury Auction Demand)</span>
            <ContextTooltip
              title="อัตราการจองซื้อพันธบัตรสหรัฐฯ (Auction Bid-to-Cover)"
              whatIsIt="อัตราส่วนยอดจองซื้อของนักลงทุนเทียบกับจำนวนพันธบัตรที่กระทรวงการคลังสหรัฐฯ นำมาประมูล"
              howToRead="เกิน 2.5 เท่า (เขียว) = นักลงทุนแย่งกันซื้อ รัฐบาลกู้เงินสบาย, ต่ำกว่า 2.3 เท่า (เหลือง) = นักลงทุนเริ่มลังเล ดอกเบี้ยอาจต้องขยับขึ้น"
              impactOnMoney="ถ้าการประมูลล้มเหลวหรือความต้องการต่ำ ดอกเบี้ยจะพุ่ง กดดันตลาดหุ้นทั่วโลก"
            />
            <span className="rounded-full bg-sky-100 text-sky-800 text-[11px] font-semibold px-2.5 py-0.5">
              ข้อมูลคลังสหรัฐฯ
            </span>
            {activeDemand?.is_stale && (
              <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
                ข้อมูลสำรอง
              </span>
            )}
          </h3>

          <div className="inline-flex max-w-full flex-wrap rounded-lg border border-sky-200/80 bg-slate-100/80 p-1">
            <button
              type="button"
              className={`rounded px-3 py-1 text-xs font-semibold transition-colors ${
                selectedTab === 'Note' ? 'bg-white text-sky-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
              onClick={() => setSelectedTab('Note')}
            >
              รุ่น 10 ปี (10-Year Note)
            </button>
            <button
              type="button"
              className={`rounded px-3 py-1 text-xs font-semibold transition-colors ${
                selectedTab === 'Bill' ? 'bg-white text-sky-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
              onClick={() => setSelectedTab('Bill')}
            >
              รุ่น 3 เดือน (13-Week Bill)
            </button>
          </div>
        </div>

        <p className="text-xs text-slate-500">
          ยอดจองซื้อประมูลพันธบัตรสหรัฐฯ รอบล่าสุด เทียบกับค่าเฉลี่ยย้อนหลัง 8 รอบก่อนหน้า
        </p>

        {btc !== null && btc !== undefined && (
          <TrafficLightSubtitle
            status={btc >= 2.5 ? 'positive' : btc <= 2.3 ? 'warning' : 'neutral'}
            text={
              btc >= 2.5
                ? `รัฐบาลสหรัฐฯ กู้เงินได้สบาย (Bid-to-Cover ${btc.toFixed(2)}x): นักลงทุนทั่วโลกยังแย่งกันซื้อพันธบัตรอย่างมั่นใจ`
                : btc <= 2.3
                ? `นักลงทุนเริ่มชะลอการซื้อ (Bid-to-Cover ${btc.toFixed(2)}x): อาจมีแรงกดดันให้ดอกเบี้ยพันธบัตรปรับขึ้น`
                : `ความต้องการประมูลอยู่ในระดับปกติ (${btc.toFixed(2)}x)`
            }
          />
        )}
      </div>

      {activeDemand ? (
        <div className="space-y-4">
          <StaleDataBanner
            isStale={activeDemand.is_stale}
            reason={activeDemand.stale_reason}
            observedAt={activeDemand.latest_auction_date}
            sourceLabel="US Treasury Fiscal Data"
          />
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
              <div className="text-[11px] font-semibold text-slate-600">
                ยอดจองซื้อล่าสุด <span className="font-normal text-slate-500">(Latest Bid-to-Cover)</span>
              </div>
              <div className="mt-1 font-mono text-xl font-bold text-slate-900">
                {btc !== null && btc !== undefined ? `${btc.toFixed(2)}x` : 'N/A'}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-500">ประมูล ณ {activeDemand.latest_auction_date}</div>
            </div>

            <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
              <div className="text-[11px] font-semibold text-slate-600">
                ค่าเฉลี่ยย้อนหลัง 8 รอบ <span className="font-normal text-slate-500">(Prior 8-Auction Mean)</span>
              </div>
              <div className="mt-1 font-mono text-xl font-bold text-slate-700">
                {priorMean !== null && priorMean !== undefined ? `${priorMean.toFixed(2)}x` : 'N/A (< 3)'}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-500">อ้างอิง {activeDemand.sample_count} รอบประมูล</div>
            </div>

            <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
              <div className="text-[11px] font-semibold text-slate-600">
                ส่วนต่างความต้องการ <span className="font-normal text-slate-500">(Demand Delta)</span>
              </div>
              <div className={`mt-1 font-mono text-xl font-bold ${
                (delta ?? 0) >= 0 ? 'text-emerald-600' : 'text-rose-600'
              }`}>
                {delta !== null && delta !== undefined ? `${delta >= 0 ? '+' : ''}${delta.toFixed(2)}x` : 'N/A'}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-500">รอบล่าสุด − ค่าเฉลี่ย 8 รอบ</div>
            </div>

            <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3.5 transition-all hover:bg-white hover:shadow-sm hover:border-sky-200 min-w-0">
              <div className="text-[11px] font-semibold text-slate-600">
                {activeDemand.security_type === 'Bill' ? (
                  <>อัตราผลตอบแทน <span className="font-normal text-slate-500">(Investment Rate)</span></>
                ) : (
                  <>ดอกเบี้ยปิดประมูล <span className="font-normal text-slate-500">(High Yield)</span></>
                )}
              </div>
              <div className="mt-1 font-mono text-xl font-bold text-sky-700">
                {activeDemand.security_type === 'Bill'
                  ? (activeDemand.latest_high_investment_rate !== null && activeDemand.latest_high_investment_rate !== undefined
                      ? `${activeDemand.latest_high_investment_rate.toFixed(3)}%`
                      : 'N/A')
                  : (activeDemand.latest_high_yield !== null && activeDemand.latest_high_yield !== undefined
                      ? `${activeDemand.latest_high_yield.toFixed(3)}%`
                      : 'N/A')}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-500">อัตราที่ปิดประมูลจริง (Awarded Rate)</div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 border-t border-sky-100/70 pt-3">
            <div>
              วงเงินเปิดขาย (Offering): <span className="font-mono font-semibold text-slate-800">${(activeDemand.latest_offering_amount_usd ?? 0).toLocaleString()}</span> • ยอดจัดสรรจริง (Accepted): <span className="font-mono font-semibold text-slate-800">${(activeDemand.latest_total_accepted_usd ?? 0).toLocaleString()}</span>
            </div>
            <div className="text-slate-500">
              แหล่งข้อมูล (Source): <span className="font-medium text-slate-700">{activeDemand.source}</span>
            </div>
          </div>

          <p className="text-[11px] text-slate-500 leading-relaxed">
            หมายเหตุ: ค่าเฉลี่ยย้อนหลังคำนวณเทียบเฉพาะพันธบัตรประเภทและอายุเดียวกัน (ไม่รวม Auction Tail เนื่องจากฐานข้อมูลทางการไม่ได้ประกาศราคาตลาดล่วงหน้า WI)
          </p>
        </div>
      ) : (
        <div className="py-4 text-center text-xs text-slate-500">
          ยังไม่มีข้อมูลผลประมูลสำหรับรุ่น {selectedTab === 'Note' ? '10-Year Note' : '13-Week Bill'}
        </div>
      )}
    </div>
  )
}
