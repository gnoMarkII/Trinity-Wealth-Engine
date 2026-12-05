import React, { useState } from 'react'
import type {
  AuctionDemandSnapshotDTO,
  CommodityVolSnapshotDTO,
  CryptoMacroLiquidityDTO,
  FinancialStressResponseDTO,
  MacroDashboardDTO,
  MetalsCotResponseDTO,
  TreasuryYieldCurveDTO,
  UsNationalDebtDTO,
} from '../../../api/types'
import { CryptoLiquidityCard } from '../CryptoLiquidityCard'
import { YieldCurveChart } from './YieldCurveChart'
import { OfrStressBar } from './OfrStressBar'
import { MetalsCotCard } from '../MetalsCotCard'
import { CommodityVolCard } from '../CommodityVolCard'
import { TreasuryAuctionDemandCard } from '../TreasuryAuctionDemandCard'
import { StackedAreaChart } from '../../charts/StackedAreaChart'
import { SectorRotationDashboard } from './SectorRotationDashboard'
import { SectionGuideHeader } from '../explainer/SectionGuideHeader'

interface UsMacroSectionProps {
  yieldCurve: TreasuryYieldCurveDTO | null
  financialStress: FinancialStressResponseDTO | null
  metalsCot: MetalsCotResponseDTO | null
  commodityVol: CommodityVolSnapshotDTO[] | null
  auctionDemandNote: AuctionDemandSnapshotDTO | null
  auctionDemandBill: AuctionDemandSnapshotDTO | null
  nationalDebt: UsNationalDebtDTO[] | null
  cryptoLiquidity?: CryptoMacroLiquidityDTO | null
  loadingCrypto?: boolean
  loadingYield?: boolean
  loadingStress?: boolean
  errorYield?: string | null
  errorStress?: string | null
  aiData?: MacroDashboardDTO | null
  aiLoading?: boolean
  aiError?: string | null
  viewMode?: 'easy' | 'pro'
}

export const UsMacroSection: React.FC<UsMacroSectionProps> = ({
  yieldCurve,
  financialStress,
  metalsCot,
  commodityVol,
  auctionDemandNote,
  auctionDemandBill,
  nationalDebt,
  cryptoLiquidity = null,
  loadingCrypto = false,
  loadingYield = false,
  loadingStress = false,
  errorYield = null,
  errorStress = null,
  viewMode = 'easy',
}) => {
  // Local Expand strictly isolated from Global Easy/Pro switch!
  const [localExpandedProTools, setLocalExpandedProTools] = useState(false)
  const isProToolsOpen = viewMode === 'pro' || localExpandedProTools

  return (
    <div className="space-y-6">
      {/* 1. Basics First: US Yield Curve & Financial Stress (Moved ABOVE RRG for beginner clarity) */}
      <div className="space-y-3">
        <SectionGuideHeader
          title="1. สัญญาณสุขภาพเศรษฐกิจและระบบการเงินสหรัฐฯ (พื้นฐานที่ต้องดูก่อน)"
          whatText="เช็กเส้นดอกเบี้ยพันธบัตร (Yield Curve) และความตึงตัวระบบธนาคาร (Financial Stress)"
          whyText="ถ้าเส้นดอกเบี้ยชันปกติและระบบการเงินไม่ตึง โอกาสเกิดวิกฤตฉับพลันจะต่ำ"
        />

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          <YieldCurveChart data={yieldCurve} loading={loadingYield} error={errorYield} />
          <OfrStressBar
            fsiValue={financialStress?.fsi_value}
            asOfDate={financialStress?.as_of_date}
            regime={financialStress?.regime}
            categories={financialStress?.categories}
            isStale={financialStress?.is_stale}
            loading={loadingStress}
            error={errorStress}
          />
        </div>
      </div>

      {/* 2. S&P 500 Sector Rotation Analysis (RRG with Beginner 4-Zone Guide) */}
      <SectorRotationDashboard viewMode={viewMode} />

      {/* 3. Pro Deep Tools (Local Expand in Easy Mode, auto-open in Pro Mode) */}
      <div className="rounded-2xl border border-slate-200/90 bg-white/85 p-4 shadow-sm">
        <button
          type="button"
          onClick={() => setLocalExpandedProTools((prev) => !prev)}
          aria-expanded={isProToolsOpen}
          className="flex items-center justify-between w-full text-left font-semibold text-sm text-slate-800 hover:text-sky-700 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded-lg"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span>🔬</span>
            <span>เครื่องมือเจาะลึกเพิ่มเติม (Crypto Liquidity, Gold COT, Commodity Vol, Auctions &amp; US Debt)</span>
            <span className="text-[11px] font-normal text-slate-500">
              {viewMode === 'pro'
                ? '(เปิดอัตโนมัติในโหมดเจาะลึก)'
                : localExpandedProTools
                  ? '(คลิกเพื่อย่อเฉพาะส่วนนี้)'
                  : '(คลิกเพื่อขยายดูรายละเอียด 5 แผง)'}
            </span>
          </div>
          <span className="font-mono text-xs text-sky-700 shrink-0">{isProToolsOpen ? '▲' : '▼'}</span>
        </button>

        {isProToolsOpen && (
          <div className="mt-4 space-y-5 border-t border-slate-100 pt-4">
            {/* Crypto Macro Liquidity Radar */}
            <CryptoLiquidityCard data={cryptoLiquidity} loading={loadingCrypto} />

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
              {/* CFTC Gold COT */}
              {metalsCot ? (
                <MetalsCotCard
                  commodity={metalsCot.commodity}
                  commodityCode={metalsCot.commodity_code}
                  asOfDate={metalsCot.as_of_date}
                  publishedAt={metalsCot.published_at}
                  openInterest={metalsCot.open_interest}
                  netManagedMoney={metalsCot.net_managed_money}
                  percentile52w={metalsCot.percentile_52w}
                  managedMoney={metalsCot.managed_money}
                  swapDealers={metalsCot.swap_dealers}
                  producerMerchant={metalsCot.producer_merchant}
                  isStale={metalsCot.is_stale}
                />
              ) : (
                <div className="rounded-xl border border-slate-100 bg-slate-50 p-4 text-xs text-slate-500">
                  ไม่มีข้อมูล CFTC Gold COT
                </div>
              )}

              {/* Commodity Volatility */}
              {Array.isArray(commodityVol) && commodityVol.length > 0 && (
                <CommodityVolCard indices={commodityVol} />
              )}
            </div>

            {/* Treasury Auction Demand */}
            {(auctionDemandNote || auctionDemandBill) && (
              <TreasuryAuctionDemandCard
                demandNote={auctionDemandNote}
                demandBill={auctionDemandBill}
              />
            )}

            {/* US National Debt to the Penny */}
            {Array.isArray(nationalDebt) && nationalDebt.length > 0 && (
              <StackedAreaChart
                data={[...nationalDebt]
                  .filter((d) => d && d.record_date)
                  .sort((a, b) => (a.record_date || '').localeCompare(b.record_date || ''))
                  .map((d) => ({
                    date: d.record_date,
                    values_by_category: {
                      public: d.debt_held_by_public_usd ? d.debt_held_by_public_usd / 1e12 : 0,
                      intragov: d.intragovernmental_holdings_usd ? d.intragovernmental_holdings_usd / 1e12 : 0,
                    },
                  }))}
                categories={[
                  { key: 'public', label: 'หนี้ที่ถือโดยประชาชน/นักลงทุน', color: '#0284c7' },
                  { key: 'intragov', label: 'หนี้ระหว่างหน่วยงานรัฐ', color: '#8b5cf6' },
                ]}
                title="หนี้สาธารณะสหรัฐฯ รายวัน (US National Debt)"
                subtitle="ติดตามภาระหนี้รวมของรัฐบาลสหรัฐฯ จากกระทรวงการคลัง (US Treasury Fiscal Data)"
                unit="$T"
                height={260}
                defaultMode="absolute"
              />
            )}
          </div>
        )}
      </div>
    </div>
  )
}
