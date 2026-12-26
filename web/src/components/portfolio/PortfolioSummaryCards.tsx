import { useState } from 'react'
import type { ActualHoldingDTO, ActualSummaryDTO, PerformanceSnapshotDTO } from '../../api/types'
import { partitionPriceRefreshInfo, type PvdValuationContext } from '../../lib/pvdPresentation'
import { thaiDayMonth, westernDay, westernDayTime } from '../../lib/dateFormat'
import { PortfolioSummaryCardsSkeleton } from '../ui/FlowSkeleton'

interface Props {
  summary: ActualSummaryDTO | null
  lastUpdated: string | null
  loading?: boolean
  refreshingPrices?: boolean
  priceRefreshInfo?: Record<string, string> | null
  onRefreshPrices?: () => void
  onViewPvdStatements?: () => void
  pvdContext?: PvdValuationContext
  holdings?: ActualHoldingDTO[]
  performanceRows?: PerformanceSnapshotDTO[]
  /** False when nothing in the portfolio can pay income */
  showIncome?: boolean
}
import { formatTHB } from '../../utils/formatters'
import { isPriceRefreshSuccess, priceDateLabel } from './portfolioSummaryHelpers'

const withReadableDays = (status: string) => status.replace(/\d{4}-\d{2}-\d{2}/g, westernDay)

function getPvdDateLabel(context: PvdValuationContext): string {
  const { hasUnknownDate } = context
  const dates = context.dates.map(westernDay)
  const latestRecordedStatementDate = context.latestRecordedStatementDate && westernDay(context.latestRecordedStatementDate)
  if (dates.length > 1) {
    const range = `${dates[0]}–${dates[dates.length - 1]}`
    return hasUnknownDate ? `ข้อมูลวันที่ PVD บางรายการไม่ครบ · วันที่ที่ทราบ ${range}` : `PVD มีหลายวัน Statement · ${range}`
  }
  if (dates.length === 1) {
    return hasUnknownDate ? `ข้อมูลวันที่ PVD บางรายการไม่ครบ · วันที่ที่ทราบ ${dates[0]}` : `PVD ตาม Statement ณ ${dates[0]}`
  }
  if (hasUnknownDate) {
    return `ข้อมูลวันที่ PVD บางรายการไม่ครบ${latestRecordedStatementDate ? ` · Statement ล่าสุดที่บันทึก ${latestRecordedStatementDate}` : ''}`
  }
  if (latestRecordedStatementDate) return `Statement ล่าสุดที่บันทึก ${latestRecordedStatementDate}`
  return 'ไม่ทราบวันที่ Statement'
}


export default function PortfolioSummaryCards({
  summary,
  lastUpdated,
  loading = false,
  refreshingPrices = false,
  priceRefreshInfo = null,
  onRefreshPrices,
  onViewPvdStatements,
  pvdContext,
  holdings = [],
  performanceRows = [],
  showIncome = true,
}: Props) {
  const [showDetails, setShowDetails] = useState(false)
  if (loading) {
    return <PortfolioSummaryCardsSkeleton />
  }
  if (!summary) {
    return null
  }

  const nav = summary.total_value_thb
  const unrealizedPnL = summary.total_unrealized_profit
  const costBasis = summary.total_cost_basis_thb ?? 0
  const pnlPct = costBasis > 0 ? (unrealizedPnL / costBasis) * 100 : null
  const isPositive = unrealizedPnL >= 0
  const hasPvd = pvdContext?.hasPvd ?? false
  const hasMarketHoldings = pvdContext?.hasMarketHoldings ?? true
  const hasNonPvdValue = pvdContext?.hasNonPvdValue ?? !hasPvd
  const hasUnknownPvdValuation = pvdContext?.hasUnknownValuation ?? false
  const pvdOnly = hasPvd && !hasNonPvdValue
  const pvdDateLabel = hasPvd && pvdContext ? getPvdDateLabel(pvdContext) : null
  const refreshPartition = partitionPriceRefreshInfo(priceRefreshInfo, holdings)
  const marketRefreshEntries = refreshPartition.marketEntries
  const pvdRefreshEntries = refreshPartition.pvdEntries
  const missingPriceSymbols = summary.missing_price_symbols ?? []
  const hasUnavailablePvdStatus = pvdRefreshEntries.some(([, status]) => /unavailable|no_data|fail|error/i.test(status))

  // เส้นมูลค่าที่บันทึกล่าสุด 15 ครั้ง รวมเงินที่ฝากหรือถอน จึงไม่บอกว่าเป็นกำไรหรือขาดทุน
  const sortedSpark = [...performanceRows]
    .sort((a, b) => a.Date.localeCompare(b.Date))
    .slice(-15)
  const navs = sortedSpark.map((r) => r.Total_NAV)
  const minNav = Math.min(...navs)
  const maxNav = Math.max(...navs)
  const showSpark = navs.length >= 2 && maxNav > minNav

  let sparkPath = ''
  let sparkArea = ''
  if (showSpark) {
    const width = 110
    const height = 26
    const padTop = 3
    const padBottom = 3

    const points = navs.map((val, idx) => {
      const x = (idx / (navs.length - 1)) * width
      const y = height - padBottom - ((val - minNav) / (maxNav - minNav)) * (height - padTop - padBottom)
      return { x, y }
    })

    sparkPath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
    sparkArea = `${sparkPath} L ${points[points.length - 1]!.x.toFixed(1)} ${height} L 0 ${height} Z`
  }
  const priceDates = priceDateLabel(holdings)

  return (
    <div className={`grid grid-cols-2 gap-3 sm:gap-3.5 ${showIncome ? 'xl:grid-cols-4' : 'xl:grid-cols-3'}`}>
      {/* Card 1: Total NAV */}
      <div className="col-span-2 flex sm:col-span-1 flex-col rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-4 sm:p-5 shadow-sm transition-all hover:shadow-md relative overflow-hidden">
        <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
          <span className="truncate">Total Portfolio NAV</span>
          <span className="rounded-full bg-flow-cyan/10 px-2 py-0.5 text-xs font-bold text-flow-blue shrink-0">THB</span>
        </div>
        <div className="mt-2">
          <div
            className="text-xl sm:text-2xl 2xl:text-3xl font-extrabold font-mono tabular-nums tracking-tight text-slate-900 truncate"
            title={formatTHB(nav)}
          >
            {formatTHB(nav)}
          </div>
        </div>
        <div className="mt-2 flex items-center justify-between text-xs text-slate-500 font-medium">
          <span className="truncate">{hasPvd ? 'มูลค่าล่าสุดที่บันทึก (รวมเงินสด)' : 'มูลค่าสุทธิปัจจุบัน (รวมเงินสด)'}</span>
          {showSpark && (
            <span className="shrink-0" title="มูลค่าที่บันทึกไว้ รวมเงินที่ฝากหรือถอนในช่วงนี้">
              ตั้งแต่ {thaiDayMonth(sortedSpark[0]!.Date)}
            </span>
          )}
        </div>
        {showSpark && (
          <svg viewBox="0 0 110 26" preserveAspectRatio="none" className="mt-2 h-7 w-full" aria-hidden="true">
            <defs>
              <linearGradient id="navSparkGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#0284c7" stopOpacity={0.25} />
                <stop offset="100%" stopColor="#0284c7" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <path d={sparkArea} fill="url(#navSparkGrad)" />
            <path
              d={sparkPath}
              stroke="#0284c7"
              strokeWidth={2}
              vectorEffect="non-scaling-stroke"
              fill="none"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        )}
        {pvdDateLabel && <div className="mt-1 text-[11px] leading-snug text-teal-800">{pvdDateLabel}</div>}
        {missingPriceSymbols.length > 0 && (
          <div role="alert" className="mt-1 text-[11px] font-semibold leading-snug text-amber-700">
            ⚠️ ยังไม่รวม {missingPriceSymbols.length} รายการที่ไม่มีราคาปัจจุบัน: {missingPriceSymbols.join(', ')}
          </div>
        )}
      </div>

      {/* Card 2: Total Unrealized Profit */}
      <div className={`flex flex-col rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-4 sm:p-5 shadow-sm transition-all hover:shadow-md overflow-hidden ${showIncome ? '' : 'col-span-2 sm:col-span-1'}`}>
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
          <span className="leading-tight">{hasUnknownPvdValuation ? 'ผลต่างมูลค่ารวม' : pvdOnly ? 'ผลประโยชน์สะสมตาม Statement' : hasPvd ? 'ผลประโยชน์สะสมรวม' : 'Unrealized Profit/Loss'}</span>
          <span
            className={`rounded-full px-2 py-0.5 text-xs font-extrabold font-sans tabular-nums shrink-0 ${
              pnlPct === null || hasUnknownPvdValuation
                ? 'bg-slate-100 text-slate-500'
                : isPositive
                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                  : 'bg-rose-50 text-rose-700 border border-rose-200'
            }`}
          >
            {pnlPct === null ? '—' : `${isPositive ? '+' : ''}${pnlPct.toFixed(2)}%`}
          </span>
        </div>
        <div
            className={`mt-2 text-xl sm:text-2xl 2xl:text-3xl font-extrabold font-sans tabular-nums tracking-tight truncate ${
            hasUnknownPvdValuation ? 'text-slate-700' : isPositive ? 'text-emerald-600' : 'text-rose-600'
          }`}
          title={`${isPositive ? '+' : ''}${formatTHB(unrealizedPnL)}`}
        >
          {isPositive ? '+' : ''}{formatTHB(unrealizedPnL)}
        </div>
        <div className="mt-2 flex items-center text-xs text-slate-500 font-medium">
          <span>
            {hasUnknownPvdValuation
              ? 'ข้อมูล PVD ไม่ครบ จึงยังยืนยันผลประโยชน์ตาม Statement ไม่ได้'
              : pvdOnly
                ? `เทียบเงินต้นสะสม · ไม่ใช่ผลตอบแทนรายปี${pvdContext?.hasUnknownDate ? ' · วันที่ Statement บางรายการไม่ครบ' : ''}`
                : hasPvd
                  ? 'เทียบต้นทุนรวมพอร์ตตามสูตรเดิม · ไม่ใช่ผลตอบแทนรายปี'
                  : 'กำไร/ขาดทุนที่ยังไม่รับรู้'}
          </span>
        </div>
      </div>

      {/* Card 3: Passive Income YTD */}
      {showIncome && <div className="flex flex-col rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-4 sm:p-5 shadow-sm transition-all hover:shadow-md overflow-hidden">
        <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
          <span className="leading-tight">Passive Income YTD</span>
          <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-xs font-bold text-amber-700 shrink-0">
            ปีนี้
          </span>
        </div>
        <div
          className="mt-2 text-xl sm:text-2xl 2xl:text-3xl font-extrabold font-mono tabular-nums tracking-tight text-slate-900 truncate"
          title={formatTHB(summary.passive_income_ytd)}
        >
          {formatTHB(summary.passive_income_ytd)}
        </div>
        <div className="mt-2 flex items-center justify-between text-xs text-slate-500 font-medium">
          <span>ปันผลสะสมทั้งหมด {formatTHB(summary.total_accumulated_dividend ?? 0)}</span>
        </div>
      </div>}

      {/* Card 4: Last Updated & Refresh */}
      <div className={`col-span-2 flex flex-col rounded-2xl border border-sky-100 bg-gradient-to-br from-panel via-panel to-sky-50/40 p-4 sm:p-5 shadow-sm transition-all hover:shadow-md overflow-hidden ${showIncome ? 'sm:col-span-1' : 'xl:col-span-1'}`}>
        <div className="flex items-center justify-between text-xs sm:text-sm font-bold uppercase tracking-wider text-slate-500">
          <span className="truncate">{hasPvd ? 'Portfolio Data Status' : 'Market Prices Status'}</span>
          {refreshingPrices && (!hasPvd || hasMarketHoldings) && (
            <span className="inline-flex items-center gap-1 rounded-full bg-sky-100 px-2 py-0.5 text-[11px] font-bold text-sky-800 animate-pulse shrink-0">
              Refreshing...
            </span>
          )}
        </div>
        <div className="mt-2 flex flex-col justify-center overflow-hidden">
          {priceDates && (
            <span className="text-sm font-bold text-slate-800" title="ตลาดสหรัฐปิดหลังเที่ยงคืนเวลาไทย จึงเป็นวันถัดจากวันซื้อขาย">
              {priceDates}
            </span>
          )}
          <span className="mt-0.5 text-[11px] sm:text-xs text-slate-500 font-medium">
            บันทึกพอร์ตล่าสุด {lastUpdated ? westernDayTime(lastUpdated) : 'ไม่ทราบ'}
          </span>
          {hasPvd && pvdDateLabel && <span className="mt-1 text-[11px] leading-snug text-teal-800">{pvdDateLabel}</span>}
        </div>
        <div className="mt-2 pt-1">
          {hasPvd && !hasMarketHoldings ? (
            <button
              type="button"
              onClick={onViewPvdStatements}
              disabled={!onViewPvdStatements}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-bold text-teal-800 transition-all hover:bg-teal-100 disabled:cursor-not-allowed disabled:opacity-50"
            >
              ดู/อัปเดต Statement PVD
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={onRefreshPrices}
                disabled={refreshingPrices}
                title="ดึงราคาตลาดล่าสุดของหุ้น/กองทุน พร้อมบันทึก Performance Snapshot ประจำวันนี้"
                className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-sky-200 bg-flow-cyan/10 px-3 py-1.5 text-xs font-bold text-flow-blue transition-all hover:bg-flow-cyan/20 disabled:cursor-not-allowed disabled:opacity-50 shadow-sm"
              >
                <svg
                  className={`h-3.5 w-3.5 shrink-0 ${refreshingPrices ? 'animate-spin' : ''}`}
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={2}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M16.023 9.348h4.992v-.001M2.985 19.644v-4.992m0 0h4.992m-4.993 0l3.181 3.183a8.25 8.25 0 0013.803-3.7M4.031 9.865a8.25 8.25 0 0113.803-3.7l3.181 3.182m0-4.991v4.99"
                  />
                </svg>
                {refreshingPrices ? 'กำลังอัปเดตราคา & Snapshot...' : 'อัปเดตราคาตลาด & Snapshot วันนี้'}
              </button>
              {hasPvd && (
                <div className="mt-1.5 text-center">
                  <button type="button" onClick={onViewPvdStatements} className="text-[11px] font-semibold text-teal-800 underline disabled:opacity-50" disabled={!onViewPvdStatements}>
                    ดู/อัปเดต Statement PVD
                  </button>
                  <p className="mt-0.5 text-[11px] text-slate-500">การ refresh ราคาตลาดไม่เปลี่ยนยอด PVD</p>
                </div>
              )}
            </>
          )}
        </div>
        {hasUnavailablePvdStatus && (
          <p role="status" className="mt-2 rounded-lg border border-amber-200 bg-amber-50 px-2 py-1.5 text-[11px] font-medium text-amber-800">
            ไม่พบมูลค่า Statement PVD สำหรับบางรายการ
          </p>
        )}
        {(() => {
          const refreshEntries = marketRefreshEntries
          const totalRefreshCount = refreshEntries.length
          if (totalRefreshCount === 0) return null

          const failedRefreshEntries = refreshEntries.filter(
            ([_, status]) => !isPriceRefreshSuccess(status)
          )
          const isAllRefreshOk = failedRefreshEntries.length === 0

          return (
            <div className="mt-2.5 rounded-xl bg-surface-inset p-2 text-xs transition-all">
              <div className="flex items-center justify-between">
                {isAllRefreshOk ? (
                  <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                    <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                    อัปเดตครบ {totalRefreshCount} รายการ
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 font-medium text-amber-700">
                    <span className="h-2 w-2 rounded-full bg-amber-500 animate-pulse" />
                    สำเร็จ {totalRefreshCount - failedRefreshEntries.length}/{totalRefreshCount} รายการ
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => setShowDetails(!showDetails)}
                  className="text-[11px] font-semibold text-slate-500 hover:text-slate-800 transition-colors"
                >
                  {showDetails ? 'ซ่อน' : 'รายละเอียด'}
                </button>
              </div>

              {!isAllRefreshOk && !showDetails && (
                <div className="mt-1.5 space-y-0.5 border-t border-slate-200/60 pt-1 text-[11px] font-mono text-amber-700">
                  {failedRefreshEntries.map(([sym, status]) => (
                    <div key={sym} className="flex justify-between items-center">
                      <span className="font-bold">{sym}:</span>
                      <span>{withReadableDays(status)}</span>
                    </div>
                  ))}
                </div>
              )}

              {showDetails && (
                <div className="mt-1.5 max-h-28 overflow-y-auto space-y-0.5 border-t border-slate-200/60 pt-1.5 text-[11px] font-mono tabular-nums">
                  {refreshEntries.map(([sym, status]) => {
                    const isOk = isPriceRefreshSuccess(status)
                    return (
                      <div key={sym} className="flex justify-between items-center">
                        <span className="font-bold text-slate-700">{sym}:</span>
                        <span className={isOk ? 'text-emerald-600 font-medium' : 'text-amber-600 font-semibold'}>
                          {withReadableDays(status)}
                        </span>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )
        })()}
      </div>
    </div>
  )
}
