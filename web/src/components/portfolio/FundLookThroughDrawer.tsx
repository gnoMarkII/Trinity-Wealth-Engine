import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useInRouterContext } from 'react-router-dom'
import { api, ApiError } from '../../api/client'
import type { FundConstituentsDTO, FundPerformanceDTO, PvdFundSearchItemDTO } from '../../api/types'
import { westernDay } from '../../lib/dateFormat'
import { useFocusTrap } from '../../hooks/useFocusTrap'
import FundNavChart from '../funds/FundNavChart'
import type { FundTimeframe } from '../funds/fundConstants'
import FundPerformanceCards from '../funds/FundPerformanceCards'
import { BriefcasePortfolioIcon, ChartTrendIcon, CloseIcon, GlobeMacroIcon, SearchIcon, StarIcon } from '../ui/AppIcons'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'
import type { WatchlistDraft } from './Modals/WatchlistModal'
import PvdProxySearchInput from './pvd/PvdProxySearchInput'

export interface AvailableFundItem {
  symbol: string
  name?: string
  asset_type?: string
}

type DrawerTab = 'look_through' | 'performance'

interface FundLookThroughDrawerProps {
  isOpen: boolean
  onClose: () => void
  selectedFundSymbol: string | null
  onSelectFund: (symbol: string) => void
  availableFunds: AvailableFundItem[]
  constituentsData?: FundConstituentsDTO | null
  loading?: boolean
  onQuickAddToWatchlist?: (draft: WatchlistDraft) => void
  directHoldingsSymbols?: string[]
  watchlistedSymbols?: string[]
  portfolioId?: string
  isPvdFund?: boolean
  currentProxySymbol?: string | null
  onSaveProxyMapping?: (
    fundCode: string,
    nextProxy: string | null,
    pickedItem?: PvdFundSearchItemDTO,
  ) => Promise<void>
  savingProxy?: boolean
}

export default function FundLookThroughDrawer({
  isOpen,
  onClose,
  selectedFundSymbol,
  onSelectFund,
  availableFunds,
  constituentsData,
  loading = false,
  onQuickAddToWatchlist,
  directHoldingsSymbols,
  watchlistedSymbols,
  portfolioId,
  isPvdFund = false,
  currentProxySymbol = null,
  onSaveProxyMapping,
  savingProxy = false,
}: FundLookThroughDrawerProps) {
  const panelRef = useFocusTrap<HTMLDivElement>(isOpen, onClose)
  const inRouter = useInRouterContext()
  const [isEditingProxy, setIsEditingProxy] = useState(false)
  const [proxyFeedback, setProxyFeedback] = useState<{ type: 'success' | 'error'; text: string } | null>(null)
  const [activeTab, setActiveTab] = useState<DrawerTab>('look_through')
  const [perfTimeframe, setPerfTimeframe] = useState<FundTimeframe>('3Y')
  const [perfData, setPerfData] = useState<FundPerformanceDTO | null>(null)
  const [perfLoading, setPerfLoading] = useState(false)
  const [perfError, setPerfError] = useState<{ status: number | null; message: string } | null>(null)
  const [perfReloadTick, setPerfReloadTick] = useState(0)
  const [forcePerfRefresh, setForcePerfRefresh] = useState(false)
  const perfSeqRef = useRef(0)

  useEffect(() => {
    setIsEditingProxy(false)
    setProxyFeedback(null)
  }, [selectedFundSymbol, isOpen])

  useEffect(() => {
    if (!isOpen || activeTab !== 'performance' || !selectedFundSymbol) return
    if (typeof api.getFundPerformance !== 'function') return

    const reqId = ++perfSeqRef.current
    const shouldForce = forcePerfRefresh
    if (shouldForce) {
      setForcePerfRefresh(false)
    }

    setPerfLoading(true)
    setPerfError(null)
    api
      .getFundPerformance(selectedFundSymbol, perfTimeframe, portfolioId, shouldForce)
      .then((res) => {
        if (perfSeqRef.current !== reqId) return
        setPerfData(res)
      })
      .catch((err: unknown) => {
        if (perfSeqRef.current !== reqId) return
        setPerfData(null)
        if (err instanceof ApiError && err.status === 404) {
          setPerfError({
            status: 404,
            message: `ไม่พบข้อมูลประวัติ NAV ของกองทุน ${selectedFundSymbol}`,
          })
        } else {
          const status = err instanceof ApiError ? err.status : null
          setPerfError({
            status,
            message:
              err instanceof Error && err.message
                ? `แหล่งข้อมูล NAV ไม่พร้อมใช้งาน: ${err.message}`
                : 'แหล่งข้อมูล NAV ไม่พร้อมใช้งานในขณะนี้',
          })
        }
      })
      .finally(() => {
        if (perfSeqRef.current === reqId) {
          setPerfLoading(false)
        }
      })
  }, [
    isOpen,
    activeTab,
    selectedFundSymbol,
    portfolioId,
    perfTimeframe,
    currentProxySymbol,
    perfReloadTick,
    forcePerfRefresh,
  ])

  const handleRetryPerf = useCallback(() => {
    setForcePerfRefresh(true)
    setPerfReloadTick((t) => t + 1)
  }, [])

  if (!isOpen) return null

  const handleSaveProxy = async (nextProxy: string | null, pickedItem?: PvdFundSearchItemDTO) => {
    if (!selectedFundSymbol || !onSaveProxyMapping) return
    setProxyFeedback(null)
    try {
      await onSaveProxyMapping(selectedFundSymbol, nextProxy, pickedItem)
      api.invalidateFundApiCache?.()
      setPerfData(null)
      setForcePerfRefresh(true)
      setPerfReloadTick((t) => t + 1)
      setIsEditingProxy(false)
      setProxyFeedback({
        type: 'success',
        text: nextProxy
          ? `บันทึก Proxy เป็น ${nextProxy} และโหลดข้อมูลใหม่แล้ว`
          : 'คืนค่า Proxy เป็นค่าเริ่มต้นระบบแล้ว',
      })
    } catch (err: unknown) {
      setProxyFeedback({
        type: 'error',
        text: err instanceof Error ? err.message : 'บันทึก Proxy Mapping ไม่สำเร็จ',
      })
    }
  }

  const topHoldings = constituentsData?.top_holdings || []
  const sectors = constituentsData?.sector_breakdown || []
  const alloc = constituentsData?.asset_allocation || {}

  return (
    <div className="fixed inset-0 z-50 overflow-hidden" role="region" aria-label="Fund Constituents Look-Through Drawer">
      {/* Backdrop */}
      <div
        aria-hidden="true"
        className="animate-fade-in fixed inset-0 bg-black/40 backdrop-blur-sm transition-opacity"
        onClick={onClose}
      />

      {/* Slide-over Container */}
      <div className="fixed inset-y-0 right-0 flex max-w-full pl-6 sm:pl-10">
        <div
          ref={panelRef}
          role="dialog"
          aria-modal="true"
          aria-labelledby="fund-look-through-drawer-title"
          className="animate-drawer-in flex w-screen max-w-xl flex-col bg-white shadow-2xl border-l border-slate-200"
        >
          {/* 1. Header (Hydro-Glass Surface) */}
          <div className="flex items-start justify-between border-b border-edge bg-surface-1 px-6 py-4 text-slate-900 shrink-0">
            <div className="space-y-1">
              <div className="flex items-center gap-2.5 flex-wrap">
                <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-sky-100 text-sky-700 border border-sky-200/80 shadow-sm">
                  <SearchIcon className="w-4 h-4" />
                </span>
                <h3 id="fund-look-through-drawer-title" className="font-mono font-extrabold text-sm sm:text-base tracking-tight text-slate-900">
                  Glass-Box Look-Through: ไส้ในกองทุน [{selectedFundSymbol}]
                </h3>
              </div>
              <p className="text-xs text-slate-500 font-medium">
                {constituentsData?.symbol === selectedFundSymbol && constituentsData?.as_of_date
                  ? `ข้อมูลส่องทะลุ ณ วันที่: ${westernDay(constituentsData.as_of_date)}`
                  : 'เจาะลึกสินทรัพย์ที่กองทุนถือครอง (Underlying Holdings & Sectors)'}
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="✕ ปิด"
              className="inline-flex items-center gap-1.5 rounded-xl bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 hover:text-slate-900 hover:bg-slate-50 border border-edge shadow-sm transition-colors"
              title="ปิดลิ้นชัก (Esc)"
            >
              <CloseIcon className="w-3.5 h-3.5" aria-hidden="true" />
              <span>ปิด</span>
            </button>
          </div>

          {/* 2. Quick Switcher Bar (Switch between funds without closing drawer) */}
          {availableFunds.length > 1 && (
            <div className="border-b border-edge bg-surface-2/60 px-6 py-2.5 flex items-center gap-2 overflow-x-auto custom-scrollbar shrink-0">
              <span className="text-[11px] font-bold text-slate-500 shrink-0">กองทุนอื่นในพอร์ต:</span>
              <div className="flex items-center gap-1.5">
                {availableFunds.map((fund) => {
                  const isActive = fund.symbol === selectedFundSymbol
                  return (
                    <button
                      key={fund.symbol}
                      type="button"
                      onClick={() => onSelectFund(fund.symbol)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-mono font-semibold transition-all whitespace-nowrap ${
                        isActive
                          ? 'bg-section-accent text-white shadow-sm'
                          : 'bg-white hover:bg-sky-50 text-slate-700 border border-edge'
                      }`}
                    >
                      {fund.symbol}
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          {/* 2.5 Segmented View Tabs (Look-Through vs Performance) */}
          <div className="border-b border-edge bg-white px-6 py-2 shrink-0 flex flex-wrap items-center justify-between gap-2">
            <div
              className="inline-flex rounded-xl bg-slate-100 p-1 gap-1"
              role="tablist"
              aria-label="มุมมองข้อมูลกองทุน"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'look_through'}
                onClick={() => setActiveTab('look_through')}
                className={`rounded-lg px-3 py-1.5 text-xs font-bold transition-all ${
                  activeTab === 'look_through'
                    ? 'bg-white text-sky-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                ไส้ในกองทุน
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'performance'}
                onClick={() => setActiveTab('performance')}
                className={`rounded-lg px-3 py-1.5 text-xs font-bold transition-all ${
                  activeTab === 'performance'
                    ? 'bg-white text-sky-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                ผลตอบแทน &amp; ความเสี่ยง
              </button>
            </div>
            {selectedFundSymbol && (() => {
              const targetHref = `/funds/${encodeURIComponent(selectedFundSymbol)}${
                portfolioId ? `?portfolio=${encodeURIComponent(portfolioId)}` : ''
              }`
              const cls =
                'inline-flex items-center rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 text-[11px] font-bold text-sky-800 hover:bg-sky-100 transition-colors whitespace-nowrap'
              return inRouter ? (
                <Link to={targetHref} onClick={onClose} className={cls}>
                  วิเคราะห์เจาะลึก / เปรียบเทียบ →
                </Link>
              ) : (
                <a href={targetHref} className={cls}>
                  วิเคราะห์เจาะลึก / เปรียบเทียบ →
                </a>
              )
            })()}
          </div>

          {/* 3. Drawer Body (Scrollable) */}
          <div className="flex-1 overflow-y-auto custom-scrollbar p-6 space-y-5 text-left bg-white">
            {isPvdFund && selectedFundSymbol && onSaveProxyMapping && (
              <div className="rounded-xl border border-slate-200 bg-slate-50/80 p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-bold text-slate-700">Proxy Mapping:</span>
                    {currentProxySymbol ? (
                      <span className="rounded bg-sky-50 px-2 py-0.5 font-mono text-xs font-bold text-sky-800 border border-sky-200">
                        {currentProxySymbol}
                      </span>
                    ) : (
                      <span className="rounded bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 border border-slate-200">
                        ค่าเริ่มต้นระบบ (Auto)
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setProxyFeedback(null)
                      setIsEditingProxy((prev) => !prev)
                    }}
                    className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                  >
                    {isEditingProxy ? 'ปิดตัวแก้' : 'แก้ Mapping'}
                  </button>
                </div>

                {proxyFeedback && (
                  <div
                    role="status"
                    className={`rounded-lg px-2.5 py-1.5 text-[11px] font-semibold ${
                      proxyFeedback.type === 'success'
                        ? 'border border-emerald-200 bg-emerald-50 text-emerald-800'
                        : 'border border-rose-200 bg-rose-50 text-rose-800'
                    }`}
                  >
                    {proxyFeedback.text}
                  </div>
                )}

                {isEditingProxy && (
                  <PvdProxySearchInput
                    value={currentProxySymbol ?? ''}
                    fundCode={selectedFundSymbol}
                    disabled={savingProxy || loading}
                    saving={savingProxy}
                    onSave={handleSaveProxy}
                    onCancel={() => setIsEditingProxy(false)}
                  />
                )}
              </div>
            )}

            {activeTab === 'performance' ? (
              <div className="space-y-4">
                {perfLoading && (
                  <TopLoadingRibbon label={`กำลังดึงผลตอบแทนของ ${selectedFundSymbol ?? ''}...`} />
                )}
                {perfLoading && !perfData ? (
                  <div className="space-y-3" aria-label="กำลังโหลดข้อมูลผลตอบแทน">
                    <div className="h-12 rounded-xl animate-shimmer" />
                    <div className="grid grid-cols-3 sm:grid-cols-4 gap-2">
                      {Array.from({ length: 7 }).map((_, i) => (
                        <div key={i} className="h-14 rounded-lg animate-shimmer" />
                      ))}
                    </div>
                  </div>
                ) : perfData ? (
                  <div className={perfLoading ? 'opacity-60 transition-opacity' : 'transition-opacity'}>
                    <FundPerformanceCards data={perfData} compact />
                  </div>
                ) : null}

                <FundNavChart
                  points={perfData?.nav_series ?? []}
                  timeframe={perfTimeframe}
                  onTimeframeChange={setPerfTimeframe}
                  currency={perfData?.currency ?? 'THB'}
                  loading={perfLoading}
                  loadingLabel={`กำลังดึงกราฟ NAV (${perfTimeframe})...`}
                  errorMessage={perfError?.message ?? null}
                  errorStatus={perfError?.status ?? null}
                  onRetry={handleRetryPerf}
                  height={190}
                />
              </div>
            ) : loading ? (
              <div className="py-16 flex flex-col items-center justify-center gap-3 text-slate-500">
                <div className="w-6 h-6 border-2 border-section-accent border-t-transparent rounded-full animate-spin" />
                <span className="text-xs font-medium">
                  กำลังดึงข้อมูลไส้ในกองทุน {selectedFundSymbol} และประมวลผล 2-Tier Master Catalog...
                </span>
              </div>
            ) : constituentsData ? (
              <>
                {/* Master Fund Info Hero Card */}
                {constituentsData.master_fund_name && (
                  <div className="rounded-xl border border-sky-200/90 bg-gradient-to-r from-sky-50/90 via-white to-blue-50/70 p-4 shadow-sm space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-sky-700 flex items-center gap-1.5">
                        <GlobeMacroIcon className="w-3.5 h-3.5" />
                        <span>กองทุนหลักต่างประเทศ (Master Fund)</span>
                      </span>
                      {constituentsData.master_fund_ticker && (
                        <span className="font-mono text-xs font-extrabold px-2 py-0.5 rounded bg-section-accent text-white shadow-sm">
                          {constituentsData.master_fund_ticker}
                        </span>
                      )}
                    </div>
                    <div className="font-bold text-sm text-slate-900">
                      {constituentsData.master_fund_name}
                    </div>
                    <p className="text-[11px] text-slate-500">
                      ส่องทะลุผ่าน Feeder Fund โดยคำนวณสัดส่วนถือครองตามน้ำหนักการลงทุนจริงของ Master ETF
                    </p>
                  </div>
                )}

                {/* Top 10 Holdings Progress Bars */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between pb-1.5 border-b border-edge">
                    <span className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      <StarIcon className="w-3.5 h-3.5 text-amber-500" />
                      <span>Top Holdings ({topHoldings.length} รายการแรก)</span>
                    </span>
                    <span className="text-[11px] text-slate-500 font-mono">สัดส่วนในกองทุน</span>
                  </div>

                  {topHoldings.length === 0 ? (
                    <div className="p-4 rounded-xl bg-slate-50 border border-edge text-xs text-slate-600 text-center">
                      กองทุนนี้ไม่มีข้อมูลหุ้นรายตัวโดยตรง (แสดงสัดส่วนระดับ Sector และ Asset Allocation)
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      {topHoldings.slice(0, 10).map((item, idx) => {
                        const pctVal = item.percent ?? 0
                        return (
                          <div key={idx} className="space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <div className="flex items-center gap-2 max-w-[75%]">
                                <span className="font-mono text-[11px] text-slate-500 w-4 text-right shrink-0">
                                  {idx + 1}.
                                </span>
                                {item.ticker && (
                                  <span className="font-mono font-extrabold text-flow-blue px-1.5 py-0.5 rounded bg-sky-50 border border-sky-200 text-[11px] shrink-0">
                                    {item.ticker}
                                  </span>
                                )}
                                <span className="font-medium text-slate-800 truncate" title={item.name}>
                                  {item.name}
                                </span>
                              </div>
                              <div className="flex items-center gap-2 shrink-0">
                                {item.ticker && (
                                  <>
                                    {directHoldingsSymbols?.includes(item.ticker) ? (
                                      <span className="text-[11px] font-bold text-blue-700 bg-blue-50 px-1.5 py-0.5 rounded border border-blue-200">
                                        ถือตรง
                                      </span>
                                    ) : watchlistedSymbols?.includes(item.ticker) ? (
                                      <span className="text-[11px] font-bold text-amber-700 bg-amber-50 px-1.5 py-0.5 rounded border border-amber-200">
                                        ใน Watchlist
                                      </span>
                                    ) : onQuickAddToWatchlist ? (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          onQuickAddToWatchlist({
                                            symbol: item.ticker!,
                                            asset_type: 'Stock',
                                            suggested_bucket_id: 'core_equities',
                                            notes: `From ${selectedFundSymbol || 'Fund'} look-through (${pctVal.toFixed(2)}%)`,
                                            source_refs: [selectedFundSymbol ? `fund:${selectedFundSymbol}` : 'fund:unknown'],
                                          })
                                        }
                                        className="text-[11px] font-bold text-flow-blue hover:text-sky-700 bg-sky-50 hover:bg-sky-100 px-1.5 py-0.5 rounded border border-sky-200 transition-colors"
                                        title={`เพิ่ม ${item.ticker} เข้า Watchlist`}
                                      >
                                        + Watchlist
                                      </button>
                                    ) : null}
                                  </>
                                )}
                                <span className="font-mono font-bold text-slate-900">
                                  {pctVal.toFixed(2)}%
                                </span>
                              </div>
                            </div>
                            <div className="w-full bg-slate-100 rounded-full h-1.5 overflow-hidden">
                              <div
                                className="bg-gradient-to-r from-sky-500 via-blue-500 to-section-accent h-1.5 rounded-full transition-all duration-300"
                                style={{ width: `${Math.min(pctVal * 3.5, 100)}%` }}
                              />
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>

                {/* Sector Breakdown */}
                <div className="space-y-2.5 pt-2 border-t border-edge">
                  <div className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                    <BriefcasePortfolioIcon className="w-3.5 h-3.5 text-sky-600" />
                    <span>สัดส่วนตามกลุ่มอุตสาหกรรม (Sector Breakdown)</span>
                  </div>
                  {sectors.length === 0 ? (
                    <div className="p-3 rounded-xl bg-slate-50 border border-edge text-xs text-slate-500">
                      ไม่มีข้อมูล Sector Breakdown
                    </div>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {sectors.map((sec, sIdx) => (
                        <div
                          key={sIdx}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs bg-slate-50 border border-edge text-slate-800 shadow-sm"
                        >
                          <span className="font-medium text-slate-700">{sec.sector_name_en}</span>
                          <span className="font-mono text-section-accent font-bold">
                            {(sec.percent ?? 0).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Asset Allocation */}
                {Object.keys(alloc).length > 0 && (
                  <div className="space-y-2.5 pt-2 border-t border-edge">
                    <div className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                      <ChartTrendIcon className="w-3.5 h-3.5 text-sky-600" />
                      <span>ประเภทสินทรัพย์ (Asset Allocation)</span>
                    </div>
                    <div className="flex flex-wrap gap-2 text-xs">
                      {Object.entries(alloc).map(([assetKey, pctVal], aIdx) => (
                        <div
                          key={aIdx}
                          className="px-2.5 py-1 rounded-md bg-sky-50 text-sky-900 border border-sky-200 flex items-center gap-1.5 font-medium"
                        >
                          <span className="capitalize">{assetKey}:</span>
                          <span className="font-mono font-bold text-sky-700">
                            {Number(pctVal).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="py-12 text-center text-xs text-slate-500 space-y-2">
                <SearchIcon className="w-7 h-7 text-slate-500 mx-auto" />
                <p>ไม่พบข้อมูลไส้ในของกองทุน {selectedFundSymbol}</p>
                <p className="text-[11px] text-slate-500">
                  อาจเป็นกองทุนใหม่ หรือยังไม่มีรายงานพอร์ตล่าสุดจาก Finnomena API
                </p>
                {isPvdFund && onSaveProxyMapping && !isEditingProxy && (
                  <button
                    type="button"
                    onClick={() => setIsEditingProxy(true)}
                    className="mt-2 inline-flex items-center rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-sky-700"
                  >
                    ตั้งค่า Proxy Finnomena สำหรับกองทุนนี้
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
