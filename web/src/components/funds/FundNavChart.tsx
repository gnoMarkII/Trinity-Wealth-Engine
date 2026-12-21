import { useId, useMemo, useState } from 'react'
import type { FundCompareSeriesPointDTO, FundNavPointDTO } from '../../api/types'
import { COMPARE_COLORS, FUND_TIMEFRAMES, type FundTimeframe } from './fundConstants'

interface FundNavChartProps {
  points: FundNavPointDTO[]
  timeframe: FundTimeframe
  onTimeframeChange: (tf: FundTimeframe) => void
  currency?: string
  symbolLabel?: string
  loading?: boolean
  loadingLabel?: string
  errorMessage?: string | null
  errorStatus?: number | null
  onRetry?: () => void
  height?: number
  compareSeries?: FundCompareSeriesPointDTO[]
  compareSymbols?: string[]
}

const CHART_W = 640
const PAD_LEFT = 54
const PAD_RIGHT = 14
const PAD_TOP = 16
const PAD_BOTTOM = 24

function formatSignedPct(val: number): string {
  return `${val >= 0 ? '+' : ''}${val.toFixed(2)}%`
}

export default function FundNavChart({
  points,
  timeframe,
  onTimeframeChange,
  currency = 'THB',
  symbolLabel,
  loading = false,
  loadingLabel = 'กำลังโหลดกราฟ NAV...',
  errorMessage = null,
  errorStatus = null,
  onRetry,
  height = 200,
  compareSeries,
  compareSymbols,
}: FundNavChartProps) {
  const gradientId = useId().replace(/:/g, '')
  const [showDrawdown, setShowDrawdown] = useState(false)
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const [hiddenCompare, setHiddenCompare] = useState<Set<string>>(() => new Set())

  const isCompareMode = Boolean(compareSeries && compareSymbols && compareSymbols.length >= 2)

  const toggleCompareSymbol = (sym: string) => {
    setHiddenCompare((prev) => {
      const next = new Set(prev)
      if (next.has(sym)) next.delete(sym)
      else next.add(sym)
      return next
    })
  }

  const singleChart = useMemo(() => {
    if (isCompareMode || points.length === 0) return null
    const innerW = CHART_W - PAD_LEFT - PAD_RIGHT
    const innerH = height - PAD_TOP - PAD_BOTTOM

    const navs = points.map((p) => p.nav)
    const rawMin = Math.min(...navs)
    const rawMax = Math.max(...navs)
    const span = rawMax - rawMin || Math.max(rawMax * 0.05, 0.01)
    const yMin = Math.max(0, rawMin - span * 0.08)
    const yMax = rawMax + span * 0.08
    const yRange = yMax - yMin || 1

    const xOf = (i: number) =>
      points.length === 1 ? PAD_LEFT + innerW / 2 : PAD_LEFT + (i / (points.length - 1)) * innerW
    const yOf = (nav: number) => PAD_TOP + ((yMax - nav) / yRange) * innerH

    const linePath = points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(p.nav).toFixed(1)}`)
      .join(' ')
    const areaPath = `${linePath} L${xOf(points.length - 1).toFixed(1)},${(
      PAD_TOP + innerH
    ).toFixed(1)} L${xOf(0).toFixed(1)},${(PAD_TOP + innerH).toFixed(1)} Z`

    const firstPoint = points[0]!
    const lastPoint = points[points.length - 1]!
    const isPositive = lastPoint.nav >= firstPoint.nav
    const strokeColor = isPositive ? '#059669' : '#e11d48'
    const fillColor = isPositive ? '#10b981' : '#f43f5e'

    const yTicks = [yMax, (yMax + yMin) / 2, yMin].map((v) => ({
      value: v,
      y: yOf(v),
    }))

    const ddH = 68
    const ddPadTop = 8
    const ddPadBottom = 16
    const ddInnerH = ddH - ddPadTop - ddPadBottom
    const minDd = Math.min(-1, ...points.map((p) => p.drawdown_pct))
    const ddYOf = (dd: number) => ddPadTop + (dd / minDd) * ddInnerH
    const ddLinePath = points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${ddYOf(p.drawdown_pct).toFixed(1)}`)
      .join(' ')
    const ddAreaPath = `M${xOf(0).toFixed(1)},${ddPadTop} ${points
      .map((p, i) => `L${xOf(i).toFixed(1)},${ddYOf(p.drawdown_pct).toFixed(1)}`)
      .join(' ')} L${xOf(points.length - 1).toFixed(1)},${ddPadTop} Z`

    return {
      innerW,
      innerH,
      xOf,
      yOf,
      linePath,
      areaPath,
      strokeColor,
      fillColor,
      yTicks,
      ddH,
      ddPadTop,
      ddLinePath,
      ddAreaPath,
      minDd,
      ddYOf,
      baseNav: firstPoint.nav,
    }
  }, [isCompareMode, points, height])

  const compareChart = useMemo(() => {
    if (!isCompareMode || !compareSeries || !compareSymbols || compareSeries.length === 0) return null
    const visibleSymbols = compareSymbols.filter((s) => !hiddenCompare.has(s))
    const innerW = CHART_W - PAD_LEFT - PAD_RIGHT
    const innerH = height - PAD_TOP - PAD_BOTTOM

    const allVals: number[] = []
    for (const pt of compareSeries) {
      for (const sym of visibleSymbols) {
        const v = pt.values?.[sym]
        if (v != null && !Number.isNaN(v)) allVals.push(v)
      }
    }
    if (allVals.length === 0) {
      return {
        innerW,
        innerH,
        visibleSymbols,
        xOf: () => PAD_LEFT,
        yOf: () => PAD_TOP,
        yTicks: [],
        paths: [],
      }
    }

    const rawMin = Math.min(...allVals, 100)
    const rawMax = Math.max(...allVals, 100)
    const span = rawMax - rawMin || 10
    const yMin = rawMin - span * 0.08
    const yMax = rawMax + span * 0.08
    const yRange = yMax - yMin || 1

    const xOf = (i: number) =>
      compareSeries.length === 1
        ? PAD_LEFT + innerW / 2
        : PAD_LEFT + (i / (compareSeries.length - 1)) * innerW
    const yOf = (v: number) => PAD_TOP + ((yMax - v) / yRange) * innerH

    const paths = visibleSymbols.map((sym) => {
      const colorIdx = compareSymbols.indexOf(sym)
      const color = COMPARE_COLORS[colorIdx % COMPARE_COLORS.length] ?? '#0284c7'
      const d = compareSeries
        .map((pt, i) => {
          const val = pt.values?.[sym]
          if (val == null || Number.isNaN(val)) return null
          return `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(val).toFixed(1)}`
        })
        .filter((s): s is string => s != null)
        .join(' ')
      return { symbol: sym, color, d }
    })

    const yTicks = [yMax, 100, yMin].map((v) => ({ value: v, y: yOf(v) }))
    return { innerW, innerH, visibleSymbols, xOf, yOf, yTicks, paths }
  }, [isCompareMode, compareSeries, compareSymbols, hiddenCompare, height])

  const activeSinglePoint = !isCompareMode && hoverIdx != null && points[hoverIdx] ? points[hoverIdx] : null
  const activeComparePoint =
    isCompareMode && compareSeries && hoverIdx != null && compareSeries[hoverIdx]
      ? compareSeries[hoverIdx]
      : null

  const handlePointerMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const totalLen = isCompareMode ? (compareSeries?.length ?? 0) : points.length
    const innerW = isCompareMode ? compareChart?.innerW : singleChart?.innerW
    if (!innerW || totalLen === 0) return
    const rect = e.currentTarget.getBoundingClientRect()
    if (rect.width <= 0) return
    const relX = ((e.clientX - rect.left) / rect.width) * CHART_W
    const ratio = (relX - PAD_LEFT) / innerW
    const clamped = Math.max(0, Math.min(1, ratio))
    setHoverIdx(Math.round(clamped * (totalLen - 1)))
  }

  const tooltipAlignRight = (totalLen: number) =>
    hoverIdx != null && totalLen > 0 && hoverIdx / totalLen > 0.6

  const tooltipStyle = (xSvg: number, totalLen: number): React.CSSProperties => {
    const pct = (xSvg / CHART_W) * 100
    return tooltipAlignRight(totalLen)
      ? { right: `${Math.max(2, 100 - pct + 2)}%`, top: '12px' }
      : { left: `${Math.min(72, Math.max(8, pct + 2))}%`, top: '12px' }
  }

  return (
    <div className="space-y-2.5 rounded-xl border border-slate-200 bg-white p-3.5 shadow-sm">
      {/* Controls Row */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          className="inline-flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-0.5"
          role="group"
          aria-label="เลือกช่วงเวลากราฟ NAV"
        >
          {FUND_TIMEFRAMES.map((tf) => {
            const active = tf === timeframe
            return (
              <button
                key={tf}
                type="button"
                aria-pressed={active}
                onClick={() => onTimeframeChange(tf)}
                className={`rounded-md px-2 py-1 text-[11px] font-bold transition-colors ${
                  active
                    ? 'bg-white text-sky-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tf}
              </button>
            )
          })}
        </div>

        {!isCompareMode ? (
          <button
            type="button"
            aria-pressed={showDrawdown}
            onClick={() => setShowDrawdown((prev) => !prev)}
            className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition-colors ${
              showDrawdown
                ? 'border-rose-200 bg-rose-50 text-rose-700'
                : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            Drawdown
          </button>
        ) : (
          <span className="text-[11px] font-semibold text-slate-500">
            Normalized Base = 100
          </span>
        )}
      </div>

      {/* Always-visible Color Legend */}
      {isCompareMode && compareSymbols ? (
        <div className="flex flex-wrap items-center gap-2" aria-label="คำอธิบายสีเส้นกราฟ">
          {compareSymbols.map((sym, idx) => {
            const color = COMPARE_COLORS[idx % COMPARE_COLORS.length] ?? '#0284c7'
            const hidden = hiddenCompare.has(sym)
            return (
              <button
                key={sym}
                type="button"
                aria-pressed={!hidden}
                onClick={() => toggleCompareSymbol(sym)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-0.5 text-[11px] font-mono font-bold transition-opacity ${
                  hidden
                    ? 'border-slate-200 bg-slate-50 text-slate-400 opacity-60 line-through'
                    : 'border-slate-200 bg-white text-slate-800 hover:bg-slate-50'
                }`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full shrink-0"
                  style={{ backgroundColor: color }}
                  aria-hidden="true"
                />
                <span>{sym}</span>
              </button>
            )
          })}
        </div>
      ) : singleChart ? (
        <div className="flex flex-wrap items-center gap-2 text-[11px]" aria-label="คำอธิบายสีเส้นกราฟ">
          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-mono font-bold text-slate-800">
            <span
              className="h-2.5 w-2.5 rounded-full shrink-0"
              style={{ backgroundColor: singleChart.strokeColor }}
              aria-hidden="true"
            />
            <span>{symbolLabel || 'NAV'} ({currency})</span>
          </span>
          {showDrawdown && (
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-0.5 font-mono font-semibold text-rose-800">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-600 shrink-0" aria-hidden="true" />
              <span>Drawdown (%)</span>
            </span>
          )}
        </div>
      ) : null}

      {/* Body */}
      {loading && (isCompareMode ? !compareChart || !compareSeries?.length : !singleChart) ? (
        <div
          aria-label="กำลังโหลดกราฟ NAV"
          className="relative flex flex-col items-center justify-center gap-2.5 overflow-hidden rounded-lg border border-sky-100 animate-shimmer"
          style={{ height: `${height}px` }}
        >
          <div className="h-7 w-7 rounded-full border-[3px] border-sky-200 border-t-sky-600 animate-spin" aria-hidden="true" />
          <span className="text-xs font-semibold text-sky-800">{loadingLabel}</span>
        </div>
      ) : errorMessage ? (
        <div
          role="alert"
          className="flex flex-col items-center justify-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-4 py-8 text-center"
        >
          <p className="text-xs font-semibold text-slate-700">{errorMessage}</p>
          {errorStatus !== 404 && onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-sky-700"
            >
              ลองใหม่ (Retry)
            </button>
          )}
        </div>
      ) : isCompareMode ? (
        !compareChart || !compareSeries || compareSeries.length === 0 ? (
          <div className="flex items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 py-10 text-xs text-slate-500">
            ไม่มีช่วงวันที่ร่วมกันสำหรับเปรียบเทียบในกรอบเวลานี้
          </div>
        ) : (
          <div className="relative">
            {loading && (
              <div
                aria-label="กำลังโหลดกราฟ NAV"
                className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-lg bg-white/60 backdrop-blur-[1px]"
              >
                <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-white px-3.5 py-1.5 text-xs font-bold text-sky-800 shadow-sm">
                  <span className="h-3.5 w-3.5 rounded-full border-2 border-sky-200 border-t-sky-600 animate-spin" aria-hidden="true" />
                  <span>{loadingLabel}</span>
                </div>
              </div>
            )}
            <div
              role="presentation"
              data-testid="fund-nav-chart-surface"
              className={loading ? 'opacity-50 transition-opacity' : 'transition-opacity'}
              onMouseMove={handlePointerMove}
              onMouseLeave={() => setHoverIdx(null)}
            >
              <svg
                viewBox={`0 0 ${CHART_W} ${height}`}
                className="w-full overflow-visible select-none"
                role="img"
                aria-label={`กราฟเปรียบเทียบ Base-100 ช่วง ${timeframe}`}
              >
                {compareChart.yTicks.map((tick, i) => (
                  <g key={i}>
                    <line
                      x1={PAD_LEFT}
                      x2={CHART_W - PAD_RIGHT}
                      y1={tick.y}
                      y2={tick.y}
                      stroke={tick.value === 100 ? '#94a3b8' : '#e2e8f0'}
                      strokeDasharray={tick.value === 100 ? '4 2' : '3 3'}
                    />
                    <text
                      x={PAD_LEFT - 6}
                      y={tick.y + 3}
                      textAnchor="end"
                      fontSize="10"
                      fill="#64748b"
                      fontFamily="ui-monospace, monospace"
                    >
                      {tick.value.toFixed(1)}
                    </text>
                  </g>
                ))}
                {compareChart.paths.map((p) => (
                  <path
                    key={p.symbol}
                    d={p.d}
                    fill="none"
                    stroke={p.color}
                    strokeWidth="2"
                    strokeLinejoin="round"
                  />
                ))}
                <text x={PAD_LEFT} y={height - 6} fontSize="10" fill="#64748b" fontFamily="ui-monospace, monospace">
                  {compareSeries[0]?.date}
                </text>
                <text
                  x={CHART_W - PAD_RIGHT}
                  y={height - 6}
                  textAnchor="end"
                  fontSize="10"
                  fill="#64748b"
                  fontFamily="ui-monospace, monospace"
                >
                  {compareSeries[compareSeries.length - 1]?.date}
                </text>
                {hoverIdx != null && activeComparePoint && compareSymbols && (
                  <g>
                    <line
                      x1={compareChart.xOf(hoverIdx)}
                      x2={compareChart.xOf(hoverIdx)}
                      y1={PAD_TOP}
                      y2={PAD_TOP + compareChart.innerH}
                      stroke="#64748b"
                      strokeDasharray="3 2"
                    />
                    {compareSymbols.map((sym, idx) => {
                      if (hiddenCompare.has(sym)) return null
                      const val = activeComparePoint.values?.[sym]
                      if (val == null || Number.isNaN(val)) return null
                      const color = COMPARE_COLORS[idx % COMPARE_COLORS.length] ?? '#0284c7'
                      return (
                        <circle
                          key={sym}
                          cx={compareChart.xOf(hoverIdx)}
                          cy={compareChart.yOf(val)}
                          r="4.5"
                          fill={color}
                          stroke="#ffffff"
                          strokeWidth="1.5"
                        />
                      )
                    })}
                  </g>
                )}
              </svg>
            </div>

            {/* Floating Compare Tooltip */}
            {hoverIdx != null && activeComparePoint && compareSymbols && !loading && (
              <div
                role="tooltip"
                className="pointer-events-none absolute z-20 min-w-[190px] rounded-xl border border-slate-200 bg-white/95 px-3 py-2 text-[11px] shadow-lg backdrop-blur-sm space-y-1"
                style={tooltipStyle(compareChart.xOf(hoverIdx), compareSeries.length)}
              >
                <div className="border-b border-slate-100 pb-1 font-mono font-bold text-slate-600">
                  {activeComparePoint.date}
                </div>
                <div className="space-y-1">
                  {compareSymbols.map((sym, idx) => {
                    if (hiddenCompare.has(sym)) return null
                    const val = activeComparePoint.values?.[sym]
                    const color = COMPARE_COLORS[idx % COMPARE_COLORS.length] ?? '#0284c7'
                    const pct = val != null ? val - 100 : null
                    return (
                      <div key={sym} className="flex items-center justify-between gap-3">
                        <span className="inline-flex items-center gap-1.5 font-mono font-bold text-slate-800">
                          <span
                            className="h-2.5 w-2.5 rounded-full shrink-0"
                            style={{ backgroundColor: color }}
                            aria-hidden="true"
                          />
                          <span>{sym}</span>
                        </span>
                        <span className="font-mono font-semibold text-slate-900 whitespace-nowrap">
                          {val != null ? val.toFixed(2) : 'N/A'}
                          {pct != null && (
                            <span
                              className={`ml-1.5 text-[10px] font-bold ${
                                pct >= 0 ? 'text-emerald-700' : 'text-rose-700'
                              }`}
                            >
                              ({formatSignedPct(pct)})
                            </span>
                          )}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        )
      ) : !singleChart ? (
        <div className="flex items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 py-10 text-xs text-slate-500">
          ไม่มีข้อมูลประวัติ NAV สำหรับช่วงเวลานี้
        </div>
      ) : (
        <div className="relative space-y-1">
          {loading && (
            <div
              aria-label="กำลังโหลดกราฟ NAV"
              className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-lg bg-white/60 backdrop-blur-[1px]"
            >
              <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-white px-3.5 py-1.5 text-xs font-bold text-sky-800 shadow-sm">
                <span className="h-3.5 w-3.5 rounded-full border-2 border-sky-200 border-t-sky-600 animate-spin" aria-hidden="true" />
                <span>{loadingLabel}</span>
              </div>
            </div>
          )}
          <div
            role="presentation"
            data-testid="fund-nav-chart-surface"
            className={loading ? 'opacity-50 transition-opacity' : 'transition-opacity'}
            onMouseMove={handlePointerMove}
            onMouseLeave={() => setHoverIdx(null)}
          >
            <svg
              viewBox={`0 0 ${CHART_W} ${height}`}
              className="w-full overflow-visible select-none"
              role="img"
              aria-label={`กราฟ NAV ย้อนหลังช่วง ${timeframe}`}
            >
              <defs>
                <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={singleChart.fillColor} stopOpacity="0.22" />
                  <stop offset="100%" stopColor={singleChart.fillColor} stopOpacity="0.01" />
                </linearGradient>
              </defs>

              {singleChart.yTicks.map((tick, i) => (
                <g key={i}>
                  <line
                    x1={PAD_LEFT}
                    x2={CHART_W - PAD_RIGHT}
                    y1={tick.y}
                    y2={tick.y}
                    stroke="#e2e8f0"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={PAD_LEFT - 6}
                    y={tick.y + 3}
                    textAnchor="end"
                    fontSize="10"
                    fill="#64748b"
                    fontFamily="ui-monospace, monospace"
                  >
                    {tick.value.toFixed(2)}
                  </text>
                </g>
              ))}

              <path d={singleChart.areaPath} fill={`url(#${gradientId})`} />
              <path
                d={singleChart.linePath}
                fill="none"
                stroke={singleChart.strokeColor}
                strokeWidth="2"
                strokeLinejoin="round"
              />

              <text x={PAD_LEFT} y={height - 6} fontSize="10" fill="#64748b" fontFamily="ui-monospace, monospace">
                {points[0]?.date}
              </text>
              <text
                x={CHART_W - PAD_RIGHT}
                y={height - 6}
                textAnchor="end"
                fontSize="10"
                fill="#64748b"
                fontFamily="ui-monospace, monospace"
              >
                {points[points.length - 1]?.date}
              </text>

              {hoverIdx != null && activeSinglePoint && (
                <g>
                  <line
                    x1={singleChart.xOf(hoverIdx)}
                    x2={singleChart.xOf(hoverIdx)}
                    y1={PAD_TOP}
                    y2={PAD_TOP + singleChart.innerH}
                    stroke="#64748b"
                    strokeDasharray="3 2"
                  />
                  <circle
                    cx={singleChart.xOf(hoverIdx)}
                    cy={singleChart.yOf(activeSinglePoint.nav)}
                    r="4.5"
                    fill={singleChart.strokeColor}
                    stroke="#ffffff"
                    strokeWidth="1.5"
                  />
                </g>
              )}
            </svg>
          </div>

          {/* Floating Single-Fund Tooltip */}
          {hoverIdx != null && activeSinglePoint && !loading && (() => {
            const winPct =
              singleChart.baseNav > 0
                ? ((activeSinglePoint.nav / singleChart.baseNav) - 1) * 100
                : null
            return (
              <div
                role="tooltip"
                className="pointer-events-none absolute z-20 min-w-[180px] rounded-xl border border-slate-200 bg-white/95 px-3 py-2 text-[11px] shadow-lg backdrop-blur-sm space-y-1"
                style={tooltipStyle(singleChart.xOf(hoverIdx), points.length)}
              >
                <div className="border-b border-slate-100 pb-1 font-mono font-bold text-slate-600">
                  {activeSinglePoint.date}
                </div>
                <div className="flex items-center justify-between gap-3">
                  <span className="inline-flex items-center gap-1.5 font-mono font-bold text-slate-800">
                    <span
                      className="h-2.5 w-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: singleChart.strokeColor }}
                      aria-hidden="true"
                    />
                    <span>{symbolLabel || 'NAV'}</span>
                  </span>
                  <span className="font-mono font-bold text-slate-900 whitespace-nowrap">
                    {activeSinglePoint.nav.toFixed(4)} {currency}
                  </span>
                </div>
                {winPct != null && (
                  <div className="flex items-center justify-between gap-3 text-[10px]">
                    <span className="text-slate-500">เทียบต้นช่วง {timeframe}</span>
                    <span className={`font-mono font-bold ${winPct >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                      {formatSignedPct(winPct)}
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between gap-3 text-[10px]">
                  <span className="text-slate-500">Drawdown</span>
                  <span className={`font-mono font-bold ${activeSinglePoint.drawdown_pct < 0 ? 'text-rose-700' : 'text-emerald-700'}`}>
                    {activeSinglePoint.drawdown_pct.toFixed(2)}%
                  </span>
                </div>
              </div>
            )
          })()}

          {showDrawdown && (
            <svg
              viewBox={`0 0 ${CHART_W} ${singleChart.ddH}`}
              className="w-full overflow-visible select-none"
              role="img"
              aria-label={`กราฟ Drawdown ช่วง ${timeframe}`}
            >
              <line
                x1={PAD_LEFT}
                x2={CHART_W - PAD_RIGHT}
                y1={singleChart.ddPadTop}
                y2={singleChart.ddPadTop}
                stroke="#cbd5e1"
              />
              <path d={singleChart.ddAreaPath} fill="#fda4af" fillOpacity="0.4" />
              <path d={singleChart.ddLinePath} fill="none" stroke="#e11d48" strokeWidth="1.25" />
              <text
                x={PAD_LEFT - 6}
                y={singleChart.ddPadTop + 4}
                textAnchor="end"
                fontSize="9"
                fill="#64748b"
                fontFamily="ui-monospace, monospace"
              >
                0%
              </text>
              <text
                x={PAD_LEFT - 6}
                y={singleChart.ddYOf(singleChart.minDd) + 3}
                textAnchor="end"
                fontSize="9"
                fill="#be123c"
                fontFamily="ui-monospace, monospace"
              >
                {singleChart.minDd.toFixed(0)}%
              </text>
            </svg>
          )}
        </div>
      )}
    </div>
  )
}
