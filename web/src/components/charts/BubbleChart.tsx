import React, { useEffect, useMemo, useRef, useState } from 'react'

export interface BubbleItem {
  id: string
  label: string
  x: number
  y: number
  size: number
  group?: string
  color?: string
}

export interface BubbleChartProps {
  data: BubbleItem[]
  title?: string
  subtitle?: string
  xLabel: string
  yLabel: string
  sizeLabel: string
  xUnit?: string
  yUnit?: string
  sizeUnit?: string
  height?: number
  className?: string
  onBubbleClick?: (item: BubbleItem) => void
  /** Lowest and highest value both axes may show, e.g. [0, 100] for scores. */
  limits?: [number, number]
  selectedId?: string | null
  formatSize?: (size: number) => string
}

const DEFAULT_WIDTH = 800
const formatTick = (value: number, span: number) => value.toFixed(span >= 20 ? 0 : 1)

export const BubbleChart: React.FC<BubbleChartProps> = ({
  data,
  title,
  subtitle,
  xLabel,
  yLabel,
  sizeLabel,
  xUnit = '',
  yUnit = '',
  sizeUnit = '',
  height = 360,
  className = '',
  onBubbleClick,
  limits,
  selectedId = null,
  formatSize,
}) => {
  const [hoveredBubble, setHoveredBubble] = useState<{ item: BubbleItem; cx: number; cy: number } | null>(null)

  // Drawn at the real width, so text keeps its size on a phone.
  const [width, setWidth] = useState(DEFAULT_WIDTH)
  const plotRef = useRef<HTMLDivElement>(null)
  const hasData = data.length > 0
  useEffect(() => {
    const el = plotRef.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => el.clientWidth > 0 && setWidth(el.clientWidth))
    observer.observe(el)
    return () => observer.disconnect()
  }, [hasData])

  const narrow = width < 520
  const padLeft = narrow ? 34 : 56
  const padRight = narrow ? 14 : 30
  const padTop = 30
  const padBottom = 45
  const plotWidth = width - padLeft - padRight
  const plotHeight = height - padTop - padBottom

  const validData = useMemo(() => {
    return data.filter((d) => typeof d.x === 'number' && typeof d.y === 'number' && d.size > 0)
  }, [data])

  const { xMin, xMax, yMin, yMax, sizeMin, sizeMax } = useMemo(() => {
    if (validData.length === 0) {
      return { xMin: 0, xMax: 100, yMin: 0, yMax: 100, sizeMin: 1, sizeMax: 10 }
    }
    const xs = validData.map((d) => d.x)
    const ys = validData.map((d) => d.y)
    const ss = validData.map((d) => d.size)

    const rawXMin = Math.min(...xs)
    const rawXMax = Math.max(...xs)
    const rawYMin = Math.min(...ys)
    const rawYMax = Math.max(...ys)

    const xSpan = rawXMax - rawXMin || 1
    const ySpan = rawYMax - rawYMin || 1

    const [lowest, highest] = limits ?? [-Infinity, Infinity]
    return {
      xMin: Math.max(lowest, rawXMin - xSpan * 0.1),
      xMax: Math.min(highest, rawXMax + xSpan * 0.1),
      yMin: Math.max(lowest, rawYMin - ySpan * 0.1),
      yMax: Math.min(highest, rawYMax + ySpan * 0.1),
      sizeMin: Math.min(...ss),
      sizeMax: Math.max(...ss),
    }
  }, [validData, limits])

  const bubbles = useMemo(() => {
    const minRadius = 8
    const maxRadius = narrow ? 22 : 36

    // Large ones first, so that small ones stay on top and can be reached.
    const drawn = [...validData].sort((a, b) => b.size - a.size).map((d) => {
      const xFrac = (d.x - xMin) / (xMax - xMin || 1)
      const yFrac = (d.y - yMin) / (yMax - yMin || 1)

      const cx = padLeft + xFrac * plotWidth
      const cy = padTop + plotHeight - yFrac * plotHeight

      // Area-proportional radius scaling (radius proportional to sqrt(size))
      const sqrtMin = Math.sqrt(sizeMin)
      const sqrtMax = Math.sqrt(sizeMax)
      const sizeFrac = sqrtMax > sqrtMin ? (Math.sqrt(d.size) - sqrtMin) / (sqrtMax - sqrtMin) : 0.5
      const r = minRadius + sizeFrac * (maxRadius - minRadius)

      const color = d.color || '#38bdf8'

      return {
        item: d,
        cx,
        cy,
        r,
        color,
      }
    })

    // A name is left out where it would cover another one; hovering or selecting still shows it.
    const names: Array<{ x: number; y: number; half: number }> = []
    return drawn.map((b) => {
      const half = b.item.label.length * 3.6 + 2
      const nameY = b.r > 16 ? b.cy + 4 : b.cy + b.r + 11 // below a bubble too small to hold it
      const free = names.every((n) => Math.abs(n.x - b.cx) > n.half + half || Math.abs(n.y - nameY) > 13)
      if (free) names.push({ x: b.cx, y: nameY, half })
      return { ...b, nameY, showName: free }
    })
  }, [validData, xMin, xMax, yMin, yMax, sizeMin, sizeMax, plotWidth, plotHeight, padLeft, padTop, narrow])

  if (validData.length === 0) {
    return (
      <div className={`flow-panel rounded-2xl border border-edge bg-panel p-6 text-center shadow-sm ${className}`}>
        {title && <h4 className="text-sm font-semibold text-slate-800">{title}</h4>}
        <p className="mt-4 text-xs text-slate-500">ยังไม่มีข้อมูลพอสำหรับแสดงแผนที่</p>
      </div>
    )
  }

  return (
    <div className={`relative flow-panel rounded-2xl border border-edge bg-panel p-5 shadow-sm backdrop-blur-md ${className}`}>
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-edge pb-3">
        <div>
          {title && <h3 className="text-base font-semibold text-slate-900">{title}</h3>}
          {subtitle && <p className="text-xs text-slate-600">{subtitle}</p>}
        </div>
        <div className="text-xs text-slate-600">
          แนวนอน: <span className="font-medium text-slate-900">{xLabel}</span> · แนวตั้ง: <span className="font-medium text-slate-900">{yLabel}</span> · ขนาดวง: <span className="font-medium text-slate-900">{sizeLabel}</span>
        </div>
      </div>

      <div className="relative w-full overflow-hidden rounded-xl border border-sky-100 bg-gradient-to-b from-slate-50/75 via-white to-sky-50/20 shadow-sm" ref={plotRef}>
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="block h-auto w-full select-none"
          role="figure"
          aria-label={title || `${xLabel} เทียบ ${yLabel}`}
        >
          {/* Horizontal Grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
            const y = padTop + plotHeight * (1 - frac)
            const val = yMin + frac * (yMax - yMin)
            return (
              <g key={`h-${idx}`}>
                <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
                <text x={padLeft - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#475569">
                  {formatTick(val, yMax - yMin)} {yUnit}
                </text>
              </g>
            )
          })}

          {/* Vertical Grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
            const x = padLeft + frac * plotWidth
            const val = xMin + frac * (xMax - xMin)
            return (
              <g key={`v-${idx}`}>
                <line x1={x} y1={padTop} x2={x} y2={padTop + plotHeight} stroke="#e2e8f0" strokeDasharray="3 3" />
                <text x={x} y={height - padBottom + 16} textAnchor="middle" fontSize="10" fill="#475569">
                  {formatTick(val, xMax - xMin)} {xUnit}
                </text>
              </g>
            )
          })}

          {/* Bubbles */}
          {bubbles.map((b) => (
            <g
              key={b.item.id}
              className="cursor-pointer focus:outline-none"
              tabIndex={0}
              role="button"
              aria-label={`${b.item.label}: ${xLabel} ${b.item.x}${xUnit}, ${yLabel} ${b.item.y}${yUnit}`}
              aria-pressed={selectedId === b.item.id}
              onClick={() => onBubbleClick?.(b.item)}
              onKeyDown={(e) => {
                if (e.key !== 'Enter' && e.key !== ' ') return
                e.preventDefault()
                onBubbleClick?.(b.item)
              }}
              onMouseEnter={() => setHoveredBubble({ item: b.item, cx: b.cx, cy: b.cy })}
              onMouseLeave={() => setHoveredBubble(null)}
              onFocus={() => setHoveredBubble({ item: b.item, cx: b.cx, cy: b.cy })}
              onBlur={() => setHoveredBubble(null)}
            >
              <circle
                cx={b.cx}
                cy={b.cy}
                r={b.r}
                fill={b.color}
                fillOpacity={0.6}
                stroke={selectedId === b.item.id || hoveredBubble?.item.id === b.item.id ? '#0f172a' : '#ffffff'}
                strokeWidth={selectedId === b.item.id ? 3 : 1.5}
              />
            </g>
          ))}

          {/* Names last, so that no bubble covers them */}
          {bubbles
            .filter((b) => b.showName || selectedId === b.item.id)
            .map((b) => (
              <text
                key={b.item.id}
                x={b.cx}
                y={b.nameY}
                textAnchor="middle"
                fontSize={b.r > 16 ? '11' : '9.5'}
                fill="#0f172a"
                fontWeight="700"
                stroke="#ffffff"
                strokeWidth="2.5"
                paintOrder="stroke"
                className="pointer-events-none"
              >
                {b.item.label}
              </text>
            ))}
        </svg>

        {hoveredBubble && (
          <div
            className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-full transform rounded-xl border border-sky-200 bg-white/95 p-3 text-xs shadow-lg backdrop-blur-md"
            style={{
              left: Math.min(width - 95, Math.max(95, hoveredBubble.cx)),
              top: hoveredBubble.cy < 130 ? hoveredBubble.cy + 130 : hoveredBubble.cy - 12,
            }}
          >
            <div className="font-semibold text-slate-900">{hoveredBubble.item.label}</div>
            {hoveredBubble.item.group && (
              <div className="text-[11px] text-slate-500">{hoveredBubble.item.group}</div>
            )}
            <div className="mt-1.5 space-y-0.5 text-[11px]">
              <div className="text-slate-600">
                {xLabel}: <span className="font-mono font-semibold text-slate-900">{hoveredBubble.item.x} {xUnit}</span>
              </div>
              <div className="text-slate-600">
                {yLabel}: <span className="font-mono font-semibold text-slate-900">{hoveredBubble.item.y} {yUnit}</span>
              </div>
              <div className="text-slate-600">
                {sizeLabel}: <span className="font-mono font-semibold text-emerald-700">{formatSize ? formatSize(hoveredBubble.item.size) : `${hoveredBubble.item.size.toLocaleString()} ${sizeUnit}`}</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
