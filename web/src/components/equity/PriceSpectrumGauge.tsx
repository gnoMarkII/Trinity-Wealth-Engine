import React from 'react'

export interface PriceSpectrumGaugeProps {
  currentPrice: number
  targetPrice12m?: number | null
  upside12mPct?: number | null
  intrinsicValue?: number | null
  buyZoneMin?: number | null
  buyZoneMax?: number | null
  isInBuyZone?: boolean | null
  stopLoss?: number | null
  currency?: string
  actionStance?: string
  stanceReason?: string | null
}

export const PriceSpectrumGauge: React.FC<PriceSpectrumGaugeProps> = ({
  currentPrice,
  targetPrice12m,
  upside12mPct,
  intrinsicValue,
  buyZoneMin,
  buyZoneMax,
  isInBuyZone,
  stopLoss,
  currency = '$',
  actionStance = 'HOLD_WAIT',
  stanceReason,
}) => {
  // Guard against missing essential numbers
  if (!currentPrice || isNaN(currentPrice)) return null

  // Collect all valid values to compute scale boundaries
  const values: number[] = [currentPrice]
  if (targetPrice12m != null && !isNaN(targetPrice12m)) values.push(targetPrice12m)
  if (intrinsicValue != null && !isNaN(intrinsicValue)) values.push(intrinsicValue)
  if (buyZoneMin != null && !isNaN(buyZoneMin)) values.push(buyZoneMin)
  if (buyZoneMax != null && !isNaN(buyZoneMax)) values.push(buyZoneMax)
  if (stopLoss != null && !isNaN(stopLoss)) values.push(stopLoss)

  const rawMin = Math.min(...values)
  const rawMax = Math.max(...values)
  const span = Math.max(rawMax - rawMin, 1)

  // Add 4% padding on each side for aesthetic breathing room
  const minBound = Math.max(0, rawMin - span * 0.04)
  const maxBound = rawMax + span * 0.04
  const totalRange = maxBound - minBound

  const getPercent = (val: number) => {
    return Math.min(100, Math.max(0, ((val - minBound) / totalRange) * 100))
  }

  const currentPct = getPercent(currentPrice)
  const stopLossPct = stopLoss != null ? getPercent(stopLoss) : null
  const buyMinPct = buyZoneMin != null ? getPercent(buyZoneMin) : null
  const buyMaxPct = buyZoneMax != null ? getPercent(buyZoneMax) : null
  const intrinsicPct = intrinsicValue != null ? getPercent(intrinsicValue) : null
  const targetPct = targetPrice12m != null ? getPercent(targetPrice12m) : null

  // Zone status text
  let zoneStatusText = ''
  let zoneStatusColor = 'text-slate-600 bg-slate-100 border-slate-200'
  if (isInBuyZone) {
    zoneStatusText = '🎯 อยู่ในโซนเข้าซื้อที่ปลอดภัย (In Optimal Buy Zone)'
    zoneStatusColor = 'text-emerald-700 bg-emerald-50 border-emerald-300'
  } else if (buyZoneMax != null && currentPrice > buyZoneMax) {
    const diff = currentPrice - buyZoneMax
    const diffPct = (diff / buyZoneMax) * 100
    zoneStatusText = `⏳ ราคาสูงกว่าโซนซื้อ +${currency}${diff.toFixed(2)} (+${diffPct.toFixed(1)}%) — รอจังหวะย่อตัว (Wait for Dip)`
    zoneStatusColor = 'text-sky-700 bg-sky-50 border-sky-300'
  } else if (buyZoneMin != null && currentPrice < buyZoneMin) {
    zoneStatusText = '⚠️ ราคาหลุดต่ำกว่าโซนซื้อ — ตรวจสอบแนวรับและวอลุ่มขาย'
    zoneStatusColor = 'text-amber-700 bg-amber-50 border-amber-300'
  }

  return (
    <div className="rounded-2xl border border-edge/90 bg-surface/80 p-5 shadow-sm space-y-5 animate-card-in">
      {/* Big Number Tier 1 Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-edge/60 pb-4">
        {/* Left: Current Price & Target Price with Big Number Callout */}
        <div className="flex flex-wrap items-baseline gap-6 sm:gap-8">
          <div>
            <span className="text-[11px] font-bold uppercase tracking-widest text-slate-500 block mb-0.5">
              <span>Current Close Price</span>
              <span className="font-normal text-slate-500 ml-1.5 lowercase tracking-normal">(ราคาปิดล่าสุด)</span>
            </span>
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-3xl sm:text-4xl font-extrabold tracking-tight text-slate-900">
                {currency}{currentPrice.toFixed(2)}
              </span>
            </div>
          </div>

          {targetPrice12m != null && (
            <div className="pr-2 border-l border-edge/60 pl-6 sm:pl-8">
              <span className="text-[11px] font-bold uppercase tracking-widest text-slate-500 block mb-0.5">
                <span>เป้ามูลค่า 12M (DCF)</span>
                <span className="font-normal text-slate-500 ml-1.5 lowercase tracking-normal">(12M Target Price — Reverse DCF)</span>
              </span>
              <div className="flex items-baseline gap-2">
                <span className="font-mono text-3xl sm:text-4xl font-extrabold tracking-tight text-emerald-600">
                  {currency}{targetPrice12m.toFixed(2)}
                </span>
                {upside12mPct != null && (
                  <span
                    className={`text-xs px-2 py-0.5 rounded-full font-bold border ${
                      upside12mPct >= 0
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-300'
                        : 'bg-rose-50 text-rose-700 border-rose-300'
                    }`}
                  >
                    {upside12mPct >= 0 ? '+' : ''}{upside12mPct.toFixed(1)}% (DCF 12M)
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right: Action Stance Badge & Dynamic Guidance */}
        <div className="flex flex-col items-start sm:items-end gap-1.5">
          <div className="flex items-center gap-2">
            <span className="text-[11px] font-bold uppercase tracking-widest text-slate-500">
              Verdict Stance:
            </span>
            <span className="px-3 py-1 rounded-full text-xs font-extrabold tracking-wider uppercase border bg-sky-50 text-sky-800 border-sky-300 shadow-sm flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-sky-500 animate-pulse" />
              {actionStance.replace(/_/g, ' ')}
            </span>
          </div>
          {stanceReason && (
            <p className="text-xs text-slate-500 max-w-sm text-left sm:text-right italic">
              {stanceReason}
            </p>
          )}
        </div>
      </div>

      {/* Infographic 1: Linear Price Spectrum Bar */}
      <div className="space-y-3 pt-1">
        <div className="flex items-center justify-between text-xs font-semibold text-slate-500">
          <span className="flex items-center gap-1.5">
            <span>🎯</span>
            <span className="tracking-wide uppercase text-[11px] text-slate-600 font-bold">
              Valuation & Execution Spectrum
            </span>
          </span>
          {zoneStatusText && (
            <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold border ${zoneStatusColor}`}>
              {zoneStatusText}
            </span>
          )}
        </div>

        {/* The Track Container — single shared 0%-100% coordinate space (no horizontal padding) */}
        <div className="relative pt-9 pb-2">
          {/* CURRENT PRICE PIN PILL (edge-aware so it never clips outside card) */}
          <div
            className="absolute top-0 z-20 pointer-events-none"
            style={{
              left: `${currentPct}%`,
              transform:
                currentPct < 15
                  ? 'translateX(0%)'
                  : currentPct > 85
                    ? 'translateX(-100%)'
                    : 'translateX(-50%)',
            }}
          >
            <div className="px-2.5 py-0.5 rounded-full bg-slate-900 text-white font-mono text-[11px] font-bold shadow-md border border-white/20 whitespace-nowrap flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-sky-400 animate-ping" />
              <span>Now: {currency}{currentPrice.toFixed(2)} <span className="font-sans font-normal text-[11px] text-slate-300">(ราคาปัจจุบัน)</span></span>
            </div>
          </div>

          {/* Background Track & Exact Percentage-Aligned Ticks */}
          <div className="relative h-3.5 w-full rounded-full bg-slate-200/80">
            {/* Optimal Buy Zone Highlight on Track */}
            {buyMinPct != null && buyMaxPct != null && (
              <div
                className="absolute top-0 bottom-0 bg-emerald-400/50 border-x border-emerald-600/70 rounded-sm"
                style={{
                  left: `${buyMinPct}%`,
                  width: `${Math.max(0.8, buyMaxPct - buyMinPct)}%`,
                }}
                title={`Optimal Buy Zone: ${currency}${buyZoneMin?.toFixed(2)} - ${currency}${buyZoneMax?.toFixed(2)}`}
              />
            )}
            {/* Intrinsic to Target Upside Shading */}
            {intrinsicPct != null && targetPct != null && (
              <div
                className="absolute top-0 bottom-0 bg-sky-300/35"
                style={{
                  left: `${Math.min(intrinsicPct, targetPct)}%`,
                  width: `${Math.abs(targetPct - intrinsicPct)}%`,
                }}
              />
            )}

            {/* Tick: Stop Loss */}
            {stopLoss != null && stopLossPct != null && (
              <div
                data-testid="spectrum-tick-stop"
                className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-rose-500 -translate-x-1/2 rounded-full z-10"
                style={{ left: `${stopLossPct}%` }}
                title={`Stop ${currency}${stopLoss.toFixed(2)} (ตัดขาดทุน)`}
              />
            )}

            {/* Ticks: Buy Min & Buy Max */}
            {buyZoneMin != null && buyMinPct != null && (
              <div
                data-testid="spectrum-tick-buy"
                className="absolute -top-1 -bottom-1 w-0.5 bg-emerald-600 -translate-x-1/2 rounded-full z-10"
                style={{ left: `${buyMinPct}%` }}
                title={`Buy ${currency}${buyZoneMin.toFixed(2)} (เริ่มซื้อ)`}
              />
            )}
            {buyZoneMax != null && buyMaxPct != null && (
              <div
                data-testid="spectrum-tick-max"
                className="absolute -top-1 -bottom-1 w-0.5 bg-emerald-700 -translate-x-1/2 rounded-full z-10"
                style={{ left: `${buyMaxPct}%` }}
                title={`Max ${currency}${buyZoneMax.toFixed(2)} (เพดานซื้อ)`}
              />
            )}

            {/* Tick: Intrinsic Value */}
            {intrinsicValue != null && intrinsicPct != null && (
              <div
                data-testid="spectrum-tick-intrinsic"
                className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-sky-500 -translate-x-1/2 rounded-full z-10"
                style={{ left: `${intrinsicPct}%` }}
                title={`Intrinsic ${currency}${intrinsicValue.toFixed(2)} (มูลค่าจริง)`}
              />
            )}

            {/* Tick: 12M Target */}
            {targetPrice12m != null && targetPct != null && (
              <div
                data-testid="spectrum-tick-target"
                className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-emerald-600 -translate-x-1/2 rounded-full z-10"
                style={{ left: `${targetPct}%` }}
                title={`Target ${currency}${targetPrice12m.toFixed(2)} (เป้าหมาย 12M)`}
              />
            )}

            {/* Exact Current Price Dot + thin stem connecting up to pill */}
            <div
              className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 z-20 flex flex-col items-center pointer-events-none"
              style={{ left: `${currentPct}%` }}
            >
              <div className="w-0.5 h-3 bg-slate-900 -mt-3 mb-0" />
              <div className="w-3.5 h-3.5 bg-slate-900 border-2 border-white rounded-full shadow-md" />
            </div>
          </div>
        </div>

        {/* Zero-Collision Structured Price Levels Legend */}
        <div
          data-testid="spectrum-levels-legend"
          className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 pt-1"
        >
          {stopLoss != null && (
            <div className="rounded-lg border border-rose-200 bg-rose-50/70 px-2.5 py-1.5 text-[11px] flex flex-col">
              <div className="flex items-center gap-1.5 text-rose-700 font-bold font-mono tabular-nums whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-rose-500 shrink-0" />
                <span>Stop {currency}{stopLoss.toFixed(2)}</span>
              </div>
              <span className="text-rose-600/90 text-[10px]">
                ตัดขาดทุน ({(((stopLoss - currentPrice) / currentPrice) * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {buyZoneMin != null && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 px-2.5 py-1.5 text-[11px] flex flex-col">
              <div className="flex items-center gap-1.5 text-emerald-800 font-bold font-mono tabular-nums whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-emerald-500 shrink-0" />
                <span>Buy {currency}{buyZoneMin.toFixed(2)}</span>
              </div>
              <span className="text-emerald-700/90 text-[10px]">
                เริ่มซื้อ ({(((buyZoneMin - currentPrice) / currentPrice) * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {buyZoneMax != null && (
            <div className="rounded-lg border border-emerald-300/80 bg-emerald-50/90 px-2.5 py-1.5 text-[11px] flex flex-col">
              <div className="flex items-center gap-1.5 text-emerald-900 font-bold font-mono tabular-nums whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-emerald-700 shrink-0" />
                <span>Max {currency}{buyZoneMax.toFixed(2)}</span>
              </div>
              <span className="text-emerald-700/90 text-[10px]">
                เพดานซื้อ ({buyZoneMax >= currentPrice ? '+' : ''}{(((buyZoneMax - currentPrice) / currentPrice) * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {intrinsicValue != null && (
            <div className="rounded-lg border border-sky-200 bg-sky-50/70 px-2.5 py-1.5 text-[11px] flex flex-col">
              <div className="flex items-center gap-1.5 text-sky-800 font-bold font-mono tabular-nums whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-sky-500 shrink-0" />
                <span>Intrinsic {currency}{intrinsicValue.toFixed(2)}</span>
              </div>
              <span className="text-sky-700/90 text-[10px]">
                มูลค่าจริง ({intrinsicValue >= currentPrice ? '+' : ''}{(((intrinsicValue - currentPrice) / currentPrice) * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {targetPrice12m != null && (
            <div className="rounded-lg border border-emerald-300 bg-emerald-100/70 px-2.5 py-1.5 text-[11px] flex flex-col">
              <div className="flex items-center gap-1.5 text-emerald-900 font-bold font-mono tabular-nums whitespace-nowrap">
                <span className="w-2 h-2 rounded-full bg-emerald-600 shrink-0" />
                <span>Target {currency}{targetPrice12m.toFixed(2)}</span>
              </div>
              <span className="text-emerald-800/90 text-[10px]">
                เป้าหมาย 12M ({targetPrice12m >= currentPrice ? '+' : ''}{(((targetPrice12m - currentPrice) / currentPrice) * 100).toFixed(1)}%)
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default PriceSpectrumGauge
