import React from 'react'

export interface PriceActionDepthLadderProps {
  currentPrice: number
  keyResistance?: number | null
  keySupport?: number | null
  buyZoneMin?: number | null
  buyZoneMax?: number | null
  stopLoss?: number | null
  tacticalTarget?: number | null
  currency?: string
  className?: string
}

export const PriceActionDepthLadder: React.FC<PriceActionDepthLadderProps> = ({
  currentPrice,
  keyResistance,
  keySupport,
  buyZoneMin,
  buyZoneMax,
  stopLoss,
  tacticalTarget,
  currency = '$',
  className = '',
}) => {
  const resistance = keyResistance ?? tacticalTarget ?? currentPrice * 1.15
  const hasDistinctLevels =
    keySupport != null && stopLoss != null && Math.abs(keySupport - stopLoss) >= 0.01
  const floor =
    keySupport != null && stopLoss != null
      ? Math.min(keySupport, stopLoss)
      : (keySupport ?? stopLoss ?? currentPrice * 0.9)

  // Calculate distance percentages from current price
  const distResistancePct = currentPrice > 0 ? ((resistance - currentPrice) / currentPrice) * 100 : 0
  const distFloorPct = currentPrice > 0 ? ((currentPrice - floor) / currentPrice) * 100 : 0
  const distKeySupportPct =
    currentPrice > 0 && keySupport != null ? ((currentPrice - keySupport) / currentPrice) * 100 : 0
  const distStopLossPct =
    currentPrice > 0 && stopLoss != null ? ((currentPrice - stopLoss) / currentPrice) * 100 : 0

  const isInBuyZone =
    buyZoneMin != null && buyZoneMax != null && currentPrice >= buyZoneMin && currentPrice <= buyZoneMax

  // Ladder position percentage for current price between floor and resistance
  const range = Math.max(0.01, resistance - floor)
  const currentPosPct = Math.min(95, Math.max(5, ((currentPrice - floor) / range) * 100))
  const isBelowBuyZone = buyZoneMin != null && currentPrice < buyZoneMin
  const isAboveBuyZone = buyZoneMax != null && currentPrice > buyZoneMax

  let badgeText = '⚡ Evaluating Entry Zone'
  let badgeClass = 'bg-slate-100 text-slate-700 border-slate-200'

  if (isInBuyZone) {
    badgeText = '🎯 Price in Optimal Entry Channel'
    badgeClass = 'bg-emerald-50 text-emerald-800 border-emerald-300'
  } else if (isBelowBuyZone) {
    badgeText = '⚠️ Below Buy Zone (Wait for Base)'
    badgeClass = 'bg-rose-50 text-rose-800 border-rose-300'
  } else if (isAboveBuyZone) {
    badgeText = '⏳ Above Buy Zone (Wait for Dip)'
    badgeClass = 'bg-slate-100 text-slate-700 border-slate-200'
  }

  return (
    <div
      data-testid="price-action-depth-ladder"
      className={`rounded-xl border border-edge/80 bg-surface/90 p-4 space-y-4 ${className}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-edge/50 pb-2.5">
        <div className="flex items-center gap-2">
          <span className="text-base">🪜</span>
          <span className="text-xs font-bold text-slate-800 tracking-tight">
            Support / Resistance Depth Ladder & Execution Channels
          </span>
        </div>
        <span className={`px-2 py-0.5 text-[11px] font-bold rounded-full border ${badgeClass}`}>
          {badgeText}
        </span>
      </div>

      {/* Vertical Depth Visualization */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
        {/* Level 1: Resistance Ceiling */}
        <div className="p-3 rounded-xl border border-rose-200 bg-rose-50/40 flex flex-col justify-between">
          <div className="flex items-center justify-between text-[11px] font-bold text-rose-800 uppercase">
            <span>🔴 Major Resistance (Ceiling)</span>
            <span>+{distResistancePct.toFixed(1)}%</span>
          </div>
          <div className="mt-2 font-mono font-black text-xl text-rose-950">
            {currency}{resistance.toFixed(2)}
          </div>
          <span className="text-[11px] text-slate-500 mt-1">
            Weekly Pivot R1 / Target Resistance
          </span>
        </div>

        {/* Level 2: Current Analysis Price */}
        <div className="p-3 rounded-xl border-2 border-sky-400 bg-sky-50/60 shadow-sm flex flex-col justify-between">
          <div className="flex items-center justify-between text-[11px] font-bold text-sky-800 uppercase">
            <span>🔵 Current Analysis Close</span>
            <span className="animate-pulse">📍 PIN</span>
          </div>
          <div className="mt-2 font-mono font-black text-2xl text-sky-950">
            {currency}{currentPrice.toFixed(2)}
          </div>
          <span className="text-[11px] text-sky-700 font-semibold mt-1">
            Channel Position: {currentPosPct.toFixed(0)}% from floor
          </span>
        </div>

        {/* Level 3: Optimal Buy Zone Channel */}
        <div className="p-3 rounded-xl border border-emerald-200 bg-emerald-50/40 flex flex-col justify-between">
          <div className="flex items-center justify-between text-[11px] font-bold text-emerald-800 uppercase">
            <span>🟢 Accumulation Zone</span>
            {isInBuyZone && <span className="text-emerald-700 font-extrabold">IN ZONE</span>}
          </div>
          <div className="mt-2 font-mono font-bold text-lg text-emerald-950 truncate">
            {buyZoneMin != null && buyZoneMax != null
              ? `${currency}${buyZoneMin.toFixed(2)} - ${currency}${buyZoneMax.toFixed(2)}`
              : 'N/A'}
          </div>
          <span className="text-[11px] text-slate-500 mt-1">
            Low-risk institutional pullback entry
          </span>
        </div>

        {/* Level 4: Key Support & Stop Loss (distinct lines when both exist and differ) */}
        <div className="p-3 rounded-xl border border-slate-200 bg-slate-50/80 flex flex-col justify-between gap-2">
          {hasDistinctLevels ? (
            <>
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] font-bold text-slate-600 uppercase">
                  <span>🛡️ แนวรับสำคัญ</span>
                  <span className="text-slate-600">-{distKeySupportPct.toFixed(1)}%</span>
                </div>
                <div className="font-mono font-bold text-base text-slate-900">
                  {currency}{keySupport!.toFixed(2)}
                </div>
              </div>
              <div className="pt-1.5 border-t border-slate-200/80 space-y-1">
                <div className="flex items-center justify-between text-[11px] font-bold text-rose-700 uppercase">
                  <span>🛑 Stop Loss</span>
                  <span className="text-rose-600">-{distStopLossPct.toFixed(1)}%</span>
                </div>
                <div className="font-mono font-black text-base text-rose-900">
                  {currency}{stopLoss!.toFixed(2)}
                </div>
              </div>
            </>
          ) : stopLoss != null ? (
            <>
              <div className="flex items-center justify-between text-[11px] font-bold text-rose-700 uppercase">
                <span>🛑 Stop Loss (จุดตัดขาดทุน)</span>
                <span className="text-rose-600">-{distStopLossPct.toFixed(1)}%</span>
              </div>
              <div className="mt-2 font-mono font-black text-xl text-slate-900">
                {currency}{stopLoss.toFixed(2)}
              </div>
              <span className="text-[11px] text-slate-500 mt-1">
                Invalidation Floor (จุดตัดขาดทุน)
              </span>
            </>
          ) : (
            <>
              <div className="flex items-center justify-between text-[11px] font-bold text-slate-600 uppercase">
                <span>🛡️ แนวรับสำคัญ (Key Support)</span>
                <span className="text-rose-600">-{distFloorPct.toFixed(1)}%</span>
              </div>
              <div className="mt-2 font-mono font-black text-xl text-slate-900">
                {currency}{floor.toFixed(2)}
              </div>
              <span className="text-[11px] text-slate-500 mt-1">
                Support Floor (Gap / Pivot S1)
              </span>
            </>
          )}
        </div>
      </div>

      {/* Channel Relative Depth Bar */}
      <div className="space-y-1.5 pt-1">
        <div className="flex items-center justify-between text-[11px] font-bold text-slate-500">
          <span>FLOOR ({currency}{floor.toFixed(2)})</span>
          <span className="text-sky-700 font-mono">CURRENT: {currency}{currentPrice.toFixed(2)}</span>
          <span>CEILING ({currency}{resistance.toFixed(2)})</span>
        </div>

        <div className="relative w-full h-3 rounded-full bg-gradient-to-r from-rose-200 via-emerald-100 to-rose-200 overflow-hidden shadow-inner border border-edge/60">
          {/* Optimal Buy Zone Range Highlight */}
          {buyZoneMin != null && buyZoneMax != null && (
            <div
              className="absolute top-0 bottom-0 bg-emerald-500/30 border-x border-emerald-500/50"
              style={{
                left: `${Math.max(0, ((buyZoneMin - floor) / range) * 100)}%`,
                width: `${Math.min(100, Math.max(5, ((buyZoneMax - buyZoneMin) / range) * 100))}%`,
              }}
              title="Optimal Buy Zone Range"
            />
          )}

          {/* Current Price Marker Pin */}
          <div
            className="absolute top-0 bottom-0 w-3 bg-sky-600 border border-white rounded-full shadow-[0_0_8px_rgba(2,132,199,0.8)] -translate-x-1.5 transition-all duration-500"
            style={{ left: `${currentPosPct}%` }}
            title={`Current Price: ${currency}${currentPrice.toFixed(2)}`}
          />
        </div>
      </div>
    </div>
  )
}

export default PriceActionDepthLadder
