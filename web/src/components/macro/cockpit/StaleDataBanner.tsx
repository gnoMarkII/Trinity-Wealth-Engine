import React from 'react'

export interface StaleDataBannerProps {
  isStale?: boolean | null
  reason?: string | null
  observedAt?: string | null
  sourceLabel?: string
  className?: string
}

export const StaleDataBanner: React.FC<StaleDataBannerProps> = ({
  isStale,
  reason,
  observedAt,
  sourceLabel,
  className = '',
}) => {
  if (!isStale) return null

  const cleanReason = typeof reason === 'string' && reason.trim().length > 0 ? reason.trim() : null

  return (
    <div
      role="status"
      className={`rounded-xl border border-amber-200/80 bg-amber-50/80 px-3 py-2 text-[11px] text-amber-900 leading-relaxed ${className}`}
    >
      <span className="font-semibold">ข้อมูลสำรอง/ล้าสมัย</span>
      {observedAt ? (
        <>
          {' '}
          ณ <span className="font-mono font-semibold">{observedAt}</span>
        </>
      ) : null}
      {cleanReason ? (
        <span> — {cleanReason}</span>
      ) : (
        <span>
          {' '}
          — แสดงข้อมูลสำรองล่าสุดชั่วคราวระหว่างรออัปเดตจาก{sourceLabel ? ` ${sourceLabel}` : 'ผู้ให้บริการ'}
        </span>
      )}
    </div>
  )
}
