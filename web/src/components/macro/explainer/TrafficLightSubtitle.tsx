import React from 'react'

export type TrafficStatus = 'positive' | 'warning' | 'danger' | 'neutral' | 'info'

export interface TrafficLightSubtitleProps {
  status: TrafficStatus
  text: string
  icon?: string
  className?: string
}

const STATUS_CONFIG: Record<TrafficStatus, { bg: string; border: string; text: string; defaultIcon: string }> = {
  positive: {
    bg: 'bg-emerald-50/80',
    border: 'border-emerald-200/80',
    text: 'text-emerald-900',
    defaultIcon: '🟢',
  },
  warning: {
    bg: 'bg-amber-50/80',
    border: 'border-amber-200/80',
    text: 'text-amber-900',
    defaultIcon: '⚠️',
  },
  danger: {
    bg: 'bg-rose-50/80',
    border: 'border-rose-200/80',
    text: 'text-rose-900',
    defaultIcon: '🚨',
  },
  neutral: {
    bg: 'bg-slate-50/80',
    border: 'border-slate-200/80',
    text: 'text-slate-800',
    defaultIcon: '⚪',
  },
  info: {
    bg: 'bg-sky-50/80',
    border: 'border-sky-200/80',
    text: 'text-sky-900',
    defaultIcon: '💡',
  },
}

const LEADING_STATUS_ICON_RE =
  /^(?:🟢|🟡|🔴|⚪|🔵|⚠️|⚠|🚨|✅|💡|⚖️|⚖|🏛️|🏛|🪙|💵|💱)\s*/u

export const TrafficLightSubtitle: React.FC<TrafficLightSubtitleProps> = ({
  status,
  text,
  icon,
  className = '',
}) => {
  const cfg = STATUS_CONFIG[status]
  const displayIcon = icon || cfg.defaultIcon
  const cleanText = text.replace(LEADING_STATUS_ICON_RE, '')

  return (
    <div
      className={`flex w-full items-start gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-medium leading-snug ${cfg.bg} ${cfg.border} ${cfg.text} ${className}`}
    >
      <span className="shrink-0 text-[11px] leading-snug" aria-hidden="true">
        {displayIcon}
      </span>
      <span className="min-w-0 flex-1 break-words">{cleanText}</span>
    </div>
  )
}

