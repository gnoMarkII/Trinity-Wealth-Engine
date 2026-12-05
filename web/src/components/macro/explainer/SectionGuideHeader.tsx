import React from 'react'
import { ContextTooltip, type ContextTooltipProps } from './ContextTooltip'

export interface SectionGuideHeaderProps {
  title: React.ReactNode
  whatText: string
  whyText?: string
  tooltip?: Omit<ContextTooltipProps, 'children'>
  rightSlot?: React.ReactNode
  headingAs?: 'h2' | 'h3' | 'h4'
  className?: string
}

/**
 * Lightweight, anti-banner-fatigue section header used consistently across Macro Cockpit.
 * Keeps explanatory guidance as a calm muted 1-line subtitle directly under the heading,
 * reserving highlighted borders strictly for Verdict / Traffic-Light callouts.
 */
export const SectionGuideHeader: React.FC<SectionGuideHeaderProps> = ({
  title,
  whatText,
  whyText,
  tooltip,
  rightSlot,
  headingAs = 'h2',
  className = '',
}) => {
  const HeadingTag = headingAs
  const headingClass =
    headingAs === 'h2'
      ? 'text-base font-bold text-slate-900 tracking-tight'
      : headingAs === 'h3'
        ? 'text-sm font-bold text-slate-900 tracking-tight'
        : 'text-xs sm:text-sm font-semibold text-slate-900'

  return (
    <div className={`space-y-1.5 border-b border-sky-100/80 pb-2.5 ${className}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 basis-56 flex-1 min-w-0">
          <HeadingTag className={headingClass}>{title}</HeadingTag>
          {tooltip && <ContextTooltip {...tooltip} />}
        </div>
        {rightSlot && <div className="max-w-full shrink-0">{rightSlot}</div>}
      </div>
      <p className="text-xs leading-relaxed text-slate-500">
        <span className="font-semibold text-slate-700">ดูเพื่ออะไร:</span> {whatText}
        {whyText ? (
          <>
            <span className="mx-1.5 text-slate-300">•</span>
            <span className="font-semibold text-slate-700">ทำไมสำคัญ:</span> {whyText}
          </>
        ) : null}
      </p>
    </div>
  )
}
