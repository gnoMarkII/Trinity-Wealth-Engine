import React, { useState, useRef, useEffect, useLayoutEffect, useCallback } from 'react'
import { createPortal } from 'react-dom'

export interface ContextTooltipProps {
  title: string
  whatIsIt?: string
  howToRead?: string
  impactOnMoney?: string
  what?: string
  normalBenchmark?: string
  decisionImpact?: string
  children?: React.ReactNode
  align?: 'left' | 'right' | 'center'
}

interface PopupPosition {
  top: number
  left: number
  maxHeight: number
}

const VIEWPORT_MARGIN = 12
const POPUP_GAP = 8
const FALLBACK_WIDTH = 384
const FALLBACK_HEIGHT = 280

export const ContextTooltip: React.FC<ContextTooltipProps> = ({
  title,
  whatIsIt,
  howToRead,
  impactOnMoney,
  what,
  normalBenchmark,
  decisionImpact,
  children,
  align = 'center',
}) => {
  const [isOpen, setIsOpen] = useState(false)
  const [fontScaleAttr, setFontScaleAttr] = useState<string | undefined>(undefined)
  const [position, setPosition] = useState<PopupPosition>({
    top: VIEWPORT_MARGIN,
    left: VIEWPORT_MARGIN,
    maxHeight: 500,
  })
  const triggerRef = useRef<HTMLButtonElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)

  const actualWhat = whatIsIt || what || ''
  const actualHow = howToRead || normalBenchmark || ''
  const actualImpact = impactOnMoney || decisionImpact || ''

  const updatePosition = useCallback(() => {
    const triggerEl = triggerRef.current
    if (!triggerEl || typeof window === 'undefined') return

    const triggerRect = triggerEl.getBoundingClientRect()
    const popupEl = popupRef.current
    const vw = window.innerWidth || 1024
    const vh = window.innerHeight || 768

    const popupWidth = Math.min(
      popupEl?.offsetWidth || FALLBACK_WIDTH,
      Math.max(240, vw - VIEWPORT_MARGIN * 2)
    )
    const popupHeight = popupEl?.offsetHeight || FALLBACK_HEIGHT

    // Preferred horizontal anchor, then strictly clamped inside [margin, vw - popupWidth - margin]
    let desiredLeft: number
    if (align === 'left') {
      desiredLeft = triggerRect.left
    } else if (align === 'right') {
      desiredLeft = triggerRect.right - popupWidth
    } else {
      desiredLeft = triggerRect.left + triggerRect.width / 2 - popupWidth / 2
    }
    const clampedLeft = Math.max(
      VIEWPORT_MARGIN,
      Math.min(vw - popupWidth - VIEWPORT_MARGIN, desiredLeft)
    )

    // Smart vertical placement: prefer below, flip above if clipped at bottom and top has more space
    const spaceBelow = vh - triggerRect.bottom - POPUP_GAP - VIEWPORT_MARGIN
    const spaceAbove = triggerRect.top - POPUP_GAP - VIEWPORT_MARGIN
    const placeAbove = spaceBelow < popupHeight && spaceAbove > spaceBelow

    let top: number
    let maxHeight: number
    if (placeAbove) {
      maxHeight = Math.max(160, Math.min(vh - VIEWPORT_MARGIN * 2, spaceAbove))
      const renderedHeight = Math.min(popupHeight, maxHeight)
      top = Math.max(VIEWPORT_MARGIN, triggerRect.top - POPUP_GAP - renderedHeight)
    } else {
      maxHeight = Math.max(160, Math.min(vh - VIEWPORT_MARGIN * 2, spaceBelow))
      top = Math.min(
        Math.max(VIEWPORT_MARGIN, triggerRect.bottom + POPUP_GAP),
        Math.max(VIEWPORT_MARGIN, vh - VIEWPORT_MARGIN - Math.min(popupHeight, maxHeight))
      )
    }

    setPosition({ top, left: clampedLeft, maxHeight })
  }, [align])

  // Compute exact position before paint + keep synced on resize/scroll while open
  useLayoutEffect(() => {
    if (!isOpen) return
    const scaleHost = triggerRef.current?.closest('[data-font-scale]')
    setFontScaleAttr(scaleHost?.getAttribute('data-font-scale') || undefined)
    updatePosition()

    const rafId = typeof window.requestAnimationFrame === 'function'
      ? window.requestAnimationFrame(() => updatePosition())
      : null

    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => {
      if (rafId !== null && typeof window.cancelAnimationFrame === 'function') {
        window.cancelAnimationFrame(rafId)
      }
      window.removeEventListener('resize', updatePosition)
      window.removeEventListener('scroll', updatePosition, true)
    }
  }, [isOpen, updatePosition])

  // Close on outside click or Escape key
  useEffect(() => {
    if (!isOpen) return

    function handleClickOutside(event: MouseEvent) {
      const target = event.target as Node
      const insideTrigger = triggerRef.current?.contains(target)
      const insidePopup = popupRef.current?.contains(target)
      if (!insideTrigger && !insidePopup) {
        setIsOpen(false)
      }
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setIsOpen(false)
        triggerRef.current?.focus()
      }
    }

    document.addEventListener('mousedown', handleClickOutside)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('mousedown', handleClickOutside)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [isOpen])

  const popupContent = isOpen ? (
    <div
      ref={popupRef}
      role="tooltip"
      data-font-scale={fontScaleAttr}
      style={{
        position: 'fixed',
        top: `${Math.round(position.top)}px`,
        left: `${Math.round(position.left)}px`,
        maxHeight: `${Math.round(position.maxHeight)}px`,
      }}
      className="macro-scalable z-[9999] w-[min(24rem,calc(100vw-24px))] overflow-y-auto custom-scrollbar rounded-2xl border border-sky-200/90 bg-white p-4 shadow-2xl ring-1 ring-slate-900/5 text-xs text-slate-700 animate-dropdown-in"
    >
      <div className="flex items-start justify-between gap-2 pb-2.5 border-b border-slate-100">
        <span className="font-bold text-slate-900 text-sm flex items-start gap-1.5 leading-snug">
          <span className="shrink-0" aria-hidden="true">💡</span>
          <span>{title}</span>
        </span>
        <button
          type="button"
          onClick={() => setIsOpen(false)}
          aria-label="ปิดคำอธิบาย"
          className="rounded-lg px-1.5 py-0.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800 text-xs font-semibold shrink-0 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
        >
          ✕
        </button>
      </div>

      <div className="mt-3 space-y-2.5 text-xs leading-relaxed">
        {actualWhat && (
          <div className="bg-sky-50/70 rounded-xl p-2.5 border border-sky-100/90">
            <span className="font-bold text-sky-950 block mb-0.5">📌 มันคืออะไร:</span>
            <span className="text-slate-700 block">{actualWhat}</span>
          </div>
        )}

        {actualHow && (
          <div className="bg-amber-50/70 rounded-xl p-2.5 border border-amber-100/90">
            <span className="font-bold text-amber-950 block mb-0.5">📊 วิธีดู (สูง/ต่ำ/ปกติ):</span>
            <span className="text-slate-700 block">{actualHow}</span>
          </div>
        )}

        {actualImpact && (
          <div className="bg-emerald-50/70 rounded-xl p-2.5 border border-emerald-100/90">
            <span className="font-bold text-emerald-950 block mb-0.5">💰 กระทบเงินในกระเป๋าเรายังไง:</span>
            <span className="text-slate-700 block">{actualImpact}</span>
          </div>
        )}
      </div>
    </div>
  ) : null

  return (
    <span className="relative inline-flex items-center">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setIsOpen((prev) => !prev)}
        className="inline-flex items-center justify-center rounded-full p-0.5 text-slate-600 hover:text-sky-700 hover:bg-sky-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
        title={`คลิกเพื่อดูคำอธิบาย: ${title}`}
        aria-label={`คำอธิบาย: ${title}`}
        aria-expanded={isOpen}
      >
        {children || (
          <span className="inline-flex h-5 items-center gap-1 rounded-full border border-sky-200/90 bg-sky-50/70 px-1.5 text-[11px] font-semibold text-sky-800 hover:border-sky-400 hover:bg-sky-100/80 transition-colors">
            <span className="font-bold">?</span>
            <span className="hidden sm:inline">อธิบาย</span>
          </span>
        )}
      </button>

      {popupContent && typeof document !== 'undefined' ? createPortal(popupContent, document.body) : popupContent}
    </span>
  )
}
