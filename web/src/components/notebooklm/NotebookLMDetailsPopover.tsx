import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

interface NotebookLMDetailsPopoverProps {
  open: boolean
  anchorRef: React.RefObject<HTMLElement | null>
  onClose: () => void
  children: React.ReactNode
}

interface PopoverCoords {
  top: number
  left: number
  width: number
  maxHeight: number
}

const VIEWPORT_MARGIN = 12
const MAX_POPOVER_WIDTH = 384
const MAX_POPOVER_HEIGHT = 600
const VERTICAL_GAP = 8

function computeCoords(anchorEl: HTMLElement | null): PopoverCoords {
  const vw = typeof window !== 'undefined' ? window.innerWidth : 1280
  const vh = typeof window !== 'undefined' ? window.innerHeight : 800
  const width = Math.min(MAX_POPOVER_WIDTH, Math.max(280, vw - VIEWPORT_MARGIN * 2))

  if (!anchorEl) {
    return {
      top: 64,
      left: Math.max(VIEWPORT_MARGIN, vw - width - VIEWPORT_MARGIN),
      width,
      maxHeight: Math.min(MAX_POPOVER_HEIGHT, vh - 80),
    }
  }

  const rect = anchorEl.getBoundingClientRect()
  const preferredLeft = rect.right - width
  const left = Math.max(
    VIEWPORT_MARGIN,
    Math.min(preferredLeft, vw - width - VIEWPORT_MARGIN)
  )

  const rawTop = rect.bottom + VERTICAL_GAP
  const top = Math.max(VIEWPORT_MARGIN, Math.min(rawTop, Math.max(VIEWPORT_MARGIN, vh - 220)))
  const availableBelow = vh - top - VIEWPORT_MARGIN
  const maxHeight = Math.max(200, Math.min(MAX_POPOVER_HEIGHT, availableBelow))

  return { top, left, width, maxHeight }
}

export const NotebookLMDetailsPopover: React.FC<NotebookLMDetailsPopoverProps> = ({
  open,
  anchorRef,
  onClose,
  children,
}) => {
  const panelRef = useRef<HTMLDivElement>(null)
  const [coords, setCoords] = useState<PopoverCoords>(() => computeCoords(null))

  useLayoutEffect(() => {
    if (!open) return
    const updatePosition = () => {
      setCoords(computeCoords(anchorRef.current))
    }
    updatePosition()
    window.addEventListener('resize', updatePosition)
    window.addEventListener('scroll', updatePosition, true)
    return () => {
      window.removeEventListener('resize', updatePosition)
      window.removeEventListener('scroll', updatePosition, true)
    }
  }, [open, anchorRef])

  useEffect(() => {
    if (!open) return

    const handleClickOutside = (e: MouseEvent) => {
      const target = e.target as Node
      if (panelRef.current?.contains(target)) return
      if (anchorRef.current?.contains(target)) return
      onClose()
    }

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        onClose()
      }
    }

    document.addEventListener('mousedown', handleClickOutside)
    window.addEventListener('keydown', handleKeyDown, true)
    return () => {
      document.removeEventListener('mousedown', handleClickOutside)
      window.removeEventListener('keydown', handleKeyDown, true)
    }
  }, [open, anchorRef, onClose])

  if (!open || typeof document === 'undefined') return null

  return createPortal(
    <div
      ref={panelRef}
      role="dialog"
      aria-label="รายละเอียดแหล่งข้อมูล NotebookLM"
      data-testid="notebooklm-details-popover"
      style={{
        position: 'fixed',
        top: `${coords.top}px`,
        left: `${coords.left}px`,
        width: `${coords.width}px`,
        maxHeight: `${coords.maxHeight}px`,
      }}
      className="z-[90] overflow-y-auto custom-scrollbar rounded-2xl border border-sky-200/90 bg-white/[0.98] p-4 shadow-[0_18px_48px_rgba(15,23,42,0.18)] backdrop-blur-xl animate-dropdown-in"
    >
      {children}
    </div>,
    document.body
  )
}
