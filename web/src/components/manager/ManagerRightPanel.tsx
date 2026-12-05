import { useState, useEffect, useCallback, useRef } from 'react'
import type { ActiveAgentStatusDTO, KanbanCardDTO } from '../../api/types'
import ManagerLiveExecutionView from './ManagerLiveExecutionView'
import ManagerSwarmView from './ManagerSwarmView'
import ManagerKanbanView from './ManagerKanbanView'
import MorningDeltaCard from './MorningDeltaCard'
import {
  CloseIcon,
  CompactLayoutIcon,
  ExpandIcon,
  KanbanBoardIcon,
  SwarmNodesIcon,
  TempleReviewIcon,
} from '../ui/AppIcons'

export type ManagerRightPanelTab = 'kanban' | 'execution' | 'swarm' | 'review'
export type KanbanWidthMode = 'compact' | 'wide' | 'full'
export type WorkspaceMode = 'chat' | 'split' | 'board'

const STORAGE_KEY_PANEL_WIDTH = 'trinity_manager_right_panel_width'
const DEFAULT_PANEL_WIDTH = 420
const MIN_PANEL_WIDTH = 340
const MAX_PANEL_WIDTH = 1200
const WIDE_KANBAN_THRESHOLD = 680

export interface ManagerRightPanelProps {
  isOpen: boolean
  onClose: () => void
  activeTab: ManagerRightPanelTab
  onTabChange: (tab: ManagerRightPanelTab) => void
  selectedJobId: string | null
  onSelectJob: (jobId: string) => void
  detectedJobIds: string[]
  activeAgentStatus?: ActiveAgentStatusDTO | null
  refreshTrigger?: number
  workspaceMode?: WorkspaceMode
  onWorkspaceModeChange?: (mode: WorkspaceMode) => void
  highlightedJobId?: string | null
  requestedCardId?: string | null
  requestedInspectorTab?: 'summary' | 'log'
  onInspectorClosed?: () => void
  onPinCardToChat?: (card: KanbanCardDTO) => void
  onCardsSync?: (cards: KanbanCardDTO[]) => void
  onTriggerQuickJob?: (prompt: string) => void
  onAskAiWithCard?: (prompt: string, card: KanbanCardDTO) => void
}

function loadInitialWidth(): number {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_PANEL_WIDTH)
    if (!raw) return DEFAULT_PANEL_WIDTH
    const parsed = Number(raw)
    if (Number.isFinite(parsed) && parsed >= MIN_PANEL_WIDTH && parsed <= MAX_PANEL_WIDTH) {
      return parsed
    }
  } catch {
    // ignore storage errors
  }
  return DEFAULT_PANEL_WIDTH
}

export default function ManagerRightPanel({
  isOpen,
  onClose,
  activeTab,
  onTabChange,
  selectedJobId,
  onSelectJob,
  detectedJobIds,
  activeAgentStatus,
  refreshTrigger,
  workspaceMode = 'split',
  onWorkspaceModeChange,
  highlightedJobId,
  requestedCardId,
  requestedInspectorTab = 'summary',
  onInspectorClosed,
  onPinCardToChat,
  onCardsSync,
  onTriggerQuickJob,
  onAskAiWithCard,
}: ManagerRightPanelProps) {
  const [kanbanWidthMode, setKanbanWidthMode] = useState<KanbanWidthMode>('compact')
  const [panelWidth, setPanelWidth] = useState<number>(loadInitialWidth)
  const [isResizing, setIsResizing] = useState(false)
  const [approvalCount, setApprovalCount] = useState<number>(0)
  const dragStartRef = useRef<{ startX: number; startWidth: number } | null>(null)

  const clampWidth = useCallback((w: number) => {
    const maxAllowed =
      typeof window !== 'undefined' && window.innerWidth > 768
        ? Math.min(MAX_PANEL_WIDTH, Math.max(MIN_PANEL_WIDTH, window.innerWidth - 280))
        : MAX_PANEL_WIDTH
    return Math.round(Math.min(maxAllowed, Math.max(MIN_PANEL_WIDTH, w)))
  }, [])

  const updateWidth = useCallback(
    (nextWidth: number) => {
      const clamped = clampWidth(nextWidth)
      setPanelWidth(clamped)
      setKanbanWidthMode(clamped >= WIDE_KANBAN_THRESHOLD ? 'wide' : 'compact')
      try {
        localStorage.setItem(STORAGE_KEY_PANEL_WIDTH, String(clamped))
      } catch {
        // ignore storage errors
      }
    },
    [clampWidth]
  )

  useEffect(() => {
    if (!isResizing) return

    function handleMouseMove(e: MouseEvent) {
      if (!dragStartRef.current) return
      // Dragging left increases right panel width; dragging right decreases it
      const deltaX = dragStartRef.current.startX - e.clientX
      updateWidth(dragStartRef.current.startWidth + deltaX)
    }

    function handleMouseUp() {
      setIsResizing(false)
      dragStartRef.current = null
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
    }

    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    return () => {
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
    }
  }, [isResizing, updateWidth])

  useEffect(() => {
    if (!isOpen || workspaceMode === 'board') return
    function onKeyDown(e: KeyboardEvent) {
      if (!e.defaultPrevented && e.key === 'Escape' && window.innerWidth < 1280) {
        onClose()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isOpen, workspaceMode, onClose])

  if (!isOpen) return null

  const isBoardFocus = workspaceMode === 'board'
  const isFullMode = isBoardFocus || (activeTab === 'kanban' && kanbanWidthMode === 'full')
  const effectiveKanbanLayout: KanbanWidthMode = isFullMode
    ? 'full'
    : panelWidth >= WIDE_KANBAN_THRESHOLD || kanbanWidthMode === 'wide'
      ? 'wide'
      : 'compact'

  // Dynamic width classes and inline width style for smooth left-right resizing
  const widthClasses = isBoardFocus
    ? 'flex-1 min-w-0 h-full w-full max-w-none'
    : isFullMode
      ? 'w-full max-w-none xl:w-full xl:max-w-none xl:flex-1'
      : 'w-full max-w-[92vw] xl:shrink-0'

  const inlinePanelStyle = isFullMode ? undefined : { width: `${panelWidth}px` }

  function handleResizeStart(e: React.MouseEvent<HTMLDivElement>) {
    e.preventDefault()
    if (isFullMode) {
      const fallbackStart =
        typeof window !== 'undefined' ? Math.min(880, window.innerWidth - 400) : 760
      setKanbanWidthMode('wide')
      setPanelWidth(fallbackStart)
      dragStartRef.current = { startX: e.clientX, startWidth: fallbackStart }
    } else {
      dragStartRef.current = { startX: e.clientX, startWidth: panelWidth }
    }
    setIsResizing(true)
  }

  function handleResizeDoubleClick() {
    setKanbanWidthMode('compact')
    setPanelWidth(DEFAULT_PANEL_WIDTH)
    try {
      localStorage.setItem(STORAGE_KEY_PANEL_WIDTH, String(DEFAULT_PANEL_WIDTH))
    } catch {
      // ignore
    }
  }

  function handleResizeKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      updateWidth(panelWidth + 40)
    } else if (e.key === 'ArrowRight') {
      e.preventDefault()
      updateWidth(panelWidth - 40)
    }
  }

  return (
    <>
      {/* Mobile Backdrop Overlay (only on < xl screens in split mode) */}
      {!isBoardFocus && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/20 backdrop-blur-sm xl:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      {/* Main Panel Container */}
      <aside
        style={inlinePanelStyle}
        data-testid="manager-right-panel"
        className={`${
          isBoardFocus
            ? 'order-1 relative flex flex-col bg-panel/90 backdrop-blur-xl'
            : `order-2 fixed inset-y-0 right-0 z-50 flex flex-col border-l border-sky-100/80 bg-panel/95 shadow-[-12px_0_32px_rgba(14,165,233,0.05)] backdrop-blur-xl ${
                isResizing ? 'transition-none' : 'transition-[width] duration-200 ease-out'
              } xl:static xl:z-auto xl:h-full`
        } ${widthClasses}`}
        aria-label="Agent Work, Kanban and Swarm Panel"
      >
        {/* Interactive Drag-to-Resize Handle on Left Edge (Split Desk only) */}
        {!isBoardFocus && (
          <div
            role="separator"
            tabIndex={0}
            aria-orientation="vertical"
            aria-label="ปรับขนาดแถบด้านข้าง"
            aria-valuenow={panelWidth}
            aria-valuemin={MIN_PANEL_WIDTH}
            aria-valuemax={MAX_PANEL_WIDTH}
            title="ลากซ้าย-ขวาเพื่อปรับขนาด (ดับเบิลคลิกเพื่อรีเซ็ต)"
            onMouseDown={handleResizeStart}
            onDoubleClick={handleResizeDoubleClick}
            onKeyDown={handleResizeKeyDown}
            className={`group absolute inset-y-0 -left-1.5 z-30 hidden w-3 cursor-col-resize items-center justify-center xl:flex ${
              isResizing ? 'bg-sky-400/20' : 'hover:bg-sky-400/15'
            }`}
          >
            {/* Subtle central grip pill */}
            <div
              className={`h-10 w-1 rounded-full transition-all ${
                isResizing
                  ? 'h-16 bg-sky-500 shadow-[0_0_8px_rgba(14,165,233,0.6)]'
                  : 'bg-sky-200/80 group-hover:h-14 group-hover:bg-sky-400'
              }`}
            />
            {/* Floating width indicator badge while actively dragging */}
            {isResizing && (
              <span className="pointer-events-none absolute -left-16 top-1/2 -translate-y-1/2 rounded-lg bg-slate-900/90 px-2 py-0.5 font-mono text-xs font-semibold text-white shadow-md">
                {panelWidth}px
              </span>
            )}
          </div>
        )}

        {/* Top Header with Tab Switcher & Action Buttons */}
        <div className="flex h-12 shrink-0 items-center justify-between border-b border-sky-100/80 px-3 bg-white/75 backdrop-blur-md gap-2">
          {/* Segmented Tab Controls — Primary Work Desk Tabs */}
          <div className="flex items-center rounded-xl bg-sky-100/50 p-0.5 overflow-x-auto no-scrollbar">
            {/* Kanban Tab */}
            <button
              type="button"
              onClick={() => onTabChange('kanban')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs sm:text-sm font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                activeTab === 'kanban'
                  ? 'bg-white text-sky-950 shadow-sm'
                  : 'text-slate-600 hover:text-sky-950'
              }`}
            >
              <KanbanBoardIcon className="h-3.5 w-3.5 text-section-accent" />
              <span>บอร์ดงาน</span>
              {approvalCount > 0 && (
                <span className="rounded-full bg-amber-100 px-1.5 py-0.5 text-[11px] font-mono font-bold text-amber-800 animate-pulse">
                  {approvalCount}
                </span>
              )}
            </button>

            {/* Morning Delta Tab */}
            <button
              type="button"
              onClick={() => onTabChange('review')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs sm:text-sm font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                activeTab === 'review'
                  ? 'bg-white text-sky-950 shadow-sm'
                  : 'text-slate-600 hover:text-sky-950'
              }`}
            >
              <TempleReviewIcon className="h-3.5 w-3.5 text-section-accent" />
              <span>Morning Delta</span>
            </button>

            {/* Swarm Tab */}
            <button
              type="button"
              onClick={() => onTabChange('swarm')}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs sm:text-sm font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                activeTab === 'swarm'
                  ? 'bg-white text-sky-950 shadow-sm'
                  : 'text-slate-600 hover:text-sky-950'
              }`}
            >
              <SwarmNodesIcon className="h-3.5 w-3.5 text-section-accent" />
              <span>Trinity Swarm</span>
              <span className="rounded-full bg-sky-200/80 px-1.5 py-0.5 text-[11px] font-mono font-bold text-sky-900">
                5
              </span>
            </button>
          </div>

          {/* Right Header Controls (Standalone Width Toggle when not controlled by Top Bar + Close Button) */}
          <div className="flex items-center gap-1">
            {activeTab === 'kanban' && !onWorkspaceModeChange && (
              <div className="hidden sm:flex items-center rounded-lg border border-sky-100 bg-white/80 p-0.5">
                <button
                  type="button"
                  onClick={() => {
                    setKanbanWidthMode('compact')
                    setPanelWidth(DEFAULT_PANEL_WIDTH)
                  }}
                  title="มุมมองกะทัดรัด (คอลัมน์เดียว)"
                  aria-label="มุมมองกะทัดรัด (คอลัมน์เดียว)"
                  className={`rounded p-1 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                    effectiveKanbanLayout === 'compact'
                      ? 'bg-sky-100 text-sky-900 font-bold'
                      : 'text-slate-500 hover:text-slate-700'
                  }`}
                >
                  <CompactLayoutIcon className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setKanbanWidthMode('full')}
                  title="มุมมองขยายเต็มจอ"
                  aria-label="มุมมองขยายเต็มจอ"
                  className={`rounded p-1 transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                    effectiveKanbanLayout === 'full'
                      ? 'bg-sky-100 text-sky-900 font-bold'
                      : 'text-slate-500 hover:text-slate-700'
                  }`}
                >
                  <ExpandIcon className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {/* Close Panel Button (switches to Chat Focus) */}
            {!isBoardFocus && (
              <button
                type="button"
                onClick={onClose}
                title="ย่อแถบด้านข้าง"
                aria-label="ย่อแถบด้านข้าง"
                className="flex h-7 w-7 items-center justify-center rounded-lg border border-sky-100 text-slate-500 hover:bg-sky-50 hover:text-slate-700 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
              >
                <CloseIcon className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Tab Content Body */}
        <div className="flex-1 min-h-0 overflow-hidden relative flex flex-col">
          {activeTab === 'review' ? (
            <div className="h-full overflow-y-auto p-3.5 custom-scrollbar">
              <MorningDeltaCard defaultExpanded={true} refreshTrigger={refreshTrigger} />
            </div>
          ) : activeTab === 'kanban' ? (
            <ManagerKanbanView
              layoutMode={effectiveKanbanLayout}
              refreshTrigger={refreshTrigger}
              selectedJobId={selectedJobId}
              highlightedJobId={highlightedJobId}
              requestedCardId={requestedCardId}
              requestedInspectorTab={requestedInspectorTab}
              onInspectorClosed={onInspectorClosed}
              onPinCardToChat={onPinCardToChat}
              onAskAiWithCard={onAskAiWithCard}
              onWatchPipeline={(jobId) => {
                onSelectJob(jobId)
              }}
              onApprovalCountChange={setApprovalCount}
              onCardsSync={onCardsSync}
            />
          ) : activeTab === 'execution' ? (
            <ManagerLiveExecutionView
              jobId={selectedJobId}
              allJobIds={detectedJobIds}
              onSelectJob={onSelectJob}
              onTriggerQuickJob={onTriggerQuickJob}
              onSwitchToSwarm={() => onTabChange('swarm')}
            />
          ) : (
            <ManagerSwarmView
              activeStatus={activeAgentStatus}
              onTriggerResearch={onTriggerQuickJob}
            />
          )}
        </div>
      </aside>
    </>
  )
}
