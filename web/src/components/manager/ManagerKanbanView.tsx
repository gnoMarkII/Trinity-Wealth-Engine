import { useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { KanbanCardDTO } from '../../api/types'
import { columnForStatus, type TerminalStatus } from '../../lib/agentStatus'
import LiveTerminal from '../LiveTerminal'
import KanbanCard from '../kanban/KanbanCard'
import KanbanColumn from '../kanban/KanbanColumn'
import KanbanDetailDrawer from '../kanban/KanbanDetailDrawer'
import KanbanCardModal from '../kanban/KanbanCardModal'
import AddCardDropdown from '../kanban/AddCardDropdown'
import EditTemplateModal from '../kanban/EditTemplateModal'
import TextInput from '../ui/TextInput'
import {
  ActivityPulseIcon,
  CheckCircleIcon,
  ClockAlertIcon,
  InboxTrayIcon,
  RefreshIcon,
} from '../ui/AppIcons'
import type { ColumnDef, FlowFilter, StatusFilter, WorkspacePreview } from '../kanban/types'
import { FLOW_OPTIONS } from '../../lib/flows'
import { loadQuickTemplates, saveQuickTemplates, type QuickTemplate } from '../../lib/quickTemplateStorage'

const KANBAN_COLUMNS: ColumnDef[] = [
  { key: 'backlog', label: 'Backlog', icon: '' },
  { key: 'approval', label: 'Request Approve', icon: '' },
  { key: 'executing', label: 'Workers Executing', icon: '' },
  { key: 'done', label: 'Done', icon: '' },
]

// Linear-style priority order for Split Desk Grouped Queue: urgent approvals & running jobs always on top
const QUEUE_PRIORITY_ORDER = ['approval', 'executing', 'backlog', 'done'] as const

const QUEUE_GROUP_META: Record<
  string,
  { label: string; dotClass: string; badgeClass: string; emptyHint?: string }
> = {
  approval: {
    label: 'รออนุมัติ (Request Approve)',
    dotClass: 'bg-amber-500 animate-pulse',
    badgeClass: 'bg-amber-100 text-amber-800',
  },
  executing: {
    label: 'กำลังดำเนินการ (Executing)',
    dotClass: 'bg-sky-500 animate-pulse',
    badgeClass: 'bg-sky-100 text-sky-800',
  },
  backlog: {
    label: 'คิวงาน (Backlog)',
    dotClass: 'bg-slate-400',
    badgeClass: 'bg-slate-100 text-slate-600',
    emptyHint: 'ยังไม่มีงานใน Backlog — กด + สร้างงาน หรือสั่งผ่าน Hermes ได้เลย',
  },
  done: {
    label: 'เสร็จล่าสุด (Done · 3 วัน)',
    dotClass: 'bg-emerald-500',
    badgeClass: 'bg-emerald-100 text-emerald-800',
  },
}

const STATUS_COLUMN_MAP: Record<StatusFilter, string[]> = {
  active: ['approval', 'executing'],
  all: ['backlog', 'approval', 'executing', 'done'],
  backlog: ['backlog'],
  done: ['done'],
}

const STATUS_TABS: { key: StatusFilter; label: string }[] = [
  { key: 'all', label: 'ทั้งหมด' },
  { key: 'active', label: 'กำลังดำเนินการ' },
  { key: 'backlog', label: 'Backlog' },
  { key: 'done', label: 'เสร็จแล้ว' },
]

const DONE_HIDE_AFTER_DAYS = 3
const NOTICE_DISMISS_MS = 2500
const NOTICE_LEAVE_MS = 150
const DELETE_ANIM_MS = 150

type ModalState = { mode: 'create' } | { mode: 'edit'; card: KanbanCardDTO } | null

interface ActiveDispatch {
  jobId: string
  dispatchedAt: number
}

function daysSince(unixSeconds: number): number {
  return (Date.now() / 1000 - unixSeconds) / 86400
}

export interface ManagerKanbanViewProps {
  layoutMode?: 'compact' | 'wide' | 'full'
  refreshTrigger?: number
  selectedJobId?: string | null
  highlightedJobId?: string | null
  requestedCardId?: string | null
  requestedInspectorTab?: 'summary' | 'log'
  onInspectorClosed?: () => void
  onPinCardToChat?: (card: KanbanCardDTO) => void
  onAskAiWithCard?: (prompt: string, card: KanbanCardDTO) => void
  onWatchPipeline?: (jobId: string) => void
  onApprovalCountChange?: (count: number) => void
  onCardsSync?: (cards: KanbanCardDTO[]) => void
}

export default function ManagerKanbanView({
  layoutMode = 'compact',
  refreshTrigger,
  selectedJobId,
  highlightedJobId,
  requestedCardId,
  requestedInspectorTab = 'summary',
  onInspectorClosed,
  onPinCardToChat,
  onAskAiWithCard,
  onWatchPipeline,
  onApprovalCountChange,
  onCardsSync,
}: ManagerKanbanViewProps) {
  const [cards, setCards] = useState<KanbanCardDTO[]>([])
  const [modalState, setModalState] = useState<ModalState>(null)
  const [modalError, setModalError] = useState<string | null>(null)
  const [quickTemplates, setQuickTemplates] = useState<QuickTemplate[]>(loadQuickTemplates)
  const [editingTemplateIndex, setEditingTemplateIndex] = useState<number | null>(null)
  const [activeDispatches, setActiveDispatches] = useState<Record<string, ActiveDispatch>>({})
  const [liveNode, setLiveNode] = useState<Record<string, string | null>>({})
  const [liveLogCount, setLiveLogCount] = useState<Record<string, number>>({})
  const [nowTick, setNowTick] = useState(Date.now())
  const [dispatching, setDispatching] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [noticeLeaving, setNoticeLeaving] = useState(false)
  const [removingIds, setRemovingIds] = useState<Set<string>>(new Set())
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [flowFilter, setFlowFilter] = useState<FlowFilter>('all')
  const [search, setSearch] = useState('')
  const [selectedCardId, setSelectedCardId] = useState<string | null>(null)
  const [inspectorTab, setInspectorTab] = useState<'summary' | 'log'>('summary')
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({})

  const tickTimer = useRef<number | null>(null)
  const noticeDismissTimer = useRef<number | null>(null)
  const noticeLeaveTimer = useRef<number | null>(null)
  const deleteTimers = useRef<Set<number>>(new Set())
  const hasLoadedOnceRef = useRef(false)
  const cardsRef = useRef<KanbanCardDTO[]>([])
  const dispatchingRef = useRef(false)
  const handledJobIdRef = useRef<string | null>(null)
  const activeCount = Object.keys(activeDispatches).length

  useEffect(() => {
    cardsRef.current = cards
    const approvalCount = cards.filter((c) => c.column_name === 'approval').length
    onApprovalCountChange?.(approvalCount)
    onCardsSync?.(cards)
  }, [cards, onApprovalCountChange, onCardsSync])

  // Open requested card when triggered from Unified Action Strip, Chat Job Card, or URL Deep-Link
  useEffect(() => {
    if (!requestedCardId) return
    if (selectedJobId) {
      handledJobIdRef.current = selectedJobId
    }
    setSelectedCardId(requestedCardId)
    setInspectorTab(requestedInspectorTab)
  }, [requestedCardId, requestedInspectorTab, selectedJobId])

  // Escape closes Slide-Over Card Inspector cleanly before any outer panel listeners
  useEffect(() => {
    if (!selectedCardId) return
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        if (selectedJobId) {
          handledJobIdRef.current = selectedJobId
        }
        setSelectedCardId(null)
        onInspectorClosed?.()
      }
    }
    window.addEventListener('keydown', onKeyDown, true)
    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [selectedCardId, selectedJobId, onInspectorClosed])

  function removeActiveDispatch(cardId: string) {
    setActiveDispatches((prev) => {
      if (!(cardId in prev)) return prev
      const next = { ...prev }
      delete next[cardId]
      return next
    })
    setLiveNode((prev) => {
      const next = { ...prev }
      delete next[cardId]
      return next
    })
    setLiveLogCount((prev) => {
      const next = { ...prev }
      delete next[cardId]
      return next
    })
  }

  async function refresh() {
    const list = await api.listKanbanCards()
    setCards(list)
  }

  useEffect(() => {
    refresh().catch((e) => setError(e instanceof ApiError ? e.message : 'โหลดการ์ดไม่สำเร็จ'))
  }, [])

  useEffect(() => {
    if (refreshTrigger !== undefined && refreshTrigger > 0) {
      refresh().catch(() => {})
    }
  }, [refreshTrigger])

  useEffect(() => {
    // Periodically sync cards every 5 seconds so background runs show up live
    const pollInterval = window.setInterval(() => {
      refresh().catch(() => {})
    }, 5000)
    return () => {
      window.clearInterval(pollInterval)
    }
  }, [])

  useEffect(() => {
    if (cards.length > 0) hasLoadedOnceRef.current = true
  }, [cards])

  // Auto-select card matching selectedJobId ONCE when a job runs
  useEffect(() => {
    if (!selectedJobId) {
      handledJobIdRef.current = null
      return
    }

    // If this job has already been auto-selected, do NOT re-select on subsequent polls/renders
    if (handledJobIdRef.current === selectedJobId) {
      return
    }

    const targetJobId = selectedJobId

    function selectMatching(items: KanbanCardDTO[]) {
      const match = items.find(
        (c) => c.job_id === targetJobId || Boolean(c.prompt && c.prompt.includes(targetJobId))
      )
      if (match) {
        // Mark as handled immediately so subsequent polls or user card changes are never overridden
        handledJobIdRef.current = targetJobId
        setSelectedCardId(match.card_id)
        setInspectorTab(requestedInspectorTab)
        return true
      }
      return false
    }

    if (selectMatching(cards)) return

    // Retry fetching cards in case the card is being created asynchronously in background
    let active = true
    const timer1 = window.setTimeout(async () => {
      if (!active || handledJobIdRef.current === targetJobId) return
      try {
        const list = await api.listKanbanCards()
        setCards(list)
        selectMatching(list)
      } catch {}
    }, 600)

    const timer2 = window.setTimeout(async () => {
      if (!active || handledJobIdRef.current === targetJobId) return
      try {
        const list = await api.listKanbanCards()
        setCards(list)
        if (!selectMatching(list)) {
          // If still not matched after retries, mark as handled so we stop querying
          handledJobIdRef.current = targetJobId
        }
      } catch {
        handledJobIdRef.current = targetJobId
      }
    }, 1600)

    return () => {
      active = false
      window.clearTimeout(timer1)
      window.clearTimeout(timer2)
    }
  }, [selectedJobId, cards, layoutMode, requestedInspectorTab])

  useEffect(() => {
    if (activeCount > 0) {
      tickTimer.current = window.setInterval(() => setNowTick(Date.now()), 1000)
    }
    return () => {
      if (tickTimer.current) window.clearInterval(tickTimer.current)
    }
  }, [activeCount])

  useEffect(() => {
    const timers = deleteTimers.current
    return () => {
      if (noticeDismissTimer.current) window.clearTimeout(noticeDismissTimer.current)
      if (noticeLeaveTimer.current) window.clearTimeout(noticeLeaveTimer.current)
      timers.forEach((id) => window.clearTimeout(id))
    }
  }, [])

  function flashNotice(message: string) {
    if (noticeDismissTimer.current) window.clearTimeout(noticeDismissTimer.current)
    if (noticeLeaveTimer.current) window.clearTimeout(noticeLeaveTimer.current)
    setNotice(message)
    setNoticeLeaving(false)
    noticeDismissTimer.current = window.setTimeout(() => {
      setNoticeLeaving(true)
      noticeLeaveTimer.current = window.setTimeout(() => {
        setNotice(null)
        setNoticeLeaving(false)
      }, NOTICE_LEAVE_MS)
    }, NOTICE_DISMISS_MS)
  }

  async function createCard(title: string, flow: string = 'manager', prompt?: string, scope: string = 'both') {
    const trimmed = title.trim()
    if (!trimmed) return
    const { created } = await api.createKanbanCard(trimmed, flow, prompt, scope)
    if (!created) {
      flashNotice(`มีการ์ดนี้อยู่ใน Backlog แล้ว — ไม่เพิ่มซ้ำ`)
    }
    await refresh()
  }

  async function updateCard(cardId: string, title: string, prompt: string, flow: string, scope: string) {
    await api.updateKanbanCard(cardId, title, prompt, flow, scope)
    await refresh()
  }

  async function handleModalSubmit(values: { title: string; prompt: string; flow: string; scope: string }) {
    setModalError(null)
    try {
      if (modalState?.mode === 'create') {
        await createCard(values.title, values.flow, values.prompt, values.scope)
      } else if (modalState?.mode === 'edit') {
        await updateCard(modalState.card.card_id, values.title, values.prompt, values.flow, values.scope)
      }
      setModalState(null)
    } catch (e) {
      setModalError(e instanceof ApiError ? e.message : 'บันทึกการ์ดไม่สำเร็จ')
    }
  }

  function openCreateModal() {
    setModalError(null)
    setModalState({ mode: 'create' })
  }

  function openEditModal(card: KanbanCardDTO) {
    setModalError(null)
    setModalState({ mode: 'edit', card })
  }

  function closeModal() {
    setModalError(null)
    setModalState(null)
  }

  async function handleQuickCreate(label: string, instruction: string, flow: string, scope: string) {
    try {
      await createCard(label, flow, instruction, scope)
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'เพิ่มการ์ดไม่สำเร็จ')
    }
  }

  function saveEditedTemplate(index: number, next: QuickTemplate) {
    setQuickTemplates((prev) => {
      const updated = prev.map((t, i) => (i === index ? next : t))
      saveQuickTemplates(updated)
      return updated
    })
    setEditingTemplateIndex(null)
  }

  async function deleteCard(cardId: string) {
    setRemovingIds((prev) => new Set(prev).add(cardId))
    const timerId = window.setTimeout(async () => {
      deleteTimers.current.delete(timerId)
      try {
        await api.deleteKanbanCard(cardId)
        removeActiveDispatch(cardId)
        if (cardId === selectedCardId) setSelectedCardId(null)
        await refresh()
      } catch (e) {
        setError(e instanceof ApiError ? e.message : 'ลบการ์ดไม่สำเร็จ')
      } finally {
        setRemovingIds((prev) => {
          const next = new Set(prev)
          next.delete(cardId)
          return next
        })
      }
    }, DELETE_ANIM_MS)
    deleteTimers.current.add(timerId)
  }

  async function dispatchCard(card: KanbanCardDTO, flow: string) {
    if (dispatchingRef.current) return
    dispatchingRef.current = true
    setDispatching(true)
    setError(null)
    try {
      const instruction = card.prompt?.trim() || card.title
      const job = await api.dispatchJob(instruction, card.card_id, flow, card.scope ?? 'both', true)
      if (job.status === 'awaiting_approval') {
        setCollapsedGroups((prev) => ({ ...prev, approval: false }))
        flashNotice('ส่งการ์ดเข้า Request Approve แล้ว — กรุณากดยอมรับก่อนเริ่มรัน')
      } else {
        setActiveDispatches((prev) => ({
          ...prev,
          [card.card_id]: { jobId: job.job_id, dispatchedAt: Date.now() },
        }))
      }
      await refresh()
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'สั่งงานไม่สำเร็จ')
    } finally {
      dispatchingRef.current = false
      setDispatching(false)
    }
  }

  async function handleApproveCard(card: KanbanCardDTO) {
    if (!card.job_id) {
      setSelectedCardId(card.card_id)
      return
    }
    if (dispatchingRef.current) return
    dispatchingRef.current = true
    setDispatching(true)
    setError(null)
    try {
      const job = await api.getJobStatus(card.job_id)
      if (job.interrupt_payload && job.interrupt_payload.type !== 'pre_run_approval') {
        setSelectedCardId(card.card_id)
        return
      }
      await api.resumeJob(card.job_id, [], [], undefined, undefined, 'approve')
      setActiveDispatches((prev) => ({
        ...prev,
        [card.card_id]: { jobId: card.job_id!, dispatchedAt: Date.now() },
      }))
      await refresh()
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'อนุมัติเริ่มรันไม่สำเร็จ')
    } finally {
      dispatchingRef.current = false
      setDispatching(false)
    }
  }

  async function handleRejectCard(card: KanbanCardDTO) {
    if (!card.job_id) return
    if (dispatchingRef.current) return
    dispatchingRef.current = true
    setDispatching(true)
    setError(null)
    try {
      await api.resumeJob(card.job_id, [], [], undefined, undefined, 'reject')
      removeActiveDispatch(card.card_id)
      await refresh()
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'ยกเลิกงานไม่สำเร็จ')
    } finally {
      dispatchingRef.current = false
      setDispatching(false)
    }
  }

  function handleTerminalStatusChange(cardId: string, status: TerminalStatus) {
    const targetColumn = columnForStatus(status)
    if (targetColumn) {
      const card = cardsRef.current.find((c) => c.card_id === cardId)
      if (card && card.column_name !== targetColumn) {
        api
          .moveKanbanCard(cardId, targetColumn)
          .then(refresh)
          .catch((e) => setError(e instanceof ApiError ? e.message : 'อัปเดตสถานะการ์ดไม่สำเร็จ'))
      }
      removeActiveDispatch(cardId)
    }
  }

  function workspacePreviewFor(card: KanbanCardDTO): WorkspacePreview | undefined {
    const d = activeDispatches[card.card_id]
    if (!d) return undefined
    return {
      node: liveNode[card.card_id] ?? null,
      logCount: liveLogCount[card.card_id] ?? 0,
      elapsedSeconds: (nowTick - d.dispatchedAt) / 1000,
    }
  }

  const visibleColumns = KANBAN_COLUMNS.filter((col) => STATUS_COLUMN_MAP[statusFilter].includes(col.key))
  const searchLower = search.trim().toLowerCase()
  const editingTemplate = editingTemplateIndex !== null ? quickTemplates[editingTemplateIndex] : undefined

  function cardsForColumn(colKey: string): KanbanCardDTO[] {
    const filtered = cards.filter((c) => {
      if (c.column_name !== colKey) return false
      if (flowFilter !== 'all' && c.flow !== flowFilter) return false
      if (searchLower) {
        const seqTag = c.display_seq != null ? `#ag-${c.display_seq}` : ''
        const matchesTitle = c.title.toLowerCase().includes(searchLower)
        const matchesSeq = seqTag.includes(searchLower) || (c.display_seq != null && String(c.display_seq) === searchLower)
        const matchesPrompt = Boolean(c.prompt && c.prompt.toLowerCase().includes(searchLower))
        if (!matchesTitle && !matchesSeq && !matchesPrompt) return false
      }
      if (colKey === 'done' && daysSince(c.updated_at) > DONE_HIDE_AFTER_DAYS) return false
      return true
    })
    if (colKey === 'done') {
      return [...filtered].sort((a, b) => b.updated_at - a.updated_at)
    }
    return filtered
  }

  function handleAskAi(card: KanbanCardDTO) {
    if (onPinCardToChat) {
      onPinCardToChat(card)
      return
    }
    if (!onAskAiWithCard) return
    const prompt = `กรุณาช่วยวิเคราะห์และให้คำแนะนำสำหรับงานนี้:\n- ID: #AG-${card.display_seq ?? card.card_id}\n- Flow: ${card.flow}\n- หัวข้องาน: ${card.title}\n- คำสั่ง: ${card.prompt?.trim() || '(ไม่มีคำสั่งเพิ่มเติม)'}\n- สถานะปัจจุบัน: ${card.column_name}`
    onAskAiWithCard(prompt, card)
  }

  function handleCloseInspector() {
    if (selectedJobId) {
      handledJobIdRef.current = selectedJobId
    }
    setSelectedCardId(null)
    onInspectorClosed?.()
  }

  function openCardInspector(card: KanbanCardDTO, tab: 'summary' | 'log' = 'summary') {
    setSelectedCardId(card.card_id)
    setInspectorTab(tab)
  }

  function renderGroupIcon(colKey: string) {
    if (colKey === 'approval') return <ClockAlertIcon className="h-3.5 w-3.5 text-amber-600 shrink-0" />
    if (colKey === 'executing') return <ActivityPulseIcon className="h-3.5 w-3.5 text-sky-600 shrink-0" />
    if (colKey === 'done') return <CheckCircleIcon className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
    return <InboxTrayIcon className="h-3.5 w-3.5 text-slate-500 shrink-0" />
  }

  const selectedCard = cards.find((c) => c.card_id === selectedCardId) ?? null
  const isQueueMode = layoutMode === 'compact'

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden bg-slate-50/45 relative">
      {/* Compact Single-Tier Toolbar (eliminates nested status/column tab conflict) */}
      <div className="shrink-0 space-y-2 border-b border-sky-100/80 bg-white/80 px-3 py-2 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-2">
          <TextInput
            uiSize="sm"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="ค้นหาชื่องาน, #AG-xx หรือคำสั่ง..."
            className="flex-1 min-w-[120px]"
          />
          <select
            value={flowFilter}
            onChange={(e) => setFlowFilter(e.target.value as FlowFilter)}
            aria-label="กรองตามกระบวนงาน"
            className="rounded-lg border border-sky-100 bg-white/95 px-2 py-1 text-xs font-medium text-sky-950 shadow-sm focus:outline-none focus:ring-1 focus:ring-sky-300"
          >
            <option value="all">ทุก Flow</option>
            {FLOW_OPTIONS.map((f) => (
              <option key={f.key} value={f.key}>
                {f.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => refresh().catch(() => {})}
            title="รีเฟรชข้อมูลบอร์ดงาน"
            aria-label="รีเฟรชข้อมูลบอร์ดงาน"
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-sky-100 bg-white text-sky-700 shadow-sm hover:bg-sky-50 transition-colors"
          >
            <RefreshIcon className="h-3.5 w-3.5" />
          </button>
          <AddCardDropdown
            quickTemplates={quickTemplates}
            onQuickCreate={handleQuickCreate}
            onOpenCustomModal={openCreateModal}
            onEditTemplate={setEditingTemplateIndex}
          />
        </div>

        {/* Status Filter Bar — Only shown in Wide/Full 4-Column Board Mode */}
        {!isQueueMode && (
          <div className="flex items-center justify-between gap-2 text-xs">
            <div className="flex items-center rounded-lg bg-sky-100/50 p-0.5">
              {STATUS_TABS.map((t) => (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setStatusFilter(t.key)}
                  className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-all ${
                    statusFilter === t.key
                      ? 'bg-white text-sky-950 shadow-sm'
                      : 'text-slate-500 hover:text-sky-900'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
            <span className="text-[11px] font-medium text-slate-500">
              แสดงการ์ดทั้งหมดในบอร์ด ({cards.length})
            </span>
          </div>
        )}
      </div>

      {notice && (
        <div
          className={`mx-3 mt-2 rounded-xl border border-amber-200 bg-amber-50/95 px-3 py-1.5 text-xs font-medium text-amber-800 ${
            noticeLeaving ? 'animate-notice-out' : 'animate-notice-in'
          }`}
        >
          {notice}
        </div>
      )}
      {error && (
        <div className="mx-3 mt-2 animate-notice-in rounded-xl border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-700">
          {error}
        </div>
      )}

      {/* Main Board / Queue Container */}
      <div className="flex-1 min-h-0 overflow-hidden relative">
        {isQueueMode ? (
          /* SPLIT DESK MODE: Linear-style Grouped Priority Queue (all 4 statuses visible at once!) */
          <div className="custom-scrollbar h-full overflow-y-auto p-3 space-y-4" data-testid="kanban-priority-queue">
            {QUEUE_PRIORITY_ORDER.map((colKey) => {
              const groupCards = cardsForColumn(colKey)
              const meta = QUEUE_GROUP_META[colKey]!
              // Always keep Request Approve & Executing visible when non-empty; hide empty approval/executing/done to stay calm
              if (groupCards.length === 0 && colKey !== 'backlog') {
                return null
              }
              const isCollapsed = Boolean(collapsedGroups[colKey])
              return (
                <section key={colKey} className="space-y-2" aria-label={meta.label}>
                  <button
                    type="button"
                    onClick={() =>
                      setCollapsedGroups((prev) => ({ ...prev, [colKey]: !prev[colKey] }))
                    }
                    className="flex w-full items-center justify-between rounded-lg px-1.5 py-1 text-left transition-colors hover:bg-sky-50/70"
                  >
                    <span className="flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-slate-600">
                      <span className={`h-2 w-2 rounded-full ${meta.dotClass}`} />
                      {renderGroupIcon(colKey)}
                      <span>{meta.label}</span>
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className={`rounded-full px-1.5 py-0.5 font-mono text-[11px] font-bold ${meta.badgeClass}`}>
                        {groupCards.length}
                      </span>
                      <span className="text-[11px] text-slate-400">{isCollapsed ? '▸' : '▾'}</span>
                    </span>
                  </button>

                  {!isCollapsed && (
                    groupCards.length === 0 ? (
                      <div className="rounded-xl border border-dashed border-sky-200/80 bg-white/60 px-3.5 py-4 text-center text-xs text-slate-500">
                        {meta.emptyHint || 'ไม่มีรายการในกลุ่มนี้'}
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {groupCards.map((c) => (
                          <KanbanCard
                            key={c.card_id}
                            card={c}
                            removing={removingIds.has(c.card_id)}
                            selected={c.card_id === selectedCardId}
                            highlighted={Boolean(highlightedJobId && c.job_id === highlightedJobId)}
                            isDone={colKey === 'done'}
                            workspacePreview={workspacePreviewFor(c)}
                            onDelete={() => deleteCard(c.card_id)}
                            onClick={() => openCardInspector(c, 'summary')}
                            editable={colKey === 'backlog'}
                            awaitingApproval={colKey === 'approval'}
                            approvalActionDisabled={dispatching}
                            dispatchDisabled={dispatching}
                            onEdit={colKey === 'backlog' ? () => openEditModal(c) : undefined}
                            onDispatch={
                              colKey === 'backlog'
                                ? () => {
                                    setError(null)
                                    dispatchCard(c, c.flow ?? 'manager')
                                  }
                                : undefined
                            }
                            onApprove={colKey === 'approval' ? () => handleApproveCard(c) : undefined}
                            onReject={colKey === 'approval' ? () => handleRejectCard(c) : undefined}
                            onAskAi={() => handleAskAi(c)}
                            onWatchLog={c.job_id ? () => openCardInspector(c, 'log') : undefined}
                          />
                        ))}
                      </div>
                    )
                  )}
                </section>
              )
            })}
          </div>
        ) : (
          /* BOARD FOCUS / WIDE MODE: 4 Columns side-by-side (never squeezed by drawer!) */
          <div className="h-full w-full min-h-0 overflow-x-auto p-3 custom-scrollbar">
            <div
              className="grid h-full min-h-0 gap-2.5 pb-2"
              style={{
                gridTemplateColumns: `repeat(${visibleColumns.length}, minmax(205px, 1fr))`,
              }}
            >
              {visibleColumns.map((col) => (
                <KanbanColumn
                  key={col.key}
                  column={col}
                  cards={cardsForColumn(col.key)}
                  isBacklogColumn={col.key === 'backlog'}
                  isApprovalColumn={col.key === 'approval'}
                  removingIds={removingIds}
                  selectedCardId={selectedCardId}
                  highlightedJobId={highlightedJobId}
                  workspacePreviewFor={workspacePreviewFor}
                  staggerCards={!hasLoadedOnceRef.current}
                  dispatchDisabled={dispatching}
                  approvalActionDisabled={dispatching}
                  onDeleteCard={deleteCard}
                  onCardClick={(c) => openCardInspector(c, 'summary')}
                  onEditCard={openEditModal}
                  onDispatchCard={(c) => {
                    setError(null)
                    dispatchCard(c, c.flow ?? 'manager')
                  }}
                  onApproveCard={col.key === 'approval' ? handleApproveCard : undefined}
                  onRejectCard={col.key === 'approval' ? handleRejectCard : undefined}
                  onAskAiCard={handleAskAi}
                  onWatchLogCard={(c) => openCardInspector(c, 'log')}
                />
              ))}
            </div>
          </div>
        )}

        {/* Non-Cramping Glass Slide-Over Card Inspector (works seamlessly in BOTH Queue and 4-Column Board!) */}
        {selectedCard && (
          <>
            <div
              className="absolute inset-0 z-20 bg-slate-900/[0.12] backdrop-blur-[2px] transition-opacity"
              onClick={handleCloseInspector}
              aria-hidden="true"
            />
            <div
              data-testid="kanban-slideover-inspector"
              className="absolute inset-y-2 right-2 z-30 flex w-[min(440px,calc(100%-16px))] flex-col overflow-hidden rounded-2xl border border-sky-200/90 bg-white/95 shadow-[-12px_12px_36px_rgba(15,23,42,0.14)] backdrop-blur-xl animate-card-in"
            >
              <KanbanDetailDrawer
                card={selectedCard}
                embedded={true}
                initialTab={inspectorTab}
                onClose={handleCloseInspector}
                onCardTransition={refresh}
                onDispatchCard={(c, flow) => dispatchCard(c, flow)}
                onAskAi={(c) => {
                  handleCloseInspector()
                  handleAskAi(c)
                }}
                onWatchPipeline={(jobId) => {
                  setInspectorTab('log')
                  onWatchPipeline?.(jobId)
                }}
              />
            </div>
          </>
        )}
      </div>

      {/* Background terminal driver for auto column transitions */}
      {Object.entries(activeDispatches).map(([cardId, d]) => (
        <LiveTerminal
          key={d.jobId}
          jobId={d.jobId}
          onStatusChange={(status) => handleTerminalStatusChange(cardId, status)}
          onNodeUpdate={(node) => setLiveNode((prev) => ({ ...prev, [cardId]: node }))}
          onLineCountChange={(count) => setLiveLogCount((prev) => ({ ...prev, [cardId]: count }))}
          hideUi
        />
      ))}

      {modalState && (
        <KanbanCardModal
          mode={modalState.mode}
          initialTitle={modalState.mode === 'edit' ? modalState.card.title : undefined}
          initialPrompt={modalState.mode === 'edit' ? (modalState.card.prompt ?? '') : undefined}
          initialFlow={modalState.mode === 'edit' ? modalState.card.flow : undefined}
          initialScope={modalState.mode === 'edit' ? modalState.card.scope : undefined}
          errorMessage={modalError}
          onClose={closeModal}
          onSubmit={handleModalSubmit}
        />
      )}

      {editingTemplateIndex !== null && editingTemplate && (
        <EditTemplateModal
          template={editingTemplate}
          onClose={() => setEditingTemplateIndex(null)}
          onSave={(next) => saveEditedTemplate(editingTemplateIndex, next)}
        />
      )}
    </div>
  )
}

