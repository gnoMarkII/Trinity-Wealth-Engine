import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { api, streamAdvisorChat } from '../api/client'
import type {
  ActiveAgentStatusDTO,
  AdvisorChatMessageDTO,
  AdvisorSessionDTO,
  KanbanCardDTO,
} from '../api/types'
import { usePageVisibility } from '../hooks/usePageVisibility'
import { extractAllJobIds, extractPrimaryJobId } from '../lib/jobDetection'
import ManagerChatStream from '../components/manager/ManagerChatStream'
import ManagerPromptComposer from '../components/manager/ManagerPromptComposer'
import ManagerMemoryDrawer from '../components/manager/ManagerMemoryDrawer'
import ManagerRightPanel, {
  type ManagerRightPanelTab,
  type WorkspaceMode,
} from '../components/manager/ManagerRightPanel'
import {
  ChatBubbleIcon,
  CheckCircleIcon,
  ClockAlertIcon,
  CloseIcon,
  KanbanBoardIcon,
  ShieldCheckIcon,
  SparklesIcon,
  SplitColumnsIcon,
} from '../components/ui/AppIcons'

const STORAGE_KEY_WORKSPACE_MODE = 'trinity_advisor_workspace_mode'
const RECENT_DONE_WINDOW_SECONDS = 86400

function loadInitialWorkspaceMode(initialView: string | null, hasCardOrJobLink: boolean): WorkspaceMode {
  if (initialView === 'board') return 'board'
  if (
    hasCardOrJobLink ||
    initialView === 'kanban' ||
    initialView === 'review' ||
    initialView === 'morning-review' ||
    initialView === 'swarm'
  ) {
    return 'split'
  }
  try {
    const saved = localStorage.getItem(STORAGE_KEY_WORKSPACE_MODE)
    if (saved === 'chat' || saved === 'split' || saved === 'board') {
      return saved
    }
  } catch {
    // ignore storage errors
  }
  return 'split'
}

function formatCardBadge(card: KanbanCardDTO): string {
  return card.display_seq != null ? `#AG-${card.display_seq}` : `#${card.card_id.slice(0, 6)}`
}

export default function ManagerAdvisor() {
  const [sessions, setSessions] = useState<AdvisorSessionDTO[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [messages, setMessages] = useState<AdvisorChatMessageDTO[]>([])
  const [isThinking, setIsThinking] = useState(false)
  const [isStreaming, setIsStreaming] = useState(false)
  const [streamingText, setStreamingText] = useState('')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [activeToolStatus, setActiveToolStatus] = useState<string | null>(null)
  const [recentEvolutionNotices, setRecentEvolutionNotices] = useState<
    Array<{ event: string; target: string; summary: string }>
  >([])
  const [sandboxRefreshTrigger, setSandboxRefreshTrigger] = useState(0)

  // URL Search Params (e.g. ?view=kanban&card=<id>&job=<id>&tab=log)
  const [searchParams, setSearchParams] = useSearchParams()
  const location = useLocation()
  const navigate = useNavigate()
  const [pendingPrefillPrompt, setPendingPrefillPrompt] = useState<string | null>(null)
  const initialView = searchParams.get('view')
  const hasInitialCardOrJob = Boolean(searchParams.get('card') || searchParams.get('job'))

  useEffect(() => {
    const stateObj = location.state as { prefillPrompt?: string } | null
    const incoming = stateObj?.prefillPrompt
    if (typeof incoming === 'string' && incoming.trim()) {
      setPendingPrefillPrompt(incoming)
      navigate(`${location.pathname}${location.search}`, { replace: true, state: null })
    }
  }, [location.pathname, location.search, location.state, navigate])

  const handlePrefillConsumed = useCallback(() => {
    setPendingPrefillPrompt(null)
  }, [])

  // 3-Mode Fluid Workspace State (Chat Focus | Split Desk | Board Focus)
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>(() =>
    loadInitialWorkspaceMode(initialView, hasInitialCardOrJob)
  )
  const [boardCopilotOpen, setBoardCopilotOpen] = useState(true)
  const [activeRightTab, setActiveRightTab] = useState<ManagerRightPanelTab>(
    initialView === 'swarm'
      ? 'swarm'
      : initialView === 'review' || initialView === 'morning-review'
        ? 'review'
        : 'kanban'
  )

  // Bidirectional Chat <-> Kanban Synchronization States
  const [kanbanCards, setKanbanCards] = useState<KanbanCardDTO[]>([])
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [highlightedJobId, setHighlightedJobId] = useState<string | null>(null)
  const [requestedCardId, setRequestedCardId] = useState<string | null>(null)
  const [requestedInspectorTab, setRequestedInspectorTab] = useState<'summary' | 'log'>('summary')
  const [pinnedCards, setPinnedCards] = useState<KanbanCardDTO[]>([])
  const [composerFocusSignal, setComposerFocusSignal] = useState(0)
  const [dismissedDoneIds, setDismissedDoneIds] = useState<Set<string>>(() => new Set())
  const [approvingCardId, setApprovingCardId] = useState<string | null>(null)
  const [activeAgentStatus, setActiveAgentStatus] = useState<ActiveAgentStatusDTO | null>(null)
  const [kanbanRefreshTrigger, setKanbanRefreshTrigger] = useState(0)

  const isPageVisible = usePageVisibility()
  const abortControllerRef = useRef<AbortController | null>(null)
  const skipNextFetchRef = useRef(false)
  const workspaceModeRef = useRef<WorkspaceMode>(workspaceMode)
  workspaceModeRef.current = workspaceMode

  const collapseFloatingDockIfNarrow = useCallback(() => {
    if (
      workspaceModeRef.current === 'board' &&
      typeof window !== 'undefined' &&
      window.innerWidth < 1536
    ) {
      setBoardCopilotOpen(false)
    }
  }, [])

  const handleWorkspaceModeChange = useCallback((mode: WorkspaceMode) => {
    setWorkspaceMode(mode)
    if (mode === 'board') {
      setActiveRightTab('kanban')
    }
    try {
      localStorage.setItem(STORAGE_KEY_WORKSPACE_MODE, mode)
    } catch {
      // ignore storage errors
    }
  }, [])

  // Keyboard shortcuts for instant 3-Mode workspace switching (Alt+1 / Alt+2 / Alt+3)
  useEffect(() => {
    function handleModeHotkey(e: KeyboardEvent) {
      if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
      if (e.key === '1') {
        e.preventDefault()
        handleWorkspaceModeChange('chat')
      } else if (e.key === '2') {
        e.preventDefault()
        handleWorkspaceModeChange('split')
      } else if (e.key === '3') {
        e.preventDefault()
        handleWorkspaceModeChange('board')
      }
    }
    window.addEventListener('keydown', handleModeHotkey)
    return () => window.removeEventListener('keydown', handleModeHotkey)
  }, [handleWorkspaceModeChange])

  // Escape closes floating Hermes Copilot Dock on < 2xl screens when no inspector or sandbox drawer is open
  useEffect(() => {
    if (workspaceMode !== 'board' || !boardCopilotOpen || drawerOpen || requestedCardId) return
    function handleEscapeDock(e: KeyboardEvent) {
      if (e.key === 'Escape' && typeof window !== 'undefined' && window.innerWidth < 1536) {
        setBoardCopilotOpen(false)
      }
    }
    window.addEventListener('keydown', handleEscapeDock)
    return () => window.removeEventListener('keydown', handleEscapeDock)
  }, [workspaceMode, boardCopilotOpen, drawerOpen, requestedCardId])

  // Sync tab, mode, and optional card/job deep-link with URL search parameters
  useEffect(() => {
    const view = searchParams.get('view')
    const cardParam = searchParams.get('card')
    const jobParam = searchParams.get('job')
    const tabParam = searchParams.get('tab') === 'log' ? 'log' : 'summary'

    if (view === 'board') {
      setActiveRightTab('kanban')
      setWorkspaceMode('board')
    } else if (view === 'kanban' || cardParam || jobParam) {
      setActiveRightTab('kanban')
      setWorkspaceMode((prev) => (prev === 'chat' ? 'split' : prev))
    } else if (view === 'review' || view === 'morning-review') {
      setActiveRightTab('review')
      setWorkspaceMode('split')
    } else if (view === 'swarm') {
      setActiveRightTab('swarm')
      setWorkspaceMode('split')
    }

    if (cardParam || jobParam) {
      collapseFloatingDockIfNarrow()
      setRequestedInspectorTab(tabParam)
      if (cardParam) setRequestedCardId(cardParam)
      if (jobParam) setSelectedJobId(jobParam)
    }
  }, [searchParams, collapseFloatingDockIfNarrow])

  const loadSessionsRef = useRef(loadSessions)
  loadSessionsRef.current = loadSessions

  // 1. Load sessions on mount
  useEffect(() => {
    void loadSessionsRef.current()
  }, [])

  async function loadSessions() {
    try {
      const data = await api.listAdvisorSessions(20)
      setSessions(data)
      if (data.length > 0 && !activeSessionId && data[0]) {
        setActiveSessionId(data[0].id)
      } else if (data.length === 0) {
        handleNewSession()
      }
    } catch (err) {
      console.error('Failed to load advisor sessions:', err)
    }
  }

  // 2. Load messages when active session changes (unless skipped by auto-session creation during send)
  useEffect(() => {
    if (!activeSessionId) return
    if (skipNextFetchRef.current) {
      skipNextFetchRef.current = false
      return
    }
    api
      .getAdvisorMessages(activeSessionId)
      .then(setMessages)
      .catch((err) => console.error('Failed to load session messages:', err))
  }, [activeSessionId])

  // 3. Poll Active Agent Status (4s interval, paused when page hidden)
  useEffect(() => {
    if (!isPageVisible) return
    let cancelled = false

    function pollActive() {
      api
        .getActiveAgentStatus()
        .then((st) => {
          if (!cancelled) setActiveAgentStatus(st)
        })
        .catch(() => {})
    }

    pollActive()
    const timer = window.setInterval(pollActive, 4000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [isPageVisible])

  // 4. Keep Kanban cards fresh when Right Panel is hidden (Chat Focus mode) so Action Strip & Status Pill stay live
  useEffect(() => {
    if (workspaceMode !== 'chat' || !isPageVisible) return
    let cancelled = false

    function fetchCardsInBackground() {
      api
        .listKanbanCards()
        .then((cards) => {
          if (!cancelled) setKanbanCards(cards)
        })
        .catch(() => {})
    }

    fetchCardsInBackground()
    const timer = window.setInterval(fetchCardsInBackground, 8000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [workspaceMode, isPageVisible, kanbanRefreshTrigger])

  // 5. Extract all Job IDs mentioned in session messages + active job
  const detectedJobIds = useMemo(() => {
    const ids = new Set<string>()
    if (activeAgentStatus?.job_id) {
      ids.add(activeAgentStatus.job_id)
    }
    for (const msg of messages) {
      for (const id of extractAllJobIds(msg.content)) {
        ids.add(id)
      }
    }
    return Array.from(ids)
  }, [messages, activeAgentStatus?.job_id])

  // Derived HITL Action Strip items
  const approvalCards = useMemo(
    () => kanbanCards.filter((c) => c.column_name === 'approval'),
    [kanbanCards]
  )

  const recentDoneCard = useMemo(() => {
    const nowSec = Date.now() / 1000
    const done = kanbanCards
      .filter(
        (c) =>
          c.column_name === 'done' &&
          !dismissedDoneIds.has(c.card_id) &&
          nowSec - c.updated_at <= RECENT_DONE_WINDOW_SECONDS
      )
      .sort((a, b) => b.updated_at - a.updated_at)
    return done[0] ?? null
  }, [kanbanCards, dismissedDoneIds])

  const openCardInspector = useCallback(
    (card: KanbanCardDTO, tab: 'summary' | 'log' = 'summary') => {
      collapseFloatingDockIfNarrow()
      setWorkspaceMode((prev) => (prev === 'chat' ? 'split' : prev))
      setActiveRightTab('kanban')
      setRequestedInspectorTab(tab)
      setRequestedCardId(card.card_id)
      if (card.job_id) setSelectedJobId(card.job_id)
    },
    [collapseFloatingDockIfNarrow]
  )

  const handleInspectorClosed = useCallback(() => {
    setRequestedCardId(null)
    setRequestedInspectorTab('summary')
    setSearchParams(
      (prev) => {
        if (!prev.has('card') && !prev.has('job') && !prev.has('tab')) return prev
        const next = new URLSearchParams(prev)
        next.delete('card')
        next.delete('job')
        next.delete('tab')
        return next
      },
      { replace: true }
    )
  }, [setSearchParams])

  const handlePinCardToChat = useCallback((card: KanbanCardDTO) => {
    setPinnedCards((prev) =>
      prev.some((item) => item.card_id === card.card_id) ? prev : [...prev, card]
    )
    setBoardCopilotOpen(true)
    setComposerFocusSignal((prev) => prev + 1)
  }, [])

  const handleUnpinCard = useCallback((cardId: string) => {
    setPinnedCards((prev) => prev.filter((item) => item.card_id !== cardId))
  }, [])

  const handleClearPinnedCards = useCallback(() => {
    setPinnedCards([])
  }, [])

  const handleJobActionComplete = useCallback(() => {
    setKanbanRefreshTrigger((prev) => prev + 1)
  }, [])

  const handleSelectJobFromChat = useCallback(
    (jobId: string) => {
      collapseFloatingDockIfNarrow()
      setSelectedJobId(jobId)
      setActiveRightTab('kanban')
      setWorkspaceMode((prev) => (prev === 'chat' ? 'split' : prev))
      const matchedCard = kanbanCards.find((c) => c.job_id === jobId)
      if (matchedCard) {
        setRequestedInspectorTab('log')
        setRequestedCardId(matchedCard.card_id)
      }
    },
    [kanbanCards, collapseFloatingDockIfNarrow]
  )

  const handleOpenKanbanFromChat = useCallback(
    (jobId?: string) => {
      collapseFloatingDockIfNarrow()
      setActiveRightTab('kanban')
      setWorkspaceMode((prev) => (prev === 'chat' ? 'split' : prev))
      if (jobId) {
        setSelectedJobId(jobId)
        const matchedCard = kanbanCards.find((c) => c.job_id === jobId)
        if (matchedCard) {
          setRequestedInspectorTab('summary')
          setRequestedCardId(matchedCard.card_id)
        }
      }
    },
    [kanbanCards, collapseFloatingDockIfNarrow]
  )

  async function handleQuickApproveCard(card: KanbanCardDTO) {
    if (!card.job_id) {
      openCardInspector(card, 'summary')
      return
    }
    if (approvingCardId) return
    setApprovingCardId(card.card_id)
    try {
      const statusDto = await api.getJobStatus(card.job_id)
      const isPreRunSafe =
        statusDto.status === 'awaiting_approval' &&
        (!statusDto.interrupt_payload || statusDto.interrupt_payload.type === 'pre_run_approval')
      if (!isPreRunSafe) {
        // Non-pre-run interactive interrupts (e.g. news_funnel_approval) must use full ApprovalPanel
        openCardInspector(card, 'summary')
        return
      }
      await api.resumeJob(card.job_id, [], [], undefined, undefined, 'approve')
      setKanbanRefreshTrigger((prev) => prev + 1)
    } catch {
      openCardInspector(card, 'summary')
    } finally {
      setApprovingCardId(null)
    }
  }

  async function handleNewSession() {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    try {
      const session = await api.createAdvisorSession('บทสนทนาใหม่')
      setSessions((prev) => [session, ...prev])
      skipNextFetchRef.current = true
      setActiveSessionId(session.id)
      setMessages([])
      setStreamingText('')
      setIsThinking(false)
      setIsStreaming(false)
      setPinnedCards([])
    } catch (err) {
      console.error('Failed to create new session:', err)
    }
  }

  function handleSelectSession(sessionId: string) {
    if (sessionId === activeSessionId) return
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setStreamingText('')
    setIsThinking(false)
    setIsStreaming(false)
    setActiveSessionId(sessionId)
  }

  async function handleSendMessage(prompt: string, contextRefs: string[]) {
    if (!prompt.trim() || isStreaming || isThinking) return

    const attachedCards = pinnedCards
    const cardCitations = attachedCards.map((c) => formatCardBadge(c))
    const mergedCitations = Array.from(new Set([...contextRefs, ...cardCitations]))

    let currentSessionId = activeSessionId
    if (!currentSessionId) {
      try {
        const session = await api.createAdvisorSession(prompt.slice(0, 30))
        if (!session?.id) return
        setSessions((prev) => [session, ...prev])
        currentSessionId = session.id
        skipNextFetchRef.current = true
        setActiveSessionId(session.id)
      } catch {
        return
      }
    }

    // Clear pinned cards right away so composer stays clean & ready
    if (attachedCards.length > 0) {
      setPinnedCards([])
    }

    // Optimistically append clean user message (without verbose card payload text)
    const tempUserMsg: AdvisorChatMessageDTO = {
      id: `temp_user_${Date.now()}`,
      session_id: currentSessionId,
      role: 'user',
      content: prompt,
      citations: mergedCitations,
      created_at: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, tempUserMsg])

    // Enter thinking state (showing ManagerFluidOrb)
    setIsThinking(true)
    setIsStreaming(false)
    setStreamingText('')
    setActiveToolStatus(null)
    setRecentEvolutionNotices([])

    // Enrich outbound prompt with structured context from pinned Kanban cards (fail-open)
    let outboundPrompt = prompt
    if (attachedCards.length > 0) {
      const cardBlocks = await Promise.all(
        attachedCards.map(async (card) => {
          const badge = formatCardBadge(card)
          let summaryExcerpt = ''
          if (card.job_id) {
            try {
              const outputs = await api.getJobOutputs(card.job_id)
              if (outputs?.executive_summary) {
                summaryExcerpt = `\nสรุปผลวิจัยล่าสุด:\n${outputs.executive_summary.slice(0, 1400)}`
              }
            } catch {
              // Fail-open if job outputs are not ready yet
            }
          }
          const lines = [
            `- การ์ด ${badge}: ${card.title} (สถานะ: ${card.column_name}, Flow: ${card.flow || 'auto'})`,
            card.prompt ? `คำสั่งงาน: ${card.prompt.slice(0, 400)}` : '',
            summaryExcerpt,
          ].filter(Boolean)
          return lines.join('\n')
        })
      )
      outboundPrompt = `[บริบทจากการ์ดบอร์ดงานที่แนบ]\n${cardBlocks.join('\n\n')}\n\n[คำถามของผู้ใช้]\n${prompt}`
    }

    const abortController = new AbortController()
    abortControllerRef.current = abortController

    let accumulatedText = ''

    await streamAdvisorChat(
      currentSessionId,
      outboundPrompt,
      contextRefs,
      (delta) => {
        setIsThinking(false)
        setIsStreaming(true)
        setActiveToolStatus(null)
        accumulatedText += delta
        setStreamingText(accumulatedText)
      },
      (donePayload) => {
        setIsThinking(false)
        setIsStreaming(false)
        setActiveToolStatus(null)
        if (accumulatedText) {
          const assistantMsg: AdvisorChatMessageDTO = {
            id: donePayload?.message_id || `temp_assistant_${Date.now()}`,
            session_id: currentSessionId!,
            role: 'assistant',
            content: accumulatedText,
            citations: donePayload?.citations || mergedCitations,
            created_at: new Date().toISOString(),
          }
          setMessages((prev) => [...prev, assistantMsg])

          const primaryJobId = extractPrimaryJobId(accumulatedText)
          if (primaryJobId) {
            setSelectedJobId(primaryJobId)
          }
        }
        setStreamingText('')
        setKanbanRefreshTrigger((prev) => prev + 1)
        api.listAdvisorSessions(20).then(setSessions).catch(() => {})
      },
      (error) => {
        console.error('Stream error:', error)
        setIsThinking(false)
        setIsStreaming(false)
        setActiveToolStatus(null)
        const errorMsg: AdvisorChatMessageDTO = {
          id: `temp_err_${Date.now()}`,
          session_id: currentSessionId!,
          role: 'assistant',
          content: `ขออภัยครับ เกิดข้อผิดพลาดในการประมวลผล: ${error}`,
          citations: [],
          created_at: new Date().toISOString(),
        }
        setMessages((prev) => [...prev, errorMsg])
        setStreamingText('')
      },
      abortController.signal,
      (job) => {
        if (job?.job_id) {
          setSelectedJobId(job.job_id)
          setKanbanRefreshTrigger((prev) => prev + 1)
        }
      },
      (evo) => {
        if (evo?.event) {
          setRecentEvolutionNotices((prev) => [...prev, evo])
          setSandboxRefreshTrigger((prev) => prev + 1)
        }
      },
      (activity) => {
        if (activity?.tool) {
          setActiveToolStatus(
            activity.status === 'running' ? `กำลังใช้ ${activity.tool}...` : null
          )
        }
      }
    )
  }

  function handleStopStreaming() {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setIsThinking(false)
    setIsStreaming(false)
  }

  function handleLiveStatusClick() {
    if (approvalCards.length > 0 && approvalCards[0]) {
      openCardInspector(approvalCards[0], 'summary')
      return
    }
    if (activeAgentStatus?.running && activeAgentStatus.job_id) {
      handleSelectJobFromChat(activeAgentStatus.job_id)
      return
    }
    if (workspaceMode === 'chat') {
      handleWorkspaceModeChange('split')
      setActiveRightTab('kanban')
    } else {
      setActiveRightTab('kanban')
    }
  }

  // Shared Unified HITL Action Strip (rendered above Prompt Composer in Chat, Split & Board Copilot Dock)
  const primaryApprovalCard = approvalCards[0] ?? null
  const actionStrip = primaryApprovalCard ? (
    <div
      data-testid="unified-action-strip"
      className="mx-3 mb-2 sm:mx-4 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-amber-300/90 bg-gradient-to-r from-amber-50/95 via-white to-amber-50/75 px-3 py-2 shadow-sm animate-notice-in"
    >
      <div className="flex min-w-0 items-center gap-2">
        <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-amber-100 text-amber-700">
          <ClockAlertIcon className="h-3.5 w-3.5 animate-pulse" />
        </span>
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-950">
            <span className="font-mono text-[11px] text-amber-800 shrink-0">
              {formatCardBadge(primaryApprovalCard)}
            </span>
            <span className="truncate">{primaryApprovalCard.title}</span>
            {approvalCards.length > 1 && (
              <span className="shrink-0 rounded-full bg-amber-200/80 px-1.5 py-0.5 text-[10px] font-bold text-amber-900">
                +{approvalCards.length - 1} รออนุมัติ
              </span>
            )}
          </div>
          <p className="text-[11px] text-amber-800/80">
            รอการยืนยันก่อนเริ่มรัน Swarm
          </p>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        <button
          type="button"
          onClick={() => openCardInspector(primaryApprovalCard, 'summary')}
          className="rounded-lg border border-amber-300 bg-white px-2.5 py-1 text-xs font-semibold text-amber-900 hover:bg-amber-50 transition-colors"
        >
          ตรวจแผน
        </button>
        <button
          type="button"
          disabled={approvingCardId === primaryApprovalCard.card_id}
          onClick={() => handleQuickApproveCard(primaryApprovalCard)}
          className="rounded-lg bg-emerald-600 px-2.5 py-1 text-xs font-semibold text-white shadow-xs hover:bg-emerald-700 transition-colors disabled:opacity-50"
        >
          {approvingCardId === primaryApprovalCard.card_id ? 'กำลังอนุมัติ...' : 'อนุมัติทันที'}
        </button>
      </div>
    </div>
  ) : recentDoneCard ? (
    <div
      data-testid="unified-action-strip"
      className="mx-3 mb-2 sm:mx-4 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-emerald-200/90 bg-gradient-to-r from-emerald-50/90 via-white to-sky-50/70 px-3 py-2 shadow-sm animate-notice-in"
    >
      <div className="flex min-w-0 items-center gap-2">
        <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-emerald-100 text-emerald-700">
          <CheckCircleIcon className="h-3.5 w-3.5" />
        </span>
        <div className="min-w-0 flex items-center gap-1.5 text-xs font-semibold text-emerald-950">
          <span className="font-mono text-[11px] text-emerald-700 shrink-0">
            {formatCardBadge(recentDoneCard)}
          </span>
          <span className="truncate">{recentDoneCard.title}</span>
          <span className="hidden sm:inline shrink-0 text-[11px] font-medium text-emerald-700">
            วิจัยเสร็จแล้ว
          </span>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        <button
          type="button"
          onClick={() => openCardInspector(recentDoneCard, 'summary')}
          className="rounded-lg border border-emerald-200 bg-white px-2.5 py-1 text-xs font-medium text-emerald-900 hover:bg-emerald-50 transition-colors"
        >
          ดูผลลัพธ์
        </button>
        <button
          type="button"
          onClick={() => handlePinCardToChat(recentDoneCard)}
          className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-2.5 py-1 text-xs font-semibold text-white shadow-xs hover:bg-sky-700 transition-colors"
        >
          <SparklesIcon className="h-3 w-3" />
          <span>คุยผลลัพธ์ต่อ</span>
        </button>
        <button
          type="button"
          onClick={() =>
            setDismissedDoneIds((prev) => {
              const next = new Set(prev)
              next.add(recentDoneCard.card_id)
              return next
            })
          }
          aria-label="ซ่อนแจ้งเตือนงานเสร็จ"
          title="ซ่อนแจ้งเตือนนี้"
          className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 transition-colors"
        >
          <CloseIcon className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  ) : null

  const isBoardFocus = workspaceMode === 'board'
  const showRightPanel = workspaceMode === 'split' || workspaceMode === 'board'

  return (
    <div className="flow-theme flex h-full w-full flex-col min-h-0 overflow-hidden bg-transparent">
      {/* Unified 56px Top Navigation Bar */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-sky-100/80 bg-white/85 px-3 backdrop-blur-xl sm:px-5">
        {/* Left: Brand Identity + Session Switcher */}
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <div className="flex shrink-0 items-center gap-2">
            <h1 className="flex items-center gap-2 text-sm sm:text-base font-bold tracking-tight text-sky-950 whitespace-nowrap">
              <span>Trinity AI Advisor</span>
              <span className="hidden 2xl:inline-flex items-center gap-1.5 rounded-full bg-emerald-50/90 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                พร้อมให้คำปรึกษา
              </span>
            </h1>
          </div>

          <div className="hidden h-4 w-px bg-sky-200/60 sm:block" />

          {/* Minimal Session Switcher + New Session */}
          <div className="flex min-w-0 items-center gap-1">
            <select
              value={activeSessionId || ''}
              onChange={(e) => handleSelectSession(e.target.value)}
              aria-label="เลือกบทสนทนา"
              className="max-w-[120px] sm:max-w-[155px] xl:max-w-[190px] truncate rounded-lg border border-transparent bg-sky-50/70 px-2.5 py-1.5 text-xs sm:text-sm font-medium text-sky-950 hover:border-sky-200/70 hover:bg-sky-50 focus:border-sky-300 focus:outline-none transition-colors"
            >
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title} ({s.message_count})
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={handleNewSession}
              title="เริ่มหัวข้อสนทนาใหม่"
              className="flex shrink-0 items-center gap-1 rounded-lg px-2 py-1.5 text-xs sm:text-sm font-medium text-sky-700 hover:bg-sky-50 transition-colors"
            >
              <span className="text-base leading-none">+</span>
              <span className="hidden xl:inline">เรื่องใหม่</span>
            </button>
          </div>
        </div>

        {/* Center: 3-Mode Fluid Workspace Switcher */}
        <div
          role="group"
          aria-label="โหมดพื้นที่ทำงาน"
          data-testid="workspace-mode-switcher"
          className="flex shrink-0 items-center rounded-xl border border-sky-100/90 bg-sky-50/70 p-0.5 shadow-inner"
        >
          <button
            type="button"
            aria-pressed={workspaceMode === 'chat'}
            onClick={() => handleWorkspaceModeChange('chat')}
            title="Chat Focus — โฟกัสคุยกับ Hermes เต็มหน้าจอ (Alt+1)"
            className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
              workspaceMode === 'chat'
                ? 'bg-white text-sky-950 shadow-sm'
                : 'text-slate-600 hover:text-sky-900'
            }`}
          >
            <ChatBubbleIcon className="h-3.5 w-3.5 text-sky-600" />
            <span className="hidden sm:inline">Chat Focus</span>
          </button>

          <button
            type="button"
            aria-pressed={workspaceMode === 'split'}
            onClick={() => handleWorkspaceModeChange('split')}
            title="Split Desk — คุยกับ Hermes คู่กับคิวงาน Priority Queue (Alt+2)"
            className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
              workspaceMode === 'split'
                ? 'bg-white text-sky-950 shadow-sm'
                : 'text-slate-600 hover:text-sky-900'
            }`}
          >
            <SplitColumnsIcon className="h-3.5 w-3.5 text-sky-600" />
            <span className="hidden sm:inline">Split Desk</span>
          </button>

          <button
            type="button"
            aria-pressed={workspaceMode === 'board'}
            onClick={() => handleWorkspaceModeChange('board')}
            title="Board Focus — บอร์ด Kanban 4 คอลัมน์เต็มตาพร้อม Hermes Mini-Copilot (Alt+3)"
            className={`flex items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
              workspaceMode === 'board'
                ? 'bg-white text-sky-950 shadow-sm'
                : 'text-slate-600 hover:text-sky-900'
            }`}
          >
            <KanbanBoardIcon className="h-3.5 w-3.5 text-sky-600" />
            <span className="hidden sm:inline">Board Focus</span>
          </button>
        </div>

        {/* Right: Unified Live Status Pill + Board Copilot Dock Toggle + Sandbox */}
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          {/* Unified Live Status Pill */}
          <button
            type="button"
            data-testid="live-status-pill"
            onClick={handleLiveStatusClick}
            title={
              approvalCards.length > 0
                ? `มี ${approvalCards.length} งานรออนุมัติ — คลิกเพื่อตรวจสอบ`
                : activeAgentStatus?.running
                  ? 'กำลังรันงานวิจัยใน Swarm — คลิกเพื่อดูสถานะ'
                  : 'เปิดบอร์ดงานและ Swarm'
            }
            className={`flex items-center gap-1.5 rounded-xl border px-2.5 sm:px-3 py-1.5 text-xs font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
              approvalCards.length > 0
                ? 'border-amber-300 bg-amber-50 text-amber-900 shadow-xs'
                : activeAgentStatus?.running
                  ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                  : 'border-sky-100 bg-white text-slate-700 hover:bg-sky-50'
            }`}
          >
            <span className="relative flex h-2 w-2">
              {approvalCards.length > 0 ? (
                <>
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-amber-400 opacity-75" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-amber-500" />
                </>
              ) : activeAgentStatus?.running ? (
                <>
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
                </>
              ) : (
                <span className="inline-flex h-2 w-2 rounded-full bg-sky-400" />
              )}
            </span>
            <span className="hidden md:inline">
              {approvalCards.length > 0
                ? `${approvalCards.length} รออนุมัติ`
                : activeAgentStatus?.running
                  ? 'กำลังรันงาน...'
                  : 'บอร์ด & Swarm'}
            </span>
          </button>

          {/* Board Focus: Hermes Mini-Copilot Dock Toggle */}
          {isBoardFocus && (
            <button
              type="button"
              data-testid="toggle-copilot-dock-btn"
              onClick={() => setBoardCopilotOpen((prev) => !prev)}
              title={boardCopilotOpen ? 'ซ่อน Hermes Copilot Dock' : 'เปิด Hermes Copilot Dock'}
              className={`flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition-all ${
                boardCopilotOpen
                  ? 'border-sky-300 bg-sky-50 text-sky-900'
                  : 'border-sky-100 bg-white text-slate-600 hover:bg-sky-50 hover:text-sky-900'
              }`}
            >
              <ChatBubbleIcon className="h-3.5 w-3.5 text-sky-600" />
              <span className="hidden lg:inline">Hermes Dock</span>
            </button>
          )}

          {/* Sandbox & Memory */}
          <button
            type="button"
            onClick={() => setDrawerOpen(true)}
            title="ตั้งค่า Hermes Sandbox & Memory"
            className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs sm:text-sm font-medium text-slate-600 hover:bg-sky-50/80 hover:text-slate-900 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          >
            <ShieldCheckIcon className="h-4 w-4 text-slate-500" />
            <span className="hidden xl:inline">Sandbox & Memory</span>
          </button>
        </div>
      </header>

      {/* Body Layout: Single Persistent Tree Across All 3 Modes (Zero Composer/SSE Remounts!) */}
      <div className="relative flex flex-1 min-h-0 overflow-hidden">
        {/* Click-outside backdrop when Hermes Mini-Copilot Dock floats over Board Focus on < 2xl screens */}
        {isBoardFocus && boardCopilotOpen && (
          <div
            onClick={() => setBoardCopilotOpen(false)}
            aria-hidden="true"
            className="absolute inset-0 z-30 bg-slate-900/[0.12] backdrop-blur-[1px] 2xl:hidden"
          />
        )}

        {/* Persistent Chat / Hermes Copilot Column (never unmounts on mode or dock toggle!) */}
        <section
          data-testid={isBoardFocus && boardCopilotOpen ? 'board-copilot-dock' : undefined}
          aria-label={isBoardFocus ? 'Hermes Mini-Copilot Dock' : 'Hermes Advisory Chat'}
          aria-hidden={isBoardFocus && !boardCopilotOpen ? true : undefined}
          className={
            isBoardFocus
              ? boardCopilotOpen
                ? 'order-2 absolute inset-y-0 right-0 z-40 flex w-[min(360px,92vw)] flex-col min-h-0 overflow-hidden border-l border-sky-100/90 bg-white/95 backdrop-blur-xl shadow-[-12px_0_32px_rgba(15,23,42,0.10)] 2xl:static 2xl:z-auto 2xl:w-[360px] 2xl:shrink-0 2xl:shadow-[-8px_0_24px_rgba(14,165,233,0.05)]'
                : 'hidden'
              : 'order-1 flex flex-1 min-w-0 flex-col min-h-0 overflow-hidden'
          }
        >
          {isBoardFocus && (
            <div className="flex h-12 shrink-0 items-center justify-between border-b border-sky-100/80 bg-white/85 px-3">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-sky-100 text-sky-700">
                  <SparklesIcon className="h-3.5 w-3.5" />
                </span>
                <span className="text-xs font-bold text-sky-950">Hermes Copilot</span>
              </div>
              <button
                type="button"
                onClick={() => setBoardCopilotOpen(false)}
                aria-label="ซ่อน Hermes Copilot Dock"
                title="ซ่อน Hermes Copilot Dock"
                className="flex h-7 w-7 items-center justify-center rounded-lg border border-sky-100 text-slate-500 hover:bg-sky-50 hover:text-slate-700 transition-colors"
              >
                <CloseIcon className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <div className="flex-1 min-h-0 overflow-hidden relative">
            <ManagerChatStream
              messages={messages}
              streamingText={streamingText}
              isThinking={isThinking}
              isStreaming={isStreaming}
              activeToolStatus={activeToolStatus}
              recentEvolutionNotices={recentEvolutionNotices}
              onQuickPromptClick={(prompt, contextRefs) =>
                handleSendMessage(prompt, contextRefs ?? ['@Portfolio'])
              }
              onSelectJob={handleSelectJobFromChat}
              onOpenKanban={handleOpenKanbanFromChat}
              onHoverJob={setHighlightedJobId}
              onJobActionComplete={handleJobActionComplete}
              compact={isBoardFocus}
            />
          </div>

          <footer className="shrink-0">
            {actionStrip}
            <ManagerPromptComposer
              onSubmit={handleSendMessage}
              isStreaming={isStreaming || isThinking}
              onStop={handleStopStreaming}
              pinnedCards={pinnedCards}
              onUnpinCard={handleUnpinCard}
              onClearPinnedCards={handleClearPinnedCards}
              focusSignal={composerFocusSignal}
              compact={isBoardFocus}
              prefillPrompt={pendingPrefillPrompt}
              onPrefillConsumed={handlePrefillConsumed}
            />
          </footer>
        </section>

        {/* Persistent Work Desk Panel (order-1 in Board Focus, order-2 in Split Desk -> zero Kanban remount!) */}
        <ManagerRightPanel
          isOpen={showRightPanel}
          onClose={() => handleWorkspaceModeChange('chat')}
          activeTab={activeRightTab}
          onTabChange={setActiveRightTab}
          selectedJobId={selectedJobId}
          onSelectJob={setSelectedJobId}
          detectedJobIds={detectedJobIds}
          activeAgentStatus={activeAgentStatus}
          refreshTrigger={kanbanRefreshTrigger}
          workspaceMode={workspaceMode}
          onWorkspaceModeChange={handleWorkspaceModeChange}
          highlightedJobId={highlightedJobId}
          requestedCardId={requestedCardId}
          requestedInspectorTab={requestedInspectorTab}
          onInspectorClosed={handleInspectorClosed}
          onPinCardToChat={handlePinCardToChat}
          onCardsSync={setKanbanCards}
          onTriggerQuickJob={(prompt) => {
            setBoardCopilotOpen(true)
            void handleSendMessage(prompt, ['@Portfolio', '@Macro'])
          }}
          onAskAiWithCard={(_prompt, card) => handlePinCardToChat(card)}
        />
      </div>

      {/* Slide-over Sandbox & Memory Drawer */}
      <ManagerMemoryDrawer
        isOpen={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        onQuickCommand={(cmd) => {
          setBoardCopilotOpen(true)
          void handleSendMessage(cmd, [])
        }}
        refreshTrigger={sandboxRefreshTrigger}
      />
    </div>
  )
}
