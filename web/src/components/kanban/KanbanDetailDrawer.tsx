import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { api, ApiError } from '../../api/client'
import type { ApprovalPayload, KanbanCardDTO } from '../../api/types'
import {
  ActivityPulseIcon,
  CloseIcon,
  KanbanBoardIcon,
  SparklesIcon,
} from '../ui/AppIcons'
import LiveTerminal from '../LiveTerminal'
import ApprovalPanel from '../ApprovalPanel'
import NewsFunnelPromptViewer from './NewsFunnelPromptViewer'
import NotebookLMCardDetail from './NotebookLMCardDetail'
import YoutubePitchDateControls from './YoutubePitchDateControls'
import EquityStockControls from './EquityStockControls'
import { FLOW_TAG, isDiscordSupportedFlow } from '../../lib/flows'
import { columnForStatus, type TerminalStatus } from '../../lib/agentStatus'
import type { JobOutputsDTO } from '../../api/types'

interface Props {
  card: KanbanCardDTO | null
  onClose: () => void
  onCardTransition: () => void
  onDispatchCard?: (card: KanbanCardDTO, flow: string) => void
  embedded?: boolean
  initialTab?: 'summary' | 'log'
  onAskAi?: (card: KanbanCardDTO) => void
  onWatchPipeline?: (jobId: string) => void
}

const WIDTH_STORAGE_KEY = 'kanban-drawer-width'
const DEFAULT_WIDTH = 384
const MIN_WIDTH = 300
const MAX_WIDTH = 720
const KanbanCardOutputs = lazy(() => import('./KanbanCardOutputs'))

function OutputsFallback() {
  return <div className="animate-shimmer h-36 rounded-xl border border-edge" />
}

function loadStoredWidth(): number {
  const raw = window.localStorage.getItem(WIDTH_STORAGE_KEY)
  const parsed = raw ? parseInt(raw, 10) : NaN
  return Number.isFinite(parsed) ? Math.min(Math.max(parsed, MIN_WIDTH), MAX_WIDTH) : DEFAULT_WIDTH
}

/**
 * แผงด้านขวาแบบ split-pane ถาวร (ไม่หุบหายเมื่อไม่มีการ์ดถูกเลือก) ปรับความกว้างซ้าย-ขวาได้
 * ผูกกับ card.job_id โดยตรง — ไม่ใช้ activeJobId ระดับหน้าเพจ (ดู Rev.2 §0: จุดเสี่ยง
 * สถาปัตยกรรมที่สุด) ทำให้คลิกการ์ดไหนก็เห็น terminal/approval ของงานนั้นจริง แม้จะไม่ใช่
 * งานล่าสุดที่เพิ่ง dispatch ก็ตาม — SSE endpoint replay log ทั้งหมดจาก seq 0 เสมอตอนเปิด
 * connection ใหม่ จึงใช้งานกับ job เก่าที่ทำเสร็จไปแล้วได้ปกติ
 */
export default function KanbanDetailDrawer({
  card,
  onClose,
  onCardTransition,
  onDispatchCard,
  embedded = false,
  initialTab = 'summary',
  onAskAi,
  onWatchPipeline,
}: Props) {
  const [approvalPayload, setApprovalPayload] = useState<ApprovalPayload | null>(null)
  const [approving, setApproving] = useState(false)
  const [terminalKey, setTerminalKey] = useState(0)
  const [terminalCollapsed, setTerminalCollapsed] = useState(false)
  const [activeInspectorTab, setActiveInspectorTab] = useState<'summary' | 'log'>(initialTab)
  const [outputsRefreshVersion, setOutputsRefreshVersion] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [width, setWidth] = useState(loadStoredWidth)
  const [resizing, setResizing] = useState(false)
  const [preSelectedEventIds, setPreSelectedEventIds] = useState<string[] | null>(null)
  const widthRef = useRef(width)
  const outputsRefreshTimer = useRef<number | null>(null)
  const terminalSectionRef = useRef<HTMLDivElement | null>(null)

  const handleNewsFunnelSelectionChange = useCallback((selectedIds: string[]) => {
    setPreSelectedEventIds(selectedIds)
  }, [])

  useEffect(() => {
    setApprovalPayload(null)
    setTerminalKey((k) => k + 1)
    setTerminalCollapsed(false)
    setOutputsRefreshVersion(0)
    setError(null)
    setPreSelectedEventIds(null)
  }, [card?.card_id])

  useEffect(() => {
    setActiveInspectorTab(initialTab)
  }, [card?.card_id, initialTab])

  useEffect(() => {
    if (!card?.job_id || card.column_name !== 'approval' || approvalPayload) return
    const getStatus = api.getJobStatus
    if (!getStatus) return
    let cancelled = false
    getStatus(card.job_id)
      .then((dto) => {
        if (!cancelled && dto.status === 'awaiting_approval' && dto.interrupt_payload) {
          setApprovalPayload(dto.interrupt_payload)
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [card?.card_id, card?.job_id, card?.column_name, approvalPayload])

  useEffect(() => {
    return () => {
      if (outputsRefreshTimer.current) window.clearTimeout(outputsRefreshTimer.current)
    }
  }, [])

  // เดิม bump refreshVersion ทุกบรรทัด log จาก SSE → GET /outputs ถี่ตามความเร็ว log
  // (หลายครั้ง/วินาทีตอน job คุยเยอะ) — throttle แบบ trailing: นัดล่วงหน้าครั้งเดียว
  // แล้วให้บรรทัดที่ตามมาในหน้าต่างเดียวกัน coalesce เข้า refetch เดียว ยังคงได้ผลลัพธ์
  // ล่าสุดภายใน ~1.5s หลังบรรทัดสุดท้ายเสมอ
  function scheduleOutputsRefresh() {
    if (outputsRefreshTimer.current !== null) return
    outputsRefreshTimer.current = window.setTimeout(() => {
      outputsRefreshTimer.current = null
      setOutputsRefreshVersion((version) => version + 1)
    }, 1500)
  }

  useEffect(() => {
    if (!resizing) return

    // pointer events แทน mouse events — ครอบคลุมทั้ง mouse, pen, touch ในชุดเดียว
    function onPointerMove(e: PointerEvent) {
      const next = Math.min(Math.max(window.innerWidth - e.clientX, MIN_WIDTH), MAX_WIDTH)
      widthRef.current = next
      setWidth(next)
    }
    function onPointerUp() {
      setResizing(false)
      window.localStorage.setItem(WIDTH_STORAGE_KEY, String(widthRef.current))
    }

    window.addEventListener('pointermove', onPointerMove)
    window.addEventListener('pointerup', onPointerUp)
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    return () => {
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('pointerup', onPointerUp)
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
    }
  }, [resizing])

  function handleStatusChange(status: TerminalStatus) {
    if (!card) return
    const targetColumn = columnForStatus(status)
    if (!targetColumn || card.column_name === targetColumn) return
    // The backend now moves the card. Trigger a refresh to pull the updated column.
    onCardTransition()
  }

  function handleTerminalStatusChange(status: TerminalStatus) {
    if (status === 'done') setTerminalCollapsed(true)
    if (status === 'done_with_warnings' || status === 'done_with_errors' || status === 'error' || status === 'awaiting_approval') setTerminalCollapsed(false)
    handleStatusChange(status)
  }

  function handleOutputsStatusChange(status: JobOutputsDTO['status']) {
    if (status === 'done') setTerminalCollapsed(true)
    if (status === 'done_with_warnings' || status === 'done_with_errors' || status === 'error' || status === 'awaiting_approval') setTerminalCollapsed(false)
  }

  async function handleApprove(
    approvedNewsLinks: string[],
    approvedYoutubeLinks: string[],
    approvedEventIds?: string[],
    approvedPitchIds?: string[],
    action: 'approve' | 'refresh_sources' | 'reject' = 'approve',
    unverifiedDraftSelections?: import('../../api/types').UnverifiedDraftSelection[],
    pitchPresentationStyles?: Record<string, string>
  ) {
    if (!card?.job_id) return
    setApproving(true)
    setError(null)
    try {
      await api.resumeJob(card.job_id, approvedNewsLinks, approvedYoutubeLinks, approvedEventIds, approvedPitchIds, action, unverifiedDraftSelections, pitchPresentationStyles)
      setApprovalPayload(null)
      onCardTransition()
      if (action !== 'reject') {
        setTerminalKey((k) => k + 1)
        setTerminalCollapsed(false)
        setOutputsRefreshVersion((version) => version + 1)
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : 'อนุมัติไม่สำเร็จ')
    } finally {
      setApproving(false)
    }
  }

  function handleAwaitingApproval(payload: ApprovalPayload) {
    if (
      payload.type === 'news_funnel_approval' &&
      card?.flow === 'news_funnel' &&
      preSelectedEventIds !== null
    ) {
      const selectedIds = preSelectedEventIds
      setPreSelectedEventIds(null)
      handleApprove([], [], selectedIds)
    } else {
      setApprovalPayload(payload)
    }
  }

  return (
    <aside
      style={embedded ? undefined : { width }}
      className={
        embedded
          ? 'flex h-full w-full min-h-0 flex-col bg-surface border-l border-slate-200 overflow-hidden'
          : 'flow-panel sticky top-0 -mr-5 -my-5 flex h-screen shrink-0 border-r-0 sm:-mr-8 sm:-my-8 overflow-hidden'
      }
    >
      {!embedded && (
        <div
          onPointerDown={(e) => {
            e.preventDefault()
            setResizing(true)
          }}
          className={`group -ml-1.5 w-3 shrink-0 cursor-col-resize touch-none ${resizing ? 'bg-sky-400/20' : ''}`}
        >
          <div className="mx-auto h-full w-px bg-slate-200 transition-colors group-hover:bg-sky-400/60" />
        </div>
      )}

      <div className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
        <div className="flex shrink-0 items-center justify-between border-b border-edge px-4 py-3">
          {card ? (
            <div className="flex items-center gap-2">
              {card.display_seq != null && (
                <span className="font-mono text-xs text-slate-500">#AG-{card.display_seq}</span>
              )}
              <span className="rounded border border-sky-200/60 bg-sky-50 px-1.5 py-0.5 text-[11px] text-blue-700">
                {FLOW_TAG[card.flow] ?? `#${card.flow}`}
              </span>
            </div>
          ) : (
            <span className="text-xs font-semibold text-slate-500">Task Details</span>
          )}
          <div className="flex items-center gap-1.5">
            {card && onAskAi && (
              <button
                type="button"
                onClick={() => onAskAi(card)}
                className="inline-flex items-center gap-1 rounded-lg bg-sky-50 px-2.5 py-1 text-xs font-semibold text-sky-700 border border-sky-200 hover:bg-sky-100 transition-colors"
                title="แนบการ์ดนี้เข้าแชทเพื่อคุยกับ Hermes"
              >
                <SparklesIcon className="h-3.5 w-3.5 shrink-0" />
                <span>{card.column_name === 'done' ? 'คุยผลลัพธ์ต่อ' : 'แนบแชท'}</span>
              </button>
            )}
            {card && (
              <button
                onClick={onClose}
                className="rounded-lg p-1.5 text-slate-500 transition-colors hover:bg-surface-strong hover:text-slate-700 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-500"
                title="ยกเลิกการเลือก"
                aria-label="ยกเลิกการเลือก"
              >
                <CloseIcon className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* Sub-tab bar for Summary & Outputs vs Live Pipeline Log */}
        {card?.job_id && (
          <div className="flex shrink-0 items-center gap-1 border-b border-edge bg-sky-50/40 px-4 py-1.5">
            <button
              type="button"
              onClick={() => setActiveInspectorTab('summary')}
              className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                activeInspectorTab === 'summary'
                  ? 'bg-white text-sky-950 shadow-sm'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              ภาพรวม &amp; ผลลัพธ์
            </button>
            <button
              type="button"
              onClick={() => {
                setActiveInspectorTab('log')
                setTerminalCollapsed(false)
                if (card.job_id) onWatchPipeline?.(card.job_id)
                window.setTimeout(() => {
                  if (typeof terminalSectionRef.current?.scrollIntoView === 'function') {
                    terminalSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' })
                  }
                }, 40)
              }}
              className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                activeInspectorTab === 'log'
                  ? 'bg-white text-sky-950 shadow-sm'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <ActivityPulseIcon className="h-3.5 w-3.5 text-sky-600" />
              <span>Live Pipeline Log</span>
            </button>
          </div>
        )}

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 custom-scrollbar overscroll-contain">
          {!card ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 text-center text-slate-500">
              <KanbanBoardIcon className="h-7 w-7 text-sky-300" />
              <p className="text-xs">คลิกการ์ดในบอร์ดเพื่อดูรายละเอียด</p>
            </div>
          ) : (
            <>
              {error && (
                <p className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">{error}</p>
              )}
              <div>
                <h2 className="text-sm font-medium leading-snug text-slate-900">{card.title}</h2>
                <p className="mt-1 text-xs text-slate-500">
                  สร้างเมื่อ {new Date(card.created_at * 1000).toLocaleString('th-TH')}
                </p>
                {(!card.job_id || activeInspectorTab === 'summary') && (
                  <>
                    {isDiscordSupportedFlow(card.flow) && (
                      <div className="mt-3 flex items-center justify-between rounded-xl border border-sky-100 bg-sky-50/50 p-2.5 shadow-sm transition-colors hover:border-sky-200">
                        <div className="flex items-center gap-2.5">
                          <div
                            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg transition-colors ${
                              card.discord_notify
                                ? 'bg-[#5865F2] text-white shadow-sm'
                                : 'bg-slate-200 text-slate-500'
                            }`}
                          >
                            <svg className="h-4 w-4 fill-current" viewBox="0 0 24 24">
                              <path d="M20.317 4.37a19.791 19.791 0 0 0-4.885-1.515.074.074 0 0 0-.079.037c-.21.375-.444.864-.608 1.25a18.27 18.27 0 0 0-5.487 0 12.64 12.64 0 0 0-.617-1.25.077.077 0 0 0-.079-.037A19.736 19.736 0 0 0 3.677 4.37a.07.07 0 0 0-.032.027C.533 9.046-.32 13.58.099 18.057a.082.082 0 0 0 .031.057 19.9 19.9 0 0 0 5.993 3.03.078.078 0 0 0 .084-.028c.462-.63.874-1.295 1.226-1.994.021-.041.001-.09-.041-.106a13.107 13.107 0 0 1-1.872-.892.077.077 0 0 1-.008-.128 10.2 10.2 0 0 0 .372-.292.074.074 0 0 1 .077-.01c3.929 1.793 8.18 1.793 12.061 0a.074.074 0 0 1 .078.01c.12.098.246.198.373.292a.077.077 0 0 1-.006.127 12.299 12.299 0 0 1-1.873.894.077.077 0 0 0-.041.107c.36.698.772 1.362 1.225 1.993a.076.076 0 0 0 .084.028 19.839 19.839 0 0 0 6.002-3.03.077.077 0 0 0 .032-.054c.5-5.177-.838-9.674-3.549-13.66a.061.061 0 0 0-.031-.028zM8.02 15.33c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.956-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.956 2.418-2.157 2.418zm7.975 0c-1.183 0-2.157-1.085-2.157-2.419 0-1.333.955-2.419 2.157-2.419 1.21 0 2.176 1.096 2.157 2.42 0 1.333-.946 2.418-2.157 2.418z"/>
                            </svg>
                          </div>
                          <div>
                            <div className="flex items-center gap-1.5">
                              <span className="text-xs font-semibold text-slate-800">
                                {card.flow === 'notebooklm'
                                  ? 'โพสต์ลง Discord (นักข่าวส่วนตัว)'
                                  : 'แจ้งเตือนผ่าน Discord'}
                              </span>
                              <span
                                className={`inline-flex rounded px-1.5 py-0.5 text-[11px] font-bold ${
                                  card.discord_notify
                                    ? 'bg-emerald-100 text-emerald-700'
                                    : 'bg-slate-100 text-slate-500'
                                }`}
                              >
                                {card.discord_notify ? 'เปิด' : 'ปิด'}
                              </span>
                            </div>
                            <p className="text-[11px] text-slate-500">
                              {card.flow === 'notebooklm'
                                ? 'ส่งไฟล์เสียง Podcast เข้าห้อง Discord ทันทีเมื่อสร้างเสร็จ'
                                : 'ส่งสรุปการวิเคราะห์/ข่าวไปยัง Discord Webhook'}
                            </p>
                          </div>
                        </div>
                        <button
                          type="button"
                          role="switch"
                          aria-checked={card.discord_notify}
                          title={card.discord_notify ? 'ปิดการแจ้งเตือน Discord' : 'เปิดการแจ้งเตือน Discord'}
                          aria-label="สลับการแจ้งเตือน Discord"
                          onClick={async () => {
                            try {
                              await api.toggleCardDiscord(card.card_id, !card.discord_notify)
                              onCardTransition()
                            } catch (e) {
                              setError(e instanceof ApiError ? e.message : 'สลับการแจ้งเตือน Discord ไม่สำเร็จ')
                            }
                          }}
                          className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-500 ${
                            card.discord_notify ? 'bg-[#5865F2]' : 'bg-slate-300'
                          }`}
                        >
                          <span
                            aria-hidden="true"
                            className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-sm ring-0 transition duration-200 ease-in-out ${
                              card.discord_notify ? 'translate-x-4' : 'translate-x-0'
                            }`}
                          />
                        </button>
                      </div>
                    )}
                    {card.flow === 'youtube_pitch' && (
                      <YoutubePitchDateControls
                        prompt={card.prompt || ''}
                        onChange={async (newPrompt) => {
                          try {
                            await api.updateKanbanCard(card.card_id, card.title, newPrompt, card.flow, card.scope)
                            onCardTransition()
                          } catch (e) {
                            setError(e instanceof ApiError ? e.message : 'อัปเดตเวลาไม่สำเร็จ')
                          }
                        }}
                        className="mt-3.5"
                      />
                    )}
                    {(card.flow === 'manager' || card.flow === 'equity_narrative' || card.flow === 'equity_quant') &&
                      (card.title.includes('วิเคราะห์หุ้น') || (card.prompt && card.prompt.startsWith('วิเคราะห์หุ้น'))) && (
                      <EquityStockControls
                        prompt={card.prompt || ''}
                        title={card.title}
                        onChange={async ({ title: newTitle, prompt: newPrompt }) => {
                          try {
                            await api.updateKanbanCard(card.card_id, newTitle, newPrompt, card.flow, card.scope)
                            onCardTransition()
                          } catch (e) {
                            setError(e instanceof ApiError ? e.message : 'อัปเดตข้อมูลหุ้นไม่สำเร็จ')
                          }
                        }}
                        className="mt-3.5"
                      />
                    )}
                    {card.prompt && card.flow !== 'notebooklm' && (
                      card.flow === 'news_funnel' ? (
                        <NewsFunnelPromptViewer
                          prompt={card.prompt}
                          onItemDeleted={onCardTransition}
                          onSelectionChange={handleNewsFunnelSelectionChange}
                          onDispatch={() => {
                            if (card && onDispatchCard) {
                              onDispatchCard(card, 'news_funnel')
                            }
                          }}
                          isExecOrDone={!!card.job_id}
                        />
                      ) : (
                        <div className="mt-3.5 rounded-xl border border-edge bg-surface p-3.5 text-xs text-slate-700 leading-relaxed shadow-sm">
                          <ReactMarkdown
                            components={{
                              a: ({ children, href }) => (
                                <a href={href} target="_blank" rel="noreferrer" className="font-medium text-sky-700 underline underline-offset-2 hover:text-sky-900">
                                  {children}
                                </a>
                              ),
                              code: ({ children }) => <code className="rounded bg-surface-strong px-1 py-0.5 font-mono text-[0.84em] text-slate-700">{children}</code>,
                              h1: ({ children }) => <h4 className="mt-4 text-sm font-bold text-slate-900 first:mt-0">{children}</h4>,
                              h2: ({ children }) => <h4 className="mt-4 text-sm font-bold text-slate-900 first:mt-0">{children}</h4>,
                              h3: ({ children }) => <h5 className="mt-3 text-xs font-bold text-sky-900 first:mt-0">{children}</h5>,
                              h4: ({ children }) => <h6 className="mt-3 text-xs font-bold text-slate-800 first:mt-0">{children}</h6>,
                              li: ({ children }) => <li className="ml-4 list-disc pl-1 mt-0.5">{children}</li>,
                              p: ({ children }) => <p className="mt-2 first:mt-0 leading-relaxed">{children}</p>,
                              ul: ({ children }) => <ul className="mt-1.5 space-y-1">{children}</ul>,
                              hr: () => <hr className="my-3 border-edge" />,
                            }}
                          >
                            {card.prompt}
                          </ReactMarkdown>
                        </div>
                      )
                    )}
                  </>
                )}
              </div>

              {card.flow === 'notebooklm' ? (
                <div className="space-y-3" ref={terminalSectionRef}>
                  {approvalPayload && (
                    <ApprovalPanel payload={approvalPayload} onApprove={handleApprove} submitting={approving} />
                  )}
                  {activeInspectorTab === 'summary' && (
                    <NotebookLMCardDetail card={card} onCardTransition={onCardTransition} />
                  )}
                  {card.job_id && (
                    <div className={activeInspectorTab === 'log' || !terminalCollapsed ? 'block' : 'hidden'}>
                      <LiveTerminal
                        key={terminalKey}
                        jobId={card.job_id}
                        onStatusChange={handleTerminalStatusChange}
                        onAwaitingApproval={handleAwaitingApproval}
                      />
                    </div>
                  )}
                </div>
              ) : card.job_id ? (
                <div className="space-y-3" ref={terminalSectionRef}>
                  {approvalPayload && (
                    <ApprovalPanel payload={approvalPayload} onApprove={handleApprove} submitting={approving} />
                  )}

                  {/* Persistent Single LiveTerminal Instance: visible immediately at top on 'log' tab, kept mounted hidden on 'summary' tab for zero SSE reconnects & live auto-resume */}
                  <div className={activeInspectorTab === 'log' ? 'block' : 'hidden'}>
                    <LiveTerminal
                      key={terminalKey}
                      jobId={card.job_id}
                      onStatusChange={handleTerminalStatusChange}
                      onAwaitingApproval={handleAwaitingApproval}
                      onLogEntry={scheduleOutputsRefresh}
                    />
                  </div>

                  {activeInspectorTab === 'summary' && (
                    <>
                      <Suspense fallback={<OutputsFallback />}>
                        <KanbanCardOutputs
                          jobId={card.job_id}
                          refreshVersion={outputsRefreshVersion}
                          onStatusChange={handleOutputsStatusChange}
                        />
                      </Suspense>
                      <button
                        type="button"
                        onClick={() => {
                          setActiveInspectorTab('log')
                          setTerminalCollapsed(false)
                        }}
                        className="flex w-full items-center justify-between rounded-xl border border-sky-100 bg-sky-50/50 px-3 py-2 text-xs font-semibold text-sky-800 hover:border-sky-200 hover:bg-sky-50 transition-colors"
                      >
                        <span className="inline-flex items-center gap-1.5">
                          <ActivityPulseIcon className="h-3.5 w-3.5 text-sky-600" />
                          <span>ดู Live Pipeline Log &amp; Execution Trace</span>
                        </span>
                        <span className="text-sky-600">→</span>
                      </button>
                    </>
                  )}
                </div>
              ) : (
                <p className="rounded-lg border border-edge bg-surface p-3 text-xs text-slate-500">
                  การ์ดนี้ยังไม่ได้ถูก dispatch — กดปุ่ม ▶ บนการ์ดใน Backlog เพื่อเริ่มทำงาน
                </p>
              )}
            </>
          )}
        </div>
      </div>
    </aside>
  )
}
