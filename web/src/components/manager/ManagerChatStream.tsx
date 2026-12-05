import { useEffect, useRef } from 'react'
import type { AdvisorChatMessageDTO } from '../../api/types'
import AdvisorMarkdown from './AdvisorMarkdown'
import ManagerFluidOrb from './ManagerFluidOrb'
import ManagerResearchJobCard from './ManagerResearchJobCard'
import { extractPrimaryJobId } from '../../lib/jobDetection'
import { KanbanBoardIcon } from '../ui/AppIcons'

const PINNED_CARD_HEADER = '[บริบทจากการ์ดบอร์ดงานที่แนบ]\n'
const USER_QUESTION_MARKER = '\n\n[คำถามของผู้ใช้]\n'

interface ParsedPinnedMessage {
  cards: Array<{ badge: string; title: string }>
  rawContext: string
  userQuestion: string
}

function parsePinnedCardMessage(content: string): ParsedPinnedMessage | null {
  if (!content.startsWith(PINNED_CARD_HEADER)) return null
  const splitIdx = content.indexOf(USER_QUESTION_MARKER)
  if (splitIdx === -1) return null

  const rawContext = content.slice(PINNED_CARD_HEADER.length, splitIdx).trim()
  const userQuestion = content.slice(splitIdx + USER_QUESTION_MARKER.length).trim()
  if (!userQuestion) return null

  const cards: Array<{ badge: string; title: string }> = []
  const cardLinePattern = /^-\s*การ์ด\s+(#AG-\d+|#[^\s:]+):\s*(.+?)(?:\s*\(สถานะ:.*\))?$/gm
  let match: RegExpExecArray | null = cardLinePattern.exec(rawContext)
  while (match !== null) {
    if (match[1] && match[2]) {
      cards.push({ badge: match[1], title: match[2].trim() })
    }
    match = cardLinePattern.exec(rawContext)
  }

  return { cards, rawContext, userQuestion }
}

interface ManagerChatStreamProps {
  messages: AdvisorChatMessageDTO[]
  streamingText: string
  isThinking: boolean
  isStreaming: boolean
  activeToolStatus?: string | null
  recentEvolutionNotices?: Array<{ event: string; target: string; summary: string }>
  onQuickPromptClick?: (prompt: string, contextRefs?: string[]) => void
  onSelectJob?: (jobId: string) => void
  onOpenKanban?: (jobId?: string) => void
  onHoverJob?: (jobId: string | null) => void
  onJobActionComplete?: () => void
  compact?: boolean
}

const STARTER_PROMPTS = [
  {
    icon: '📊',
    title: 'วิเคราะห์ความเสี่ยงและสัดส่วนพอร์ต',
    prompt: 'ช่วยวิเคราะห์ความเสี่ยงและสัดส่วนพอร์ตปัจจุบัน พร้อมข้อเสนอแนะในการปรับสมดุล',
    contextRefs: ['@Portfolio'],
  },
  {
    icon: '🏛️',
    title: 'สรุปภาพรวมมหภาค & Morning Delta',
    prompt: 'สรุปประเด็นเศรษฐกิจมหภาคสำคัญและ Morning Delta ที่กระทบพอร์ตเช้านี้',
    contextRefs: ['@Macro', '@Portfolio'],
  },
  {
    icon: '🔬',
    title: 'วิเคราะห์ Valuation & ปัจจัยหุ้นหลักในพอร์ต',
    prompt: 'ช่วยวิเคราะห์ Valuation, DCF และความคาดหวังของตลาดสำหรับหุ้นหลักในพอร์ตปัจจุบัน',
    contextRefs: ['@Portfolio'],
  },
  {
    icon: '🛡️',
    title: 'ตรวจสอบ Guardrails 3 ถังการลงทุน',
    prompt: 'ตรวจสอบสถานะ Guardrails และเงินสำรองสภาพคล่อง 3 ถังว่าสอดคล้องกับสภาวะตลาดหรือไม่',
    contextRefs: ['@Portfolio', '@Essence'],
  },
]

export default function ManagerChatStream({
  messages,
  streamingText,
  isThinking,
  isStreaming,
  activeToolStatus,
  recentEvolutionNotices = [],
  onQuickPromptClick,
  onSelectJob,
  onOpenKanban,
  onHoverJob,
  onJobActionComplete,
  compact = false,
}: ManagerChatStreamProps) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (typeof bottomRef.current?.scrollIntoView === 'function') {
      bottomRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, streamingText, isThinking])

  const isEmpty = messages.length === 0 && !streamingText && !isThinking

  if (isEmpty) {
    return (
      <div className={`flex h-full flex-col items-center justify-center text-center animate-page-in ${compact ? 'p-3' : 'p-4 sm:p-6'}`}>
        <div className="mx-auto flex w-full max-w-xl flex-col items-center my-auto py-6">
          <h2 className={`font-semibold tracking-tight text-sky-950 mb-2 ${compact ? 'text-lg' : 'text-2xl sm:text-3xl'}`}>
            มีอะไรให้ช่วยวิเคราะห์วันนี้ไหมครับ?
          </h2>
          <p className={`text-slate-500 mb-5 max-w-md ${compact ? 'text-xs' : 'text-sm'}`}>
            ผู้จัดการกองทุนและที่ปรึกษา AI พร้อมเชื่อมโยงข้อมูลพอร์ตและสภาวะตลาด
          </p>

          {/* Clean 4 Starter Prompt Pills */}
          <div className={`grid w-full grid-cols-1 gap-2 text-left ${compact ? '' : 'sm:grid-cols-2 sm:gap-2.5'}`}>
            {STARTER_PROMPTS.map((item) => (
              <button
                key={item.title}
                type="button"
                onClick={() => onQuickPromptClick?.(item.prompt, item.contextRefs)}
                className={`group flex items-center justify-between rounded-xl border border-sky-100/80 bg-white/80 font-medium text-sky-950 shadow-sm hover:border-sky-300 hover:bg-sky-50/70 transition-all ${compact ? 'px-3 py-2 text-xs' : 'px-4 py-3 text-sm'}`}
              >
                <span className="flex items-center gap-2.5 truncate">
                  <span className="text-base shrink-0">{item.icon}</span>
                  <span className="truncate group-hover:text-sky-700 transition-colors">
                    {item.title}
                  </span>
                </span>
                <span className="text-slate-300 group-hover:translate-x-0.5 group-hover:text-sky-500 transition-all text-sm shrink-0 ml-1">
                  →
                </span>
              </button>
            ))}
          </div>

          {!compact && (
            <p className="mt-6 text-xs text-slate-500">
              กด <kbd className="rounded bg-sky-100/70 px-1.5 py-0.5 font-mono text-xs text-sky-800">Ctrl+K</kbd> หรือพิมพ์ <kbd className="rounded bg-sky-100/70 px-1.5 py-0.5 font-mono text-xs text-sky-800">/</kbd> เพื่อเปิดคลังคำสั่งทั้งหมด
            </p>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className={`custom-scrollbar h-full overflow-y-auto ${compact ? 'space-y-4 px-3 py-4' : 'space-y-6 px-4 py-6 sm:px-6'}`}>
      <div className={`mx-auto max-w-4xl ${compact ? 'space-y-3.5' : 'space-y-5'}`}>
        {messages.map((msg) => {
          const isUser = msg.role === 'user'
          const parsedPinned = isUser ? parsePinnedCardMessage(msg.content) : null
          const displayContent = parsedPinned ? parsedPinned.userQuestion : msg.content

          return (
            <div
              key={msg.id}
              className={`flex gap-2.5 animate-chat-turn-in ${
                isUser ? 'justify-end' : 'justify-start'
              }`}
            >
              {!isUser && <ManagerFluidOrb mode="avatar" />}

              <div
                className={`rounded-2xl transition-all ${
                  compact ? 'max-w-[90%] p-3 text-sm' : 'max-w-[85%] sm:max-w-[78%] p-4'
                } ${
                  isUser
                    ? 'border border-sky-300/60 bg-sky-500/10 text-sky-950 shadow-sm'
                    : 'border border-sky-100/70 bg-white/90 text-slate-800 shadow-[0_4px_20px_rgba(14,165,233,0.04)] backdrop-blur-md'
                }`}
              >
                {/* Citations / Context Tags */}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
                    {msg.citations.map((c) => (
                      <span
                        key={c}
                        className="rounded-full border border-sky-100 bg-sky-50/80 px-2.5 py-0.5 text-xs font-medium text-sky-700"
                      >
                        {c}
                      </span>
                    ))}
                  </div>
                )}

                {/* Compact Pinned Kanban Card Context Pill when reloaded from persisted history */}
                {parsedPinned && (
                  <div
                    data-testid="chat-attached-card-context"
                    className="mb-2.5 rounded-xl border border-sky-200/80 bg-white/85 px-2.5 py-1.5 text-xs text-sky-900"
                  >
                    <div className="flex flex-wrap items-center gap-1.5">
                      <KanbanBoardIcon className="h-3.5 w-3.5 shrink-0 text-sky-600" />
                      {parsedPinned.cards.length > 0 ? (
                        parsedPinned.cards.map((card) => (
                          <span
                            key={`${card.badge}-${card.title}`}
                            className="inline-flex max-w-full items-center gap-1 rounded-full border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-semibold text-sky-900"
                          >
                            <span className="font-mono text-sky-700 shrink-0">{card.badge}</span>
                            <span className="truncate max-w-[200px]">{card.title}</span>
                          </span>
                        ))
                      ) : (
                        <span className="text-[11px] font-semibold text-sky-800">แนบบริบทจากการ์ดบอร์ดงาน</span>
                      )}
                    </div>
                    <details className="mt-1">
                      <summary className="cursor-pointer text-[11px] font-medium text-sky-700 hover:text-sky-900">
                        ดูบริบทการ์ดที่ส่งให้ AI
                      </summary>
                      <pre className="mt-1.5 max-h-40 overflow-y-auto whitespace-pre-wrap rounded-lg border border-sky-100 bg-sky-50/50 p-2 font-sans text-[11px] leading-relaxed text-slate-600 custom-scrollbar">
                        {parsedPinned.rawContext}
                      </pre>
                    </details>
                  </div>
                )}

                {/* Message Body */}
                <AdvisorMarkdown content={displayContent} onActionClick={onQuickPromptClick} />

                {/* Job Card (if message spawned a research job) */}
                {(() => {
                  const matchedJobId = extractPrimaryJobId(displayContent)
                  if (!matchedJobId) return null
                  const tickerMatch = msg.content.match(/(?:สำหรับ|วิจัย|หุ้น)\s*([A-Z]{1,6})\b/)
                  const matchedTicker: string = tickerMatch && tickerMatch[1] ? tickerMatch[1] : ''
                  const isMacro = msg.content.toLowerCase().includes('macro') || msg.content.includes('มหภาค') || msg.content.includes('เศรษฐกิจ')
                  return (
                    <ManagerResearchJobCard
                      jobId={matchedJobId}
                      ticker={matchedTicker}
                      jobType={matchedTicker ? 'equity_intel' : (isMacro ? 'macro_intel' : 'equity_intel')}
                      status="queued"
                      onSelectJob={onSelectJob}
                      onOpenKanban={onOpenKanban ? () => onOpenKanban(matchedJobId) : undefined}
                      onHoverJob={onHoverJob}
                      onJobActionComplete={onJobActionComplete}
                    />
                  )
                })()}
              </div>

              {isUser && (
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-sky-200 bg-sky-100 text-xs font-bold text-sky-800">
                  คุณ
                </div>
              )}
            </div>
          )
        })}

        {/* Initial Thinking State: ManagerFluidOrb */}
        {isThinking && (
          <div className="flex justify-start gap-3 animate-chat-turn-in">
            <ManagerFluidOrb mode="avatar" />
            <div className="flex items-center gap-3 rounded-2xl border border-sky-100/70 bg-white/90 px-6 py-2 shadow-[0_4px_20px_rgba(14,165,233,0.04)] backdrop-blur-md">
              <ManagerFluidOrb size="sm" />
              {activeToolStatus && (
                <span className="text-xs font-medium text-sky-700">{activeToolStatus}</span>
              )}
            </div>
          </div>
        )}

        {/* Recent Self-Evolution Pills */}
        {!isThinking && !isStreaming && recentEvolutionNotices.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5 pl-11 animate-fade-in">
            {recentEvolutionNotices.map((evo, idx) => (
              <span
                key={`${evo.event}-${idx}`}
                title={evo.summary}
                className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50/90 px-2.5 py-0.5 text-[11px] font-medium text-emerald-800"
              >
                <span>🧬</span>
                <span>{evo.event}</span>
                {evo.target ? <span className="text-emerald-600">({evo.target})</span> : null}
              </span>
            ))}
          </div>
        )}

        {/* Real-time Streaming Response Turn: 28px Orb Avatar */}
        {isStreaming && streamingText && (
          <div className="flex justify-start gap-3 animate-chat-turn-in">
            <ManagerFluidOrb mode="avatar" />
            <div className="max-w-[85%] sm:max-w-[78%] rounded-2xl border border-sky-100/70 bg-white/90 p-4 text-slate-800 shadow-[0_4px_20px_rgba(14,165,233,0.04)] backdrop-blur-md">
              <AdvisorMarkdown content={streamingText} isStreaming onActionClick={onQuickPromptClick} />

              {/* Job Card (if streaming text already spawned or contains a research job) */}
              {(() => {
                const matchedJobId = extractPrimaryJobId(streamingText)
                if (!matchedJobId) return null
                const tickerMatch = streamingText.match(/(?:สำหรับ|วิจัย|หุ้น)\s*([A-Z]{1,6})\b/)
                const matchedTicker: string = tickerMatch && tickerMatch[1] ? tickerMatch[1] : ''
                const isMacro =
                  streamingText.toLowerCase().includes('macro') ||
                  streamingText.includes('มหภาค') ||
                  streamingText.includes('เศรษฐกิจ')
                return (
                  <ManagerResearchJobCard
                    jobId={matchedJobId}
                    ticker={matchedTicker}
                    jobType={matchedTicker ? 'equity_intel' : (isMacro ? 'macro_intel' : 'equity_intel')}
                    status="running"
                    onSelectJob={onSelectJob}
                    onOpenKanban={onOpenKanban ? () => onOpenKanban(matchedJobId) : undefined}
                    onHoverJob={onHoverJob}
                    onJobActionComplete={onJobActionComplete}
                  />
                )
              })()}

              <div className="mt-2 flex items-center gap-1.5 text-xs text-sky-600">
                <span className="h-2 w-2 rounded-full bg-flow-blue animate-pulse" />
                <span className="font-medium text-[11px]">กำลังสร้างคำตอบ...</span>
              </div>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  )
}
