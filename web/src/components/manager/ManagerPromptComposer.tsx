import { useState, useRef, useEffect, type KeyboardEvent } from 'react'
import type { KanbanCardDTO } from '../../api/types'
import { KanbanBoardIcon, SparklesIcon } from '../ui/AppIcons'
import {
  loadFavoritePrompts,
  togglePinFavoritePrompt,
  addCustomFavoritePrompt,
  updateFavoritePrompt,
  deleteFavoritePrompt,
  FAVORITES_UPDATED_EVENT,
  type FavoritePromptItem,
  type CreateFavoritePromptInput,
} from '../../lib/favoritePromptsStorage'
import ManagerFavoritePromptsPopover from './ManagerFavoritePromptsPopover'

interface ManagerPromptComposerProps {
  onSubmit: (message: string, contextRefs: string[]) => void
  isStreaming: boolean
  onStop?: () => void
  pinnedCards?: KanbanCardDTO[]
  onUnpinCard?: (cardId: string) => void
  onClearPinnedCards?: () => void
  focusSignal?: number
  compact?: boolean
  prefillPrompt?: string | null
  onPrefillConsumed?: () => void
}

const CONTEXT_PILLS = [
  { label: '@Portfolio', desc: 'ข้อมูลพอร์ตจริง' },
  { label: '@Macro', desc: 'ภาวะเศรษฐกิจมหภาค' },
  { label: '@Digest', desc: 'สรุปข่าวรายวัน' },
  { label: '@Essence', desc: 'กฎ 5 เสาหลัก & 3 ถังเงิน' },
]

function getPinnedCardSuggestions(card: KanbanCardDTO): string[] {
  if (card.column_name === 'done') {
    return [
      'สรุปประเด็นสำคัญและจุดเสี่ยงหลัก',
      'เทียบผลลัพธ์กับสัดส่วนพอร์ตปัจจุบัน',
      'ควรปรับ Action หรือสัดส่วนอย่างไรต่อ?',
    ]
  }
  if (card.column_name === 'approval') {
    return [
      'ช่วยรีวิวแผนงานนี้ก่อนอนุมัติ',
      'มีจุดเสี่ยงหรือขอบเขตที่ควรปรับเพิ่มไหม?',
      'งานนี้กระทบพอร์ตส่วนไหนบ้าง?',
    ]
  }
  return [
    'ช่วยขยายความคำสั่งงานนี้ให้คมขึ้น',
    'เช็กว่าซ้ำกับงานวิจัยเดิมไหม',
    'แนะนำตัวชี้วัดสำคัญที่ควรโฟกัสเพิ่ม',
  ]
}

function pinnedCardDotClass(columnName: string): string {
  if (columnName === 'done') return 'bg-emerald-500'
  if (columnName === 'approval') return 'bg-amber-500'
  if (columnName === 'executing') return 'bg-sky-500 animate-pulse'
  return 'bg-slate-400'
}

export default function ManagerPromptComposer({
  onSubmit,
  isStreaming,
  onStop,
  pinnedCards = [],
  onUnpinCard,
  onClearPinnedCards,
  focusSignal = 0,
  compact = false,
  prefillPrompt = null,
  onPrefillConsumed,
}: ManagerPromptComposerProps) {
  const [input, setInput] = useState('')
  const [selectedPills, setSelectedPills] = useState<string[]>([])
  const [prompts, setPrompts] = useState<FavoritePromptItem[]>(loadFavoritePrompts)
  const [activeTicker, setActiveTicker] = useState('NVDA')
  const [isPopoverOpen, setIsPopoverOpen] = useState(false)
  const [justFilled, setJustFilled] = useState(false)

  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const fillGlowTimerRef = useRef<number | null>(null)
  const cursorTimerRef = useRef<number | null>(null)

  useEffect(() => {
    if (!prefillPrompt || !prefillPrompt.trim()) return
    setInput(prefillPrompt)
    setJustFilled(true)
    if (fillGlowTimerRef.current !== null) window.clearTimeout(fillGlowTimerRef.current)
    fillGlowTimerRef.current = window.setTimeout(() => setJustFilled(false), 1200)
    textareaRef.current?.focus()
    onPrefillConsumed?.()
  }, [prefillPrompt, onPrefillConsumed])

  useEffect(() => {
    return () => {
      if (fillGlowTimerRef.current !== null) window.clearTimeout(fillGlowTimerRef.current)
      if (cursorTimerRef.current !== null) window.clearTimeout(cursorTimerRef.current)
    }
  }, [])

  // Listen to external favorite updates
  useEffect(() => {
    function handleUpdate(e: Event) {
      const customEvent = e as CustomEvent<FavoritePromptItem[]>
      if (customEvent.detail && Array.isArray(customEvent.detail)) {
        setPrompts(customEvent.detail)
      } else {
        setPrompts(loadFavoritePrompts())
      }
    }
    window.addEventListener(FAVORITES_UPDATED_EVENT, handleUpdate)
    return () => window.removeEventListener(FAVORITES_UPDATED_EVENT, handleUpdate)
  }, [])

  // Global Ctrl+K / Cmd+K listener
  useEffect(() => {
    function handleGlobalKey(e: globalThis.KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setIsPopoverOpen((prev) => !prev)
      }
    }
    window.addEventListener('keydown', handleGlobalKey)
    return () => window.removeEventListener('keydown', handleGlobalKey)
  }, [])

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`
    }
  }, [input])

  // Focus & glow composer whenever a Kanban card is pinned into chat
  useEffect(() => {
    if (!focusSignal) return
    setJustFilled(true)
    const timer = window.setTimeout(() => setJustFilled(false), 700)
    textareaRef.current?.focus()
    return () => window.clearTimeout(timer)
  }, [focusSignal])

  const primaryPinnedCard = pinnedCards.length > 0 ? pinnedCards[pinnedCards.length - 1] : null
  const followUpSuggestions = primaryPinnedCard ? getPinnedCardSuggestions(primaryPinnedCard) : []

  function handleSuggestionClick(suggestion: string) {
    if (isStreaming) return
    onSubmit(suggestion, selectedPills)
    setInput('')
    setSelectedPills([])
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  function togglePill(pillLabel: string) {
    if (selectedPills.includes(pillLabel)) {
      setSelectedPills(selectedPills.filter((p) => p !== pillLabel))
    } else {
      setSelectedPills([...selectedPills, pillLabel])
    }
  }

  function handleFillInput(promptText: string, contextRefs: string[]) {
    setInput(promptText)
    // Merge contextRefs into selectedPills without duplicates
    setSelectedPills((prev) => Array.from(new Set([...prev, ...contextRefs])))
    setJustFilled(true)
    if (fillGlowTimerRef.current !== null) window.clearTimeout(fillGlowTimerRef.current)
    fillGlowTimerRef.current = window.setTimeout(() => {
      fillGlowTimerRef.current = null
      setJustFilled(false)
    }, 700)

    if (textareaRef.current) {
      textareaRef.current.focus()
      if (cursorTimerRef.current !== null) window.clearTimeout(cursorTimerRef.current)
      // Position cursor at the end
      cursorTimerRef.current = window.setTimeout(() => {
        cursorTimerRef.current = null
        if (textareaRef.current) {
          textareaRef.current.selectionStart = textareaRef.current.value.length
          textareaRef.current.selectionEnd = textareaRef.current.value.length
        }
      }, 20)
    }
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    } else if (e.key === '/' && input.trim() === '') {
      e.preventDefault()
      setIsPopoverOpen(true)
    }
  }

  function handleSend() {
    const trimmed = input.trim()
    if (!trimmed || isStreaming) return
    onSubmit(trimmed, selectedPills)
    setInput('')
    setSelectedPills([])
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  function handleTogglePin(id: string) {
    const updated = togglePinFavoritePrompt(id)
    setPrompts(updated)
  }

  function handleCreateCustom(data: CreateFavoritePromptInput) {
    const updated = addCustomFavoritePrompt(data)
    setPrompts(updated)
  }

  function handleUpdateCustom(id: string, data: CreateFavoritePromptInput) {
    const updated = updateFavoritePrompt(id, data)
    setPrompts(updated)
  }

  function handleDeleteCustom(id: string) {
    const updated = deleteFavoritePrompt(id)
    setPrompts(updated)
  }

  return (
    <div className={`w-full border-t border-sky-100/80 bg-white/75 backdrop-blur-xl transition-all ${compact ? 'p-2.5' : 'p-3 sm:p-4'}`}>
      <div className="mx-auto max-w-4xl">
        {/* Integrated Composer Box (Claude / ChatGPT Style) */}
        <div
          className={`relative flex flex-col rounded-3xl border bg-panel shadow-[0_8px_30px_rgba(14,165,233,0.06)] transition-all ${
            compact ? 'p-2.5 rounded-2xl' : 'p-3'
          } ${
            justFilled
              ? 'border-sky-400 ring-2 ring-sky-300/80 shadow-[0_0_15px_rgba(14,165,233,0.25)]'
              : 'border-sky-200/80 focus-within:border-sky-400 focus-within:ring-2 focus-within:ring-sky-200/50'
          }`}
        >
          {/* Pinned Kanban Card Context Chips + Contextual Follow-up Suggestions */}
          {pinnedCards.length > 0 && (
            <div
              data-testid="composer-pinned-cards"
              className="mb-2 space-y-1.5 rounded-2xl border border-sky-200/80 bg-sky-50/70 px-2.5 py-2 animate-notice-in"
            >
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-sky-900">
                  <KanbanBoardIcon className="h-3.5 w-3.5 text-sky-600" />
                  <span>การ์ดที่แนบ:</span>
                </span>
                {pinnedCards.map((card) => {
                  const badgeId =
                    card.display_seq != null ? `#AG-${card.display_seq}` : `#${card.card_id.slice(0, 6)}`
                  return (
                    <span
                      key={card.card_id}
                      className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-sky-300/90 bg-white px-2.5 py-0.5 text-xs font-semibold text-sky-950 shadow-xs"
                    >
                      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${pinnedCardDotClass(card.column_name)}`} />
                      <span className="font-mono text-[11px] text-sky-700 shrink-0">{badgeId}</span>
                      <span className="truncate max-w-[180px] sm:max-w-[240px]">{card.title}</span>
                      {onUnpinCard && (
                        <button
                          type="button"
                          onClick={() => onUnpinCard(card.card_id)}
                          aria-label={`ถอดการ์ด ${card.title}`}
                          title="ถอดการ์ดออกจากบริบทแชท"
                          className="ml-0.5 rounded-full p-0.5 text-slate-400 hover:bg-sky-100 hover:text-sky-900 transition-colors"
                        >
                          ✕
                        </button>
                      )}
                    </span>
                  )
                })}
                {pinnedCards.length > 1 && onClearPinnedCards && (
                  <button
                    type="button"
                    onClick={onClearPinnedCards}
                    className="ml-auto text-[11px] font-medium text-slate-500 hover:text-slate-700 underline"
                  >
                    ล้างการ์ด
                  </button>
                )}
              </div>

              {followUpSuggestions.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <span className="text-[11px] font-medium text-slate-500">ถามด่วน:</span>
                  {followUpSuggestions.map((suggestion) => (
                    <button
                      key={suggestion}
                      type="button"
                      disabled={isStreaming}
                      onClick={() => handleSuggestionClick(suggestion)}
                      className="rounded-xl border border-sky-200/80 bg-white/90 px-2.5 py-1 text-[11px] font-medium text-sky-900 hover:border-sky-300 hover:bg-sky-100/70 transition-colors disabled:opacity-50"
                    >
                      {suggestion}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Active Context Chips (if any selected, shown at top of textarea) */}
          {selectedPills.length > 0 && (
            <div className="mb-2 flex flex-wrap items-center gap-1.5 px-1 animate-notice-in">
              <span className="text-xs font-medium text-sky-800/70">บริบทที่เลือก:</span>
              {selectedPills.map((pill) => (
                <span
                  key={pill}
                  className="inline-flex items-center gap-1 rounded-full border border-sky-300 bg-sky-100/90 px-2.5 py-0.5 text-xs font-semibold text-sky-800 shadow-sm"
                >
                  <span>{pill}</span>
                  <button
                    type="button"
                    onClick={() => togglePill(pill)}
                    className="ml-0.5 rounded-full p-0.5 text-sky-600 hover:bg-sky-200 hover:text-sky-900 transition-colors"
                    title={`ลบ ${pill}`}
                  >
                    ✕
                  </button>
                </span>
              ))}
              <button
                type="button"
                onClick={() => setSelectedPills([])}
                className="text-xs text-slate-500 hover:text-slate-600 underline ml-1"
              >
                ล้างทั้งหมด
              </button>
            </div>
          )}

          {/* Textarea */}
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              pinnedCards.length > 0
                ? 'พิมพ์คำถามเกี่ยวกับการ์ดที่แนบ หรือคลิกคำถามด่วนด้านบน...'
                : 'ปรึกษาการลงทุน, วิเคราะห์พอร์ต, หรือพิมพ์ / เพื่อเปิดคลังคำสั่ง...'
            }
            className={`custom-scrollbar max-h-40 w-full resize-none rounded-lg bg-transparent px-2.5 py-1.5 text-sky-950 placeholder-slate-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 leading-relaxed ${
              compact ? 'min-h-[40px] text-sm' : 'min-h-[48px] text-[15px] sm:text-base'
            }`}
          />

          {/* Integrated Bottom Action Bar */}
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-sky-100/60 pt-2">
            {/* Left Tools & Context Controls */}
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              {/* Command Library Button — Calm Minimal Style */}
              <button
                type="button"
                onClick={() => setIsPopoverOpen(true)}
                title="เปิดคลังคำสั่งโปรดครอบคลุมทุกมิติ (Ctrl+K หรือพิมพ์ /)"
                className="flex shrink-0 items-center gap-1.5 rounded-xl border border-sky-100 bg-sky-50/60 px-2.5 py-1.5 text-xs sm:text-sm font-medium text-sky-900 hover:border-sky-200 hover:bg-sky-100/70 transition-all active:scale-95"
              >
                <SparklesIcon className="h-3.5 w-3.5 text-sky-500 shrink-0" />
                <span>คลังคำสั่ง</span>
                {!compact && (
                  <span className="hidden sm:inline font-mono text-[11px] text-sky-700/70 rounded bg-sky-100/80 px-1.5 py-0.5">
                    Ctrl+K
                  </span>
                )}
              </button>

              {!compact && <div className="h-4 w-px bg-sky-200/60 mx-1 hidden sm:block" />}

              {/* Context Quick Pills */}
              <div className="flex items-center gap-1 overflow-x-auto no-scrollbar py-0.5">
                {CONTEXT_PILLS.map((pill) => {
                  const active = selectedPills.includes(pill.label)
                  return (
                    <button
                      key={pill.label}
                      type="button"
                      onClick={() => togglePill(pill.label)}
                      title={pill.desc}
                      className={`rounded-xl px-2.5 py-1 text-xs font-medium transition-all ${
                        active
                          ? 'border border-sky-400 bg-sky-100 text-sky-900 font-bold shadow-sm'
                          : 'border border-sky-100/80 bg-white/80 text-slate-600 hover:border-sky-200 hover:bg-sky-50/70 hover:text-sky-800'
                      }`}
                    >
                      {pill.label}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Right Submit / Stop Button */}
            <div className="flex items-center gap-1.5 shrink-0 ml-auto">
              {isStreaming ? (
                <button
                  type="button"
                  onClick={onStop}
                  className="flex h-9 items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 text-xs sm:text-sm font-semibold text-rose-600 shadow-sm transition-colors hover:bg-rose-100"
                >
                  <span className="h-2 w-2 rounded-full bg-rose-500 animate-pulse" />
                  <span>หยุดตอบ</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!input.trim()}
                  onClick={handleSend}
                  className={`flex h-9 items-center justify-center gap-1.5 rounded-xl px-4 text-xs sm:text-sm font-semibold shadow-sm transition-all ${
                    input.trim()
                      ? 'bg-sky-500 hover:bg-sky-600 text-white shadow-[0_4px_16px_rgba(14,165,233,0.3)] hover:brightness-105 active:scale-95'
                      : 'cursor-not-allowed bg-slate-100 text-slate-500'
                  }`}
                >
                  <span>ส่งคำถาม</span>
                  <span className="text-sm">➔</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Popover Command Modal */}
      <ManagerFavoritePromptsPopover
        isOpen={isPopoverOpen}
        onClose={() => setIsPopoverOpen(false)}
        prompts={prompts}
        activeTicker={activeTicker}
        onActiveTickerChange={setActiveTicker}
        onTogglePin={handleTogglePin}
        onCreateCustom={handleCreateCustom}
        onUpdateCustom={handleUpdateCustom}
        onDeleteCustom={handleDeleteCustom}
        onSelectToEdit={handleFillInput}
        onSelectAndSend={(prompt, refs) => onSubmit(prompt, refs)}
      />
    </div>
  )
}
