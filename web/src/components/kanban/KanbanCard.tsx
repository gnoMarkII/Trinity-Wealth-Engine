import type { CSSProperties, KeyboardEvent } from 'react'
import type { KanbanCardDTO } from '../../api/types'
import { nodeDisplayName } from '../../lib/nodeDisplayNames'
import { FLOW_TAG } from '../../lib/flows'
import { CloseIcon, EditPenIcon, SparklesIcon } from '../ui/AppIcons'
import type { WorkspacePreview } from './types'

interface Props {
  card: KanbanCardDTO
  removing: boolean
  selected?: boolean
  highlighted?: boolean
  isDone?: boolean
  workspacePreview?: WorkspacePreview
  onDelete: () => void
  onClick: () => void
  editable?: boolean
  awaitingApproval?: boolean
  approvalActionDisabled?: boolean
  dispatchDisabled?: boolean
  onEdit?: () => void
  onDispatch?: () => void
  onApprove?: () => void
  onReject?: () => void
  onAskAi?: () => void
  onWatchLog?: () => void
  style?: CSSProperties
}

function formatElapsed(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))}s`
  return `${Math.round(seconds / 60)}m`
}

function handleCardKeyDown(e: KeyboardEvent<HTMLDivElement>, onClick: () => void) {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault()
    onClick()
  }
}

export default function KanbanCard({
  card,
  removing,
  selected,
  highlighted,
  isDone,
  workspacePreview,
  onDelete,
  onClick,
  editable,
  awaitingApproval,
  approvalActionDisabled,
  dispatchDisabled,
  onEdit,
  onDispatch,
  onApprove,
  onReject,
  onAskAi,
  onWatchLog,
  style,
}: Props) {
  const isAccentState = Boolean(selected || workspacePreview || highlighted)
  const cardBorderClass = highlighted
    ? 'border-2 border-sky-400 ring-2 ring-sky-300/40 bg-sky-50/40'
    : isAccentState
      ? 'border-2 border-flow-sky bg-white/95'
      : awaitingApproval
        ? 'border-amber-200/90 bg-gradient-to-b from-amber-50/40 to-white'
        : 'border-sky-100/90 bg-white/95'

  return (
    <div
      onClick={onClick}
      onKeyDown={(e) => handleCardKeyDown(e, onClick)}
      role="button"
      tabIndex={0}
      style={style}
      data-card-id={card.card_id}
      className={`group relative cursor-pointer rounded-xl border p-2.5 text-xs text-slate-800 shadow-[0_4px_16px_rgba(14,165,233,0.04)] transition-all duration-150 hover:-translate-y-0.5 hover:border-sky-300 hover:shadow-[0_8px_22px_rgba(14,165,233,0.11)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-flow-cyan ${cardBorderClass} ${
        removing ? 'animate-card-out' : 'animate-card-in'
      }`}
    >
      {editable && onEdit && (
        <button
          onClick={(e) => {
            e.stopPropagation()
            onEdit()
          }}
          onKeyDown={(e) => e.stopPropagation()}
          title="แก้ไขการ์ด"
          aria-label="แก้ไขการ์ด"
          className="absolute right-7 top-1 rounded p-1 text-slate-500 opacity-0 transition-opacity hover:bg-surface-strong hover:text-sky-800 focus:opacity-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-sky-500 group-hover:opacity-100"
        >
          <EditPenIcon className="h-3 w-3" />
        </button>
      )}
      <button
        onClick={(e) => {
          e.stopPropagation()
          onDelete()
        }}
        onKeyDown={(e) => e.stopPropagation()}
        title="ลบการ์ด"
        aria-label="ลบการ์ด"
        className="absolute right-1 top-1 rounded p-1 text-slate-500 opacity-0 transition-opacity hover:bg-surface-strong hover:text-red-600 focus:opacity-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-red-500 group-hover:opacity-100"
      >
        <CloseIcon className="h-3 w-3" />
      </button>
      <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 pr-5">
        <div className="flex flex-wrap items-center gap-1 min-w-0">
          {editable && onDispatch && card.flow !== 'notebooklm' && (
            <button
              onClick={(e) => {
                e.stopPropagation()
                onDispatch()
              }}
              onKeyDown={(e) => e.stopPropagation()}
              disabled={dispatchDisabled}
              title={dispatchDisabled ? 'กำลังส่งงานอื่นอยู่ — รอสักครู่' : 'ส่งงานให้ Swarm (Run Job)'}
              aria-label="ส่งงานให้ Swarm"
              className="group/play inline-flex items-center justify-center gap-1 rounded-md border border-emerald-300 bg-emerald-100/90 px-2 py-0.5 text-[11px] font-bold text-emerald-700 shadow-sm transition-all duration-150 hover:border-emerald-600 hover:bg-emerald-600 hover:text-white hover:shadow focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-emerald-500 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:border-emerald-300 disabled:hover:bg-emerald-100/90 disabled:hover:text-emerald-700"
            >
              <svg
                viewBox="0 0 24 24"
                fill="currentColor"
                className="h-3 w-3 text-emerald-600 transition-colors group-hover/play:text-white"
              >
                <path d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.347a1.125 1.125 0 0 1 0 1.972l-11.54 6.347a1.125 1.125 0 0 1-1.667-.986V5.653Z" />
              </svg>
              <span>Play</span>
            </button>
          )}
          {card.display_seq != null && (
            <span className="shrink-0 font-mono text-[11px] font-medium text-slate-500">#AG-{card.display_seq}</span>
          )}
          {onAskAi && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                onAskAi()
              }}
              onKeyDown={(e) => e.stopPropagation()}
              title="ส่งหัวข้อนี้เข้าแชทเพื่อปรึกษา AI Advisor"
              aria-label="ปรึกษา AI"
              className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-semibold shadow-sm transition-colors ${
                isDone
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:border-emerald-300 hover:bg-emerald-100'
                  : 'border-sky-200 bg-sky-50 text-sky-700 hover:border-sky-300 hover:bg-sky-100'
              }`}
            >
              <SparklesIcon className="h-3 w-3 shrink-0" />
              <span>{isDone ? 'คุยผลลัพธ์ต่อ' : 'แนบแชท'}</span>
            </button>
          )}
          {onWatchLog && card.job_id && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                onWatchLog()
              }}
              onKeyDown={(e) => e.stopPropagation()}
              title="เปิด Live Pipeline Log"
              aria-label="เปิด Live Pipeline Log"
              className="inline-flex items-center gap-0.5 rounded-md border border-slate-200/90 bg-white px-1.5 py-0.5 text-[11px] font-medium text-slate-600 transition-colors hover:border-sky-200 hover:bg-sky-50 hover:text-sky-800"
            >
              <span>Log</span>
            </button>
          )}
        </div>
        <span className="max-w-[100%] truncate rounded border border-sky-200/60 bg-sky-50 px-1.5 py-0.5 text-[11px] font-medium text-blue-700">
          {FLOW_TAG[card.flow] ?? `#${card.flow}`}
        </span>
      </div>
      <p className="text-sm font-semibold leading-snug text-slate-800 break-words">{card.title}</p>
      {awaitingApproval && (
        <div className="mt-2 space-y-1.5 rounded-lg border border-amber-200 bg-amber-50/85 p-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-amber-800">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500" />
            <span>รอยอมรับก่อนเริ่มรัน</span>
          </div>
          {(onApprove || onReject) && (
            <div className="flex items-center gap-1.5">
              {onApprove && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    onApprove()
                  }}
                  onKeyDown={(e) => e.stopPropagation()}
                  disabled={approvalActionDisabled}
                  className="flex-1 rounded-md border border-emerald-300 bg-emerald-600 px-2 py-1 text-[11px] font-bold text-white shadow-sm transition-colors hover:bg-emerald-700 disabled:opacity-40"
                >
                  ✅ ยอมรับและรัน
                </button>
              )}
              {onReject && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    onReject()
                  }}
                  onKeyDown={(e) => e.stopPropagation()}
                  disabled={approvalActionDisabled}
                  className="rounded-md border border-rose-200 bg-white px-2 py-1 text-[11px] font-semibold text-rose-700 transition-colors hover:bg-rose-50 disabled:opacity-40"
                >
                  ❌ ยกเลิก
                </button>
              )}
            </div>
          )}
        </div>
      )}
      {workspacePreview && (
        <div className="mt-2 flex items-center gap-1.5 rounded-md border border-edge bg-surface px-1.5 py-1 text-[11px] font-medium text-slate-700">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
          <span>
            {nodeDisplayName(workspacePreview.node)} • {workspacePreview.logCount} log lines •{' '}
            {formatElapsed(workspacePreview.elapsedSeconds)}
          </span>
        </div>
      )}
    </div>
  )
}
