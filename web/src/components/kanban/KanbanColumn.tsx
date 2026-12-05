import type { KanbanCardDTO } from '../../api/types'
import KanbanCard from './KanbanCard'
import type { ColumnDef, WorkspacePreview } from './types'

const STATUS_DOT: Record<string, string> = {
  backlog: 'bg-slate-400',
  approval: 'bg-amber-500',
  executing: 'bg-sky-500 animate-pulse',
  done: 'bg-emerald-500',
}

const STAGGER_STEP_MS = 30
const STAGGER_CAP_MS = 240

interface Props {
  column: ColumnDef
  cards: KanbanCardDTO[]
  isBacklogColumn: boolean
  isApprovalColumn?: boolean
  removingIds: Set<string>
  selectedCardId?: string | null
  highlightedJobId?: string | null
  workspacePreviewFor: (card: KanbanCardDTO) => WorkspacePreview | undefined
  staggerCards?: boolean
  dispatchDisabled?: boolean
  approvalActionDisabled?: boolean
  onDeleteCard: (cardId: string) => void
  onCardClick: (card: KanbanCardDTO) => void
  onEditCard?: (card: KanbanCardDTO) => void
  onDispatchCard?: (card: KanbanCardDTO) => void
  onApproveCard?: (card: KanbanCardDTO) => void
  onRejectCard?: (card: KanbanCardDTO) => void
  onAskAiCard?: (card: KanbanCardDTO) => void
  onWatchLogCard?: (card: KanbanCardDTO) => void
}

export default function KanbanColumn({
  column,
  cards,
  isBacklogColumn,
  isApprovalColumn,
  removingIds,
  selectedCardId,
  highlightedJobId,
  workspacePreviewFor,
  staggerCards,
  dispatchDisabled,
  approvalActionDisabled,
  onDeleteCard,
  onCardClick,
  onEditCard,
  onDispatchCard,
  onApproveCard,
  onRejectCard,
  onAskAiCard,
  onWatchLogCard,
}: Props) {
  return (
    <div className="flex h-full flex-col rounded-2xl border border-sky-100/90 bg-white/75 p-2.5 shadow-[0_8px_28px_rgba(14,165,233,0.05)] backdrop-blur-md transition-colors duration-150">
      <h3 className="mb-2.5 flex shrink-0 items-center justify-between gap-1.5 px-1 text-xs font-bold text-sky-950">
        <span className="flex items-center gap-1.5 truncate">
          <span className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT[column.key] ?? 'bg-slate-400'}`} />
          <span className="truncate">{column.label}</span>
        </span>
        <span className={`rounded-full px-1.5 py-0.5 font-mono text-[11px] font-bold ${
          column.key === 'approval' && cards.length > 0
            ? 'bg-amber-100 text-amber-800'
            : 'bg-sky-50 text-slate-600'
        }`}>
          {cards.length}
        </span>
      </h3>
      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto px-0.5 pb-2 pt-1 custom-scrollbar">
        {cards.map((c, i) => (
          <KanbanCard
            key={c.card_id}
            card={c}
            removing={removingIds.has(c.card_id)}
            selected={c.card_id === selectedCardId}
            highlighted={Boolean(highlightedJobId && c.job_id === highlightedJobId)}
            isDone={column.key === 'done'}
            workspacePreview={workspacePreviewFor(c)}
            onDelete={() => onDeleteCard(c.card_id)}
            onClick={() => onCardClick(c)}
            editable={isBacklogColumn}
            awaitingApproval={Boolean(isApprovalColumn)}
            approvalActionDisabled={approvalActionDisabled}
            dispatchDisabled={dispatchDisabled}
            onEdit={onEditCard ? () => onEditCard(c) : undefined}
            onDispatch={onDispatchCard ? () => onDispatchCard(c) : undefined}
            onApprove={isApprovalColumn && onApproveCard ? () => onApproveCard(c) : undefined}
            onReject={isApprovalColumn && onRejectCard ? () => onRejectCard(c) : undefined}
            onAskAi={onAskAiCard ? () => onAskAiCard(c) : undefined}
            onWatchLog={onWatchLogCard ? () => onWatchLogCard(c) : undefined}
            style={staggerCards ? { animationDelay: `${Math.min(i * STAGGER_STEP_MS, STAGGER_CAP_MS)}ms` } : undefined}
          />
        ))}
      </div>
    </div>
  )
}
