import type { TransactionItemDTO } from '../api/types'

const ACTION_NAMES: Record<string, string> = { VOID_BUY: 'ยกเลิกรายการซื้อ', VOID_SELL: 'ยกเลิกรายการขาย' }

export const actionName = (action: string): string => ACTION_NAMES[action] ?? action

/** The note without the line the system puts first when it cancels a trade. */
export const readableNote = (notes: string | null | undefined): string =>
  (notes ?? '').replace(/^\[VOID\] Reversal of \S+(?: \| )?/, '')

/** The trades another row cancels; they no longer count, though their own rows do not say so. */
export const cancelledTradeIds = (trades: TransactionItemDTO[]): Set<string> =>
  new Set(trades.filter((t) => t.action.startsWith('VOID_') && t.related_transaction_id).map((t) => t.related_transaction_id!))
