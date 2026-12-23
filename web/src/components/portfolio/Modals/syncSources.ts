import { api } from '../../../api/client'
import type {
  DimeBatchScanCompleteEvent,
  DimeBatchScanProgressEvent,
  DimeBatchScanWarningEvent,
  DimeEmailMetadataDTO,
  DimeScanResponseDTO,
  DimeStagedItemDTO,
} from '../../../api/types'

export type SyncSource = 'dime' | 'wealthx' | 'scb' | 'arr_gold'

interface SyncOptions {
  portfolioId: string
  password?: string
  forceRescan: boolean
}

/** What the four sync streams report; not every broker sends every field. */
export type SyncWarning = Partial<DimeBatchScanWarningEvent> & { message?: string; type?: string }
export type SyncComplete = Partial<DimeBatchScanCompleteEvent> & {
  imported?: number
  already_in_portfolio_count?: number
}
export interface SyncCallbacks {
  onProgress: (data: Partial<DimeBatchScanProgressEvent>) => void
  onWarning: (data: SyncWarning) => void
  onComplete: (data: SyncComplete) => void
  onError: (err: unknown) => void
}

interface SourceConfig {
  id: SyncSource
  name: string
  detail: string
  /** Its confirmations are PDF files, possibly locked with a password */
  hasPdf: boolean
  canRescan: boolean
  searchHint: string
  noEmails: string
  searchEmails: (query?: string) => Promise<DimeEmailMetadataDTO[]>
  scanEmail: (email: DimeEmailMetadataDTO, options: SyncOptions) => Promise<DimeScanResponseDTO>
  scanFile?: (file: File, password?: string) => Promise<DimeScanResponseDTO>
  syncAll: (options: SyncOptions, callbacks: SyncCallbacks) => Promise<void>
  commit: (scanId: string, portfolioId: string, itemIds: string[]) => ReturnType<typeof api.commitDimeTrades>
}

const staged = (res: { scan_id: string; item_count: number; items: unknown[] }): DimeScanResponseDTO => ({
  scan_id: res.scan_id,
  item_count: res.item_count,
  items: res.items as DimeStagedItemDTO[],
})

export const SYNC_SOURCES: SourceConfig[] = [
  {
    id: 'dime',
    name: 'Dime!',
    detail: 'หุ้น US และกองทุน',
    hasPdf: true,
    canRescan: true,
    searchHint: 'ชื่อหุ้นหรือหัวข้ออีเมล',
    noEmails: 'ไม่พบอีเมล Trade Confirmation จาก Dime ในกล่องข้อความ',
    searchEmails: async (query) => (await api.getDimeEmails(query, 15)).emails || [],
    scanEmail: async (em, o) => staged(await api.scanDimeEmail(em.message_id, em.attachment_id, o.password)),
    scanFile: (file, password) => api.scanDimeUpload(file, password),
    syncAll: (o, callbacks) =>
      api.streamBatchDimeSync(
        { password: o.password, force_rescan: o.forceRescan, portfolio_id: o.portfolioId },
        callbacks
      ),
    commit: (scanId, portfolioId, itemIds) => api.commitDimeTrades(scanId, portfolioId, itemIds),
  },
  {
    id: 'wealthx',
    name: 'WealthX',
    detail: 'กองทุนไทย',
    hasPdf: true,
    canRescan: true,
    searchHint: 'ชื่อกองทุนหรือหัวข้ออีเมล',
    noEmails: 'ไม่พบอีเมลใบยืนยันการซื้อขายจาก WealthX (noreply@wealthx.co) ในกล่องข้อความ',
    searchEmails: async (query) => (await api.getWealthXEmails(query, 15)).emails || [],
    scanEmail: async (em, o) => staged(await api.scanWealthXEmail(em.message_id, em.attachment_id, o.password)),
    scanFile: (file, password) => api.scanWealthXUpload(file, password),
    syncAll: (o, callbacks) =>
      api.streamBatchWealthXSync(
        { password: o.password, force_rescan: o.forceRescan, portfolio_id: o.portfolioId },
        callbacks
      ),
    commit: (scanId, portfolioId, itemIds) => api.commitWealthXTrades(scanId, portfolioId, itemIds),
  },
  {
    id: 'scb',
    name: 'SCB',
    detail: 'กองทุนไทย',
    hasPdf: false,
    canRescan: false,
    searchHint: 'ชื่อกองทุนหรือหัวข้ออีเมล',
    noEmails: 'ไม่พบอีเมลยืนยันการทำรายการซื้อกองทุนจาก SCBAM (fundclick.scbam@scb.co.th) ในกล่องข้อความ',
    searchEmails: async (query) => (await api.getScbEmails(query, 15)).emails || [],
    scanEmail: async (em, o) => staged(await api.scanScbEmail(em.message_id, o.portfolioId)),
    syncAll: (o, callbacks) => api.streamBatchScbSync({ portfolio_id: o.portfolioId }, callbacks),
    commit: (scanId, portfolioId, itemIds) => api.commitScbTrades(scanId, portfolioId, itemIds),
  },
  {
    id: 'arr_gold',
    name: 'ARR Gold',
    detail: 'ทองคำ',
    hasPdf: false,
    canRescan: true,
    searchHint: 'ซื้อทองคำ ขายทองคำ หรือเลขอ้างอิง',
    noEmails: 'ไม่พบอีเมลยืนยันการซื้อขายทองคำจาก ARR (noreply@arrgoldtrading.com) ในกล่องข้อความ',
    searchEmails: async (query) =>
      ((await api.getArrGoldEmails(query, 20)).emails || []).map((em) => ({
        ...em,
        attachment_id: em.attachment_id ?? '',
        filename: em.filename ?? '',
      })),
    scanEmail: async (em) => staged(await api.scanArrGoldEmail(em.message_id, em.attachment_id || undefined, em.subject)),
    syncAll: (o, callbacks) =>
      api.streamBatchArrGoldSync({ portfolio_id: o.portfolioId, force_rescan: o.forceRescan }, callbacks),
    commit: (scanId, portfolioId, itemIds) => api.commitArrGoldTrades(scanId, portfolioId, itemIds),
  },
]
