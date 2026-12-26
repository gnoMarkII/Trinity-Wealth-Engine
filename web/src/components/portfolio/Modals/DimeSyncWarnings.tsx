import { api } from '../../../api/client'
import type { DimeBatchScanWarningEvent } from '../../../api/types'
import { westernDayTime } from '../../../lib/dateFormat'
import { AlertTriangleIcon, ChevronDownIcon } from '../../ui/AppIcons'
import type { SyncSource } from './syncSources'

interface Props {
  source: SyncSource
  warnings: DimeBatchScanWarningEvent[]
  password?: string
  onInspect: (warning: DimeBatchScanWarningEvent) => void
}

/** Confirmations the sync set aside because they need a person to check them. */
export default function DimeSyncWarnings({ source, warnings, password, onInspect }: Props) {
  if (warnings.length === 0) return null

  const download = async (w: DimeBatchScanWarningEvent) => {
    if (!w.message_id || !w.attachment_id) return
    try {
      const fetchPdf = source === 'wealthx' ? api.fetchWealthXPdfBlob : api.fetchDimePdfBlob
      const url = URL.createObjectURL(await fetchPdf(w.message_id, w.attachment_id, password, false))
      const link = document.createElement('a')
      link.href = url
      link.download = w.filename || 'confirmation.pdf'
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      URL.revokeObjectURL(url)
    } catch {
      // The viewer shows the reason when the document is opened
      onInspect(w)
    }
  }

  return (
    <details className="group rounded-xl bg-amber-50 text-xs text-amber-900">
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-xl px-3 py-2.5 font-semibold [&::-webkit-details-marker]:hidden">
        <AlertTriangleIcon className="h-4 w-4 shrink-0 text-amber-600" />
        <span className="flex-1">พักไว้ {warnings.length} ฉบับที่ต้องตรวจเอง</span>
        <ChevronDownIcon className="h-4 w-4 transition-transform group-open:rotate-180" />
      </summary>
      <ul className="divide-y divide-amber-200/70 px-3 pb-1">
        {warnings.map((w, idx) => (
          <li key={idx} className="space-y-1 py-2.5">
            <p className="break-words font-semibold text-slate-900">
              {w.filename || w.subject || 'ใบยืนยัน'}
              {w.received_at && <span className="ml-1.5 font-normal text-slate-500">{westernDayTime(w.received_at)}</span>}
            </p>
            <p className="break-words leading-relaxed">{w.reason}</p>
            {w.message_id && (w.attachment_id || w.can_preview) && (
              <div className="flex gap-4 font-semibold text-sky-700">
                <button type="button" onClick={() => onInspect(w)} className="py-1 hover:underline">
                  {source === 'scb' ? 'ดูอีเมล' : 'ดูเอกสาร'}
                </button>
                {w.attachment_id && (source === 'dime' || source === 'wealthx') && (
                  <button type="button" onClick={() => void download(w)} className="py-1 hover:underline">
                    ดาวน์โหลด
                  </button>
                )}
              </div>
            )}
          </li>
        ))}
      </ul>
    </details>
  )
}
