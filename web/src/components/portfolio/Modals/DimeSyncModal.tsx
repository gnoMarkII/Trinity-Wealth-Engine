import { useRef, useState } from 'react'
import Modal from '../../ui/Modal'
import DimePdfViewerModal from './DimePdfViewerModal'
import DimeSyncReview from './DimeSyncReview'
import DimeSyncWarnings from './DimeSyncWarnings'
import { SYNC_SOURCES, type SyncSource } from './syncSources'
import { api } from '../../../api/client'
import { AlertTriangleIcon, CheckCircleIcon, ChevronDownIcon, CloseIcon } from '../../ui/AppIcons'
import type {
  ActualPortfolioStateDTO,
  DimeBatchScanProgressEvent,
  DimeBatchScanWarningEvent,
  DimeEmailMetadataDTO,
  DimeScanResponseDTO,
} from '../../../api/types'
import { westernDayTime } from '../../../lib/dateFormat'
import { getErrorMessage } from '../../../utils/errorUtils'

interface Props {
  portfolioId: string
  onClose: () => void
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

const PRIMARY_BUTTON =
  'rounded-xl bg-flow-blue font-bold text-white transition-colors hover:bg-sky-600 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-flow-cyan disabled:cursor-not-allowed disabled:opacity-50'
const SECONDARY_BUTTON =
  'rounded-xl border border-slate-200 bg-white font-semibold text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50'
const TEXT_INPUT =
  'min-w-0 flex-1 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 focus:border-flow-blue focus:outline-none focus:ring-2 focus:ring-flow-blue/20'

export default function DimeSyncModal({ portfolioId, onClose, onSuccess }: Props) {
  const [sourceId, setSourceId] = useState<SyncSource>('dime')
  const source = SYNC_SOURCES.find((s) => s.id === sourceId)!

  const [optionsOpen, setOptionsOpen] = useState(false)
  const [password, setPassword] = useState('')
  const [forceRescan, setForceRescan] = useState(false)
  const [emailQuery, setEmailQuery] = useState('')
  const [emails, setEmails] = useState<DimeEmailMetadataDTO[]>([])

  // What is running now; one at a time, because the result belongs to the chosen broker
  const [busy, setBusy] = useState<'sync' | 'search' | 'scan' | 'commit' | null>(null)
  const [scanningEmail, setScanningEmail] = useState<DimeEmailMetadataDTO | null>(null)
  const [progress, setProgress] = useState<Partial<DimeBatchScanProgressEvent> | null>(null)

  const [stagedResult, setStagedResult] = useState<DimeScanResponseDTO | null>(null)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [warnings, setWarnings] = useState<DimeBatchScanWarningEvent[]>([])
  const [inspecting, setInspecting] = useState<DimeBatchScanWarningEvent | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const options = { portfolioId, password: password.trim() || undefined, forceRescan }

  const clearResults = () => {
    setStagedResult(null)
    setWarnings([])
    setError(null)
    setMessage(null)
    setProgress(null)
  }

  const showStaged = (res: DimeScanResponseDTO) => {
    setStagedResult(res)
    setSelectedIds(res.items.map((it) => it.item_id))
  }

  const showError = (err: unknown, fallback: string) => {
    const text = getErrorMessage(err, fallback)
    setError(text)
    // The password field is among the options; bring it up when that is what is missing
    if (source.hasPdf && /รหัสผ่าน|password/i.test(text)) setOptionsOpen(true)
  }

  const handleSourceChange = (id: SyncSource) => {
    if (id === sourceId) return
    setSourceId(id)
    setEmails([])
    setEmailQuery('')
    setPassword('')
    setForceRescan(false)
    clearResults()
  }

  const handleSyncAll = async () => {
    clearResults()
    setBusy('sync')
    setProgress({})
    try {
      await source.syncAll(options, {
        onProgress: setProgress,
        onWarning: (data) =>
          setWarnings((prev) => [
            ...prev,
            { ...data, reason: data.reason ?? data.message ?? data.type ?? 'คำเตือนระหว่างดึงข้อมูล' },
          ]),
        onComplete: (data) => {
          const items = data.items ?? []
          const known = (data.skipped_synced_count || 0) + (data.already_in_portfolio_count || 0)
          if (data.warnings && data.warnings.length > 0) setWarnings(data.warnings)
          if (items.length > 0) {
            showStaged({ scan_id: data.scan_id || '', item_count: items.length, items })
          }
          if (data.imported) {
            setMessage(`นำเข้าแล้ว ${data.imported} รายการ`)
            api.getActualPortfolioState(false, false, portfolioId).then(onSuccess).catch(() => {})
          } else if (items.length > 0) {
            if (known > 0) setMessage(`ข้าม ${known} รายการที่มีในพอร์ตแล้ว`)
          } else if (known > 0) {
            setMessage(`ไม่มีรายการใหม่ มีในพอร์ตแล้วทั้ง ${known} รายการ`)
          } else {
            setMessage(data.message || 'ไม่พบรายการใหม่')
          }
        },
        onError: (err) => showError(err, 'เกิดข้อผิดพลาดขณะดึงข้อมูล'),
      })
    } catch (err: unknown) {
      showError(err, 'ไม่สามารถเริ่มดึงข้อมูลได้')
    } finally {
      setBusy(null)
    }
  }

  const handleSearch = async () => {
    clearResults()
    setBusy('search')
    try {
      const found = await source.searchEmails(emailQuery.trim() || undefined)
      setEmails(found)
      if (found.length === 0) setError(source.noEmails)
    } catch (err: unknown) {
      showError(err, 'ไม่สามารถค้นหาอีเมลได้ กรุณาตรวจสอบการตั้งค่า Gmail IMAP')
    } finally {
      setBusy(null)
    }
  }

  const scan = async (run: () => Promise<DimeScanResponseDTO>, failure: string) => {
    clearResults()
    setBusy('scan')
    try {
      const res = await run()
      if (res.items.length > 0) showStaged(res)
      else setMessage('ไม่พบรายการซื้อขายในเอกสารนี้')
    } catch (err: unknown) {
      showError(err, failure)
    } finally {
      setBusy(null)
      setScanningEmail(null)
    }
  }

  const handleScanEmail = (email: DimeEmailMetadataDTO) => {
    setScanningEmail(email)
    return scan(() => source.scanEmail(email, options), 'ไม่สามารถอ่านรายการจากอีเมลนี้ได้')
  }

  const handleCommit = async () => {
    if (!stagedResult) return
    setBusy('commit')
    setError(null)
    try {
      const res = await source.commit(stagedResult.scan_id, portfolioId, selectedIds)
      setMessage(`บันทึกแล้ว ${res.imported_count} รายการ`)
      // Stays busy until it closes, so the same trades cannot be saved twice
      setTimeout(() => {
        onSuccess(res.state)
        onClose()
      }, 1200)
    } catch (err: unknown) {
      showError(err, 'บันทึกรายการลงพอร์ตไม่สำเร็จ')
      setBusy(null)
    }
  }

  return (
    <Modal
      titleId="transaction-sync-title"
      onClose={onClose}
      panelClassName="flex max-h-[calc(100dvh-2rem)] max-w-lg flex-col overflow-hidden rounded-2xl bg-white text-slate-800 shadow-2xl shadow-sky-900/10"
    >
      <div className="flex shrink-0 items-center gap-2 px-5 py-4">
        {stagedResult && (
          <button
            type="button"
            onClick={clearResults}
            disabled={busy !== null}
            aria-label="กลับ"
            className="-ml-1.5 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-700"
          >
            <ChevronDownIcon className="h-4 w-4 rotate-90" />
          </button>
        )}
        <h3 id="transaction-sync-title" className="flex-1 text-base font-bold text-slate-900">
          {stagedResult ? `พบ ${stagedResult.items.length} รายการจาก ${source.name}` : 'ดึงรายการซื้อขายจาก Gmail'}
        </h3>
        <button
          type="button"
          onClick={onClose}
          aria-label="ปิด"
          className="-mr-1.5 rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-700"
        >
          <CloseIcon className="h-4 w-4" />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 pb-5">
        {error && (
          <div role="alert" className="flex items-start gap-2 rounded-xl bg-rose-50 px-3 py-2.5 text-xs text-rose-800">
            <AlertTriangleIcon className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <p className="min-w-0 break-words">{error}</p>
          </div>
        )}
        {message && (
          <div role="status" className="flex items-start gap-2 rounded-xl bg-emerald-50 px-3 py-2.5 text-xs text-emerald-800">
            <CheckCircleIcon className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            <p className="min-w-0 break-words">{message}</p>
          </div>
        )}
        {busy !== 'sync' && (
          <DimeSyncWarnings
            source={sourceId}
            warnings={warnings}
            password={options.password}
            onInspect={setInspecting}
          />
        )}

        {stagedResult ? (
          <DimeSyncReview items={stagedResult.items} selectedIds={selectedIds} onChangeSelected={setSelectedIds} />
        ) : (
          <>
            <div role="group" aria-label="โบรกเกอร์" className="grid grid-cols-2 gap-2">
              {SYNC_SOURCES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={s.id === sourceId}
                  disabled={busy !== null}
                  onClick={() => handleSourceChange(s.id)}
                  className={`rounded-xl border px-3.5 py-2.5 text-left transition-colors disabled:cursor-not-allowed ${
                    s.id === sourceId
                      ? 'border-flow-blue bg-sky-50 ring-1 ring-flow-blue'
                      : 'border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-50'
                  }`}
                >
                  <span className="block text-sm font-bold text-slate-900">{s.name}</span>
                  <span className="block text-xs text-slate-500">{s.detail}</span>
                </button>
              ))}
            </div>

            {busy === 'sync' ? (
              <div className="space-y-2 py-1">
                <div className="flex justify-between gap-3 text-xs font-semibold text-slate-700">
                  <span>
                    {progress?.total ? `กำลังอ่านฉบับที่ ${progress.current} จาก ${progress.total}` : 'กำลังเชื่อมต่อ Gmail...'}
                  </span>
                  <span className="shrink-0">พบ {progress?.items_found ?? 0} รายการ</span>
                </div>
                <div
                  role="progressbar"
                  aria-label="ความคืบหน้าการดึงข้อมูล"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progress?.percent ?? 0}
                  className="h-2 overflow-hidden rounded-full bg-slate-100"
                >
                  <div
                    className="h-full rounded-full bg-flow-blue transition-all duration-300"
                    style={{ width: `${Math.max(progress?.percent ?? 0, 5)}%` }}
                  />
                </div>
              </div>
            ) : (
              <div>
                <button
                  type="button"
                  onClick={handleSyncAll}
                  disabled={busy !== null}
                  className={`w-full px-4 py-3 text-sm ${PRIMARY_BUTTON}`}
                >
                  ดึงรายการใหม่จาก {source.name}
                </button>
                <p className="mt-2 text-center text-xs text-slate-500">ตรวจรายการได้ก่อนบันทึก</p>
              </div>
            )}

            <div className="border-t border-slate-100 pt-3">
              <button
                type="button"
                aria-expanded={optionsOpen}
                onClick={() => setOptionsOpen(!optionsOpen)}
                className="flex w-full items-center justify-between py-1 text-xs font-semibold text-slate-600 hover:text-slate-900"
              >
                ตัวเลือกเพิ่มเติม
                <ChevronDownIcon className={`h-4 w-4 transition-transform ${optionsOpen ? 'rotate-180' : ''}`} />
              </button>

              {optionsOpen && (
                <fieldset disabled={busy !== null} className="mt-3 min-w-0 space-y-4 text-xs">
                  {source.canRescan && (
                    <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                      <input
                        type="checkbox"
                        checked={forceRescan}
                        onChange={(e) => setForceRescan(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 text-flow-blue"
                      />
                      สแกนอีเมลเก่าซ้ำทั้งหมด
                    </label>
                  )}

                  {source.hasPdf && (
                    <div>
                      <label htmlFor="sync-pdf-password" className="mb-1.5 block text-slate-700">
                        รหัสเปิดไฟล์ PDF
                      </label>
                      <div className="flex">
                        <input
                          id="sync-pdf-password"
                          type="password"
                          autoComplete="off"
                          value={password}
                          onChange={(e) => setPassword(e.target.value)}
                          placeholder="เว้นว่างเพื่อใช้รหัสที่ตั้งไว้"
                          className={TEXT_INPUT}
                        />
                      </div>
                    </div>
                  )}

                  <form
                    onSubmit={(e) => {
                      e.preventDefault()
                      void handleSearch()
                    }}
                  >
                    <label htmlFor="sync-email-query" className="mb-1.5 block text-slate-700">
                      เลือกอีเมลทีละฉบับ
                    </label>
                    <div className="flex gap-2">
                      <input
                        id="sync-email-query"
                        type="text"
                        value={emailQuery}
                        onChange={(e) => setEmailQuery(e.target.value)}
                        placeholder={source.searchHint}
                        className={TEXT_INPUT}
                      />
                      <button type="submit" className={`shrink-0 px-4 py-2 ${SECONDARY_BUTTON}`}>
                        {busy === 'search' ? 'กำลังค้นหา...' : 'ค้นหา'}
                      </button>
                    </div>
                    {emails.length > 0 && (
                      <ul className="mt-2 divide-y divide-slate-100">
                        {emails.map((em, idx) => (
                          <li key={`${em.message_id}-${em.attachment_id}-${idx}`} className="flex items-center gap-3 py-2.5">
                            <div className="min-w-0 flex-1">
                              <p className="truncate font-semibold text-slate-900" title={em.subject}>{em.subject}</p>
                              <p className="truncate text-slate-500">
                                {westernDayTime(em.received_at)}
                                {em.filename && ` · ${em.filename}`}
                              </p>
                            </div>
                            <button
                              type="button"
                              onClick={() => void handleScanEmail(em)}
                              className={`shrink-0 px-3 py-1.5 ${SECONDARY_BUTTON}`}
                            >
                              {scanningEmail === em ? 'กำลังอ่าน...' : 'เปิดรายการ'}
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </form>

                  {source.scanFile && (
                    <div className="flex items-center justify-between gap-3">
                      <span className="text-slate-700">ใช้ไฟล์ PDF จากเครื่อง</span>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept="application/pdf"
                        aria-label="ไฟล์ PDF"
                        className="hidden"
                        onChange={(e) => {
                          const file = e.target.files?.[0]
                          e.target.value = ''
                          if (file) void scan(() => source.scanFile!(file, options.password), 'ไม่สามารถอ่านไฟล์ PDF ได้')
                        }}
                      />
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className={`shrink-0 px-4 py-2 ${SECONDARY_BUTTON}`}
                      >
                        {busy === 'scan' && !scanningEmail ? 'กำลังอ่าน...' : 'เลือกไฟล์'}
                      </button>
                    </div>
                  )}
                </fieldset>
              )}
            </div>
          </>
        )}
      </div>

      {stagedResult && (
        <div className="flex shrink-0 justify-end gap-2 border-t border-slate-100 px-5 py-3 text-sm">
          <button type="button" onClick={onClose} disabled={busy !== null} className={`px-4 py-2 ${SECONDARY_BUTTON}`}>
            ยกเลิก
          </button>
          <button
            type="button"
            onClick={handleCommit}
            disabled={busy !== null || selectedIds.length === 0}
            className={`px-5 py-2 ${PRIMARY_BUTTON}`}
          >
            {busy === 'commit' ? 'กำลังบันทึก...' : `บันทึก ${selectedIds.length} รายการ`}
          </button>
        </div>
      )}

      {inspecting && (
        <DimePdfViewerModal
          warning={inspecting}
          password={options.password}
          source={sourceId}
          onClose={() => setInspecting(null)}
        />
      )}
    </Modal>
  )
}
