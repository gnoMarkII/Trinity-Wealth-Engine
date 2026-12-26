import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../../../api/client'
import type { PvdNotebookLMExportStatusDTO } from '../../../api/types'
import { westernDayTime } from '../../../lib/dateFormat'
import {
  AlertTriangleIcon,
  BookOpenIcon,
  CheckSmallIcon,
  ChevronDownIcon,
  ExternalLinkIcon,
  RefreshIcon,
  SparklesIcon,
} from '../../ui/AppIcons'
import { NotebookLMDetailsPopover } from '../../notebooklm/NotebookLMDetailsPopover'
import { evaluateDocumentFamily, isSourceResultOk } from '../../notebooklm/sourceChecklist'

interface PvdNotebookLMExportProps {
  portfolioId: string
  disabled?: boolean
  onNotify?: (message: string, type: 'info' | 'success' | 'error') => void
}

const IN_PROGRESS_STATES = ['queued', 'preparing', 'uploading', 'verifying', 'running']
const COMPLETED_STATES = ['ready', 'ready_with_warnings', 'completed']
const FAILED_STATES = ['failed', 'partial', 'blocked']

const PVD_DOCUMENT_ITEMS = [
  { code: '00', matchPrefixes: ['00-research-guide'], label: 'คู่มือค้นคว้า & Prompt ตัวอย่าง' },
  { code: '01', matchPrefixes: ['01-allocation-plan'], label: 'สรุปแผนจัดสรร PVD (Quant vs AI & 6 โหมด)' },
  { code: '02', matchPrefixes: ['02-fund-menu-and-metrics'], label: 'รายละเอียดกองทุน CAGR / Vol / TER & ไส้ใน' },
  { code: '03', matchPrefixes: ['03-total-wealth-and-context'], label: 'Investor Axis, Total-Wealth & Macro' },
  { code: '04', matchPrefixes: ['04-structured-appendix'], label: 'ภาคผนวกข้อมูลเชิงโครงสร้าง (JSON)' },
] as const

export const PvdNotebookLMExport: React.FC<PvdNotebookLMExportProps> = ({
  portfolioId,
  disabled = false,
  onNotify,
}) => {
  const [exportData, setExportData] = useState<PvdNotebookLMExportStatusDTO | null>(null)
  const [loading, setLoading] = useState(false)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [showDetails, setShowDetails] = useState(false)
  const popoverRef = useRef<HTMLDivElement>(null)

  const pollTimerRef = useRef<number | null>(null)
  const isMountedRef = useRef(true)
  const activeTokenRef = useRef(0)
  const onNotifyRef = useRef(onNotify)
  onNotifyRef.current = onNotify

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current)
      pollTimerRef.current = null
    }
  }, [])

  const pollExport = useCallback(
    (exportId: string, token: number) => {
      stopPolling()
      pollTimerRef.current = window.setTimeout(async () => {
        if (!isMountedRef.current || activeTokenRef.current !== token) return
        try {
          const updated = await api.getPvdNotebookLMExport(exportId)
          if (!isMountedRef.current || activeTokenRef.current !== token) return
          setExportData(updated)
          if (IN_PROGRESS_STATES.includes(updated.state)) {
            pollExport(exportId, token)
          } else if (COMPLETED_STATES.includes(updated.state)) {
            onNotifyRef.current?.('ส่งข้อมูลจัดสรร PVD ไปยัง NotebookLM สำเร็จ พร้อมค้นคว้าแล้ว', 'success')
          } else if (FAILED_STATES.includes(updated.state)) {
            onNotifyRef.current?.(
              `การส่งข้อมูล PVD ไปยัง NotebookLM: ${updated.error || updated.state}`,
              'error',
            )
          }
        } catch (err) {
          if (!isMountedRef.current || activeTokenRef.current !== token) return
          console.error('Failed to poll PVD NotebookLM export:', err)
        }
      }, 2500)
    },
    [stopPolling],
  )

  useEffect(() => {
    isMountedRef.current = true
    const token = ++activeTokenRef.current

    const checkLatest = async () => {
      if (typeof api.getLatestPvdNotebookLMExport !== 'function') return
      setLoading(true)
      try {
        const latest = await api.getLatestPvdNotebookLMExport(portfolioId)
        if (!isMountedRef.current || activeTokenRef.current !== token) return
        setExportData(latest)
        if (latest && IN_PROGRESS_STATES.includes(latest.state)) {
          pollExport(latest.export_id, token)
        }
      } catch (err) {
        if (
          isMountedRef.current &&
          activeTokenRef.current === token &&
          err instanceof ApiError &&
          err.status === 404
        ) {
          setExportData(null)
        }
      } finally {
        if (isMountedRef.current && activeTokenRef.current === token) setLoading(false)
      }
    }

    void checkLatest()
    return () => {
      isMountedRef.current = false
      activeTokenRef.current += 1
      stopPolling()
    }
  }, [portfolioId, pollExport, stopPolling])

  const handleCloseDetails = useCallback(() => {
    setShowDetails(false)
  }, [])

  const handleExport = async () => {
    if (isSubmitting || disabled) return
    const token = activeTokenRef.current
    setIsSubmitting(true)
    try {
      const resp = await api.exportPvdToNotebookLM(portfolioId, { mode: 'all_retained' })
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      onNotifyRef.current?.('เริ่มเตรียมและส่งข้อมูลจัดสรร PVD ไปยัง NotebookLM', 'info')
      pollExport(resp.export_id, token)
      const current = await api.getPvdNotebookLMExport(resp.export_id)
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      setExportData(current)
    } catch (err) {
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      console.error('Failed to trigger PVD NotebookLM export:', err)
      onNotifyRef.current?.(
        err instanceof Error ? err.message : 'ไม่สามารถส่งข้อมูล PVD ไปยัง NotebookLM ได้',
        'error',
      )
    } finally {
      if (isMountedRef.current) setIsSubmitting(false)
    }
  }

  const isCompleted = Boolean(exportData && COMPLETED_STATES.includes(exportData.state))
  const isFailed = Boolean(exportData && FAILED_STATES.includes(exportData.state))
  const isBackendInProgress = Boolean(exportData && IN_PROGRESS_STATES.includes(exportData.state))
  const isInProgress = isBackendInProgress || isSubmitting
  const primaryNotebook = exportData?.notebooks && exportData.notebooks.length > 0 ? exportData.notebooks[0] : null
  const okSourcesCount = exportData?.source_results?.filter((s) => isSourceResultOk(s.status)).length ?? 0
  const totalSourcesCount = exportData?.source_results?.length || PVD_DOCUMENT_ITEMS.length

  return (
    <div className="relative inline-flex items-center gap-1.5" ref={popoverRef}>
      {/* Completed */}
      {isCompleted && primaryNotebook && !isInProgress && (
        <div className="flex items-center gap-1.5">
          <a
            href={primaryNotebook.url}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-blue-700 via-blue-600 to-sky-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-all hover:opacity-95 hover:shadow whitespace-nowrap"
            title="เปิดสมุดค้นคว้าแผน PVD บน Google NotebookLM ในแท็บใหม่"
          >
            <BookOpenIcon className="h-3.5 w-3.5 shrink-0" />
            <span>เปิด NotebookLM เพื่อค้นคว้า</span>
            <ExternalLinkIcon className="h-3 w-3 opacity-85 shrink-0" />
          </a>

          <button
            type="button"
            onClick={() => setShowDetails((v) => !v)}
            className="cursor-pointer flex items-center gap-1.5 rounded-xl border border-sky-200 bg-sky-50/75 px-2.5 py-1.5 text-xs font-medium text-sky-900 shadow-sm transition-all hover:bg-sky-100/80 whitespace-nowrap"
            title="ดูรายละเอียดชุดข้อมูล PVD ที่ส่งออกและตัวเลือกอัปเดต"
            aria-expanded={showDetails}
          >
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
            <span className="hidden sm:inline">
              {okSourcesCount}/{totalSourcesCount} แหล่ง
            </span>
            <ChevronDownIcon className={`h-3 w-3 text-sky-700 transition-transform ${showDetails ? 'rotate-180' : ''}`} />
          </button>
        </div>
      )}

      {/* In progress */}
      {isInProgress && (
        <div className="flex items-center gap-2 rounded-xl border border-sky-200 bg-sky-50/80 px-3 py-1.5 text-xs font-medium text-sky-900 animate-pulse shadow-sm">
          <RefreshIcon className="h-3.5 w-3.5 animate-spin text-sky-600 shrink-0" />
          <span>
            {isBackendInProgress
              ? `กำลังส่งออก PVD (${okSourcesCount}/${totalSourcesCount})...`
              : 'กำลังเตรียมส่งออก PVD...'}
          </span>
        </div>
      )}

      {/* Failed */}
      {isFailed && !isInProgress && (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowDetails((v) => !v)}
            className="cursor-pointer flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100/80 transition-colors"
            title={exportData?.error || 'การส่งออกขัดข้อง'}
          >
            <AlertTriangleIcon className="h-3.5 w-3.5 text-rose-600 shrink-0" />
            <span>ส่งออกไม่สำเร็จ</span>
          </button>
          <button
            type="button"
            onClick={() => void handleExport()}
            disabled={isSubmitting || disabled}
            className="cursor-pointer flex items-center gap-1 rounded-xl border border-rose-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-rose-700 shadow-sm hover:bg-rose-50 disabled:opacity-50"
            title="สร้างชุดข้อมูล PVD ล่าสุดและส่งขึ้น NotebookLM ใหม่"
          >
            <RefreshIcon className={`h-3.5 w-3.5 shrink-0 ${isSubmitting ? 'animate-spin' : ''}`} />
            <span>ลองใหม่</span>
          </button>
        </div>
      )}

      {/* Initial / Ready to trigger */}
      {(!exportData || (!isCompleted && !isFailed && !isInProgress)) && !loading && !isInProgress && (
        <button
          type="button"
          onClick={() => void handleExport()}
          disabled={isSubmitting || disabled}
          className="cursor-pointer flex items-center gap-1.5 rounded-xl border border-sky-200 bg-gradient-to-r from-white via-sky-50/60 to-blue-50/70 px-3 py-1.5 text-xs font-semibold text-sky-700 shadow-sm transition-all hover:border-sky-300 hover:bg-sky-50 hover:shadow disabled:opacity-50"
          title="รวบรวมแผนจัดสรร PVD (Quant, AI, 6 โหมด, กองทุนทั้งหมด, Total-Wealth) ส่งขึ้น Google NotebookLM"
        >
          <BookOpenIcon className="h-3.5 w-3.5 shrink-0" />
          <span>ส่งข้อมูล PVD ไป NotebookLM</span>
        </button>
      )}

      <NotebookLMDetailsPopover
        open={Boolean(showDetails && exportData)}
        anchorRef={popoverRef}
        onClose={handleCloseDetails}
      >
        {exportData && (
          <>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center gap-1.5">
                <SparklesIcon className="h-4 w-4 text-sky-600 shrink-0" />
                <span className="font-bold text-xs text-slate-900">PVD NotebookLM Research Bundle</span>
              </div>
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  isCompleted
                    ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                    : 'bg-rose-50 text-rose-700 border border-rose-200'
                }`}
              >
                {isCompleted ? 'พร้อมใช้งาน' : isFailed ? 'ล้มเหลว' : 'กำลังประมวลผล'}
              </span>
            </div>

            <div className="py-2.5 space-y-2 text-[11px] text-slate-600">
              <div className="flex justify-between items-center text-[11px] text-slate-500">
                <span>สร้างชุดข้อมูลเมื่อ:</span>
                <span className="font-mono text-slate-700">
                  {exportData.snapshot_at ? westernDayTime(exportData.snapshot_at) : 'N/A'}
                </span>
              </div>
              <div className="flex justify-between items-center text-[11px] text-slate-500">
                <span>Snapshot Hash:</span>
                <span className="font-mono text-slate-700" title={exportData.bundle_hash}>
                  {exportData.bundle_hash ? `${exportData.bundle_hash.slice(0, 14)}...` : 'N/A'}
                </span>
              </div>

              {exportData.warnings && exportData.warnings.length > 0 && (
                <div className="rounded-xl bg-amber-50/80 p-2 border border-amber-200/70 text-[11px] text-amber-900 space-y-1">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertTriangleIcon className="h-3.5 w-3.5 text-amber-600 shrink-0" />
                    <span>ข้อสังเกตความสมบูรณ์ของข้อมูล:</span>
                  </div>
                  <ul className="list-disc list-inside space-y-0.5 pl-1 text-[11px] text-amber-800">
                    {exportData.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              {exportData.error && (
                <div className="rounded-xl bg-rose-50/80 p-2 border border-rose-200 text-[11px] text-rose-800">
                  <span className="font-semibold block mb-0.5">ข้อผิดพลาด:</span>
                  <p className="text-[11px]">{exportData.error}</p>
                </div>
              )}

              <div className="mt-2 space-y-1 rounded-xl bg-slate-50/80 p-2.5 border border-slate-100">
                <span className="font-semibold text-slate-700 block mb-1">
                  เอกสารที่ส่งออก ({okSourcesCount}/{totalSourcesCount}):
                </span>
                <div className="grid grid-cols-1 gap-1 text-[11px]">
                  {PVD_DOCUMENT_ITEMS.map((doc) => {
                    const evaluation = evaluateDocumentFamily(
                      exportData.source_results,
                      doc.matchPrefixes,
                      isCompleted,
                    )
                    return (
                      <div key={doc.code} className="flex items-center gap-1.5 justify-between">
                        <div className="flex items-center gap-1.5 truncate">
                          {evaluation.isOk ? (
                            <CheckSmallIcon className="h-3 w-3 text-emerald-600 shrink-0" />
                          ) : (
                            <span className="inline-block w-1.5 h-1.5 rounded-full bg-rose-400 mx-0.5 shrink-0" />
                          )}
                          <span className="truncate" title={doc.label}>
                            {doc.code}: {doc.label}
                            {evaluation.partCount > 1 ? ` (${evaluation.partCount} ส่วน)` : ''}
                          </span>
                        </div>
                        {evaluation.failedStatus && (
                          <span className="text-[11px] text-rose-600 shrink-0">{evaluation.failedStatus}</span>
                        )}
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100 flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  setShowDetails(false)
                  void handleExport()
                }}
                disabled={isSubmitting || disabled}
                className="cursor-pointer inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-sky-700 hover:bg-sky-50 transition-colors disabled:opacity-50"
                title="สร้าง Snapshot แผน PVD ล่าสุดและอัปโหลดใหม่"
              >
                <RefreshIcon className="h-3 w-3 shrink-0" />
                <span>ส่งออกชุดข้อมูลใหม่</span>
              </button>

              {primaryNotebook?.url && (
                <a
                  href={primaryNotebook.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3 py-1 text-[11px] font-semibold text-white hover:opacity-90 transition-opacity"
                >
                  <span>เปิดในเบราว์เซอร์</span>
                  <ExternalLinkIcon className="h-3 w-3 shrink-0" />
                </a>
              )}
            </div>
          </>
        )}
      </NotebookLMDetailsPopover>
    </div>
  )
}
