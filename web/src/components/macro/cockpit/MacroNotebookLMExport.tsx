import React, { useEffect, useState, useCallback, useRef } from 'react'
import { api, ApiError } from '../../../api/client'
import type { MacroNotebookLMExportStatusDTO } from '../../../api/types'
import {
  AlertTriangleIcon,
  BookOpenIcon,
  CheckSmallIcon,
  ChevronDownIcon,
  ExternalLinkIcon,
  RefreshIcon,
  SparklesIcon,
} from '../../ui/AppIcons'
import { evaluateDocumentFamily, isSourceResultOk } from '../../notebooklm/sourceChecklist'
import { NotebookLMDetailsPopover } from '../../notebooklm/NotebookLMDetailsPopover'

interface MacroNotebookLMExportProps {
  onNotify?: (message: string, type: 'info' | 'success' | 'error') => void
}

const IN_PROGRESS_STATES = ['queued', 'preparing', 'uploading', 'verifying', 'running']
const COMPLETED_STATES = ['ready', 'ready_with_warnings', 'completed']
const FAILED_STATES = ['failed', 'partial', 'blocked']

const MACRO_DOCUMENT_ITEMS = [
  { code: '00', matchPrefixes: ['00-research-guide'], label: 'คู่มือแนวทางการค้นคว้า & Prompt ตัวอย่าง' },
  { code: '01', matchPrefixes: ['01-current-macro-report'], label: 'รายงานภาพรวมเศรษฐกิจ Macro ปัจจุบัน' },
  { code: '02', matchPrefixes: ['reports-history'], label: 'ประวัติรายงานเศรษฐกิจย้อนหลัง' },
  { code: '03', matchPrefixes: ['observables-us'], label: 'ตลาดสหรัฐฯ & สภาพคล่องทางการเงิน' },
  { code: '04', matchPrefixes: ['observables-th'], label: 'ข้อมูลเศรษฐกิจ & หนี้สาธารณะไทย' },
  { code: '05', matchPrefixes: ['observables-global'], label: 'ตัวชี้วัดตลาดโลก & สินค้าโภคภัณฑ์' },
  { code: '06', matchPrefixes: ['sector-rotation'], label: 'การหมุนเวียนกลุ่มอุตสาหกรรม (Sector Rotation)' },
  { code: '07', matchPrefixes: ['news-and-references'], label: 'ข่าวกรองและแหล่งอ้างอิง (Curated News)' },
  { code: '08', matchPrefixes: ['structured-appendix'], label: 'ภาคผนวกข้อมูลเชิงโครงสร้าง (Structured JSON)' },
] as const

export const MacroNotebookLMExport: React.FC<MacroNotebookLMExportProps> = ({ onNotify }) => {
  const [exportData, setExportData] = useState<MacroNotebookLMExportStatusDTO | null>(null)
  const [loading, setLoading] = useState(false)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [showDetails, setShowDetails] = useState(false)
  const popoverRef = useRef<HTMLDivElement>(null)

  // Polling ref and unmount / stale-token guards to prevent concurrent poll loops and unmount leaks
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

  const pollExport = useCallback((exportId: string, token: number) => {
    stopPolling()
    pollTimerRef.current = window.setTimeout(async () => {
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      try {
        const updated = await api.getMacroNotebookLMExport(exportId)
        if (!isMountedRef.current || activeTokenRef.current !== token) return
        setExportData(updated)
        if (IN_PROGRESS_STATES.includes(updated.state)) {
          pollExport(exportId, token)
        } else if (COMPLETED_STATES.includes(updated.state)) {
          onNotifyRef.current?.('ส่งข้อมูล Macro ไปยัง NotebookLM สำเร็จ พร้อมค้นคว้าแล้ว', 'success')
        } else if (FAILED_STATES.includes(updated.state)) {
          onNotifyRef.current?.(`การส่งข้อมูล Macro ไปยัง NotebookLM: ${updated.error || updated.state}`, 'error')
        }
      } catch (err) {
        if (!isMountedRef.current || activeTokenRef.current !== token) return
        console.error('Failed to poll macro export:', err)
      }
    }, 2500)
  }, [stopPolling])

  // Fetch latest export on mount
  useEffect(() => {
    isMountedRef.current = true
    const token = ++activeTokenRef.current
    const checkLatest = async () => {
      setLoading(true)
      try {
        const latest = await api.getLatestMacroNotebookLMExport()
        if (!isMountedRef.current || activeTokenRef.current !== token) return
        setExportData(latest)
        if (latest && IN_PROGRESS_STATES.includes(latest.state)) {
          pollExport(latest.export_id, token)
        }
      } catch (err) {
        // 404 or null is normal if no export has been made yet
        if (isMountedRef.current && activeTokenRef.current === token && err instanceof ApiError && err.status === 404) {
          setExportData(null)
        }
      } finally {
        if (isMountedRef.current && activeTokenRef.current === token) setLoading(false)
      }
    }

    checkLatest()
    return () => {
      isMountedRef.current = false
      activeTokenRef.current += 1
      stopPolling()
    }
  }, [pollExport, stopPolling])

  const handleCloseDetails = useCallback(() => {
    setShowDetails(false)
  }, [])

  const handleExport = async () => {
    if (isSubmitting) return
    const token = activeTokenRef.current
    setIsSubmitting(true)
    try {
      const resp = await api.exportMacroToNotebookLM({ mode: 'all_retained' })
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      onNotifyRef.current?.('เริ่มกระบวนการจัดเตรียมและอัปโหลดข้อมูล Macro ไปยัง NotebookLM', 'info')
      pollExport(resp.export_id, token)
      // Instant optimistic fetch
      const current = await api.getMacroNotebookLMExport(resp.export_id)
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      setExportData(current)
    } catch (err) {
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      console.error('Failed to trigger macro export:', err)
      onNotifyRef.current?.(
        err instanceof ApiError ? err.message : 'ไม่สามารถส่งข้อมูลไปยัง NotebookLM ได้',
        'error'
      )
    } finally {
      if (isMountedRef.current) setIsSubmitting(false)
    }
  }

  const handleRetry = async () => {
    if (!exportData || isSubmitting) return
    const token = activeTokenRef.current
    setIsSubmitting(true)
    try {
      const resp = await api.retryMacroNotebookLMExport(exportData.export_id)
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      onNotifyRef.current?.('สั่งลองส่งข้อมูล Macro ใหม่อีกครั้งแล้ว', 'info')
      pollExport(resp.export_id, token)
      const current = await api.getMacroNotebookLMExport(resp.export_id)
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      setExportData(current)
    } catch (err) {
      if (!isMountedRef.current || activeTokenRef.current !== token) return
      console.error('Failed to retry macro export:', err)
      onNotifyRef.current?.(
        err instanceof ApiError ? err.message : 'ไม่สามารถลองส่งข้อมูลใหม่ได้',
        'error'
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
  const totalSourcesCount = exportData?.source_results?.length || MACRO_DOCUMENT_ITEMS.length

  return (
    <div className="relative inline-flex items-center gap-2" ref={popoverRef}>
      {/* 1. If completed (and not currently re-exporting), show "เปิด NotebookLM" link + status badge */}
      {isCompleted && primaryNotebook && !isInProgress && (
        <div className="flex items-center gap-1.5">
          <a
            href={primaryNotebook.url}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-blue-700 via-blue-600 to-sky-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-all hover:opacity-95 hover:shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 whitespace-nowrap"
            title="เปิดสมุดค้นคว้าบน Google NotebookLM ในแท็บใหม่"
          >
            <BookOpenIcon className="h-3.5 w-3.5 shrink-0" />
            <span>เปิด NotebookLM เพื่อค้นคว้า</span>
            <ExternalLinkIcon className="h-3 w-3 opacity-85 shrink-0" />
          </a>

          {/* Details Dropdown trigger */}
          <button
            type="button"
            onClick={() => setShowDetails(!showDetails)}
            className="flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50/75 px-2.5 py-1.5 text-xs font-medium text-sky-900 shadow-sm transition-all hover:bg-sky-100/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 whitespace-nowrap"
            title="ดูรายละเอียดชุดข้อมูลที่ส่งออกและตัวเลือกอัปเดต"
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

      {/* 2. If in progress, show spinner and progress */}
      {isInProgress && (
        <div className="flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50/80 px-3 py-1.5 text-xs font-medium text-sky-900 animate-pulse shadow-sm">
          <RefreshIcon className="h-3.5 w-3.5 animate-spin text-section-accent shrink-0" />
          <span>
            {isBackendInProgress
              ? `กำลังส่งออก Macro (${okSourcesCount}/${totalSourcesCount})...`
              : 'กำลังเตรียมส่งออก Macro...'}
          </span>
        </div>
      )}

      {/* 3. If failed, show error badge with retry button */}
      {isFailed && !isInProgress && (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowDetails(!showDetails)}
            className="flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100/80 transition-colors"
            title={exportData?.error || 'การส่งออกขัดข้อง'}
          >
            <AlertTriangleIcon className="h-3.5 w-3.5 text-rose-600 shrink-0" />
            <span>ส่งออกไม่สำเร็จ</span>
          </button>
          <button
            type="button"
            onClick={handleRetry}
            disabled={isSubmitting}
            className="flex items-center gap-1 rounded-lg border border-rose-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-rose-700 shadow-sm hover:bg-rose-50 disabled:opacity-50"
            title="ลองส่งข้อมูลใหม่อีกครั้ง"
          >
            <RefreshIcon className={`h-3.5 w-3.5 shrink-0 ${isSubmitting ? 'animate-spin' : ''}`} />
            <span>ลองใหม่</span>
          </button>
        </div>
      )}

      {/* 4. If no export data exists yet, or initial state, show initial export button */}
      {(!exportData || (!isCompleted && !isFailed && !isInProgress)) && !loading && !isInProgress && (
        <button
          type="button"
          onClick={handleExport}
          disabled={isSubmitting}
          className="flex items-center gap-1.5 rounded-lg border border-sky-200 bg-gradient-to-r from-white via-sky-50/60 to-blue-50/70 px-3 py-1.5 text-xs font-semibold text-section-accent shadow-sm transition-all hover:border-sky-300 hover:bg-sky-50 hover:shadow disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          title="รวบรวมข้อมูล Macro ทั้งหมดส่งไปยัง Google NotebookLM เพื่อค้นคว้า (ไม่สร้างพอดแคสต์ ไม่เรียก Discord)"
        >
          <BookOpenIcon className="h-3.5 w-3.5 shrink-0" />
          <span>ส่งข้อมูล Macro ไป NotebookLM</span>
        </button>
      )}

      {/* Popover Disclosure: Source Coverage & Re-export (Portaled above all backdrop-blur stacking contexts) */}
      <NotebookLMDetailsPopover
        open={Boolean(showDetails && exportData)}
        anchorRef={popoverRef}
        onClose={handleCloseDetails}
      >
        {exportData && (
          <>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div className="flex items-center gap-1.5">
                <SparklesIcon className="h-4 w-4 text-section-accent shrink-0" />
                <span className="font-bold text-xs text-slate-900">
                  NotebookLM Research Bundle
                </span>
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
                <span>รายงานประเมินเมื่อ:</span>
                <span className="font-mono text-slate-700">
                  {exportData.snapshot_at
                    ? new Date(exportData.snapshot_at).toLocaleString('th-TH')
                    : 'N/A'}
                </span>
              </div>
              <div className="flex justify-between items-center text-[11px] text-slate-500">
                <span>Snapshot Hash:</span>
                <span className="font-mono text-slate-700" title={exportData.bundle_hash}>
                  {exportData.bundle_hash ? `${exportData.bundle_hash.slice(0, 14)}...` : 'N/A'}
                </span>
              </div>

              {/* Warnings list if any */}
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

              {/* Error explanation if failed */}
              {exportData.error && (
                <div className="rounded-xl bg-rose-50/80 p-2 border border-rose-200 text-[11px] text-rose-800">
                  <span className="font-semibold block mb-0.5">ข้อผิดพลาด:</span>
                  <p className="text-[11px]">{exportData.error}</p>
                </div>
              )}

              {/* Sources Checklist */}
              <div className="mt-2 space-y-1 rounded-xl bg-slate-50/80 p-2.5 border border-slate-100">
                <span className="font-semibold text-slate-700 block mb-1">
                  เอกสารที่ส่งออก ({okSourcesCount}/{totalSourcesCount}):
                </span>
                <div className="grid grid-cols-1 gap-1 text-[11px]">
                  {MACRO_DOCUMENT_ITEMS.map((doc) => {
                    const evaluation = evaluateDocumentFamily(
                      exportData.source_results,
                      doc.matchPrefixes,
                      isCompleted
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
                          <span className="text-[11px] text-rose-600 shrink-0">
                            {evaluation.failedStatus}
                          </span>
                        )}
                      </div>
                    )
                  })}
                </div>
              </div>

              <div className="text-[11px] text-slate-500 italic pt-1">
                * Research Companion สำหรับค้นคว้าเท่านั้น — ไม่มีการสร้าง Podcast, Discord หรือเขียนทับ conviction
              </div>
            </div>

            {/* Action Row inside popover */}
            <div className="pt-2 border-t border-slate-100 flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  setShowDetails(false)
                  handleExport()
                }}
                disabled={isSubmitting}
                className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-section-accent hover:bg-sky-50 transition-colors disabled:opacity-50"
                title="สร้าง Snapshot ใหม่และส่งออกอีกครั้ง"
              >
                <RefreshIcon className="h-3 w-3 shrink-0" />
                <span>ส่งออกชุดข้อมูลใหม่</span>
              </button>

              {primaryNotebook?.url && (
                <a
                  href={primaryNotebook.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-lg bg-section-accent px-3 py-1 text-[11px] font-semibold text-white hover:opacity-90 transition-opacity"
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
