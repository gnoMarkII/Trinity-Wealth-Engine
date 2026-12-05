import React, { useEffect, useState } from 'react'
import { api } from '../../../api/client'
import type { ThaiHardDataRecordDTO, ThaiHardDataSnapshotDTO } from '../../../api/types'
import { useFocusTrap } from '../../../hooks/useFocusTrap'
import { getErrorMessage } from '../../../utils/errorUtils'
import { CloseIcon } from '../../ui/AppIcons'

export interface ThaiHardDataUpdateModalProps {
  isOpen: boolean
  onClose: () => void
  records: ThaiHardDataRecordDTO[]
  initialSeriesId?: string
  onSaved: (snapshot: ThaiHardDataSnapshotDTO) => void
}

const SERIES_OPTIONS: {
  id: string
  label: string
  periodPlaceholder: string
  authority: string
}[] = [
  {
    id: 'TH_REAL_GDP',
    label: 'Real GDP ไทย (% YoY — สศช. ประกาศรายไตรมาส)',
    periodPlaceholder: 'เช่น 2026-Q3',
    authority: 'สำนักงานสภาพัฒนาการเศรษฐกิจและสังคมแห่งชาติ (สศช. / NESDC)',
  },
  {
    id: 'TH_CORE_CPI_YOY',
    label: 'เงินเฟ้อพื้นฐาน Core CPI ไทย (% YoY — ก.พาณิชย์)',
    periodPlaceholder: 'เช่น 2026-10',
    authority: 'สำนักงานนโยบายและยุทธศาสตร์การค้า กระทรวงพาณิชย์ (สนค. / MOC)',
  },
  {
    id: 'TH_CPI_YOY',
    label: 'เงินเฟ้อทั่วไป Headline CPI ไทย (% YoY)',
    periodPlaceholder: 'เช่น 2026-10',
    authority: 'สำนักงานนโยบายและยุทธศาสตร์การค้า กระทรวงพาณิชย์ (สนค. / MOC)',
  },
  {
    id: 'TH_MPI_YOY',
    label: 'ดัชนีผลผลิตอุตสาหกรรม MPI ไทย (% YoY — สศอ.)',
    periodPlaceholder: 'เช่น 2026-10',
    authority: 'สำนักงานเศรษฐกิจอุตสาหกรรม (สศอ. / OIE)',
  },
]

export const ThaiHardDataUpdateModal: React.FC<ThaiHardDataUpdateModalProps> = ({
  isOpen,
  onClose,
  records,
  initialSeriesId = 'TH_REAL_GDP',
  onSaved,
}) => {
  const [seriesId, setSeriesId] = useState(initialSeriesId)
  const [inputMode, setInputMode] = useState<'form' | 'csv'>('form')
  const [valueInput, setValueInput] = useState('')
  const [prevInput, setPrevInput] = useState('')
  const [periodInput, setPeriodInput] = useState('')
  const [csvText, setCsvText] = useState('')
  const [saving, setSaving] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const dialogRef = useFocusTrap<HTMLDivElement>(isOpen, onClose)

  useEffect(() => {
    if (isOpen) {
      setSeriesId(initialSeriesId)
      setErrorMsg(null)
    }
  }, [isOpen, initialSeriesId])

  if (!isOpen) return null

  const activeMeta = SERIES_OPTIONS.find((s) => s.id === seriesId) ?? {
    id: 'TH_REAL_GDP',
    label: 'Real GDP ไทย (% YoY — สศช. ประกาศรายไตรมาส)',
    periodPlaceholder: 'เช่น 2026-Q3',
    authority: 'สำนักงานสภาพัฒนาการเศรษฐกิจและสังคมแห่งชาติ (สศช. / NESDC)',
  }
  const currentRecord = records.find((r) => r.series_id === seriesId)

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    setErrorMsg(null)
    setSaving(true)

    try {
      let snapshot: ThaiHardDataSnapshotDTO
      if (inputMode === 'csv') {
        if (!csvText.trim()) {
          setErrorMsg('กรุณาวางข้อมูล CSV ทางการก่อนบันทึก')
          setSaving(false)
          return
        }
        snapshot = await api.recordThaiHardData({
          series_id: seriesId,
          csv_text: csvText,
          source_authority: activeMeta.authority,
        })
      } else {
        const parsedVal = Number(valueInput.trim())
        if (!valueInput.trim() || !Number.isFinite(parsedVal)) {
          setErrorMsg('กรุณากรอกค่าตัวเลขที่ถูกต้อง (เช่น 2.4)')
          setSaving(false)
          return
        }
        if (!periodInput.trim()) {
          setErrorMsg(`กรุณาระบุงวดข้อมูล (${activeMeta.periodPlaceholder})`)
          setSaving(false)
          return
        }
        const parsedPrev =
          prevInput.trim() !== '' && Number.isFinite(Number(prevInput.trim()))
            ? Number(prevInput.trim())
            : undefined

        snapshot = await api.recordThaiHardData({
          series_id: seriesId,
          value: parsedVal,
          prev: parsedPrev ?? null,
          period: periodInput.trim(),
          source_authority: activeMeta.authority,
        })
      }

      onSaved(snapshot)
      setValueInput('')
      setPrevInput('')
      setPeriodInput('')
      setCsvText('')
      onClose()
    } catch (err) {
      setErrorMsg(getErrorMessage(err, 'ไม่สามารถบันทึกตัวเลขประกาศทางการได้'))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="thai-hard-data-modal-title"
    >
      <div
        className="fixed inset-0 bg-slate-900/40 backdrop-blur-sm"
        onClick={onClose}
        aria-hidden="true"
      />

      <div
        ref={dialogRef}
        className="relative z-10 w-full max-w-lg rounded-2xl border border-sky-200 bg-white p-5 shadow-2xl space-y-4"
      >
        <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h3 id="thai-hard-data-modal-title" className="text-sm sm:text-base font-bold text-slate-900">
              อัปเดตตัวเลขเศรษฐกิจไทยจากประกาศทางการ
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              บันทึกตัวเลขจริงจาก สศช. / กระทรวงพาณิชย์ แบบ Atomic (เพื่อปลดล็อกการประเมินสภาวะเศรษฐกิจไทยโดยไม่ใช้ค่าจำลอง)
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="ปิดหน้าต่าง"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
          >
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
          <div>
            <label htmlFor="th-series-select" className="block font-semibold text-slate-700 mb-1">
              เลือกตัวชี้วัดที่ต้องการอัปเดต
            </label>
            <select
              id="th-series-select"
              value={seriesId}
              onChange={(e) => setSeriesId(e.target.value)}
              className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
            >
              {SERIES_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            {currentRecord?.value != null && (
              <p className="mt-1 text-[11px] text-slate-500">
                ค่าปัจจุบันในระบบ: <strong className="font-mono text-slate-700">{currentRecord.value}%</strong>{' '}
                (งวด {currentRecord.period || currentRecord.observed_at || '—'})
              </p>
            )}
          </div>

          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            <button
              type="button"
              onClick={() => setInputMode('form')}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                inputMode === 'form' ? 'bg-white text-sky-800 shadow-sm' : 'text-slate-600'
              }`}
            >
              กรอกตัวเลขประกาศ (เร็ว 10 วิ)
            </button>
            <button
              type="button"
              onClick={() => setInputMode('csv')}
              className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                inputMode === 'csv' ? 'bg-white text-sky-800 shadow-sm' : 'text-slate-600'
              }`}
            >
              วาง CSV ทางการ (รองรับ พ.ศ.)
            </button>
          </div>

          {inputMode === 'form' ? (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label htmlFor="th-value-input" className="block font-semibold text-slate-700 mb-1">
                  ค่าล่าสุด (%) *
                </label>
                <input
                  id="th-value-input"
                  type="number"
                  step="0.01"
                  value={valueInput}
                  onChange={(e) => setValueInput(e.target.value)}
                  placeholder="เช่น 2.4"
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
                />
              </div>

              <div>
                <label htmlFor="th-prev-input" className="block font-semibold text-slate-700 mb-1">
                  งวดก่อนหน้า (ถ้ามี)
                </label>
                <input
                  id="th-prev-input"
                  type="number"
                  step="0.01"
                  value={prevInput}
                  onChange={(e) => setPrevInput(e.target.value)}
                  placeholder="เช่น 2.3"
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
                />
              </div>

              <div>
                <label htmlFor="th-period-input" className="block font-semibold text-slate-700 mb-1">
                  งวดข้อมูล *
                </label>
                <input
                  id="th-period-input"
                  type="text"
                  value={periodInput}
                  onChange={(e) => setPeriodInput(e.target.value)}
                  placeholder={activeMeta.periodPlaceholder}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
                />
              </div>
            </div>
          ) : (
            <div>
              <label htmlFor="th-csv-input" className="block font-semibold text-slate-700 mb-1">
                วางข้อความ CSV (ต้องมีคอลัมน์ period และ value)
              </label>
              <textarea
                id="th-csv-input"
                rows={4}
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                placeholder={'period,value,prev\n2026-Q3,2.4,2.3'}
                className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-100"
              />
            </div>
          )}

          <div className="rounded-lg bg-sky-50/70 border border-sky-100 p-2.5 text-[11px] text-slate-600">
            <strong>แหล่งอ้างอิง:</strong> {activeMeta.authority}
          </div>

          {errorMsg && (
            <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-800">
              {errorMsg}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              ยกเลิก
            </button>
            <button
              type="submit"
              disabled={saving}
              className="rounded-xl bg-section-accent px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-blue-900 disabled:opacity-50"
            >
              {saving ? 'กำลังบันทึก...' : 'บันทึกตัวเลขทางการ'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
