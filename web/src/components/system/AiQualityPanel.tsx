import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { HarnessTelemetryDTO } from '../../api/types'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'
import PercentCard from './PercentCard'

// The macro checks report codes (schemas/warning_registry.py); the stock checks already report Thai sentences.
const ISSUES: Record<string, string> = {
  COVERAGE_WARNING_INCOMPLETE: 'ให้มุมมองไม่ครบสินทรัพย์หลัก 5 กลุ่ม',
  MISSING_ASSET_BUCKET: 'ไม่ได้ระบุหมวดของสินทรัพย์',
  MISSING_OBSERVABLE_REFS: 'ไม่ได้อ้างอิงตัวเลขจริงที่ระบบให้ไป',
  SUPPORTING_DATA_MISMATCH: 'ตัวเลขที่อ้างไม่ตรงกับข้อมูลจริง',
  PT_MANDATORY_FIELD_MISSING: 'ไอเดียจับคู่ซื้อขายกรอกข้อมูลไม่ครบ',
  PT_EXECUTION_GUARDRAIL: 'ไอเดียจับคู่ซื้อขายมีรายละเอียดการลงมือไม่ครบ',
  GRACEFUL_DROP_PAIR_TRADES: 'ไอเดียจับคู่ซื้อขายไม่ผ่านเกณฑ์ ระบบจึงตัดออก',
  DEFENSIVE_LOW_SUPPORTING_DATA: 'มุมมองสินทรัพย์ไม่มีตัวเลขรองรับพอ',
  PT_DEFENSIVE_LOW: 'ไอเดียจับคู่ซื้อขายไม่มีตัวเลขรองรับพอ',
  RS_DEFENSIVE_LOW: 'ฉากทัศน์ความเสี่ยงขาดตัวเลขหรือเครื่องมือป้องกัน',
  GOLD_CONTRADICTION: 'แนะนำเพิ่มทองคำโดยมีเหตุผลรองรับไม่พอ',
  US_EQUITY_CONTRADICTION: 'แนะนำเพิ่มหุ้น ทั้งที่อ้างสัญญาณเศรษฐกิจที่ไม่ดี',
  REGIME_CONTRADICTION: 'สรุปว่าภาวะเศรษฐกิจเอื้อต่อการลงทุน ทั้งที่อ้างว่าเงินเฟ้อสูง',
  CONVICTION_CONTRADICTION: 'แนะนำเพิ่มทั้งหุ้นเติบโตและพันธบัตรโดยไม่อธิบายเหตุผล',
}

function FirstPass({ label, passed, checked }: { label: string; passed: number; checked: number }) {
  return (
    <PercentCard
      label={label}
      good={passed}
      total={checked}
      detail={`ผ่านตั้งแต่รอบแรก ${passed.toLocaleString('th-TH')} จาก ${checked.toLocaleString('th-TH')} ครั้ง`}
      empty="เดิมบันทึกเฉพาะครั้งที่พบปัญหา % จะขึ้นหลังตรวจงานครั้งถัดไป"
    />
  )
}

function Figure({ label, value, warn = false }: { label: string; value: number; warn?: boolean }) {
  return (
    <div className="px-4 py-3">
      <dt className="text-xs text-slate-700">{label}</dt>
      <dd className={`mt-0.5 text-xl font-bold tabular-nums ${warn ? 'text-amber-800' : 'text-slate-900'}`}>
        {value.toLocaleString('th-TH')} ครั้ง
      </dd>
    </div>
  )
}

export default function AiQualityPanel() {
  const [data, setData] = useState<HarnessTelemetryDTO | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let cancelled = false
    api.getHarnessTelemetry().then(
      (res) => {
        if (cancelled) return
        // The server answers zeros with an error when it cannot read its own record.
        if (res.error) setFailed(true)
        else setData(res)
      },
      () => {
        if (!cancelled) setFailed(true)
      },
    )
    return () => {
      cancelled = true
    }
  }, [])

  if (failed) {
    return (
      <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800">
        โหลดผลตรวจงาน AI ไม่สำเร็จ
      </p>
    )
  }
  if (!data) return <TopLoadingRibbon label="กำลังโหลดผลตรวจงาน AI..." />

  const total = data.total_events
  const passed = Math.round(data.resolved_rate * total)
  const issues = data.top_recurring_issues
  return (
    <div className="space-y-5">
      <p className="max-w-2xl text-sm text-slate-700">
        ก่อนนำบทวิเคราะห์หุ้นและมุมมองเศรษฐกิจไปใช้ ระบบตรวจงานที่ AI เขียน ปัญหาบางแบบส่งกลับให้ AI แก้ บางแบบใช้งานต่อโดยติดคำเตือนไว้ ตัวเลขนี้สะสมตั้งแต่เริ่มบันทึก
      </p>
      {total === 0 ? (
        <p className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm font-semibold text-slate-800">ยังไม่มีผลตรวจงาน AI</p>
      ) : (
        <>
          <div className="grid gap-3 sm:grid-cols-2">
            <FirstPass label="บทวิเคราะห์หุ้น" {...data.first_pass.equity} />
            <FirstPass label="มุมมองเศรษฐกิจ" {...data.first_pass.macro} />
          </div>
          <div className="rounded-2xl border border-edge bg-white">
            <dl className="grid divide-y divide-slate-100 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              <Figure label="ผลตรวจที่บันทึกไว้" value={total} />
              <Figure label="ผ่านเกณฑ์ให้ใช้ต่อ" value={passed} />
              <Figure label="ยังไม่ผ่านหลังให้แก้" value={total - passed} warn={total > passed} />
            </dl>
          </div>
          <section>
            <h2 className="mb-2 text-sm font-bold text-slate-900">ปัญหาที่พบ</h2>
            {issues.length === 0 ? (
              <p className="text-sm text-slate-700">ไม่พบปัญหาในผลตรวจที่บันทึกไว้</p>
            ) : (
              <ul className="divide-y divide-slate-100 rounded-2xl border border-edge bg-white">
                {issues.map(([issue, count]) => (
                  <li key={issue} className="flex items-baseline justify-between gap-4 px-4 py-3 text-sm text-slate-800">
                    <span className="min-w-0 break-words">{ISSUES[issue] ?? issue}</span>
                    <span className="shrink-0 tabular-nums text-slate-700">{count} ครั้ง</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      )}
    </div>
  )
}
