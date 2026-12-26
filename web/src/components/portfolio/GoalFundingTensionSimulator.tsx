import { useState } from 'react'
import { api } from '../../api/client'
import type { GoalAdjustmentLeversDTO, GoalSimulationDTO } from '../../api/types'
import { localDateKey } from '../../lib/dateFormat'
import { monthName } from '../../lib/yearlyReport'
import { useDebouncedRequest } from '../../hooks/useDebouncedRequest'
import { monthsFromDays } from '../../lib/goalMonths'
import { formatTHB } from '../../utils/formatters'

export interface GoalFundingTensionSimulatorProps {
  goalName: string
  targetAmountThb: number
  currentAmountThb: number
  monthlySavingsThb: number
  deadlineDaysLeft: number
  requiredReturnPct?: number | null
  tensionLevel?: string | null
  adjustmentLevers: GoalAdjustmentLeversDTO
  expectedAnnualReturn?: number
  defaultExpanded?: boolean
}

interface Plan {
  savings: number
  months: number
  returnPct: number
  target: number
}

// Limits of the simulate endpoint.
const MAX_MONTHS = 600
const MAX_RETURN_PCT = 60

const baht = (value: number) => `฿${Math.round(value).toLocaleString('en-US')}`
const roundUp = (value: number, step: number) => Math.ceil(value / step) * step

function formatMonths(months: number): string {
  if (months < 12) return `${months} เดือน`
  const rest = months % 12
  return rest === 0 ? `${months / 12} ปี` : `${Math.floor(months / 12)} ปี ${rest} เดือน`
}

function monthFromNow(months: number): string {
  const today = new Date()
  const then = localDateKey(new Date(today.getFullYear(), today.getMonth() + months, 1))
  return `${monthName(then)} ${then.slice(0, 4)}`
}

interface SliderProps {
  label: string
  value: number
  text: string
  before: string | null
  min: number
  max: number
  step: number
  onChange: (value: number) => void
}

function PlanSlider({ label, value, text, before, min, max, step, onChange }: SliderProps) {
  return (
    <label className="block rounded-xl border border-edge/70 bg-white p-3">
      <span className="flex items-baseline justify-between gap-2 text-xs">
        <span className="font-semibold text-slate-700">{label}</span>
        <span className="font-mono text-sm font-bold tabular-nums text-slate-900">{text}</span>
      </span>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={text}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="mt-2 h-6 w-full cursor-pointer accent-sky-600"
      />
      {before && <span className="block text-[11px] text-slate-500">แผนเดิม {before}</span>}
    </label>
  )
}

function outcome(result: GoalSimulationDTO, months: number): { tone: string; title: string } {
  const reach = result.months_to_reach ?? 0
  switch (result.status) {
    case 'already_reached':
      return { tone: 'text-emerald-800', title: 'เงินที่มีตอนนี้ถึงเป้าแล้ว' }
    case 'on_time':
      return {
        tone: 'text-emerald-800',
        title: `ถึงเป้าราว ${monthFromNow(reach)}${reach < months ? ` เร็วกว่าเวลาที่ตั้งไว้ ${formatMonths(months - reach)}` : ' ทันเวลาที่ตั้งไว้'}`,
      }
    case 'late':
      return { tone: 'text-amber-900', title: `ถึงเป้าราว ${monthFromNow(reach)} ช้ากว่าเวลาที่ตั้งไว้ ${formatMonths(reach - months)}` }
    default:
      return { tone: 'text-rose-800', title: 'แผนนี้ไปไม่ถึงเป้า เพราะไม่มีเงินออมหรือผลตอบแทนมาเพิ่มเงิน' }
  }
}

export default function GoalFundingTensionSimulator({
  goalName,
  targetAmountThb,
  currentAmountThb,
  monthlySavingsThb,
  deadlineDaysLeft,
  requiredReturnPct,
  tensionLevel,
  adjustmentLevers: levers,
  expectedAnnualReturn = 7.0,
  defaultExpanded = false,
}: GoalFundingTensionSimulatorProps) {
  const [isExpanded, setIsExpanded] = useState(defaultExpanded)
  const [changes, setChanges] = useState<Partial<Plan>>({})

  const isCritical = tensionLevel === 'CRITICAL_TENSION'
  const isTense = isCritical || tensionLevel === 'MODERATE_TENSION'
  const original: Plan = {
    savings: monthlySavingsThb,
    months: Math.min(MAX_MONTHS, monthsFromDays(deadlineDaysLeft)),
    returnPct: expectedAnnualReturn,
    target: targetAmountThb,
  }
  const plan: Plan = { ...original, ...changes }
  const isChanged = (Object.keys(original) as Array<keyof Plan>).some((k) => plan[k] !== original[k])

  const { result, pending, failed } = useDebouncedRequest(isExpanded ? JSON.stringify([currentAmountThb, plan]) : null, () =>
    api.simulateGoal({
      current_amount: currentAmountThb,
      target_amount: plan.target,
      monthly_savings: plan.savings,
      months: plan.months,
      annual_return_pct: plan.returnPct,
    }),
  )

  const reqPct = requiredReturnPct ?? null
  const presets: Array<{ key: string; title: string; detail: string; change: Partial<Plan> }> = [
    {
      key: 'save_more',
      title: 'ออมเพิ่ม',
      detail: `เป็น ${baht(levers.total_monthly_savings_needed_thb)}/ด.`,
      change: { savings: levers.total_monthly_savings_needed_thb },
    },
    {
      key: 'extend_timeline',
      title: 'ยืดเวลา',
      detail: `เป็น ${formatMonths(levers.total_months_needed)}`,
      change: { months: levers.total_months_needed },
    },
    {
      key: 'downsize_target',
      title: 'ลดเป้า',
      detail: `เหลือ ${baht(levers.downsized_target_thb)}`,
      change: { target: levers.downsized_target_thb },
    },
    {
      key: 'accept_risk',
      title: 'รับเสี่ยงเพิ่ม',
      detail: `ต้องได้ ${reqPct?.toFixed(1)}% ต่อปี`,
      change: { returnPct: reqPct ?? expectedAnnualReturn },
    },
  ].filter(
    ({ key, change }) =>
      (key !== 'save_more' || levers.save_more_monthly_thb > 0) &&
      (key !== 'extend_timeline' || (levers.extend_timeline_months > 0 && levers.total_months_needed <= MAX_MONTHS)) &&
      (key !== 'downsize_target' || (levers.downsized_target_thb > 0 && levers.downsized_target_thb < targetAmountThb)) &&
      (key !== 'accept_risk' || (reqPct !== null && reqPct > expectedAnnualReturn && (change.returnPct ?? 0) <= MAX_RETURN_PCT)),
  )

  const targetStep = targetAmountThb >= 1_000_000 ? 10_000 : 1_000
  const set = (change: Partial<Plan>) => setChanges((now) => ({ ...now, ...change }))
  // Savings are rounded to a satang, which can leave a baht or so missing in a plan that is on time.
  const isShort = result?.status === 'late' || result?.status === 'never'
  const summary = result && outcome(result, plan.months)

  return (
    <div
      data-testid="goal-funding-tension-simulator"
      className={`overflow-hidden rounded-2xl border shadow-sm ${
        isCritical ? 'border-rose-200 bg-rose-50/50' : isTense ? 'border-amber-200 bg-amber-50/50' : 'border-sky-200 bg-sky-50/50'
      }`}
    >
      <button
        type="button"
        onClick={() => setIsExpanded(!isExpanded)}
        aria-expanded={isExpanded}
        className="flex w-full cursor-pointer items-center justify-between gap-3 p-3 text-left hover:bg-black/[0.02] sm:p-3.5"
      >
        <span className="min-w-0">
          <span className="block text-xs font-bold text-slate-900 sm:text-sm">
            {isCritical ? 'เป้านี้ต้องการผลตอบแทนสูงมาก' : isTense ? 'เป้านี้ต้องพึ่งผลตอบแทนค่อนข้างสูง' : 'ลองปรับแผนของเป้านี้'}
          </span>
          <span className="mt-0.5 block text-[11px] text-slate-600">
            {isTense && reqPct !== null
              ? `ต้องได้ ${reqPct.toFixed(1)}% ต่อปี เทียบกับสมมติฐาน ${expectedAnnualReturn.toFixed(1)}%`
              : 'ดูว่าออมหรือใช้เวลาต่างไปแล้วเป็นอย่างไร'}
          </span>
        </span>
        <span className="shrink-0 rounded-full border border-slate-300 bg-white px-3 py-1 text-[11px] font-bold text-slate-700">
          {isExpanded ? 'ซ่อน' : 'ลองปรับแผน'}
        </span>
      </button>

      {isExpanded && (
        <div className="space-y-3 border-t border-edge/60 p-3 sm:p-4" role="group" aria-label={`ลองปรับแผน ${goalName}`}>
          {presets.length > 0 && (
            <div>
              <p className="text-[11px] font-semibold text-slate-600">ปรับเพียงอย่างเดียวให้ถึงเป้า</p>
              <div className="mt-1.5 grid grid-cols-2 gap-2">
                {presets.map(({ key, title, detail, change }) => {
                  const wanted = { ...original, ...change }
                  const active = (Object.keys(original) as Array<keyof Plan>).every((k) => plan[k] === wanted[k])
                  return (
                    <button
                      key={key}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setChanges(change)}
                      className={`cursor-pointer rounded-xl border px-3 py-2 text-left transition-colors ${
                        active ? 'border-sky-500 bg-sky-50 ring-1 ring-sky-500' : 'border-edge bg-white hover:border-sky-300 hover:bg-sky-50/50'
                      }`}
                    >
                      <span className="block text-xs font-bold text-slate-900">{title}</span>
                      <span className="block text-[11px] tabular-nums text-slate-600">{detail}</span>
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          <div className="grid gap-2">
            <PlanSlider
              label="เงินออมต่อเดือน"
              value={plan.savings}
              text={baht(plan.savings)}
              before={plan.savings === original.savings ? null : baht(original.savings)}
              min={0}
              max={roundUp(Math.max(levers.total_monthly_savings_needed_thb * 1.5, original.savings * 2, 10_000), 1_000)}
              step={500}
              onChange={(savings) => set({ savings })}
            />
            <PlanSlider
              label="ระยะเวลา"
              value={plan.months}
              text={formatMonths(plan.months)}
              before={plan.months === original.months ? null : formatMonths(original.months)}
              min={1}
              max={Math.min(MAX_MONTHS, Math.max(original.months * 2, levers.total_months_needed + 24, 60))}
              step={1}
              onChange={(months) => set({ months })}
            />
            <PlanSlider
              label="ผลตอบแทนต่อปี"
              value={plan.returnPct}
              text={`${plan.returnPct.toFixed(1)}%`}
              before={plan.returnPct === original.returnPct ? null : `${original.returnPct.toFixed(1)}%`}
              min={0}
              max={Math.min(MAX_RETURN_PCT, Math.max(15, Math.ceil(reqPct ?? 0)))}
              step={0.5}
              onChange={(returnPct) => set({ returnPct })}
            />
            <PlanSlider
              label="เงินเป้าหมาย"
              value={plan.target}
              text={baht(plan.target)}
              before={plan.target === original.target ? null : baht(original.target)}
              min={targetStep}
              max={roundUp(original.target * 2, targetStep)}
              step={targetStep}
              onChange={(target) => set({ target })}
            />
          </div>

          <div className="rounded-xl border border-edge bg-white p-3.5" aria-live="polite" aria-busy={pending}>
            {failed && <p className="text-xs font-semibold text-rose-700">คำนวณไม่สำเร็จ ลองขยับแถบอีกครั้ง</p>}
            {!result && !failed && <p className="text-xs text-slate-500">กำลังคำนวณ...</p>}
            {result && summary && (
              <div className={`transition-opacity ${pending ? 'opacity-50' : ''}`}>
                <p className={`text-sm font-bold ${summary.tone}`}>{summary.title}</p>
                <div className="mt-2.5 h-2.5 overflow-hidden rounded-full bg-slate-100" aria-hidden="true">
                  <div
                    className={`h-full rounded-full transition-[width] duration-300 ${isShort ? 'bg-amber-500' : 'bg-emerald-500'}`}
                    style={{ width: `${Math.min(100, (result.projected_amount_thb / plan.target) * 100)}%` }}
                  />
                </div>
                <dl className="mt-2.5 grid gap-y-1.5 text-xs">
                  <div className="flex justify-between gap-3">
                    <dt className="text-slate-600">เงินเมื่อครบเวลา</dt>
                    <dd className="font-mono font-bold tabular-nums text-slate-900">{formatTHB(result.projected_amount_thb)}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-slate-600">ขาดจากเป้า</dt>
                    <dd className="font-mono font-bold tabular-nums text-slate-900">{formatTHB(isShort ? result.shortfall_thb : 0)}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-slate-600">เงินที่ออมเพิ่มทั้งหมด</dt>
                    <dd className="font-mono tabular-nums text-slate-900">{formatTHB(result.total_saved_thb)}</dd>
                  </div>
                  {isShort && (
                    <div className="flex justify-between gap-3">
                      <dt className="text-slate-600">ต้องออมเดือนละเท่าไรจึงทัน</dt>
                      <dd className="font-mono tabular-nums text-slate-900">{formatTHB(result.monthly_savings_needed_thb)}</dd>
                    </div>
                  )}
                </dl>
              </div>
            )}
            {plan.returnPct > expectedAnnualReturn && (
              <p className="mt-2.5 text-xs text-amber-900">
                ผลตอบแทนที่สูงกว่า {expectedAnnualReturn.toFixed(1)}% ต่อปีต้องรับความเสี่ยงขาดทุนมากขึ้น และอาจทำไม่ได้จริง
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-[11px] text-slate-600">เป็นการประมาณโดยให้ผลตอบแทนเท่ากันทุกปี ไม่ใช่การรับประกัน และไม่บันทึกลงเป้าหมายจริง</p>
            <button
              type="button"
              disabled={!isChanged}
              onClick={() => setChanges({})}
              className="cursor-pointer rounded-lg border border-slate-300 bg-white px-3 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 disabled:cursor-default disabled:opacity-40"
            >
              กลับไปแผนเดิม
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
