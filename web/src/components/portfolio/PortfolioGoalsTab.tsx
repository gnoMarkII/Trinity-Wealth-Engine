import { useState } from 'react'
import type { ActualGoalItemDTO, ActualGoalsResponseDTO } from '../../api/types'
import { formatTHB } from '../../utils/formatters'
import { westernDay, westernDayTime } from '../../lib/dateFormat'
import { api } from '../../api/client'
import GoalModal from './Modals/GoalModal'
import GoalFundingTensionSimulator from './GoalFundingTensionSimulator'

interface Props {
  goals: ActualGoalItemDTO[]
  generatedAt: string | null
  portfolios?: import('../../api/types').PortfolioMetaDTO[]
  selectedPortfolioId?: string
  allocationPolicy?: import('../../api/types').ActualPortfolioStateDTO['allocation_policy']
  bucketSummaries?: import('../../api/types').BucketAllocationSummaryDTO[]
  onSuccess?: (res: ActualGoalsResponseDTO) => void
}

export default function PortfolioGoalsTab({
  goals,
  generatedAt,
  portfolios = [],
  selectedPortfolioId = 'default',
  allocationPolicy,
  bucketSummaries = [],
  onSuccess,
}: Props) {
  const [modalOpen, setModalOpen] = useState(false)
  const [editingGoal, setEditingGoal] = useState<ActualGoalItemDTO | null>(null)

  const handleDelete = async (name: string, portfolioId?: string | null) => {
    if (!onSuccess) return
    if (!window.confirm(`คุณต้องการลบเป้าหมาย "${name}" หรือไม่?`)) return
    try {
      const res = await api.removeGoal(name, portfolioId || selectedPortfolioId)
      onSuccess(res)
    } catch (err: any) {
      alert(err?.message || 'ลบเป้าหมายไม่สำเร็จ')
    }
  }

  const getGoalTypeBadge = (type: string) => {
    switch (type) {
      case 'nav_target':
        return <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700">เป้าหมาย NAV รวม</span>
      case 'cash_target':
        return <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700">เป้าหมายเงินสด/สำรอง</span>
      case 'passive_income_ytd':
        return <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">เป้าหมายเงินปันผล/ปี</span>
      case 'bucket_target':
        return <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700">เป้าหมายเฉพาะ Bucket</span>
      default:
        return <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-xs font-semibold text-sky-700">{type}</span>
    }
  }

  const getPriorityTierBadge = (tier?: string | null) => {
    switch (tier) {
      case 'needs':
        return (
          <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-bold text-emerald-800 inline-flex items-center gap-1">
            🛡️ Needs (ล้มเหลวไม่ได้)
          </span>
        )
      case 'wishes':
        return (
          <span className="rounded-full bg-sky-50 border border-sky-200 px-2.5 py-0.5 text-[11px] font-bold text-blue-800 inline-flex items-center gap-1">
            🚀 Wishes (เสี่ยงสูงได้)
          </span>
        )
      case 'wants':
      default:
        return (
          <span className="rounded-full bg-sky-50 border border-sky-200 px-2.5 py-0.5 text-[11px] font-bold text-sky-800 inline-flex items-center gap-1">
            ⚖️ Wants (สำคัญมาก)
          </span>
        )
    }
  }

  const getFlexibilityBadge = (flexibility?: string | null) => {
    switch (flexibility) {
      case 'none':
        return (
          <span className="rounded-full bg-slate-100 border border-slate-200 px-2 py-0.5 text-[11px] font-medium text-slate-700 inline-flex items-center gap-1">
            🔒 ไม่ยืดหยุ่น
          </span>
        )
      case 'timeline_flexible':
        return (
          <span className="rounded-full bg-blue-50 border border-blue-200 px-2 py-0.5 text-[11px] font-medium text-blue-700 inline-flex items-center gap-1">
            ⏱️ ยืดหยุ่นเวลา
          </span>
        )
      case 'amount_flexible':
        return (
          <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[11px] font-medium text-amber-700 inline-flex items-center gap-1">
            💰 ยืดหยุ่นยอด
          </span>
        )
      case 'fully_flexible':
        return (
          <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[11px] font-medium text-emerald-700 inline-flex items-center gap-1">
            🔄 ยืดหยุ่นเต็มที่
          </span>
        )
      default:
        return null
    }
  }


  return (
    <div className="space-y-6">
      <div className="flex justify-end">
        <div className="flex flex-wrap items-center gap-3">
          {generatedAt && (
            <span className="text-xs text-slate-500">
              อัปเดต: {westernDayTime(generatedAt)}
            </span>
          )}
          {onSuccess && (
            <button
              type="button"
              onClick={() => {
                setEditingGoal(null)
                setModalOpen(true)
              }}
              className="rounded-xl bg-flow-blue px-4 py-2 text-xs font-bold text-white shadow-md hover:bg-sky-600 transition-colors"
            >
              + เพิ่มเป้าหมาย
            </button>
          )}
        </div>
      </div>

      {/* Goals Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 2xl:grid-cols-3 gap-5">
        {goals.map((goal) => {
          const progress = Math.max(0, Math.min(100, goal.progress_pct))
          const isCompleted = progress >= 100
          const linkedPortName = portfolios.find(p => p.id === (goal.portfolio_id || 'default'))?.name || goal.portfolio_id || 'default'

          return (
            <div
              key={goal.name}
              className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-panel p-5 sm:p-6 shadow-sm transition-all hover:shadow-md relative group"
            >
              <div>
                {/* Header Top Bar: Badges & Actions */}
                <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-sky-100/70">
                  <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                    {getGoalTypeBadge(goal.goal_type)}
                    {getPriorityTierBadge(goal.priority_tier)}
                    {getFlexibilityBadge(goal.flexibility)}
                    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100/80 px-2 py-0.5 text-[11px] font-medium text-slate-600 truncate max-w-[180px]">
                      📁 {linkedPortName}
                    </span>
                  </div>
                  {onSuccess && (
                    <div className="flex items-center gap-1 shrink-0 opacity-80 group-hover:opacity-100 transition-opacity">
                      <button
                        type="button"
                        onClick={() => setEditingGoal(goal)}
                        className="rounded-lg p-1.5 text-slate-500 hover:bg-sky-50 hover:text-flow-blue transition-colors"
                        title="แก้ไขเป้าหมาย"
                      >
                        ✏️
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(goal.name, goal.portfolio_id)}
                        className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-50 hover:text-rose-600 transition-colors"
                        title="ลบเป้าหมาย"
                      >
                        🗑️
                      </button>
                    </div>
                  )}
                </div>

                {/* Header Title: Full Width */}
                <div className="mt-3">
                  <h4 className="font-extrabold text-slate-900 text-base sm:text-lg leading-snug tracking-tight">
                    {goal.name}
                  </h4>
                </div>

                {/* Progress Bar & Percentage */}
                <div className="mt-4 space-y-1.5">
                  <div className="flex items-baseline justify-between text-xs sm:text-sm">
                    <span className="text-slate-500 font-medium">ความคืบหน้า</span>
                    <span className="font-extrabold text-slate-900 font-mono text-sm sm:text-base">{progress.toFixed(1)}%</span>
                  </div>
                  {/* Progress Bar */}
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-sky-100/60 p-0.5">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isCompleted
                          ? 'bg-emerald-500'
                          : progress > 70
                            ? 'bg-flow-blue'
                            : progress > 30
                              ? 'bg-amber-500'
                              : 'bg-rose-400'
                      }`}
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>

                {/* Current & Target Amount Box */}
                <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl bg-sky-50/60 p-3.5 border border-sky-100/60">
                  <div className="min-w-0">
                    <span className="text-slate-500 font-medium block text-[11px] mb-0.5">Current Amount</span>
                    <span className="font-bold font-sans tabular-nums text-sm sm:text-base text-slate-900 block truncate" title={formatTHB(goal.current_amount_thb)}>
                      {formatTHB(goal.current_amount_thb)}
                    </span>
                  </div>
                  <div className="min-w-0 text-right">
                    <span className="text-slate-500 font-medium block text-[11px] mb-0.5">Target Amount</span>
                    <span className="font-extrabold font-sans tabular-nums text-sm sm:text-base text-flow-blue block truncate" title={formatTHB(goal.target_amount_thb)}>
                      {formatTHB(goal.target_amount_thb)}
                    </span>
                  </div>
                </div>

                {/* Risk Required & Tension Analysis (The Three Faces of Risk) */}
                <div className="mt-3.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                    <div className="flex items-center gap-1.5">
                      <span className="font-semibold text-slate-500">ผลตอบแทนที่ต้องการ:</span>
                      {goal.required_return_pct !== null && goal.required_return_pct !== undefined ? (
                        <span
                          className={`rounded-md px-2 py-0.5 font-mono font-bold ${
                            goal.required_return_pct === 0
                              ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                              : goal.tension_level === 'CRITICAL_TENSION'
                                ? 'bg-rose-50 text-rose-700 border border-rose-200'
                                : goal.tension_level === 'MODERATE_TENSION'
                                  ? 'bg-amber-50 text-amber-700 border border-amber-200'
                                  : 'bg-sky-50 text-sky-700 border border-sky-200'
                          }`}
                        >
                          {goal.required_return_pct === 0
                            ? '0.0% (ออมครบตามแผน)'
                            : `${goal.required_return_pct.toFixed(1)}% ต่อปี`}
                        </span>
                      ) : (
                        <span className="text-slate-500 italic">ไม่ได้ระบุกำหนดเวลา</span>
                      )}
                    </div>

                    {goal.monthly_savings_thb ? (
                      <span className="text-slate-500 font-mono text-[11px]">
                        ออมสะสม: <strong className="text-slate-700 font-bold">{formatTHB(goal.monthly_savings_thb)}</strong>/ด.
                      </span>
                    ) : null}
                  </div>

                  {/* Income of the year so far does not grow like savings, so those goals have no simulator. */}
                  {goal.adjustment_levers && goal.goal_type !== 'passive_income_ytd' && !isCompleted && (goal.deadline_days_left ?? 0) > 0 && (
                    <GoalFundingTensionSimulator
                      goalName={goal.name}
                      targetAmountThb={goal.target_amount_thb}
                      currentAmountThb={goal.current_amount_thb}
                      monthlySavingsThb={goal.monthly_savings_thb || 0}
                      deadlineDaysLeft={goal.deadline_days_left ?? 0}
                      requiredReturnPct={goal.required_return_pct}
                      tensionLevel={goal.tension_level}
                      adjustmentLevers={goal.adjustment_levers}
                    />
                  )}
                </div>

                {/* Linked Purpose Bucket & Funding Attribution (WP13 Task 9) */}
                {goal.bucket_id && (
                  <div className="mt-3.5 rounded-xl border border-sky-100 bg-sky-50/50 p-3 text-xs">
                    {(() => {
                      // The buckets given here are those of the portfolio on the page
                      const isHere = (goal.portfolio_id || 'default') === selectedPortfolioId
                      const bucketSummary = isHere ? bucketSummaries.find((bs) => bs.bucket_id === goal.bucket_id) : undefined
                      const isGone = isHere && bucketSummaries.length > 0 && !bucketSummary
                      const linkedBucket =
                        isHere && !isGone
                          ? allocationPolicy?.purpose_buckets?.find((pb) => pb.bucket_id === goal.bucket_id)
                          : undefined
                      return (
                        <>
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="text-sm">🎯</span>
                              <span className="font-bold text-blue-950 truncate">
                                {isGone
                                  ? 'Bucket ที่ถูกลบแล้ว'
                                  : bucketSummary?.name || linkedBucket?.name || (isHere ? 'Bucket ที่เลือก' : 'Bucket ของพอร์ตอื่น')}
                              </span>
                              {linkedBucket?.role && (
                                <span className="rounded bg-sky-100 px-1.5 py-0.5 text-[11px] text-blue-800">
                                  {linkedBucket.role}
                                </span>
                              )}
                            </div>
                            {bucketSummary && (
                              <span className="font-mono font-bold text-blue-900 tabular-nums shrink-0">
                                {formatTHB(bucketSummary.actual_value_thb)}
                              </span>
                            )}
                          </div>
                          {bucketSummary && (
                            <div className="mt-1 flex items-center justify-between text-[11px] text-blue-700/90 font-medium">
                              <span>สัดส่วนในพอร์ต: {bucketSummary.actual_percent.toFixed(1)}%</span>
                              {goal.target_amount_thb > 0 && (
                                <span>
                                  ทุนสนับสนุนเป้าหมาย:{' '}
                                  {((bucketSummary.actual_value_thb / goal.target_amount_thb) * 100).toFixed(1)}%
                                </span>
                              )}
                            </div>
                          )}
                        </>
                      )
                    })()}
                  </div>
                )}

                {goal.notes && (
                  <p className="mt-3 text-xs text-slate-500 italic line-clamp-2">“{goal.notes}”</p>
                )}
              </div>


              <div className="mt-5 border-t border-sky-100 pt-3 flex items-center justify-between text-xs">
                <div>
                  {goal.deadline ? (
                    <span className="text-slate-600 font-medium">
                      📅 เป้าหมาย: <strong className="text-slate-800 font-semibold">{westernDay(goal.deadline)}</strong>
                    </span>
                  ) : (
                    <span className="text-slate-500">ไม่มีกำหนดระยะเวลา</span>
                  )}
                </div>
                <div>
                  {goal.deadline_days_left !== null && goal.deadline_days_left !== undefined ? (
                    <span
                      className={`rounded-lg px-2.5 py-1 font-sans tabular-nums font-bold text-xs ${
                        goal.deadline_days_left < 30
                          ? 'bg-rose-50 text-rose-700 border border-rose-200/60'
                          : 'bg-sky-50 text-sky-700 border border-sky-200/60'
                      }`}
                    >
                      เหลือ {goal.deadline_days_left} วัน
                    </span>
                  ) : isCompleted ? (
                    <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-bold text-emerald-700 border border-emerald-200/60 text-xs">สำเร็จแล้ว 🎉</span>
                  ) : null}
                </div>
              </div>
            </div>
          )
        })}

        {goals.length === 0 && (
          <div className="col-span-full rounded-2xl border border-dashed border-sky-200 p-12 text-center text-slate-500">
            ยังไม่มีเป้าหมายการลงทุน (Goals) ในขณะนี้
          </div>
        )}
      </div>

      {(modalOpen || editingGoal) && onSuccess && (
        <GoalModal
          initialGoal={editingGoal}
          existingNames={goals.filter(g => (g.portfolio_id || 'default') === (editingGoal?.portfolio_id || selectedPortfolioId)).map(g => g.name)}
          portfolios={portfolios}
          selectedPortfolioId={selectedPortfolioId}
          onClose={() => {
            setModalOpen(false)
            setEditingGoal(null)
          }}
          onSuccess={(res) => {
            onSuccess(res)
          }}
        />
      )}
    </div>
  )
}
