import { useEffect, useState } from 'react'
import FormModal, { FormField, FormInput, FormSelect } from './FormModal'
import { GoalIcon } from '../icons/PortfolioIcons'
import { api } from '../../../api/client'
import type { ActualGoalItemDTO, ActualGoalsResponseDTO, AllocationTargetDTO, PortfolioMetaDTO } from '../../../api/types'

interface Props {
  initialGoal?: ActualGoalItemDTO | null
  existingNames?: string[]
  portfolios?: PortfolioMetaDTO[]
  selectedPortfolioId?: string
  onClose: () => void
  onSuccess: (response: ActualGoalsResponseDTO) => void
}

export default function GoalModal({ initialGoal, existingNames = [], portfolios = [], selectedPortfolioId = 'default', onClose, onSuccess }: Props) {
  const isEdit = !!initialGoal
  const [name, setName] = useState(initialGoal?.name || '')
  const [goalType, setGoalType] = useState<'nav_target' | 'cash_target' | 'passive_income_ytd' | 'bucket_target'>(
    (initialGoal?.goal_type as any) || 'nav_target'
  )
  const [targetAmountThb, setTargetAmountThb] = useState<string>(
    initialGoal?.target_amount_thb !== undefined ? initialGoal.target_amount_thb.toString() : ''
  )
  const [deadline, setDeadline] = useState<string>(initialGoal?.deadline || '')
  const [yearsFromNow, setYearsFromNow] = useState<string>('')
  const [notes, setNotes] = useState(initialGoal?.notes || '')
  const [portfolioId, setPortfolioId] = useState<string>(initialGoal?.portfolio_id || selectedPortfolioId || 'default')
  const [bucketId, setBucketId] = useState<string>(initialGoal?.bucket_id || '')
  const [priorityTier, setPriorityTier] = useState<'needs' | 'wants' | 'wishes'>(
    (initialGoal?.priority_tier as any) || 'wants'
  )
  const [flexibility, setFlexibility] = useState<'none' | 'timeline_flexible' | 'amount_flexible' | 'fully_flexible'>(
    (initialGoal?.flexibility as any) || 'none'
  )
  const [monthlySavingsThb, setMonthlySavingsThb] = useState<string>(
    initialGoal?.monthly_savings_thb !== undefined && initialGoal?.monthly_savings_thb !== null
      ? initialGoal.monthly_savings_thb.toString()
      : ''
  )

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // The buckets of the portfolio chosen in this form, which may not be the one on the page
  const [buckets, setBuckets] = useState<AllocationTargetDTO[] | 'loading' | 'failed'>('loading')
  const needsBucket = goalType === 'bucket_target'

  useEffect(() => {
    if (!needsBucket) return
    let live = true
    setBuckets('loading')
    api
      .getActualPortfolioState(false, false, portfolioId)
      .then((state) => { if (live) setBuckets(state.allocation_targets ?? []) })
      .catch(() => { if (live) setBuckets('failed') })
    return () => {
      live = false
    }
  }, [needsBucket, portfolioId])

  const bucketChoices = Array.isArray(buckets) ? buckets : []
  const bucketIsListed = bucketChoices.some((b) => b.bucket_id === bucketId)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const trimmedName = name.trim()
    if (!trimmedName || !targetAmountThb || parseFloat(targetAmountThb) <= 0) {
      setError('กรุณาระบุชื่อเป้าหมาย และจำนวนเป้าหมาย THB ที่มากกว่า 0')
      return
    }
    const isNameChanged = isEdit && initialGoal && trimmedName !== initialGoal.name
    if (!isEdit && existingNames.includes(trimmedName)) {
      setError('ชื่อเป้าหมายนี้มีอยู่แล้ว — ใช้ปุ่มแก้ไขแทน หรือตั้งชื่ออื่นเพื่อไม่ให้ไปทับเป้าหมายเดิม')
      return
    }
    if (isNameChanged && existingNames.includes(trimmedName)) {
      setError('ชื่อเป้าหมายนี้มีอยู่แล้ว — กรุณาตั้งชื่ออื่นเพื่อไม่ให้ซ้ำกับเป้าหมายเดิม')
      return
    }
    if (needsBucket && !bucketIsListed) {
      setError(
        buckets === 'failed'
          ? 'โหลดรายการ Bucket ไม่สำเร็จ จึงยังบันทึกไม่ได้ กรุณาปิดแล้วเปิดหน้าต่างนี้ใหม่'
          : buckets === 'loading' ? 'กำลังโหลดรายการ Bucket กรุณารอสักครู่' : 'กรุณาเลือก Bucket ที่ต้องการติดตาม'
      )
      return
    }
    setLoading(true)
    setError(null)
    try {
      const targetName = isEdit && initialGoal ? initialGoal.name : trimmedName
      const res = await api.upsertGoal(targetName, {
        goal_type: goalType,
        target_amount_thb: parseFloat(targetAmountThb),
        deadline: deadline || null,
        years_from_now: yearsFromNow ? parseInt(yearsFromNow, 10) : null,
        notes: notes.trim() || null,
        portfolio_id: portfolioId,
        bucket_id: needsBucket ? bucketId : null,
        new_name: isNameChanged ? trimmedName : undefined,
        priority_tier: priorityTier,
        flexibility: flexibility,
        monthly_savings_thb: monthlySavingsThb ? parseFloat(monthlySavingsThb) : 0.0,
      })
      onSuccess(res)
      onClose()
    } catch (err: any) {
      setError(err?.message || 'บันทึกเป้าหมายไม่สำเร็จ')
    } finally {
      setLoading(false)
    }
  }


  return (
    <FormModal
      titleId="goal-modal-title"
      title={isEdit ? `แก้ไขเป้าหมาย: ${initialGoal?.name}` : 'ตั้งเป้าหมายทางการเงินใหม่ (Add Goal)'}
      icon={<GoalIcon className="w-5 h-5 text-flow-blue" />}
      onClose={onClose}
      onSubmit={handleSubmit}
      error={error}
      loading={loading}
      submitText={isEdit ? '💾 บันทึกเป้าหมาย' : '+ ตั้งเป้าหมายใหม่'}
      submitClassName="bg-flow-blue hover:bg-sky-600"
      panelClassName="max-w-md rounded-2xl border border-sky-100 bg-white p-6 shadow-2xl"
    >
      <FormField label="เชื่อมโยงกับพอร์ตการลงทุน (Portfolio)">
        <FormSelect
          value={portfolioId}
          onChange={(e) => {
            setPortfolioId(e.target.value)
            setBucketId('')
          }}
        >
          {portfolios.length > 0 ? (
            portfolios.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} {p.is_default ? '(หลัก)' : ''}
              </option>
            ))
          ) : (
            <option value="default">พอร์ตลงทุนหลัก</option>
          )}
        </FormSelect>
      </FormField>

      <FormField label="ชื่อเป้าหมาย (Goal Name)" required>
        <FormInput
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. พอร์ต 10 ล้านแรก, เงินสำรองฉุกเฉิน 100k"
          className="font-bold"
          required
        />
      </FormField>

      <div className="grid grid-cols-2 gap-3">
        <FormField label="ประเภทเป้าหมาย (Goal Type)">
          <FormSelect
            value={goalType}
            onChange={(e) => setGoalType(e.target.value as any)}
          >
            <option value="nav_target">มูลค่าพอร์ตรวม (Total NAV)</option>
            <option value="cash_target">เงินสำรองในพอร์ต (Cash Target)</option>
            <option value="passive_income_ytd">ปันผลสะสมปีนี้ (Passive Income YTD)</option>
            <option value="bucket_target">มูลค่าตาม Bucket กลยุทธ์ (Bucket Target)</option>
          </FormSelect>
        </FormField>

        <FormField label="เป้าหมายที่ต้องการ (THB)" required>
          <FormInput
            type="number"
            step="any"
            min="0.01"
            value={targetAmountThb}
            onChange={(e) => setTargetAmountThb(e.target.value)}
            placeholder="e.g. 10000000"
            className="font-bold"
            required
          />
        </FormField>
      </div>

      {needsBucket && (
        <FormField label="Bucket ที่ต้องการติดตาม" required>
          <FormSelect
            aria-label="Bucket ที่ต้องการติดตาม"
            value={bucketIsListed ? bucketId : ''}
            onChange={(e) => setBucketId(e.target.value)}
            disabled={!Array.isArray(buckets)}
            required
          >
            <option value="">
              {buckets === 'loading' ? 'กำลังโหลด...' : buckets === 'failed' ? 'โหลดรายการ Bucket ไม่สำเร็จ' : 'เลือก Bucket'}
            </option>
            {bucketChoices.map((b) => (
              <option key={b.bucket_id} value={b.bucket_id}>{b.name}</option>
            ))}
          </FormSelect>
          {Array.isArray(buckets) && bucketId && !bucketIsListed && (
            <p className="mt-1 text-xs font-medium text-amber-800">Bucket เดิมของเป้าหมายนี้ถูกลบแล้ว กรุณาเลือกใหม่</p>
          )}
          {Array.isArray(buckets) && buckets.length === 0 && (
            <p className="mt-1 text-xs font-medium text-amber-800">พอร์ตนี้ยังไม่มี Bucket ให้เลือก</p>
          )}
        </FormField>
      )}

      <div className="grid grid-cols-2 gap-3">
        <FormField label="วันที่เป้าหมาย (Deadline - เลือกได้)">
          <FormInput
            type="date"
            value={deadline}
            onChange={(e) => {
              setDeadline(e.target.value)
              if (e.target.value) setYearsFromNow('')
            }}
            className="font-medium"
          />
        </FormField>

        <FormField label="หรืออีกกี่ปีข้างหน้า (Years)">
          <FormInput
            type="number"
            min="1"
            max="100"
            value={yearsFromNow}
            onChange={(e) => {
              setYearsFromNow(e.target.value)
              if (e.target.value) setDeadline('')
            }}
            placeholder="e.g. 5"
            className="font-mono"
          />
        </FormField>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <FormField label="ระดับความสำคัญ (Priority Tier)">
          <FormSelect
            value={priorityTier}
            onChange={(e) => setPriorityTier(e.target.value as any)}
          >
            <option value="needs">🛡️ Essential (Needs: ล้มเหลวไม่ได้)</option>
            <option value="wants">⚖️ Important (Wants: สำคัญมาก)</option>
            <option value="wishes">🚀 Aspirational (Wishes: เสี่ยงสูงได้)</option>
          </FormSelect>
        </FormField>

        <FormField label="ความยืดหยุ่น (Flexibility)">
          <FormSelect
            value={flexibility}
            onChange={(e) => setFlexibility(e.target.value as any)}
          >
            <option value="none">🔒 กำหนดตายตัว (Strict)</option>
            <option value="timeline_flexible">⏳ ยืดหยุ่นเวลาได้</option>
            <option value="amount_flexible">📉 ปรับลดจำนวนเงินได้</option>
            <option value="fully_flexible">✨ ยืดหยุ่นได้ทั้งสองด้าน</option>
          </FormSelect>
        </FormField>
      </div>

      <FormField label="เงินออมสะสมที่จัดสรรต่อเดือน (Monthly Savings THB)">
        <FormInput
          type="number"
          step="any"
          min="0"
          value={monthlySavingsThb}
          onChange={(e) => setMonthlySavingsThb(e.target.value)}
          placeholder="เช่น 10000 (ใส่ 0 หากไม่มีเงินออมเพิ่ม)"
          className="font-mono"
        />
      </FormField>

      <FormField label="รายละเอียดเพิ่มเติม / กลยุทธ์ (Notes)">
        <FormInput
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="เช่น ทยอยออมเดือนละ 50,000 บาทใน Index ETF"
        />
      </FormField>

    </FormModal>
  )
}
