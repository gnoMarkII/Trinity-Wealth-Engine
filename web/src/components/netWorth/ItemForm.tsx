import { useState, type FormEvent, type ReactNode } from 'react'
import { api } from '../../api/client'
import type { NetWorthDTO, NetWorthItemDTO } from '../../api/types'
import { todayLocalDateString } from '../../utils/formatters'
import FormModal, { FormInput, FormSelect } from '../portfolio/Modals/FormModal'
import { ASSET_CATEGORIES, DEBT_CATEGORIES, GOLD } from './names'

export type FormTask =
  | { task: 'add'; kind: NetWorthItemDTO['kind'] }
  | { task: 'amount' | 'describe' | 'close'; item: NetWorthItemDTO }

interface Props {
  form: FormTask
  onClose: () => void
  onSaved: (worth: NetWorthDTO) => void
}

function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div>
      <label className="block font-bold text-slate-700">
        <span className="mb-1 block">{label}</span>
        {children}
      </label>
      {hint && <p className="mt-1 text-slate-600">{hint}</p>}
    </div>
  )
}

function titleOf(form: FormTask): string {
  if (form.task === 'add') return form.kind === 'asset' ? 'เพิ่มทรัพย์สิน' : 'เพิ่มหนี้สิน'
  if (form.task === 'amount' && form.item.category === GOLD) return `แก้น้ำหนัก: ${form.item.name}`
  return `${{ amount: 'อัปเดตยอด', describe: 'แก้ชื่อหรือประเภท', close: 'ปิดรายการ' }[form.task]}: ${form.item.name}`
}

/** Adds an asset or a debt, or changes one part of it. */
export default function ItemForm({ form, onClose, onSaved }: Props) {
  const item = form.task === 'add' ? null : form.item
  const kind = form.task === 'add' ? form.kind : form.item.kind
  // Gold is measured by weight, so an entry cannot turn into gold or out of it
  const categories = Object.entries(kind === 'asset' ? ASSET_CATEGORIES : DEBT_CATEGORIES)
    .filter(([key]) => !item || (key === GOLD) === (item.category === GOLD))
  const today = todayLocalDateString()
  const [name, setName] = useState(item?.name ?? '')
  const [category, setCategory] = useState(item?.category ?? categories[0]![0])
  const [amount, setAmount] = useState('')
  const [day, setDay] = useState(today)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const isGold = category === GOLD
  const save = () => {
    if (isGold && form.task === 'add') return api.addNetWorthGold(name, Number(amount))
    if (isGold && form.task === 'amount') return api.setNetWorthGold(form.item.item_id, Number(amount))
    if (form.task === 'add') return api.addNetWorthItem({ kind, name, category, amount_thb: Number(amount), day })
    if (form.task === 'amount') return api.setNetWorthAmount(form.item.item_id, day, Number(amount))
    if (form.task === 'describe') return api.describeNetWorthItem(form.item.item_id, { name, category })
    return api.closeNetWorthItem(form.item.item_id, day)
  }
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setSaving(true)
    setError(null)
    try {
      onSaved(await save())
    } catch (err: any) {
      setError(err?.message || 'บันทึกไม่สำเร็จ')
      setSaving(false)
    }
  }

  const describes = form.task === 'add' || form.task === 'describe'
  const hasAmount = form.task === 'add' || form.task === 'amount'
  return (
    <FormModal
      titleId="net-worth-form-title"
      title={titleOf(form)}
      onClose={onClose}
      onSubmit={submit}
      error={error}
      loading={saving}
      submitText="บันทึก"
    >
      {describes && (
        <>
          <Field label="ชื่อ" hint="ตั้งชื่อที่จำได้ ไม่ต้องใส่เลขบัญชี">
            <FormInput required maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="ประเภท">
            <FormSelect value={category} onChange={(e) => { setCategory(e.target.value); setAmount('') }}>
              {categories.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </FormSelect>
          </Field>
        </>
      )}
      {hasAmount && isGold && (
        <Field
          label="น้ำหนัก (บาททอง)"
          hint="เฉพาะทองรูปพรรณ 96.5% · 1 สลึง = 0.25 บาท · ถ้าชั่งเป็นกรัม ให้หารด้วย 15.16 · ระบบคิดมูลค่าจากราคารับซื้อของสมาคมค้าทองคำให้ นับตั้งแต่วันนี้ ร้านอาจรับซื้อจริงต่ำกว่านี้"
        >
          <FormInput type="number" required min="0.0001" step="0.0001" value={amount} onChange={(e) => setAmount(e.target.value)} className="font-mono" />
        </Field>
      )}
      {hasAmount && !isGold && (
        <Field
          label={kind === 'asset' ? 'มูลค่า (บาท)' : 'ยอดหนี้คงเหลือ (บาท)'}
          hint={kind === 'asset' ? 'อย่าใส่เงินที่อยู่ในพอร์ตแล้ว จะถูกนับซ้ำ' : 'ใส่ยอดที่ยังค้างทั้งหมด ไม่ใช่ค่างวดต่อเดือน'}
        >
          <FormInput type="number" required min="0" step="0.01" value={amount} onChange={(e) => setAmount(e.target.value)} className="font-mono" />
        </Field>
      )}
      {(form.task === 'close' || (hasAmount && !isGold)) && (
        <Field
          label={form.task === 'close' ? 'เลิกนับตั้งแต่วันที่' : 'ยอด ณ วันที่'}
          hint={form.task === 'close' ? 'เช่น ขายไปแล้วหรือผ่อนหมดแล้ว ประวัติยังเก็บไว้' : 'ถ้ามีอยู่ก่อนแล้ว ใส่ยอดเก่าย้อนหลังเพิ่มได้ กราฟจะได้ต่อเนื่อง'}
        >
          <FormInput type="date" required max={today} value={day} onChange={(e) => setDay(e.target.value)} />
        </Field>
      )}
    </FormModal>
  )
}
