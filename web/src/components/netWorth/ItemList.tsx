import { useState } from 'react'
import { api } from '../../api/client'
import type { NetWorthDTO, NetWorthItemDTO } from '../../api/types'
import { westernDay } from '../../lib/dateFormat'
import { formatTHB } from '../../utils/formatters'
import Button from '../ui/Button'
import ItemForm, { type FormTask } from './ItemForm'
import { GOLD, goldWeight, typeName } from './names'

const LINK = 'min-h-10 text-xs font-semibold text-sky-800 underline underline-offset-2 hover:text-sky-950 disabled:opacity-50'

interface Props {
  kind: NetWorthItemDTO['kind']
  items: NetWorthItemDTO[]
  goldPrice: NetWorthDTO['gold_price']
  onChange: (worth: NetWorthDTO) => void
}

/** The assets or the debts typed in by the user, with the amount of each day behind them. */
export default function ItemList({ kind, items, goldPrice, onChange }: Props) {
  const [form, setForm] = useState<FormTask | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const title = kind === 'asset' ? 'ทรัพย์สินอื่น' : 'หนี้สิน'
  const own = items.filter((i) => i.kind === kind)
  const closed = own.filter((i) => i.closed_on)

  const run = async (question: string | null, change: () => Promise<NetWorthDTO>) => {
    if (question && !window.confirm(question)) return
    setBusy(true)
    setError(null)
    try {
      onChange(await change())
    } catch (err: any) {
      setError(err?.message || 'บันทึกไม่สำเร็จ')
    } finally {
      setBusy(false)
    }
  }
  const row = (item: NetWorthItemDTO) => <Item key={item.item_id} item={item} goldPrice={goldPrice} busy={busy} onForm={setForm} onRun={run} />

  return (
    <section aria-label={title} className="rounded-2xl border border-edge bg-panel p-4 shadow-sm sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-base font-bold text-slate-900">{title}</h2>
        <Button variant="secondary" size="sm" onClick={() => setForm({ task: 'add', kind })}>
          {kind === 'asset' ? 'เพิ่มทรัพย์สิน' : 'เพิ่มหนี้สิน'}
        </Button>
      </div>
      {error && <div role="alert" className="mt-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-900">{error}</div>}
      {own.length === 0 && (
        <p className="mt-2 text-sm text-slate-600">
          {kind === 'asset' ? 'ยังไม่ได้ใส่ เช่น บัญชีธนาคาร ทองรูปพรรณ บ้าน รถ' : 'ยังไม่ได้ใส่ เช่น หนี้บ้าน หนี้รถ เงินกู้สหกรณ์'}
        </p>
      )}
      <ul className="mt-1 divide-y divide-edge">{own.filter((i) => !i.closed_on).map(row)}</ul>
      {closed.length > 0 && (
        <details className="mt-2 border-t border-edge pt-2">
          <summary className="cursor-pointer text-xs font-semibold text-slate-600">ปิดแล้ว {closed.length} รายการ</summary>
          <ul className="divide-y divide-edge">{closed.map(row)}</ul>
        </details>
      )}
      {form && <ItemForm form={form} onClose={() => setForm(null)} onSaved={(worth) => { setForm(null); onChange(worth) }} />}
    </section>
  )
}

interface ItemProps {
  item: NetWorthItemDTO
  goldPrice: NetWorthDTO['gold_price']
  busy: boolean
  onForm: (form: FormTask) => void
  onRun: (question: string | null, change: () => Promise<NetWorthDTO>) => void
}

function Item({ item, goldPrice, busy, onForm, onRun }: ItemProps) {
  const { latest } = item
  const isGold = item.category === GOLD
  const change = isGold ? 'แก้น้ำหนัก' : 'อัปเดตยอด'
  // A weight entered while no new price came is worth the price of an earlier day
  const dated = isGold ? `ราคารับซื้อ ${westernDay(goldPrice?.day ?? latest.day)}` : `ยอด ณ ${westernDay(latest.day)}`
  return (
    <li className="py-3">
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="break-words font-semibold text-slate-900">{item.name}</p>
          <p className="text-xs text-slate-600">
            {typeName(item.category)} · {item.closed_on ? `ปิดเมื่อ ${westernDay(item.closed_on)}` : dated}
          </p>
          {isGold && latest.gold_baht !== null && (
            <p className="text-xs text-slate-600">
              {goldWeight(latest.gold_baht)}{!item.closed_on && goldPrice && ` × ${formatTHB(goldPrice.buy_thb)}`}
            </p>
          )}
          {item.out_of_date && <p className="text-xs font-semibold text-amber-800">{isGold ? 'ราคารับซื้อเก่าแล้ว' : 'ยอดเก่ากว่า 3 เดือน'}</p>}
        </div>
        <p className="shrink-0 font-mono font-bold text-slate-900">{formatTHB(latest.amount_thb)}</p>
      </div>
      <div className="flex flex-wrap items-start gap-x-4">
        {!item.closed_on && (
          <button type="button" className={LINK} aria-label={`${change} ${item.name}`} onClick={() => onForm({ task: 'amount', item })}>{change}</button>
        )}
        <details className="min-w-0 flex-1">
          <summary aria-label={`ประวัติและแก้ไข ${item.name}`} className="flex min-h-10 cursor-pointer items-center text-xs font-semibold text-slate-600">ประวัติและแก้ไข<span aria-hidden="true" className="ml-1">▾</span></summary>
          <ul className="text-xs text-slate-700">
            {[...item.amounts].reverse().map((a) => (
              <li key={a.day} className="flex flex-wrap items-center gap-x-4">
                <span>{westernDay(a.day)}</span>
                {a.gold_baht !== null && <span>{goldWeight(a.gold_baht)}</span>}
                <span className="font-mono">{formatTHB(a.amount_thb)}</span>
                {item.amounts.length > 1 && (
                  <button
                    type="button"
                    className={LINK}
                    disabled={busy}
                    aria-label={`ลบยอดวันที่ ${westernDay(a.day)}`}
                    onClick={() => onRun(`ลบยอด ${formatTHB(a.amount_thb)} ของวันที่ ${westernDay(a.day)} หรือไม่?`, () => api.removeNetWorthAmount(item.item_id, a.day))}
                  >
                    ลบยอดนี้
                  </button>
                )}
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-x-4">
            <button type="button" className={LINK} onClick={() => onForm({ task: 'describe', item })}>แก้ชื่อหรือประเภท</button>
            {item.closed_on ? (
              <button type="button" className={LINK} disabled={busy} onClick={() => onRun(null, () => api.closeNetWorthItem(item.item_id, null))}>เปิดใหม่</button>
            ) : (
              <button type="button" className={LINK} onClick={() => onForm({ task: 'close', item })}>ปิดรายการ</button>
            )}
            <button
              type="button"
              className={LINK}
              disabled={busy}
              onClick={() => onRun(`ลบ "${item.name}" พร้อมประวัติทั้งหมดหรือไม่? ลบแล้วกู้คืนไม่ได้ ถ้าขายหรือผ่อนหมดแล้วให้ใช้ "ปิดรายการ" แทน`, () => api.deleteNetWorthItem(item.item_id))}
            >
              ลบทั้งรายการ
            </button>
          </div>
        </details>
      </div>
    </li>
  )
}
