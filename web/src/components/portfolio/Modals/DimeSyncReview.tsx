import type { DimeStagedItemDTO } from '../../../api/types'
import { westernDay } from '../../../lib/dateFormat'

interface Props {
  items: DimeStagedItemDTO[]
  selectedIds: string[]
  onChangeSelected: (ids: string[]) => void
}

const ACTION: Record<string, { label: string; className: string }> = {
  BUY: { label: 'ซื้อ', className: 'text-emerald-700' },
  SELL: { label: 'ขาย', className: 'text-rose-700' },
}

/** Adds thousands separators without touching the digits the broker sent. */
function withCommas(value: string): string {
  const [whole = '', ...rest] = value.split('.')
  return [whole.replace(/\B(?=(\d{3})+$)/g, ','), ...rest].join('.')
}

/** The trades found, for the person to check before they are saved. */
export default function DimeSyncReview({ items, selectedIds, onChangeSelected }: Props) {
  const allSelected = items.length > 0 && selectedIds.length === items.length

  const toggle = (id: string) =>
    onChangeSelected(selectedIds.includes(id) ? selectedIds.filter((x) => x !== id) : [...selectedIds, id])

  return (
    <div>
      {items.length > 1 && (
        <label className="flex cursor-pointer items-center gap-3 pb-2 text-xs text-slate-600">
          <input
            type="checkbox"
            checked={allSelected}
            onChange={() => onChangeSelected(allSelected ? [] : items.map((it) => it.item_id))}
            className="h-4 w-4 rounded border-slate-300 text-flow-blue"
          />
          เลือกทั้งหมด ({selectedIds.length}/{items.length})
        </label>
      )}
      <ul className="divide-y divide-slate-100 border-t border-slate-100">
        {items.map((it) => {
          const selected = selectedIds.includes(it.item_id)
          const action = ACTION[it.action] ?? { label: it.action, className: 'text-slate-700' }
          return (
            <li key={it.item_id} className="flex gap-3 py-3">
              <input
                type="checkbox"
                checked={selected}
                onChange={() => toggle(it.item_id)}
                aria-label={`เลือก ${it.symbol} ${westernDay(it.trade_date)}`}
                className="mt-0.5 h-4 w-4 shrink-0 cursor-pointer rounded border-slate-300 text-flow-blue"
              />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-3 text-sm">
                  <p className={`min-w-0 break-words font-bold ${selected ? 'text-slate-900' : 'text-slate-500'}`}>
                    {it.symbol} <span className={`text-xs font-semibold ${action.className}`}>{action.label}</span>
                  </p>
                  <p className={`shrink-0 font-semibold tabular-nums ${selected ? 'text-slate-900' : 'text-slate-500'}`}>
                    {withCommas(it.net_amount)} {it.currency}
                  </p>
                </div>
                <p className="mt-0.5 text-xs tabular-nums text-slate-500">
                  {westernDay(it.trade_date)} · {withCommas(it.units)} หน่วย × {withCommas(it.price)}
                </p>
                <details className="mt-1 text-xs text-slate-500">
                  <summary className="w-fit cursor-pointer hover:text-slate-700">รายละเอียด</summary>
                  <dl className="mt-1.5 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 [&>dd]:break-all [&>dd]:tabular-nums [&>dd]:text-slate-700">
                    <dt>ยอดก่อนค่าธรรมเนียม</dt>
                    <dd>{withCommas(it.gross_amount)} {it.currency}</dd>
                    <dt>ค่าธรรมเนียม</dt>
                    <dd>
                      {it.fees.commission} + VAT {it.fees.vat} + อื่นๆ {it.fees.other_fees} {it.fees.fee_currency}
                    </dd>
                    <dt>เลขใบยืนยัน</dt>
                    <dd>{it.confirmation_no}</dd>
                    {it.order_id && (
                      <>
                        <dt>เลขคำสั่ง</dt>
                        <dd>{it.order_id}</dd>
                      </>
                    )}
                  </dl>
                </details>
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
