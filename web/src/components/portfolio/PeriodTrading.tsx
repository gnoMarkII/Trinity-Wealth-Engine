import { useState, type ReactNode } from 'react'
import type { BuyResultDTO, PeriodResultDTO } from '../../api/types'
import { assetRows, baht, longDay, signedBaht, signedPct } from '../../lib/yearlyReport'

function Fact({ title, value, children }: { title: string; value: string; children: ReactNode }) {
  return (
    <div className="border-l-2 border-sky-200 pl-3">
      <dt className="text-xs text-slate-600">{title}</dt>
      <dd>
        <span className="block text-lg font-bold tabular-nums text-slate-900">{value}</span>
        <span className="block text-xs tabular-nums text-slate-600">{children}</span>
      </dd>
    </div>
  )
}

function BuyList({ title, buys, empty }: { title: string; buys: BuyResultDTO[]; empty: string }) {
  return (
    <div>
      <h4 className="mb-1 text-sm font-semibold text-slate-900">{title}</h4>
      {buys.length === 0 && <p className="text-xs text-slate-500">{empty}</p>}
      <ul className="divide-y divide-edge">
        {buys.map((buy, i) => (
          <li key={`${buy.symbol}-${buy.day}-${i}`} className="flex items-baseline justify-between gap-3 py-2">
            <span className="min-w-0">
              <span className="block truncate text-sm font-semibold text-slate-900" title={buy.symbol}>{buy.symbol}</span>
              <span className="block text-xs tabular-nums text-slate-600">
                ซื้อ {longDay(buy.day)} ฿{baht(buy.paid)} · {buy.held ? 'ยังถืออยู่' : 'ขายแล้ว'}
              </span>
            </span>
            <span className="shrink-0 text-right tabular-nums">
              <span className={`block text-sm font-bold ${buy.profit < 0 ? 'text-rose-700' : 'text-emerald-700'}`}>{signedPct(buy.pct)}</span>
              <span className="block text-xs text-slate-600">{signedBaht(buy.profit)}</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** What was bought and sold in a period, the money and dividends of it, and which purchases turned out best and worst. */
export default function PeriodTrading({ result }: { result: PeriodResultDTO }) {
  const [open, setOpen] = useState(false)
  const { trading, money } = result
  const rows = assetRows(result)

  return (
    <section aria-label="การซื้อขาย" className="space-y-4 border-t border-edge pt-5">
      <h3 className="text-base font-bold text-slate-900">การซื้อขาย</h3>
      <dl className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Fact title="ซื้อขาย" value={`${trading.buys + trading.sells} ครั้ง`}>ซื้อ {trading.buys} · ขาย {trading.sells}</Fact>
        <Fact title="ลงเงินเพิ่มสุทธิ (บาท)" value={signedBaht(result.net_bought)}>
          ซื้อ {baht(trading.bought)} − ขาย {baht(trading.sold)}
          {money.deposited != null && (
            <span className="block">ฝาก {baht(money.deposited)} · ถอน {baht(money.withdrawn ?? 0)}</span>
          )}
        </Fact>
        <Fact title="ปันผลที่ได้ (บาท)" value={baht(money.dividends)}>
          {money.dividends_waiting > 0 ? `รอเงินเข้าอีก ${baht(money.dividends_waiting)}` : 'หลังหักภาษี'}
        </Fact>
        <Fact title="ตัวที่ขาย ถือมาเฉลี่ย" value={trading.sold_after_days == null ? '–' : `${trading.sold_after_days} วัน`}>
          {trading.sold_after_days == null
            ? 'ไม่ได้ขายในช่วงนี้'
            : `สั้นสุด ${trading.sold_after_min} · นานสุด ${trading.sold_after_max} วัน`}
        </Fact>
      </dl>

      {trading.buys > 0 && (
        <div className="grid gap-6 md:grid-cols-2">
          <BuyList title="ซื้อได้ดีที่สุด" buys={trading.best_buys} empty="ยังไม่มีการซื้อที่กำไร" />
          <BuyList title="ซื้อได้แย่ที่สุด" buys={trading.worst_buys} empty="ไม่มีการซื้อที่ขาดทุน" />
        </div>
      )}

      <div>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="flex w-full items-center justify-between rounded-xl border border-sky-100 bg-white/70 px-4 py-2.5 text-left text-sm font-semibold text-slate-800 hover:border-sky-300"
        >
          {open ? 'ซ่อนรายตัว' : `ดูรายตัวทั้ง ${rows.length} ตัว`}
          <span aria-hidden="true" className={`transition-transform ${open ? 'rotate-180' : ''}`}>⌄</span>
        </button>
        {open && (
          <table className="mt-2 w-full table-fixed text-xs tabular-nums text-slate-700 sm:text-sm">
            <thead>
              <tr className="border-b border-edge text-xs text-slate-600 [&>th]:py-2 [&>th]:font-medium">
                <th scope="col" className="w-[32%] text-left">ตัว</th>
                <th scope="col" className="text-right">ซื้อ/ขาย</th>
                <th scope="col" className="text-right">ถือ (วัน)</th>
                <th scope="col" className="text-right">กำไร</th>
                <th scope="col" className="text-right">ปันผล</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.symbol} className="border-b border-edge/60 [&>td]:py-1.5 [&>td]:text-right">
                  <th scope="row" className="truncate py-1.5 pr-2 text-left font-semibold text-slate-900" title={row.symbol}>{row.symbol}</th>
                  <td>{row.buys}/{row.sells}</td>
                  <td>{row.daysHeld == null ? '–' : row.daysHeld.toLocaleString('en-US')}</td>
                  <td>{signedBaht(row.profit)}</td>
                  <td>{row.dividends > 0 ? baht(row.dividends) : '–'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="text-xs leading-relaxed text-slate-500">
        <p>
          ผลของการซื้อแต่ละครั้งเทียบกับราคาที่ขายจริง หรือราคาล่าสุดถ้ายังถือ โดยนับว่าขายของที่ซื้อก่อนออกก่อน
          จึงไม่เท่ากับกำไรที่ขายแล้วด้านบนซึ่งใช้ต้นทุนเฉลี่ย
        </p>
        <p>ปันผลเป็นค่าประมาณ นับตามวันที่จ่าย</p>
        {open && <p>จำนวนวันที่ถือนับจากการซื้อครั้งแรกถึงสิ้นช่วง ไม่นับวันที่ไม่ได้ถือ</p>}
      </div>
    </section>
  )
}
