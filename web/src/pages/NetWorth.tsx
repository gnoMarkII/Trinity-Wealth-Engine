import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api/client'
import type { NetWorthDTO } from '../api/types'
import ItemList from '../components/netWorth/ItemList'
import MonthlyChart from '../components/netWorth/MonthlyChart'
import { typeName } from '../components/netWorth/names'
import Button from '../components/ui/Button'
import { westernDay } from '../lib/dateFormat'
import { signedBaht } from '../lib/yearlyReport'
import { formatTHB } from '../utils/formatters'

type Portfolio = NetWorthDTO['portfolios'][number]

const ACCESS = {
  now: { name: 'ใช้ได้ทันที', color: 'bg-emerald-600' },
  days: { name: 'ขายได้ในไม่กี่วัน', color: 'bg-sky-500' },
  tied: { name: 'ติดเงื่อนไข', color: 'bg-slate-500' },
}
const CARD = 'rounded-2xl border border-edge bg-panel p-4 shadow-sm sm:p-5'

/** What day the figures of a portfolio are of. */
function dayText({ oldest_day: oldest, newest_day: newest, from_statement: statement }: Portfolio): string {
  if (!oldest || !newest) return ''
  const days = oldest === newest ? westernDay(oldest) : `${westernDay(oldest)} – ${westernDay(newest)}`
  return `${statement ? 'ใบแจ้งยอด' : 'ราคา'} ${days}`
}

export default function NetWorth() {
  const [data, setData] = useState<NetWorthDTO | null>(null)
  const [failed, setFailed] = useState(false)

  const load = useCallback(() => {
    setFailed(false)
    api.getNetWorth().then(setData).catch(() => setFailed(true))
  }, [])
  useEffect(load, [load])

  return (
    <div className="space-y-5">
      <h1 className="text-xl font-bold text-slate-900">Net Worth</h1>
      {failed ? (
        <div role="alert" className={`${CARD} flex flex-wrap items-center gap-3 text-sm text-slate-700`}>
          โหลดยอดรวมไม่สำเร็จ
          <Button onClick={load}>ลองใหม่</Button>
        </div>
      ) : data ? <Totals data={data} onChange={setData} /> : <p role="status" className="text-sm text-slate-600">กำลังรวมยอด...</p>}
    </div>
  )
}

function Totals({ data, onChange }: { data: NetWorthDTO; onChange: (worth: NetWorthDTO) => void }) {
  const missing = data.portfolios.flatMap((p) => p.without_price)
  const groups = data.access.filter((g) => g.value_thb > 0)
  return (
    <>
      <section className={CARD}>
        <h2 className="text-sm font-semibold text-slate-600">{data.is_complete ? 'ยอดสุทธิ' : 'ยอดสุทธิเท่าที่รู้ (ยังไม่ครบ)'}</h2>
        <p className="mt-1 font-mono text-3xl font-extrabold text-slate-900 sm:text-4xl">{formatTHB(data.net_thb)}</p>
        <p className="mt-2 flex flex-wrap gap-x-6 text-sm text-slate-700">
          <span>ทรัพย์สิน <span className="font-mono font-semibold">{formatTHB(data.assets_thb)}</span></span>
          <span>หนี้สิน <span className="font-mono font-semibold">{formatTHB(data.debts_thb)}</span></span>
          {data.change_thb !== null && (
            <span><span className="font-mono font-semibold">{signedBaht(data.change_thb)}</span> จากสิ้นเดือนก่อน</span>
          )}
        </p>
        {!data.is_complete && (
          <div role="alert" className="mt-3 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
            {data.unreadable.length > 0 && <p>อ่านไม่ได้: {data.unreadable.join(', ')}</p>}
            {missing.length > 0 && <p>ยังไม่มีราคา: {missing.join(', ')}</p>}
          </div>
        )}
        {data.items.length === 0 && (
          <p className="mt-2 text-xs text-slate-600">
            ตอนนี้นับแค่พอร์ตในระบบ ใส่ทรัพย์สินอื่นและหนี้สินด้านล่างเพื่อให้ยอดครบ
          </p>
        )}
      </section>

      {groups.length > 0 && (
        <section className={CARD} aria-labelledby="access-title">
          <h2 id="access-title" className="text-base font-bold text-slate-900">หยิบใช้ได้เร็วแค่ไหน</h2>
          <div aria-hidden="true" className="mt-3 flex h-4 gap-0.5 overflow-hidden rounded-full">
            {groups.map((g) => <div key={g.access} className={ACCESS[g.access].color} style={{ flexGrow: g.value_thb, flexBasis: 0 }} />)}
          </div>
          <ul className="mt-4 grid gap-4 sm:grid-cols-3">
            {groups.map((g) => (
              <li key={g.access}>
                <p className="flex items-center gap-2 text-sm font-semibold text-slate-700">
                  <span aria-hidden="true" className={`h-2.5 w-2.5 rounded-full ${ACCESS[g.access].color}`} />
                  {ACCESS[g.access].name} {g.share_pct.toFixed(1)}%
                </p>
                <p className="font-mono text-lg font-bold text-slate-900">{formatTHB(g.value_thb)}</p>
                {g.types.map((t) => (
                  <p key={t.asset_type} className="flex justify-between gap-3 text-xs text-slate-600">
                    <span>{typeName(t.asset_type)}</span>
                    <span className="font-mono">{formatTHB(t.value_thb)}</span>
                  </p>
                ))}
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className={CARD} aria-labelledby="months-title">
        <h2 id="months-title" className="mb-3 text-base font-bold text-slate-900">รายเดือน</h2>
        <MonthlyChart months={data.months} />
      </section>

      <section className={CARD} aria-labelledby="where-title">
        <h2 id="where-title" className="text-base font-bold text-slate-900">พอร์ต</h2>
        <ul className="mt-2 divide-y divide-edge">
          {data.portfolios.map((p) => (
            <li key={p.portfolio_id} className="flex items-start justify-between gap-4 py-3">
              <div className="min-w-0">
                <Link to={`/portfolio?${new URLSearchParams({ portfolio_id: p.portfolio_id })}`} className="font-semibold text-sky-800 hover:underline">
                  {p.name}
                </Link>
                <p className="text-xs text-slate-600">{dayText(p)}</p>
                {p.out_of_date.length > 0 && (
                  <p className="text-xs font-semibold text-amber-800">
                    {p.from_statement ? 'ใบแจ้งยอดเก่ากว่า 6 เดือน' : `ราคาเก่าแล้ว: ${p.out_of_date.join(', ')}`}
                  </p>
                )}
              </div>
              <div className="shrink-0 text-right">
                <p className="font-mono font-bold text-slate-900">{formatTHB(p.value_thb)}</p>
                <p className="text-xs text-slate-600">{p.share_pct.toFixed(1)}%</p>
              </div>
            </li>
          ))}
        </ul>
      </section>

      <ItemList kind="asset" items={data.items} goldPrice={data.gold_price} onChange={onChange} />
      <ItemList kind="debt" items={data.items} goldPrice={data.gold_price} onChange={onChange} />
    </>
  )
}
