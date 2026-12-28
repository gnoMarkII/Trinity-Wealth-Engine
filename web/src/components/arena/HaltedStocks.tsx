import { useState, type FormEvent } from 'react'
import { api, ApiError } from '../../api/client'
import type { ArenaHaltedDTO } from '../../api/types'
import Button from '../ui/Button'
import { dollars } from './arenaLabels'

const INPUT = 'mt-1 w-full rounded-lg border border-slate-300 dark:border-white/15 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs text-slate-900 dark:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-flow-cyan'

function SettleForm({ stock, onDone }: { stock: ArenaHaltedDTO; onDone: () => void }) {
  const [price, setPrice] = useState('')
  const [source, setSource] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const send = async (event: FormEvent) => {
    event.preventDefault()
    setSending(true)
    setError(null)
    try {
      await api.settleArenaStock({ symbol: stock.symbol, price, source })
      onDone()
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 409 ? exc.message : 'บันทึกไม่สำเร็จ ตรวจราคาและแหล่งที่มาอีกครั้ง')
    } finally {
      setSending(false)
    }
  }

  return (
    <form onSubmit={send} className="mt-2 grid gap-2 sm:grid-cols-[8rem_1fr_auto] sm:items-end">
      <label className="font-semibold">
        ราคาปิดบัญชี ($)
        <input className={INPUT} type="number" min="0" step="0.0001" required value={price} onChange={(e) => setPrice(e.target.value)} />
      </label>
      <label className="font-semibold">
        แหล่งที่มา
        <input className={INPUT} required minLength={3} maxLength={300} value={source} placeholder="เช่น ลิงก์ประกาศของบริษัท" onChange={(e) => setSource(e.target.value)} />
      </label>
      <Button type="submit" size="sm" disabled={sending}>ยืนยันราคา</Button>
      {error && <p role="alert" className="font-semibold text-rose-700 dark:text-rose-300 sm:col-span-3">{error}</p>}
    </form>
  )
}

export default function HaltedStocks({ stocks, onDone }: { stocks: ArenaHaltedDTO[]; onDone: () => void }) {
  if (stocks.length === 0) return null
  return (
    <section className="rounded-2xl border border-amber-200 dark:border-amber-300/40 bg-amber-50 dark:bg-amber-400/15 p-4 text-xs text-amber-950 dark:text-amber-100">
      <h2 className="text-sm font-bold">หุ้นที่ไม่มีราคาแล้ว</h2>
      <p className="mt-1">อาจถูกซื้อกิจการหรือถอนจากตลาด หาราคาสุดท้ายที่ผู้ถือหุ้นได้รับ แล้วยืนยันเพื่อเปลี่ยนเป็นเงินสด ยืนยันแล้วแก้ไม่ได้</p>
      <ul className="mt-3 space-y-3">
        {stocks.map((stock) => (
          <li key={stock.symbol}>
            <strong>{stock.symbol}</strong> {stock.name} · ราคาล่าสุด {dollars(stock.last_price, 2)} · ขาดราคา {stock.missing_sessions} วันทำการ
            {stock.settling ? <p className="mt-1 font-semibold">ยืนยันราคาแล้ว จะเปลี่ยนเป็นเงินสดเมื่อปิดบัญชีวันถัดไป</p> : <SettleForm stock={stock} onDone={onDone} />}
          </li>
        ))}
      </ul>
    </section>
  )
}
