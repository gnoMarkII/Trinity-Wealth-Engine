import { useState } from 'react'
import FormModal, { FormField, FormInput, FormSelect } from './FormModal'
import { CashFlowIcon } from '../icons/PortfolioIcons'
import { api } from '../../../api/client'
import AvailableCash from './AvailableCash'
import RecentCashFlows from './RecentCashFlows'
import { todayLocalDateString } from '../../../utils/formatters'
import type { ActualHoldingDTO, ActualPortfolioStateDTO } from '../../../api/types'

interface Props {
  selectedPortfolioId: string
  holdings: ActualHoldingDTO[]
  onClose: () => void
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

export default function CashFlowModal({ selectedPortfolioId, holdings, onClose, onSuccess }: Props) {
  const [action, setAction] = useState<'deposit' | 'withdraw'>('deposit')
  const [amount, setAmount] = useState<string>('')
  const [currency, setCurrency] = useState<'THB' | 'USD'>('THB')
  const [exchangeRate, setExchangeRate] = useState<string>('')
  const [date, setDate] = useState<string>(() => todayLocalDateString())
  const [notes, setNotes] = useState<string>('')
  const [historyOnly, setHistoryOnly] = useState(false)
  const [saved, setSaved] = useState(0)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const cashOf = (symbol: string) => holdings.find((h) => h.symbol === symbol)?.units ?? 0
  const available = cashOf(`CASH_${currency}`)
  const overdrawn = !historyOnly && action === 'withdraw' && parseFloat(amount) > available

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (historyOnly && !date) {
      setError('กรุณาระบุวันที่ของรายการเก่า')
      return
    }
    if (!amount || parseFloat(amount) <= 0) {
      setError('กรุณาระบุจำนวนเงินให้ถูกต้อง')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const state = await api.manageCashFlow(
        {
          action,
          amount: parseFloat(amount),
          currency,
          exchange_rate: exchangeRate ? parseFloat(exchangeRate) : null,
          date: date || null,
          notes: notes.trim(),
          history_only: historyOnly,
        },
        selectedPortfolioId
      )
      onSuccess(state)
      if (historyOnly) {
        // Old entries come several at a time, so the form stays for the next one
        setAmount('')
        setNotes('')
        setExchangeRate('') // the rate belongs to the day just saved
        setSaved((count) => count + 1)
      } else {
        onClose()
      }
    } catch (err: any) {
      setError(err?.message || 'บันทึกกระแสเงินสดไม่สำเร็จ')
    } finally {
      setLoading(false)
    }
  }

  return (
    <FormModal
      titleId="cashflow-modal-title"
      title="จัดการเงินสด (Deposit / Withdraw)"
      icon={<CashFlowIcon className="w-5 h-5 text-flow-blue" />}
      onClose={onClose}
      onSubmit={handleSubmit}
      error={error}
      loading={loading}
      submitDisabled={overdrawn}
      submitText={
        historyOnly
          ? `บันทึกรายการ${action === 'deposit' ? 'ฝาก' : 'ถอน'}เก่า`
          : action === 'deposit' ? '✅ ยืนยันการฝากเงิน (Deposit)' : '🚨 ยืนยันการถอนเงิน (Withdraw)'
      }
      submitClassName={action === 'deposit' ? 'bg-emerald-600 hover:bg-emerald-700' : 'bg-rose-600 hover:bg-rose-700'}
      panelClassName="max-w-md rounded-2xl border border-sky-100 bg-white p-6 shadow-2xl"
    >
      <AvailableCash usd={cashOf('CASH_USD')} thb={cashOf('CASH_THB')} />

      <FormField label="ประเภทการทำรายการ">
        <div className="flex rounded-xl bg-slate-100 p-1 font-bold">
          <button
            type="button"
            onClick={() => setAction('deposit')}
            className={`flex-1 rounded-lg py-2 text-center transition-all ${
              action === 'deposit' ? 'bg-emerald-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            ➕ ฝากเงินเข้าพอร์ต (Deposit)
          </button>
          <button
            type="button"
            onClick={() => setAction('withdraw')}
            className={`flex-1 rounded-lg py-2 text-center transition-all ${
              action === 'withdraw' ? 'bg-rose-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            ➖ ถอนเงินออก (Withdraw)
          </button>
        </div>
      </FormField>

      <div className="grid grid-cols-2 gap-3">
        <FormField
          label="จำนวนเงิน (Amount)"
          hint={overdrawn && <span role="alert" className="font-semibold text-rose-700">มากกว่าเงินสด {currency} ที่มี</span>}
          required
        >
          <FormInput
            type="number"
            step="any"
            min="0.01"
            value={amount}
            onChange={(e) => setAmount(e.target.value)}
            placeholder="0.00"
            className="font-mono font-bold"
            required
          />
        </FormField>

        <FormField label="สกุลเงิน (Currency)">
          <FormSelect
            value={currency}
            onChange={(e) => setCurrency(e.target.value as 'THB' | 'USD')}
            className="font-bold"
          >
            <option value="THB">THB (เงินบาท)</option>
            <option value="USD">USD (ดอลลาร์สหรัฐ)</option>
          </FormSelect>
        </FormField>
      </div>

      {currency === 'USD' && (
        <FormField
          label="อัตราแลกเปลี่ยน (USD/THB)"
          hint="* ว่างไว้เพื่อใช้เรทของวันที่ทำรายการ"
        >
          <FormInput
            type="number"
            step="any"
            min="0"
            value={exchangeRate}
            onChange={(e) => setExchangeRate(e.target.value)}
            placeholder="e.g. 34.50"
            className="font-mono"
          />
        </FormField>
      )}

      <div className="grid grid-cols-2 gap-3">
        <FormField label="วันที่ทำรายการ">
          <FormInput
            type="date"
            max={todayLocalDateString()}
            value={date}
            onChange={(e) => setDate(e.target.value)}
            className="font-medium"
          />
        </FormField>

        <FormField label="บันทึกเพิ่มเติม (Notes)">
          <FormInput
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="เช่น โอนเงินเพิ่มพอร์ต..."
          />
        </FormField>
      </div>

      <div className="flex items-start gap-2.5">
        <input
          id="cashflow-history-only"
          type="checkbox"
          checked={historyOnly}
          onChange={(e) => setHistoryOnly(e.target.checked)}
          className="mt-0.5 h-4 w-4 shrink-0 accent-sky-700"
        />
        <label htmlFor="cashflow-history-only" className="cursor-pointer font-bold text-slate-700">
          รายการเก่า ไม่เปลี่ยนเงินสดตอนนี้
          <span className="block font-normal text-slate-500">ใช้ดูว่าแต่ละปีเติมเงินเท่าไหร่ ในแท็บผลงาน</span>
        </label>
      </div>
      {!historyOnly && !!date && date < todayLocalDateString() && (
        <p className="font-semibold text-amber-800">
          วันที่ผ่านมาแล้ว ถ้าไม่ติ๊กช่องนี้ ระบบจะ{action === 'deposit' ? 'เพิ่ม' : 'หัก'}เงินสดที่มีอยู่ตอนนี้ด้วย
        </p>
      )}

      <RecentCashFlows key={saved} portfolioId={selectedPortfolioId} onUndone={onSuccess} />
    </FormModal>
  )
}
