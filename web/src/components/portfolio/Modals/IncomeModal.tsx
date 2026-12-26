import { useEffect, useState } from 'react'
import FormModal, { FormField, FormInput, FormSelect } from './FormModal'
import { IncomeIcon } from '../icons/PortfolioIcons'
import { api } from '../../../api/client'
import { todayLocalDateString } from '../../../utils/formatters'
import { activeTrades } from '../../../lib/pvdStatementHistory'
import type { ActualPortfolioStateDTO, IncomeRecordDTO } from '../../../api/types'

interface Props {
  holdingsSymbols: string[]
  selectedPortfolioId: string
  onClose: () => void
  onSuccess: (state: ActualPortfolioStateDTO) => void
  /** Edit mode: correct this recorded income (amount, date, notes; type and stock stay fixed). */
  editRecord?: IncomeRecordDTO | null
}

export default function IncomeModal({ holdingsSymbols, selectedPortfolioId, onClose, onSuccess, editRecord }: Props) {
  const isEdit = !!editRecord
  const [incomeType, setIncomeType] = useState<'Dividend' | 'Interest' | 'Rental' | 'Other'>(
    editRecord?.income_type ?? 'Dividend'
  )
  const [amountThb, setAmountThb] = useState<string>(editRecord ? String(editRecord.amount_thb) : '')
  const [sourceSymbol, setSourceSymbol] = useState<string>(editRecord?.source_symbol ?? '')
  const [date, setDate] = useState<string>(() => editRecord?.date ?? todayLocalDateString())
  const [notes, setNotes] = useState<string>(editRecord?.notes ?? '')
  const symbolOptions = isEdit && sourceSymbol && !holdingsSymbols.includes(sourceSymbol)
    ? [sourceSymbol, ...holdingsSymbols]
    : holdingsSymbols

  // A dividend is often paid after the shares were sold
  const [tradedSymbols, setTradedSymbols] = useState<string[]>([])
  useEffect(() => {
    if (isEdit) return
    let alive = true
    api.getTransactions(selectedPortfolioId)
      .then((res) => {
        const trades = activeTrades(res.transactions).filter((t) => t.action === 'BUY' || t.action === 'SELL')
        if (alive) setTradedSymbols([...new Set(trades.map((t) => t.symbol))].sort())
      })
      .catch(() => {}) // the stocks still held can be picked without it
    return () => { alive = false }
  }, [isEdit, selectedPortfolioId])
  const soldSymbols = tradedSymbols.filter((s) => !holdingsSymbols.includes(s))

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!amountThb || parseFloat(amountThb) <= 0) {
      setError('กรุณาระบุจำนวนเงินบาทที่ได้รับ (มากกว่า 0)')
      return
    }
    if (incomeType === 'Dividend' && !sourceSymbol) {
      setError('เงินปันผลต้องระบุหุ้นที่จ่าย')
      return
    }
    setLoading(true)
    setError(null)
    try {
      if (editRecord) {
        const state = await api.editIncome(
          editRecord.income_id,
          { amount_thb: parseFloat(amountThb), date: date || null, notes: notes.trim() },
          selectedPortfolioId
        )
        onSuccess(state)
        onClose()
        return
      }
      const state = await api.recordIncome(
        {
          income_type: incomeType,
          amount_thb: parseFloat(amountThb),
          source_symbol: incomeType === 'Dividend' ? sourceSymbol : null,
          date: date || null,
          notes: notes.trim(),
        },
        selectedPortfolioId
      )
      onSuccess(state)
      onClose()
    } catch (err: any) {
      setError(err?.message || 'บันทึกรายรับไม่สำเร็จ')
    } finally {
      setLoading(false)
    }
  }

  return (
    <FormModal
      titleId="income-modal-title"
      title={isEdit ? 'แก้ไขรายการรายได้ที่บันทึกไว้' : 'บันทึกกระแสเงินสดรับ (Passive Income / Dividend)'}
      icon={<IncomeIcon className="w-5 h-5 text-emerald-600" />}
      onClose={onClose}
      onSubmit={handleSubmit}
      error={error}
      loading={loading}
      submitText={isEdit ? '💾 บันทึกการแก้ไข' : '💰 บันทึกรายรับเข้าพอร์ต'}
      submitClassName="bg-emerald-600 hover:bg-emerald-700"
      panelClassName="max-w-md rounded-2xl border border-sky-100 bg-white p-6 shadow-2xl"
    >
      <div className="grid grid-cols-2 gap-3">
        <FormField label="ประเภทรายรับ (Income Type)">
          <FormSelect
            value={incomeType}
            onChange={(e) => setIncomeType(e.target.value as any)}
            disabled={isEdit}
            className="font-bold"
          >
            <option value="Dividend">เงินปันผล (Dividend)</option>
            <option value="Interest">ดอกเบี้ย (Interest)</option>
            <option value="Rental">ค่าเช่า (Rental)</option>
            <option value="Other">อื่น ๆ (Other)</option>
          </FormSelect>
        </FormField>

        <FormField label="จำนวนเงินที่ได้รับ (THB)" required>
          <FormInput
            type="number"
            step="any"
            min="0.01"
            value={amountThb}
            onChange={(e) => setAmountThb(e.target.value)}
            placeholder="0.00 บาท"
            className="font-bold"
            required
          />
        </FormField>
      </div>

      {incomeType === 'Dividend' && (
        <FormField
          label="หุ้นที่จ่ายปันผล (Source Ticker)"
          required
          hint="* ระบุยอดสุทธิที่ได้รับจริงหลังหักภาษี — บันทึกเป็นรอบปันผลของหุ้นนี้ การ sync ภายหลังจะใช้ยอดนี้แทนรอบเดียวกันและไม่นับซ้ำ"
        >
          <FormSelect
            value={sourceSymbol}
            onChange={(e) => setSourceSymbol(e.target.value)}
            disabled={isEdit}
            aria-label="หุ้นที่จ่ายปันผล"
            className="font-mono font-medium"
          >
            <option value="">-- เลือกหุ้น --</option>
            {symbolOptions.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
            {soldSymbols.length > 0 && (
              <optgroup label="ขายไปแล้ว">
                {soldSymbols.map((s) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </optgroup>
            )}
          </FormSelect>
        </FormField>
      )}

      <div className="grid grid-cols-2 gap-3">
        <FormField label="วันที่รับเงิน">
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
            placeholder="เช่น ปันผล Q2/2569..."
          />
        </FormField>
      </div>
    </FormModal>
  )
}
