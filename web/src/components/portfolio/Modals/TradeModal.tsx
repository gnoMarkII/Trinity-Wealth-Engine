import { useState } from 'react'
import FormModal, { FormField, FormInput, FormSelect } from './FormModal'
import { TradeIcon } from '../icons/PortfolioIcons'
import { api } from '../../../api/client'
import AvailableCash from './AvailableCash'
import { todayLocalDateString } from '../../../utils/formatters'
import { COOP, COOP_NAME, isCoop } from '../../../lib/coop'
import { holdingCurrency } from '../../../lib/holdingCurrency'
import type { AllocationTargetDTO, ActualPortfolioStateDTO, ActualHoldingDTO } from '../../../api/types'

interface Props {
  targets: AllocationTargetDTO[]
  holdings?: ActualHoldingDTO[]
  selectedPortfolioId: string
  onClose: () => void
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

type Currency = 'THB' | 'USD'

const ASSET_TYPES: [string, string][] = [
  ['Stock', 'หุ้น (Stock)'],
  ['Fund', 'กองทุนรวม (Fund)'],
  ['ETF', 'ETF'],
  ['Gold', 'ทอง (Gold)'],
  ['REIT', 'อสังหาฯ / REIT'],
  ['Crypto', 'คริปโต (Crypto)'],
  ['Bond', 'ตราสารหนี้ (Bond)'],
  [COOP, COOP_NAME],
]
const GOLD_SYMBOL = 'GOLD-99.99'
const COOP_PRICE = '10'
const INSUFFICIENT_CASH = /(?:Insufficient cash|เงินสดไม่พอ)/i

/** The currency this kind of asset is usually bought in: what the portfolio already holds of it decides. */
function usualCurrency(assetType: string, holdings: ActualHoldingDTO[]): Currency {
  if (assetType === 'Gold') return 'USD'
  if (assetType === 'Fund') return 'THB'
  const same = holdings.filter((h) => h.asset_type === assetType)
  return same.filter((h) => holdingCurrency(h) === 'USD').length * 2 > same.length ? 'USD' : 'THB'
}

const toCents = (amount: number) => Math.round(amount * 100 + 1e-6) / 100

export default function TradeModal({ targets, holdings, selectedPortfolioId, onClose, onSuccess }: Props) {
  const [symbol, setSymbol] = useState('')
  const [chosenType, setChosenType] = useState('Stock')
  const [action, setAction] = useState<'buy' | 'sell'>('buy')
  const [units, setUnits] = useState<string>('')
  const [price, setPrice] = useState<string>('')
  const [chosenCurrency, setChosenCurrency] = useState<Currency | null>(null)
  const [exchangeRate, setExchangeRate] = useState<string>('')
  const [date, setDate] = useState<string>(() => todayLocalDateString())
  const [notes, setNotes] = useState<string>('')
  const [chosenBucket, setChosenBucket] = useState<string>('')
  const [chosenPaidOutside, setChosenPaidOutside] = useState(false)

  // An asset already held keeps its own type, currency and bucket
  const held = holdings?.find((h) => h.asset_type !== 'Cash' && h.symbol.toUpperCase() === symbol.trim().toUpperCase())
  const assetType = held?.asset_type ?? chosenType
  const currency: Currency = held ? holdingCurrency(held) : isCoop(chosenType) ? 'THB' : chosenCurrency ?? usualCurrency(chosenType, holdings ?? [])
  const coop = isCoop(assetType)
  const paidOutsideCash = coop && action === 'buy' && chosenPaidOutside
  const bucketId = held ? held.bucket_id ?? '' : chosenBucket
  const typeOptions = ASSET_TYPES.some(([value]) => value === assetType)
    ? ASSET_TYPES
    : [...ASSET_TYPES, [assetType, assetType] as [string, string]]

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fxSource, setFxSource] = useState<string | null>(null)
  const [fetchingFx, setFetchingFx] = useState(false)

  const fetchFxForDate = async (targetDate: string) => {
    if (currency !== 'USD') return
    setFetchingFx(true)
    try {
      const res = await api.getFxRate(targetDate)
      // Never pre-fill a placeholder rate: it would be submitted as if the user typed it.
      if (res?.rate && res.source !== 'fallback') {
        setExchangeRate(res.rate.toFixed(4))
        setFxSource(res.source)
      } else {
        setFxSource('unavailable')
      }
    } catch {
      setFxSource('unavailable')
    } finally {
      setFetchingFx(false)
    }
  }

  // Cash as the server last told it: newer than the page's copy after a top-up or a refused trade
  const [cashNow, setCashNow] = useState<Partial<Record<Currency, number>>>({})
  const cashUsd = cashNow.USD ?? holdings?.find((h) => h.symbol === 'CASH_USD')?.units ?? 0
  const cashThb = cashNow.THB ?? holdings?.find((h) => h.symbol === 'CASH_THB')?.units ?? 0
  const tradeFx = currency === 'USD' && exchangeRate ? parseFloat(exchangeRate) : null
  const availableCash = currency === 'USD' ? cashUsd : cashThb
  const totalRequired = toCents((parseFloat(units) || 0) * (parseFloat(price) || 0))
  const missingAmount = Math.max(0, toCents(totalRequired - availableCash))

  const trade = (side: 'buy' | 'sell') =>
    api.executeTrade(
      {
        symbol: symbol.trim().toUpperCase(),
        asset_type: assetType,
        action: side,
        units: parseFloat(units),
        price: parseFloat(price),
        currency,
        exchange_rate: tradeFx,
        date: date || null,
        notes: notes.trim(),
        bucket_id: bucketId || null,
        paid_outside_cash: paidOutsideCash,
      },
      selectedPortfolioId
    )

  // A small difference is rounding, which the server allows too
  const heldUnits = held?.units ?? 0
  const overselling = action === 'sell' && !!symbol.trim() && (!held || parseFloat(units) > heldUnits + 1e-6)

  const noteCashFrom = (message: string) => {
    if (!INSUFFICIENT_CASH.test(message)) return
    const available = /available: ([\d,.]*\d)/.exec(message)?.[1]
    if (available) setCashNow((prev) => ({ ...prev, [currency]: Number(available.replace(/,/g, '')) }))
  }

  const handleQuickTopupAndBuy = async () => {
    if (!symbol.trim() || !units || !price) return
    setLoading(true)
    setError(null)
    let deposited = false
    try {
      // The deposit is its own transaction: if the buy then fails, a retry must not deposit it again
      if (missingAmount > 0) {
        const funded = await api.manageCashFlow({
          action: 'deposit',
          amount: missingAmount,
          currency,
          exchange_rate: tradeFx,
          date: date || null,
          notes: `Auto top-up for ${symbol.trim().toUpperCase()} buy trade`,
        }, selectedPortfolioId)
        deposited = true
        const balance = funded.holdings?.find((h) => h.symbol === `CASH_${currency}`)?.units
        setCashNow((prev) => ({ ...prev, [currency]: balance ?? availableCash + missingAmount }))
        onSuccess(funded)
      }
      const state = await trade('buy')
      onSuccess(state)
      onClose()
    } catch (err: any) {
      const message = err?.message || 'เติมเงินสดและสั่งซื้อไม่สำเร็จ'
      noteCashFrom(message)
      setError(deposited ? `ฝากเงินเข้าพอร์ตแล้ว แต่ยังซื้อไม่สำเร็จ: ${message}` : message)
    } finally {
      setLoading(false)
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!symbol.trim() || !units || !price) {
      setError('กรุณาระบุ Symbol, จำนวนหน่วย และราคาต่อหน่วย')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const state = await trade(action)
      onSuccess(state)
      onClose()
    } catch (err: any) {
      noteCashFrom(err?.message || '')
      setError(err?.message || 'บันทึกการเทรดไม่สำเร็จ')
    } finally {
      setLoading(false)
    }
  }

  const renderErrorNode = () => {
    if (!error) return null
    const isInsufficientCash = INSUFFICIENT_CASH.test(error) && action === 'buy'

    return (
      <div className="space-y-2">
        <div>{error}</div>
        {isInsufficientCash && (
          <button
            type="button"
            onClick={handleQuickTopupAndBuy}
            disabled={loading}
            className="mt-1 flex items-center justify-center gap-1.5 w-full rounded-xl bg-amber-600 px-3.5 py-2 text-xs font-bold text-white shadow-md hover:bg-amber-700 disabled:opacity-50 transition-colors cursor-pointer"
          >
            <span>💵</span>
            <span>
              {missingAmount > 0 && `เติมเงินสดเพิ่ม ${missingAmount.toFixed(2)} ${currency} & `}ยืนยันการซื้อทันที
            </span>
          </button>
        )}
      </div>
    )
  }

  return (
    <FormModal
      titleId="trade-modal-title"
      title="บันทึกคำสั่งซื้อ/ขายสินทรัพย์ (Trade Entry)"
      icon={<TradeIcon className="w-5 h-5 text-flow-blue" />}
      onClose={onClose}
      onSubmit={handleSubmit}
      error={renderErrorNode()}
      loading={loading}
      submitDisabled={overselling}
      submitText={action === 'buy' ? '✅ ยืนยันการซื้อ (BUY)' : '🚨 ยืนยันการขาย (SELL)'}
      submitClassName={action === 'buy' ? 'bg-emerald-600 hover:bg-emerald-700' : 'bg-rose-600 hover:bg-rose-700'}
    >
      <AvailableCash usd={cashUsd} thb={cashThb} />
      <div className="grid grid-cols-2 gap-3">
        <FormField label="ประเภทรายการ">
          <div className="flex rounded-xl bg-slate-100 p-1 font-bold">
            <button
              type="button"
              onClick={() => setAction('buy')}
              className={`flex-1 rounded-lg py-1.5 text-center transition-all ${
                action === 'buy' ? 'bg-emerald-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              ซื้อ (BUY)
            </button>
            <button
              type="button"
              onClick={() => setAction('sell')}
              className={`flex-1 rounded-lg py-1.5 text-center transition-all ${
                action === 'sell' ? 'bg-rose-600 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              ขาย (SELL)
            </button>
          </div>
        </FormField>

        <FormField label="สัญลักษณ์ / Ticker Symbol" required>
          <FormInput
            type="text"
            value={symbol}
            onChange={(e) => setSymbol(e.target.value)}
            placeholder="e.g. AAPL, PTT, NVDA"
            className="font-mono font-bold uppercase"
            required
          />
        </FormField>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <FormField label="ประเภทสินทรัพย์ (Asset Type)">
          <FormSelect
            value={assetType}
            disabled={!!held}
            aria-label="ประเภทสินทรัพย์"
            onChange={(e) => {
              setChosenType(e.target.value)
              if (isCoop(e.target.value) && !price) setPrice(COOP_PRICE)
              else if (coop && price === COOP_PRICE) setPrice('')
              // The one gold symbol prices are looked up under
              if (e.target.value === 'Gold' && !symbol.trim()) setSymbol(GOLD_SYMBOL)
              else if (e.target.value !== 'Gold' && symbol === GOLD_SYMBOL) setSymbol('')
            }}
          >
            {typeOptions.map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </FormSelect>
        </FormField>

        <FormField label="กลุ่มกลยุทธ์ (Bucket Assign)">
          <FormSelect
            value={bucketId}
            disabled={!!held}
            aria-label="กลุ่มกลยุทธ์"
            onChange={(e) => setChosenBucket(e.target.value)}
          >
            <option value="">-- ไม่ระบุกลุ่ม --</option>
            {targets.map((t) => (
              <option key={t.bucket_id} value={t.bucket_id}>
                {t.name}
              </option>
            ))}
          </FormSelect>
        </FormField>
      </div>

      {(held || coop || assetType === 'Gold') && (
        <p className="-mt-2 text-[11px] text-slate-500">
          {[
            held && 'มีในพอร์ตแล้ว จึงใช้ประเภท Bucket และสกุลเงินเดิม',
            coop && 'มูลค่าหุ้นสหกรณ์ใช้ราคาที่ซื้อล่าสุด ไม่ดึงราคาตลาด',
            assetType === 'Gold' && 'ทอง 1 หน่วย = 1 ออนซ์ทรอย ราคาเป็น USD',
          ].filter(Boolean).join(' · ')}
        </p>
      )}

      <div className="grid grid-cols-3 gap-3">
        <FormField label="จำนวนหน่วย (Units)" required>
          <FormInput
            type="number"
            step="any"
            min="0"
            value={units}
            onChange={(e) => setUnits(e.target.value)}
            placeholder="0.00"
            className="font-mono font-bold"
            required
          />
        </FormField>

        <FormField label="ราคาต่อหน่วย (Price)" required>
          <FormInput
            type="number"
            step="any"
            min="0"
            value={price}
            onChange={(e) => setPrice(e.target.value)}
            placeholder="0.00"
            className="font-mono font-bold"
            required
          />
        </FormField>

        <FormField label="สกุลเงิน (Currency)">
          <FormSelect
            value={currency}
            disabled={!!held || coop}
            aria-label="สกุลเงิน"
            onChange={(e) => setChosenCurrency(e.target.value as Currency)}
            className="font-bold"
          >
            <option value="THB">THB (฿)</option>
            <option value="USD">USD ($)</option>
          </FormSelect>
        </FormField>
      </div>

      {coop && action === 'buy' && (
        <div className="space-y-1">
          <label className="inline-flex cursor-pointer select-none items-center gap-2 text-xs font-semibold text-slate-700">
            <input
              type="checkbox"
              checked={chosenPaidOutside}
              onChange={(e) => setChosenPaidOutside(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-flow-blue focus:ring-flow-blue"
            />
            <span>หักจากเงินเดือน / ยอดยกมา</span>
          </label>
          {paidOutsideCash && (
            <p className="text-[11px] text-slate-500">
              เงินสดในพอร์ตไม่เปลี่ยน และระบบบันทึกเงินฝากยอดเดียวกันให้
              {date && date < todayLocalDateString() && ' กราฟมูลค่าพอร์ตของวันที่ผ่านมาจะไม่เปลี่ยนตาม'}
            </p>
          )}
        </div>
      )}

      {action === 'sell' && symbol.trim() && (
        <p
          role={overselling ? 'alert' : undefined}
          className={`-mt-1 text-xs font-semibold ${overselling ? 'text-rose-700' : 'text-slate-600'}`}
        >
          {held
            ? `มีอยู่ ${heldUnits.toLocaleString('en-US', { maximumFractionDigits: 8 })} หน่วย${overselling ? ' กรอกขายเกินที่มี' : ''}`
            : `ไม่มี ${symbol.trim().toUpperCase()} ในพอร์ตนี้`}
        </p>
      )}

      {currency === 'USD' && (
        <FormField
          label="อัตราแลกเปลี่ยน (USD/THB)"
          hint={
            fetchingFx
              ? '⏳ กำลังดึงเรทอัตราแลกเปลี่ยน...'
              : fxSource === 'unavailable'
              ? '⚠️ ดึงเรทจริงไม่ได้ — กรุณากรอกอัตราแลกเปลี่ยนเอง'
              : fxSource
              ? `* เรท (${fxSource}): ${exchangeRate || '-'} THB/USD`
              : '* ว่างไว้เพื่อใช้เรทตลาดปัจจุบันอัตโนมัติจากระบบ'
          }
        >
          <div className="relative">
            <FormInput
              type="number"
              step="any"
              min="0"
              value={exchangeRate}
              onChange={(e) => {
                setExchangeRate(e.target.value)
                setFxSource('manual')
              }}
              placeholder="e.g. 34.50"
              className="font-mono pr-16"
            />
            <button
              type="button"
              onClick={() => fetchFxForDate(date)}
              disabled={fetchingFx}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded-lg bg-slate-100 hover:bg-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-600 disabled:opacity-50 transition-colors"
            >
              {fetchingFx ? '⏳' : '🔄 ดึงเรท'}
            </button>
          </div>
        </FormField>
      )}

      <div className="grid grid-cols-2 gap-3">
        <FormField label="วันที่ทำรายการ">
          <FormInput
            type="date"
            max={todayLocalDateString()}
            value={date}
            onChange={(e) => {
              const newDate = e.target.value
              setDate(newDate)
              if (currency === 'USD' && newDate) {
                fetchFxForDate(newDate)
              }
            }}
            className="font-medium"
          />
        </FormField>

        <FormField label="บันทึกเพิ่มเติม (Notes)">
          <FormInput
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="เหตุผลในการเทรด..."
          />
        </FormField>
      </div>
    </FormModal>
  )
}
