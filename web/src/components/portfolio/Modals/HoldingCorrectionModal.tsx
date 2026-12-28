import { useState } from 'react'
import FormModal, { FormField, FormInput, FormSelect } from './FormModal'
import Modal from '../../ui/Modal'
import { EditIcon } from '../icons/PortfolioIcons'
import { api } from '../../../api/client'
import type { AllocationTargetDTO, ActualHoldingDTO, ActualPortfolioStateDTO } from '../../../api/types'
import { westernDay } from '../../../lib/dateFormat'
import { COOP, COOP_NAME, isCoop } from '../../../lib/coop'
import { holdingCurrency } from '../../../lib/holdingCurrency'
import { isPvdHolding, isValidIsoDate } from '../../../lib/pvdPresentation'

interface Props {
  portfolioId: string
  holding: ActualHoldingDTO
  targets: AllocationTargetDTO[]
  onClose: () => void
  onSuccess: (state: ActualPortfolioStateDTO) => void
}

export default function HoldingCorrectionModal({ portfolioId, holding, targets, onClose, onSuccess }: Props) {
  const initialUnits = holding.units.toString()
  const [units, setUnits] = useState<string>(initialUnits)
  // The cost is kept in the currency the holding was paid for in; dollars win when both are known.
  const currency = holdingCurrency(holding)
  const initialAvgCost = (holding.avg_cost_usd ?? holding.avg_cost_thb ?? 0).toString()
  const [avgCost, setAvgCost] = useState<string>(initialAvgCost)
  const initialDividend = holding.accumulated_dividend_thb?.toString() ?? ''
  const [accumulatedDividendThb, setAccumulatedDividendThb] = useState<string>(initialDividend)
  const [assetType, setAssetType] = useState<string>(holding.asset_type || 'Stock')
  const [bucketId, setBucketId] = useState<string>(holding.bucket_id || '')
  const [reason, setReason] = useState<string>('ปรับปรุงข้อมูลพอร์ต (Correction)')
  // Entered as percent (e.g. 15); blank keeps the currency default (THB 10% / USD 15%).
  const initialWithholdingPct =
    holding.dividend_withholding_rate !== null && holding.dividend_withholding_rate !== undefined
      ? String(Math.round(holding.dividend_withholding_rate * 10000) / 100)
      : ''
  const [withholdingPct, setWithholdingPct] = useState<string>(initialWithholdingPct)
  // '' = automatic (derived from cost currency); mirrors backend is_listed_security.
  const initialMarket = holding.market ?? ''
  const [market, setMarket] = useState<string>(initialMarket)
  const isListedType = !/(cash|fund|gold|bond|pvd|rmf|ssf|thaiesg|coop)/i.test(assetType)

  const [loading, setLoading] = useState(false)
  // Manual dividend mode: a hand-set total that sync skips; resuming re-derives it from the rounds.
  const isManualDividend = holding.dividend_source === 'manual'
  const [resumeDividendSync, setResumeDividendSync] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (isPvdHolding(holding)) {
      setError('ยอด PVD อัปเดตจาก Statement จึงแก้ไขรายกองไม่ได้')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const state = await api.editHolding(holding.symbol, {
        // Only what was changed is sent: a new bucket must not rewrite the cost.
        units: units !== '' && units !== initialUnits ? parseFloat(units) : null,
        avg_cost: avgCost !== '' && avgCost !== initialAvgCost ? parseFloat(avgCost) : null,
        accumulated_dividend_thb:
          !resumeDividendSync && accumulatedDividendThb !== '' && accumulatedDividendThb !== initialDividend
            ? parseFloat(accumulatedDividendThb)
            : null,
        resume_dividend_sync: resumeDividendSync,
        asset_type: assetType || null,
        bucket_id: bucketId || null,
        reset_bucket: bucketId === '' && Boolean(holding.bucket_id),
        dividend_withholding_rate:
          withholdingPct !== '' && withholdingPct !== initialWithholdingPct ? parseFloat(withholdingPct) / 100 : null,
        // Clearing a previously set rate returns to the currency default (THB 10% / USD 15%).
        reset_dividend_withholding_rate: withholdingPct === '' && initialWithholdingPct !== '',
        market: isListedType && market !== '' && market !== initialMarket ? (market as 'TH' | 'US') : null,
        reset_market: isListedType && market === '' && initialMarket !== '',
        reason: reason.trim(),
      }, portfolioId)
      onSuccess(state)
      onClose()
    } catch (err: any) {
      setError(err?.message || 'ปรับปรุงข้อมูล Holding ไม่สำเร็จ')
    } finally {
      setLoading(false)
    }
  }

  if (isPvdHolding(holding)) {
    const asOfDate = holding.pvd_valuation?.as_of_date
    return (
      <Modal titleId="correction-modal-title" onClose={onClose} panelClassName="max-w-md rounded-2xl border border-teal-100 bg-white p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 id="correction-modal-title" className="text-base font-bold text-slate-900">ข้อมูล PVD แบบอ่านอย่างเดียว</h2>
            <p className="mt-1 font-mono text-sm text-teal-800">{holding.symbol}</p>
          </div>
          <button type="button" onClick={onClose} className="text-slate-500 hover:text-slate-700" aria-label="ปิดหน้าต่าง">✕</button>
        </div>
        <p className="mt-4 rounded-lg border border-teal-100 bg-teal-50 p-3 text-sm text-teal-900">
          ยอด PVD อัปเดตจาก Statement จึงแก้ไขรายกองไม่ได้
        </p>
        <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
          <dt className="text-slate-500">หน่วย</dt><dd className="text-right font-mono">{holding.units.toLocaleString()}</dd>
          <dt className="text-slate-500">มูลค่า</dt><dd className="text-right font-mono">{holding.market_value_thb.toLocaleString()}</dd>
          <dt className="text-slate-500">วันที่ Statement</dt>
          <dd className="text-right font-mono">{isValidIsoDate(asOfDate) ? westernDay(asOfDate) : 'ไม่ทราบวันที่ Statement'}</dd>
        </dl>
        <div className="mt-5 flex justify-end">
          <button type="button" onClick={onClose} className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50">ปิด</button>
        </div>
      </Modal>
    )
  }

  return (
    <FormModal
      titleId="correction-modal-title"
      title={
        <>
          <span>แก้ไขข้อมูลรายตัว: </span>
          <span className="text-flow-blue font-mono">{holding.symbol}</span>
        </>
      }
      icon={<EditIcon className="w-5 h-5 text-flow-blue" />}
      onClose={onClose}
      onSubmit={handleSubmit}
      error={error}
      loading={loading}
      submitText="💾 บันทึกการปรับปรุง"
      submitClassName="bg-flow-blue hover:bg-sky-600"
      panelClassName="max-w-md rounded-2xl border border-sky-100 bg-white p-6 shadow-2xl"
    >
      <div className="grid grid-cols-2 gap-3">
        <FormField label="จำนวนหน่วย (Units)" required>
          <FormInput
            type="number"
            step="any"
            min="0"
            value={units}
            onChange={(e) => setUnits(e.target.value)}
            className="font-bold"
            required
          />
        </FormField>

        <FormField
          label={`ต้นทุนเฉลี่ยต่อหน่วย (${currency})`}
          required
        >
          <FormInput
            type="number"
            step="any"
            min="0"
            value={avgCost}
            onChange={(e) => setAvgCost(e.target.value)}
            aria-label={`ต้นทุนเฉลี่ยต่อหน่วย (${currency})`}
            className="font-bold"
            required
          />
        </FormField>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <FormField label="ประเภทสินทรัพย์">
          <FormSelect
            value={assetType}
            onChange={(e) => setAssetType(e.target.value)}
          >
            <option value="Stock">หุ้น (Stock)</option>
            <option value="Fund">กองทุนรวม (Fund)</option>
            <option value="ETF">ETF</option>
            <option value="Gold">ทอง (Gold)</option>
            <option value="REIT">อสังหาฯ / REIT</option>
            <option value="Crypto">คริปโต (Crypto)</option>
            <option value="Bond">ตราสารหนี้ (Bond)</option>
            {(currency === 'THB' || isCoop(assetType)) && <option value={COOP}>{COOP_NAME}</option>}
          </FormSelect>
        </FormField>

        <FormField label="กลุ่มกลยุทธ์ (Bucket)">
          <FormSelect
            value={bucketId}
            onChange={(e) => setBucketId(e.target.value)}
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

      <FormField
        label="เงินปันผลสะสม (Accumulated Dividend THB)"
        hint="แก้ยอดนี้แล้วหุ้นตัวนี้จะเข้าโหมด manual — การ sync ปันผลจะไม่เขียนทับ"
      >
        <FormInput
          type="number"
          step="any"
          value={accumulatedDividendThb}
          onChange={(e) => setAccumulatedDividendThb(e.target.value)}
          disabled={resumeDividendSync}
          aria-label="เงินปันผลสะสม (THB)"
          className="font-mono"
        />
      </FormField>

      {isManualDividend && (
        <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={resumeDividendSync}
            onChange={(e) => setResumeDividendSync(e.target.checked)}
            className="rounded border-slate-300 text-flow-blue focus:ring-flow-blue w-4 h-4"
          />
          <span>กลับไปใช้ยอดจาก sync (คำนวณจากรายการปันผลแทนยอดที่แก้เอง)</span>
        </label>
      )}

      <FormField label={`ภาษีหัก ณ ที่จ่ายปันผล (%) — เว้นว่าง = ค่าเริ่มต้น ${isCoop(assetType) ? '0%' : 'THB 10% / USD 15%'}`}>
        <FormInput
          type="number"
          step="any"
          min="0"
          max="100"
          value={withholdingPct}
          onChange={(e) => setWithholdingPct(e.target.value)}
          className="font-mono"
          aria-label="ภาษีหัก ณ ที่จ่ายปันผล (%)"
        />
      </FormField>

      {isListedType && (
        <FormField label="ตลาดที่จดทะเบียน — ใช้ดึงปันผลและข้อมูลตลาด">
          <FormSelect
            value={market}
            onChange={(e) => setMarket(e.target.value)}
            aria-label="ตลาดที่จดทะเบียน"
          >
            <option value="">อัตโนมัติ (ตามสกุลเงินต้นทุน)</option>
            <option value="TH">ไทย (SET)</option>
            <option value="US">สหรัฐฯ (US)</option>
          </FormSelect>
        </FormField>
      )}

      <FormField label="เหตุผลในการแก้ไข (Audit Reason)" required>
        <FormInput
          type="text"
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          required
        />
      </FormField>
    </FormModal>
  )
}
