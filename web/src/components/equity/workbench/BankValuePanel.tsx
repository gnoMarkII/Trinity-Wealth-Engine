import type { ReactNode } from 'react'
import type { ReverseDCFResultDTO } from '../../../api/types'

const pct = (value: number, digits = 1) => `${value.toFixed(digits)}%`

function Row({ label, detail, children }: { label: string; detail?: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5">
      <dt className="min-w-0 text-slate-600">
        {label}
        {detail && <span className="block text-xs text-slate-500">{detail}</span>}
      </dt>
      <dd className="shrink-0 text-right font-semibold tabular-nums text-slate-900">{children}</dd>
    </div>
  )
}

/** How wide the value of a bank, insurer or other lender is, and what it rests on. Shown for one without a value too. */
export function BankValuePanel({ reverseDcf, currency }: { reverseDcf?: ReverseDCFResultDTO | null; currency: string }) {
  const basis = reverseDcf?.bank_value_basis
  if (basis?.cost_of_equity_pct == null) return null

  const money = (value: number) => `${currency}${value.toFixed(2)}`
  const today = reverseDcf?.alternative_intrinsic_value
  const reported = basis.reported_roe_pct
  const used = basis.used_roe_pct
  const isAdjusted = reported != null && used != null && pct(reported) !== pct(used)
  const hasCountryRisk = basis.country_risk_premium_pct !== 0

  return (
    <section aria-label="ที่มาของมูลค่าจากทุนต่อหุ้น" className="rounded-xl border border-edge/70 bg-surface/70 p-4 text-sm shadow-sm">
      <h3 className="font-semibold text-slate-900">ที่มาของมูลค่าจากทุนต่อหุ้น</h3>
      {basis.values_disagree && (
        <p className="mt-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-amber-900">
          กำไรปีล่าสุดกับกำไรเฉลี่ย 3 ปีให้มูลค่าคนละฝั่งของราคา จึงยังบอกไม่ได้ว่าถูกหรือแพง
        </p>
      )}
      <div className={`mt-2 grid gap-x-8 ${today != null ? 'md:grid-cols-2' : ''}`}>
        {today != null && (
          <dl className="divide-y divide-edge/40">
            <Row label="มูลค่าวันนี้ จากกำไรปีล่าสุด">{money(today)}</Row>
            {basis.value_low != null && basis.value_high != null && (
              <Row label="ช่วงมูลค่า" detail="ถ้าต้นทุนเงินทุนต่างไป ±1 จุด">
                {money(basis.value_low)} – {money(basis.value_high)}
              </Row>
            )}
            {basis.value_on_average_roe != null && basis.average_roe_pct != null && (
              <Row label="ถ้าใช้กำไรเฉลี่ย 3 ปี" detail={`ROE ตามงบ ${pct(basis.average_roe_pct)}`}>
                {money(basis.value_on_average_roe)}
              </Row>
            )}
            {basis.book_value_per_share != null && <Row label="ทุนต่อหุ้น">{money(basis.book_value_per_share)}</Row>}
          </dl>
        )}
        <dl className="divide-y divide-edge/40">
          <Row
            label="ต้นทุนเงินทุน"
            detail={`พันธบัตรรัฐบาล 10 ปี ${pct(basis.risk_free_rate_pct, 2)} + beta ${basis.beta?.toFixed(2)} × ${pct(basis.equity_risk_premium_pct, 2)}${hasCountryRisk ? ' + ความเสี่ยงประเทศ' : ''}`}
          >
            {pct(basis.cost_of_equity_pct)}
          </Row>
          {hasCountryRisk && (
            <Row label={`ความเสี่ยงประเทศ (${basis.country})`}>{pct(basis.country_risk_premium_pct, 2)}</Row>
          )}
          {used != null && reported != null && (
            <Row
              label="กำไรต่อทุน (ROE) ที่ใช้"
              detail={isAdjusted ? `ตามงบ ${pct(reported)} หลังตัดเงินเฟ้อส่วนที่สูงกว่าสหรัฐฯ` : undefined}
            >
              {pct(used)}
            </Row>
          )}
        </dl>
      </div>
    </section>
  )
}
