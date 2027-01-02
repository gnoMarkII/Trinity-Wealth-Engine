import type { MarginCycleDTO } from '../../api/types'
import { useMarginCycle } from '../../hooks/useMarginCycle'
import { times, usualPe } from '../../lib/marginCycle'

type Earnings = NonNullable<MarginCycleDTO['earnings']>
const PROFIT: Record<NonNullable<Earnings['profit_now']>, string> = {
  above_usual: 'กำไรสูงกว่าปกติ', near_usual: 'กำไรใกล้ระดับปกติ', below_usual: 'กำไรต่ำกว่าปกติ', loss: 'ตอนนี้ขาดทุน',
}

/** Under the name of a stock whose margin comes and goes, because its P/E misleads at both ends. Yellow only where it
 * looks too cheap, and never red: nobody knows when the profit turns. */
export function CyclicalNotice({ ticker, market, onShowPast }: { ticker: string; market: string; onShowPast: () => void }) {
  const found = useMarginCycle(ticker, market === 'US')
  if (!found?.is_cyclical) return null
  const earnings = found.earnings
  const profit = earnings?.profit_now
  const usual = earnings && usualPe(earnings)
  const isHigh = profit === 'above_usual'
  return (
    <section aria-label="ลักษณะธุรกิจ" className={`max-w-xl rounded-xl border px-3.5 py-2.5 text-sm leading-relaxed ${isHigh ? 'border-amber-300 bg-amber-50 text-amber-950' : 'border-edge bg-surface-2 text-slate-800'}`}>
      <p className="font-semibold">{isHigh && <span aria-hidden="true">⚠ </span>}หุ้นวัฏจักร{profit && ` · ${PROFIT[profit]}`}</p>
      {isHigh && <p><strong>P/E {times(earnings!.pe_now!)} เท่าอาจดูถูกเกินจริง</strong> ถ้ากำไรกลับสู่ระดับปกติ P/E จะเป็น {usual}</p>}
      {profit === 'below_usual' && <p>P/E {times(earnings!.pe_now!)} เท่าอาจดูแพงเกินจริง ถ้ากำไรกลับสู่ระดับปกติ P/E จะเป็น {usual} แต่ไม่รู้ว่าจะฟื้นเมื่อไร</p>}
      {profit === 'loss' && <p>ใช้ P/E ไม่ได้ในช่วงนี้ และไม่รู้ว่ากำไรจะฟื้นเมื่อไร</p>}
      <p className={`text-xs ${isHigh ? 'text-amber-900' : 'text-slate-600'}`}>
        อัตรากำไรเคยลดแรงมาแล้ว {found.falls.length} ครั้ง{' '}
        <button type="button" onClick={onShowPast} className="rounded py-1 font-semibold text-sky-800 underline underline-offset-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45">
          ดูรอบที่ผ่านมา
        </button>
      </p>
    </section>
  )
}
