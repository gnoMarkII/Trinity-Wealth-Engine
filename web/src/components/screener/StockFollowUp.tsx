import { useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { AccountsCheckDTO, PortfolioFitDTO, ScreenerStockDTO, StockFitDTO } from '../../api/types'
import { formatThaiShortDate } from '../../lib/dateFormat'
import Button from '../ui/Button'
import { formatAccountsAmount } from './screenerLabels'

const baht = (value: number) => `฿${Math.round(value).toLocaleString('en-US')}`

/** Only what should make the reader stop; the rest is in the detail. */
export function FitNotes({ fit }: { fit?: StockFitDTO }) {
  if (!fit) return null
  const notes = [
    fit.policy_fit === 'fail' && { text: 'ชนข้อห้ามของคุณ', tone: 'text-rose-700' },
    fit.capacity_status === 'constrained' && { text: 'พอร์ตเต็มเพดานแล้ว', tone: 'text-amber-800' },
    fit.direct_value_thb > 0 && { text: `ถืออยู่แล้ว ${fit.weight_pct.toFixed(1)}% (รวมในกองทุน)`, tone: 'text-sky-800' },
  ].filter((n) => n !== false)
  return notes.map((n) => <div key={n.text} className={`text-[11px] font-semibold ${n.tone}`}>{n.text}</div>)
}

function policyText(fit: StockFitDTO, portfolio: PortfolioFitDTO) {
  if (!portfolio.has_confirmed_policy) return 'ยังไม่มีหลักลงทุนที่ยืนยันแล้ว จึงยังตรวจไม่ได้'
  return fit.policy_fit === 'fail' ? 'ชนข้อห้ามที่ตั้งไว้' : 'ไม่ชนชื่อหุ้นหรือ sector ที่ห้ามไว้'
}

function roomText(fit: StockFitDTO, portfolio: PortfolioFitDTO) {
  if (fit.capacity_status === 'not_applicable') return 'พอร์ตยังไม่มีมูลค่า'
  if (fit.issuer_room_thb == null || fit.sector_room_thb == null) return 'ยังไม่รู้ เพราะข้อมูลในกองทุนไม่พอ'
  const bySector = fit.sector_room_thb < fit.issuer_room_thb
  const cap = bySector ? `sector ไม่เกิน ${portfolio.sector_cap_pct}% ค่าเริ่มต้นของระบบ` : `หุ้นเดียวไม่เกิน ${portfolio.single_stock_cap_pct}%${portfolio.cap_is_investors_own ? ' ตามหลักลงทุนของคุณ' : ' ค่าเริ่มต้นของระบบ'}`
  const room = Math.min(fit.sector_room_thb, fit.issuer_room_thb)
  return room <= 0 ? `เต็มแล้ว (${cap})` : `ไม่เกิน ${baht(room)} (${cap})`
}

function fundText(fit: StockFitDTO) {
  if (fit.indirect_value_thb <= 0) return 'ไม่พบในหุ้นหลักที่กองทุนเปิดเผย'
  return `อย่างน้อย ${baht(fit.indirect_value_thb)} (${fit.through_funds.join(', ')})`
}

export function PortfolioFitDetail({ fit, portfolio, failed }: { fit?: StockFitDTO; portfolio: PortfolioFitDTO | null; failed: boolean }) {
  const rows: Array<[string, string]> =
    fit && portfolio
      ? [
          ['ข้อห้าม', policyText(fit, portfolio)],
          ['พื้นที่ที่ถือเพิ่มได้', roomText(fit, portfolio)],
          ['ถือตรง', fit.direct_value_thb > 0 ? baht(fit.direct_value_thb) : 'ไม่ได้ถือ'],
          ['ถือผ่านกองทุน', fundText(fit)],
        ]
      : []
  return (
    <section>
      <h3 className="text-xs font-bold text-slate-800">เทียบกับพอร์ต</h3>
      {rows.length > 0 ? (
        <dl className="mt-2 space-y-1.5 text-xs">
          {rows.map(([label, value]) => (
            <div key={label} className="flex justify-between gap-3">
              <dt className="shrink-0 text-slate-600">{label}</dt>
              <dd className="text-right text-slate-900">{value}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="mt-2 text-xs text-slate-600">{failed ? 'เทียบกับพอร์ตไม่สำเร็จ' : 'กำลังเทียบกับพอร์ต...'}</p>
      )}
      {portfolio?.fund_holdings_known_pct != null && (
        <p className="mt-2 text-[11px] text-slate-500">
          กองทุนเปิดเผยหุ้นที่ถือราว {Math.round(portfolio.fund_holdings_known_pct)}% ของเงินในกองทุน ยอดจริงอาจสูงกว่านี้ และยังไม่นับว่ามีเงินสดพอไหม
        </p>
      )}
    </section>
  )
}

const FIGURES = { revenue: 'รายได้', net_income: 'กำไรสุทธิ' }

const VERDICTS: Record<AccountsCheckDTO['status'], { text: string; tone: string }> = {
  matches: { text: 'ตรงกับงบที่ยื่นต่อ SEC (ต่างไม่เกิน 5%)', tone: 'text-emerald-700' },
  differs: { text: 'ต่างจากงบที่ยื่นต่อ SEC เกิน 5% ควรเปิดงบดูก่อน', tone: 'text-amber-900' },
  not_comparable: { text: 'ยังเทียบไม่ได้ เพราะไม่มีตัวเลขของปีหรือสกุลเงินเดียวกัน', tone: 'text-slate-700' },
  no_sec_data: { text: 'ไม่มีงบจาก SEC ให้เทียบ ควรดูงบจากเว็บไซต์บริษัท', tone: 'text-slate-700' },
}

const change = (pct: number | null | undefined) => (pct == null ? '' : ` (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}% จากปีก่อน)`)

function AccountsResult({ result, currency }: { result: AccountsCheckDTO; currency: string }) {
  const verdict = VERDICTS[result.status]
  const quarter = result.latest_quarter
  return (
    <div className="mt-2 space-y-2 text-xs">
      <p className={`font-semibold ${verdict.tone}`}>{verdict.text}</p>
      {result.figures.some((f) => f.matches != null) && (
        <table className="w-full">
          <thead className="text-[11px] text-slate-500">
            <tr>
              <th scope="col" className="text-left font-normal">ปีถึง {formatThaiShortDate(result.fiscal_end)}</th>
              <th scope="col" className="text-right font-normal">ใช้จัดอันดับ</th>
              <th scope="col" className="text-right font-normal">SEC</th>
            </tr>
          </thead>
          <tbody>
            {result.figures.filter((f) => f.matches != null).map((f) => (
              <tr key={f.name}>
                <th scope="row" className="text-left font-normal text-slate-600">{FIGURES[f.name]}</th>
                <td className="text-right font-mono tabular-nums">{formatAccountsAmount(f.used, currency)}</td>
                <td className="text-right font-mono tabular-nums">{formatAccountsAmount(f.filed, currency)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {result.is_financial && <p className="text-[11px] text-slate-500">ไม่เทียบรายได้ของธนาคารและประกัน เพราะแต่ละแหล่งนับรายได้ต่างกัน</p>}
      {result.newer_fiscal_end && (
        <p className="text-amber-900">มีงบปีใหม่ถึง {formatThaiShortDate(result.newer_fiscal_end)} แล้ว แต่อันดับยังใช้งบปีก่อนหน้า</p>
      )}
      {quarter && (
        <p className="text-slate-700">
          ไตรมาสล่าสุดถึง {formatThaiShortDate(quarter.end)}:
          {quarter.revenue != null && ` รายได้ ${formatAccountsAmount(quarter.revenue, currency)}${change(quarter.revenue_change_pct)}`}
          {quarter.net_income != null && ` กำไรสุทธิ ${formatAccountsAmount(quarter.net_income, currency)}${change(quarter.net_income_change_pct)}`}
        </p>
      )}
    </div>
  )
}

export function AccountsCheck({ stock }: { stock: ScreenerStockDTO }) {
  const [result, setResult] = useState<AccountsCheckDTO | null>(null)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')

  const check = async () => {
    setChecking(true)
    setError('')
    try {
      setResult(await api.checkScreenerAccounts(stock.symbol))
    } catch (err) {
      const gone = err instanceof ApiError && err.status === 404
      setError(gone ? 'หุ้นนี้ไม่อยู่ในอันดับล่าสุดแล้ว' : 'ดึงงบไม่สำเร็จ ลองใหม่อีกครั้งในอีกสักครู่')
    } finally {
      setChecking(false)
    }
  }

  return (
    <section>
      <h3 className="text-xs font-bold text-slate-800">ตรวจงบก่อนตัดสินใจ</h3>
      <div aria-live="polite">
        {result && <AccountsResult result={result} currency={stock.reporting_currency ?? 'USD'} />}
        {checking && (
          <p className="mt-2 text-xs text-slate-600">กำลังดึงงบจาก SEC ปกติไม่เกินครึ่งนาที ธนาคารและบริษัทใหญ่บางแห่งอาจใช้หลายนาทีในครั้งแรก</p>
        )}
        {error && <p className="mt-2 text-xs font-semibold text-rose-700">{error}</p>}
      </div>
      {!result && !checking && (
        <Button className="mt-2" size="sm" variant="secondary" onClick={check}>เทียบกับงบ SEC</Button>
      )}
    </section>
  )
}
