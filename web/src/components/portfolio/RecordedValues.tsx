import { useMemo, useState } from 'react'
import type { PerformanceSnapshotDTO } from '../../api/types'
import { useRecordedDays } from '../../hooks/useRecordedDays'
import { baht, longDay, signedBaht } from '../../lib/yearlyReport'
import ValueChart from '../charts/ValueChart'
import { ChevronDownIcon } from '../ui/AppIcons'

/** Not all of the profit: what was sold before a day is no longer in its value and cost. */
const PROFIT_NAME = 'กำไรที่ยังไม่ขาย'

function Table({ rows }: { rows: PerformanceSnapshotDTO[] }) {
  return (
    <div className="mt-2 max-h-96 overflow-auto">
      <table className="w-full text-right text-xs tabular-nums text-slate-700">
        <thead className="sticky top-0 bg-white align-bottom text-slate-500">
          <tr>
            <th scope="col" className="py-2 pr-2 text-left font-medium sm:pr-3">วันที่บันทึก</th>
            <th scope="col" className="px-1.5 py-2 font-medium sm:px-3">มูลค่า</th>
            <th scope="col" className="px-1.5 py-2 font-medium sm:px-3">ต้นทุน</th>
            <th scope="col" className="px-1.5 py-2 font-medium sm:px-3">{PROFIT_NAME}</th>
            <th scope="col" className="py-2 pl-1.5 font-medium sm:pl-3">เงินสด</th>
          </tr>
        </thead>
        <tbody>
          {rows.toReversed().map((row) => (
            <tr key={row.Date} className="border-t border-sky-50">
              <th scope="row" className="whitespace-nowrap py-1.5 pr-2 text-left font-normal sm:pr-3">{longDay(row.Date)}</th>
              <td className="px-1.5 py-1.5 sm:px-3">{baht(row.Total_NAV)}</td>
              <td className="px-1.5 py-1.5 sm:px-3">{baht(row.Total_Cost)}</td>
              <td className="px-1.5 py-1.5 sm:px-3">{signedBaht(row.Unrealized_PnL)}</td>
              <td className="py-1.5 pl-1.5 sm:pl-3">{row.Cash_Balance ? baht(row.Cash_Balance) : '–'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

interface Props {
  portfolioId: string
  /** Any change to it reads the values again. */
  portfolio: unknown
  /** The table starts after this day. */
  after?: string | undefined
  /** Last day in the table. */
  until?: string | undefined
  /** Draws the values too, for a portfolio without a report. */
  withChart?: boolean
}

/** What was recorded each day, in a table that is read once it is opened. */
export default function RecordedValues({ portfolioId, portfolio, after = '', until, withChart = false }: Props) {
  const [open, setOpen] = useState(false)
  const { rows, failed } = useRecordedDays(portfolioId, withChart || open, portfolio)
  const values = useMemo(
    () => (rows ?? []).map((row) => ({ day: row.Date, value: row.Total_NAV, money: row.Total_Cost })),
    [rows],
  )
  const listed = rows?.filter(({ Date: day }) => day > after && (!until || day <= until))

  if (withChart && rows?.length === 0) return null
  return (
    <div>
      {withChart && values.length > 1 && (
        <div className="mb-4">
          <ValueChart rows={values} moneyName="ต้นทุน" profitName={PROFIT_NAME} />
        </div>
      )}
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1 text-xs font-semibold text-slate-600 hover:text-slate-900"
      >
        <ChevronDownIcon className={`h-3.5 w-3.5 transition-transform ${open ? '' : '-rotate-90'}`} aria-hidden="true" />
        ตารางรายวัน (มูลค่า ต้นทุน เงินสด)
      </button>
      {open && listed && listed.length > 0 && <Table rows={listed} />}
      {open && listed?.length === 0 && <p className="mt-2 text-xs text-slate-500">ช่วงนี้ไม่มีวันที่ระบบบันทึกไว้</p>}
      {(open || withChart) && !rows && (
        <p role="status" className="mt-2 text-xs text-slate-500">
          {failed ? 'โหลดมูลค่าที่บันทึกไว้ไม่สำเร็จ' : 'กำลังโหลด...'}
        </p>
      )}
    </div>
  )
}
