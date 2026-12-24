import { Fragment, useMemo } from 'react'
import type { PortfolioFitDTO, ScreenerStockDTO, StockFitDTO } from '../../api/types'
import { formatThaiShortDate } from '../../lib/dateFormat'
import { BoltStrategyIcon, CheckSmallIcon, ChevronDownIcon, ChevronUpIcon, StarIcon } from '../ui/AppIcons'
import { AccountsCheck, FitNotes, PortfolioFitDetail } from './StockFollowUp'
import { SECTORS, factorLabel, flagInfo, formatMarketCap, keyFigures, strengths, symbolKey } from './screenerLabels'

interface Props {
  stocks: ScreenerStockDTO[]
  watchlisted: ReadonlySet<string>
  portfolioFit: PortfolioFitDTO | null
  portfolioFitFailed: boolean
  /** Symbol whose details are open. */
  open: string | null
  onOpenChange: (symbol: string | null) => void
  onAddToWatchlist: (stock: ScreenerStockDTO) => void
  onAnalyze: (stock: ScreenerStockDTO) => void
}

const FOCUS = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45'

function Flags({ names }: { names: string[] }) {
  const warningsFirst = [...names].sort((a, b) => Number(flagInfo(b).warn) - Number(flagInfo(a).warn))
  return (
    <ul className="flex flex-wrap gap-1">
      {warningsFirst.map((name) => {
        const { label, hint, warn } = flagInfo(name)
        return (
          <li
            key={name}
            title={hint}
            className={`whitespace-nowrap rounded-md border px-1.5 py-0.5 text-[11px] font-semibold ${
              warn ? 'border-amber-200 bg-amber-50 text-amber-900' : 'border-slate-200 bg-slate-50 text-slate-600'
            }`}
          >
            {label}
          </li>
        )
      })}
    </ul>
  )
}

interface DetailProps {
  stock: ScreenerStockDTO
  fit?: StockFitDTO
  portfolioFit: PortfolioFitDTO | null
  portfolioFitFailed: boolean
}

function StockDetail({ stock, fit, portfolioFit, portfolioFitFailed }: DetailProps) {
  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <section>
        <h3 className="text-xs font-bold text-slate-800">
          ที่มาของคะแนน <span className="font-normal text-slate-500">(100 = ดีสุดใน sector)</span>
        </h3>
        <ul className="mt-2 space-y-1.5">
          {stock.factors.map((f) => (
            <li key={f.name} className="grid grid-cols-[minmax(0,1fr)_5rem_2.5rem] items-center gap-2 text-xs">
              <span className="text-slate-700">
                {factorLabel(f.name)} <span className="text-slate-500">· น้ำหนัก {f.weight}%</span>
              </span>
              <span className="h-1.5 overflow-hidden rounded-full bg-slate-200" aria-hidden="true">
                <span className="block h-full rounded-full bg-section-accent" style={{ width: `${f.percentile ?? 0}%` }} />
              </span>
              <span className="text-right font-mono tabular-nums text-slate-900">
                {f.percentile == null ? 'ไม่มี' : Math.round(f.percentile)}
              </span>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3 className="text-xs font-bold text-slate-800">ตัวเลขสำคัญ</h3>
        <dl className="mt-2 grid gap-x-6 gap-y-1.5 text-xs sm:grid-cols-2">
          {keyFigures(stock).map(({ label, value }) => (
            <div key={label} className="flex justify-between gap-3">
              <dt className="text-slate-600">{label}</dt>
              <dd className="whitespace-nowrap font-mono tabular-nums text-slate-900">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-[11px] text-slate-500">
          งบ {stock.years_used} ปี ถึง {formatThaiShortDate(stock.fiscal_end)} จาก{' '}
          {stock.fundamentals_source === 'sec' ? 'SEC' : 'Yahoo'} ({stock.reporting_currency ?? 'USD'})
          {stock.member_since && ` · ผ่านเกณฑ์ตั้งแต่ ${formatThaiShortDate(stock.member_since)}`}
        </p>
        {stock.flags.some((f) => flagInfo(f).warn) && (
          <ul className="mt-2 space-y-1 text-xs text-amber-900">
            {stock.flags
              .filter((f) => flagInfo(f).warn)
              .map((f) => (
                <li key={f}>
                  <strong>{flagInfo(f).label}:</strong> {flagInfo(f).hint}
                </li>
              ))}
          </ul>
        )}
      </section>
      <PortfolioFitDetail fit={fit} portfolio={portfolioFit} failed={portfolioFitFailed} />
      <AccountsCheck stock={stock} />
    </div>
  )
}

export default function ScreenerTable({ stocks, watchlisted, portfolioFit, portfolioFitFailed, open, onOpenChange, onAddToWatchlist, onAnalyze }: Props) {
  const fits = useMemo(() => new Map(portfolioFit?.stocks.map((f) => [f.symbol, f])), [portfolioFit])

  return (
    <div className="overflow-x-auto rounded-2xl border border-edge bg-white shadow-sm custom-scrollbar">
      <table className="w-full text-left text-xs">
        <thead className="border-b border-edge bg-slate-50 text-[11px] font-bold text-slate-600">
          <tr>
            <th scope="col" className="px-2 py-2.5 sm:px-3 text-right">อันดับ</th>
            <th scope="col" className="px-2 py-2.5 sm:px-3">หุ้น</th>
            <th scope="col" className="px-2 py-2.5 sm:px-3 text-right">คะแนน</th>
            <th scope="col" className="hidden px-2 py-2.5 sm:px-3 xl:table-cell">จุดเด่น</th>
            <th scope="col" className="hidden px-2 py-2.5 sm:px-3 md:table-cell">ป้ายเตือน</th>
            <th scope="col" className="hidden px-2 py-2.5 sm:px-3 text-right sm:table-cell">ราคา / มูลค่า</th>
            <th scope="col" className="px-2 py-2.5 sm:px-3"><span className="sr-only">การทำงาน</span></th>
          </tr>
        </thead>
        <tbody>
          {stocks.map((s) => {
            const isOpen = open === s.symbol
            const detailId = `screener-detail-${s.symbol}`
            return (
              <Fragment key={s.symbol}>
                <tr className={`border-t border-slate-100 align-top ${isOpen ? 'bg-sky-50/60' : 'hover:bg-sky-50/40'}`}>
                  <td className="px-2 py-3 sm:px-3 text-right font-mono tabular-nums text-slate-600">{s.rank}</td>
                  <td className="px-2 py-3 sm:px-3 sm:min-w-36">
                    <button
                      type="button"
                      onClick={() => onOpenChange(isOpen ? null : s.symbol)}
                      aria-expanded={isOpen}
                      aria-controls={detailId}
                      aria-label={`รายละเอียด ${s.symbol}`}
                      className={`flex items-center gap-1 rounded font-mono text-sm font-bold text-slate-900 hover:text-section-accent ${FOCUS}`}
                    >
                      {s.symbol}
                      {isOpen ? <ChevronUpIcon className="h-3.5 w-3.5" /> : <ChevronDownIcon className="h-3.5 w-3.5" />}
                    </button>
                    <div className="mt-0.5 max-w-32 truncate sm:max-w-56 text-slate-600" title={s.name}>{s.name}</div>
                    <div className="text-[11px] text-slate-500">{SECTORS[s.sector] ?? s.sector}</div>
                    <FitNotes fit={fits.get(s.symbol)} />
                    <div className="mt-1.5 md:hidden"><Flags names={s.flags.filter((f) => flagInfo(f).warn)} /></div>
                  </td>
                  <td className="whitespace-nowrap px-2 py-3 sm:px-3 text-right">
                    <div className="font-mono text-sm font-bold tabular-nums text-slate-900">{s.score.toFixed(1)}</div>
                    {s.is_member && <div className="text-[11px] font-semibold text-emerald-700">ผ่านเกณฑ์</div>}
                  </td>
                  <td className="hidden px-2 py-3 sm:px-3 text-slate-700 xl:table-cell">
                    {strengths(s).map((text) => <div key={text}>{text}</div>)}
                  </td>
                  <td className="hidden max-w-64 px-2 py-3 sm:px-3 md:table-cell"><Flags names={s.flags} /></td>
                  <td className="hidden whitespace-nowrap px-2 py-3 sm:px-3 text-right font-mono tabular-nums sm:table-cell">
                    <div className="text-slate-900">{s.price == null ? '-' : `$${s.price.toFixed(2)}`}</div>
                    <div className="text-slate-500">{formatMarketCap(s.market_cap)}</div>
                  </td>
                  <td className="px-2 py-3 sm:px-3">
                    <div className="flex flex-col items-stretch gap-1.5 whitespace-nowrap 2xl:flex-row 2xl:justify-end">
                      {watchlisted.has(symbolKey(s.symbol)) ? (
                        <span className="relative inline-flex items-center gap-1 px-2.5 py-1.5 font-semibold text-emerald-700">
                          <CheckSmallIcon className="h-3.5 w-3.5" aria-hidden="true" />
                          <span className="max-sm:sr-only">อยู่ใน Watchlist</span>
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => onAddToWatchlist(s)}
                          aria-label={`เพิ่ม ${s.symbol} เข้า Watchlist`}
                          className={`relative inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 font-semibold text-slate-800 hover:bg-sky-50 ${FOCUS}`}
                        >
                          <StarIcon className="h-3.5 w-3.5" aria-hidden="true" />
                          <span className="max-sm:sr-only">Watchlist</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onAnalyze(s)}
                        aria-label={`วิเคราะห์ลึก ${s.symbol}`}
                        className={`relative inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 font-semibold text-sky-800 hover:bg-sky-100 ${FOCUS}`}
                      >
                        <BoltStrategyIcon className="h-3.5 w-3.5" aria-hidden="true" />
                        <span className="max-sm:sr-only">วิเคราะห์ลึก</span>
                      </button>
                    </div>
                  </td>
                </tr>
                {isOpen && (
                  <tr id={detailId} className="bg-sky-50/60">
                    <td colSpan={7} className="px-3 pb-5 pt-1 sm:px-4">
                      <StockDetail stock={s} fit={fits.get(s.symbol)} portfolioFit={portfolioFit} portfolioFitFailed={portfolioFitFailed} />
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
