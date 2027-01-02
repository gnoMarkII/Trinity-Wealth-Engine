import { useMemo, type ReactNode } from 'react'
import type { MarginCycleDTO } from '../../api/types'
import { useMarginCycle } from '../../hooks/useMarginCycle'
import { usePointed } from '../../hooks/usePointed'
import { logTicks, MARGIN_CYCLE_ID, standing, times, usualPe, withoutGaps, yearNames } from '../../lib/marginCycle'
import { CHART_COLORS, heightOf, PLOT_HEIGHT, PLOT_WIDTH, ticksFor } from '../../lib/plotScale'
import { longDay, monthName, signedPct } from '../../lib/yearlyReport'
import { BoxKey, Legend, LineKey } from '../charts/Legend'
import { PlotFrame, PlotLine } from '../charts/TimePlot'

type Fall = MarginCycleDTO['falls'][number]

const BAND = '#94a3b8'
const pct = (value: number) => `${value < 0 ? '−' : ''}${Math.abs(value).toFixed(1)}%`
const MARGIN = { gross: 'อัตรากำไรขั้นต้น', operating: 'อัตรากำไรจากการดำเนินงาน' } as const
const LOWEST_DRAWN = -100 // a year almost without sales (DVN, airlines) would flatten all the others
const billions = (value: number) => `${value < 0 ? '−' : ''}$${times(Math.abs(value) / 1e9)} พันล้าน`
const dollars = (value: number) => `$${value.toLocaleString('en-US', value < 100 ? { minimumFractionDigits: 2, maximumFractionDigits: 2 } : { maximumFractionDigits: 0 })}`
const change = (value: number | null | undefined) => (value == null ? 'ไม่มีข้อมูล' : signedPct(value))
const ofMonth = (month: string) => Date.parse(`${month}-28`)

/** The margin over the price, on one time axis. A band is a fall of the margin from its highest to its lowest. */
function Charts({ found }: { found: MarginCycleDTO }) {
  const [pointed, onPoint] = usePointed(found)
  const { margins, prices, falls } = found
  const name = MARGIN[found.basis]
  const drawn = useMemo(() => {
    const from = Date.parse(margins[0]!.end)
    const to = Math.max(Date.parse(margins.at(-1)!.end), prices.length ? ofMonth(prices.at(-1)!.month) : 0)
    return {
      from, to, names: yearNames(from, to), lines: withoutGaps(margins),
      marginTicks: ticksFor(margins.map((m) => Math.max(LOWEST_DRAWN, m.pct)), true), priceTicks: prices.length > 1 ? logTicks(prices.map((p) => p.close)) : [],
    }
  }, [margins, prices])
  const place = (time: number) => Math.max(0, (time - drawn.from) / (drawn.to - drawn.from))
  const time = drawn.from + ((pointed ?? 1000) / 1000) * (drawn.to - drawn.from)
  const nearest = <T,>(items: T[], when: (item: T) => number) =>
    items.reduce((best, item) => (Math.abs(when(item) - time) < Math.abs(when(best) - time) ? item : best))
  const margin = nearest(margins, (m) => Date.parse(m.end))
  const price = prices.length ? nearest(prices, (p) => ofMonth(p.month)) : null

  const frame = (label: string, ticks: number[], tickText: (tick: number) => string, shapes: ReactNode, rest?: ReactNode) => (
    <PlotFrame label={label} ticks={ticks} tickText={tickText} names={drawn.names} onPoint={(at) => onPoint(at === null ? null : Math.round(at * 1000))}>
      {falls.map((fall) => {
        const left = place(Date.parse(fall.high_end))
        return <div key={fall.high_end} data-testid="fall" className="absolute inset-y-0" style={{ left: `${left * 100}%`, width: `${(place(Date.parse(fall.low_end)) - left) * 100}%`, background: BAND, opacity: 0.22 }} />
      })}
      <svg viewBox={`0 0 ${PLOT_WIDTH} ${PLOT_HEIGHT}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">{shapes}</svg>
      {pointed !== null && <div className="absolute inset-y-0 border-l border-slate-400" style={{ left: `${pointed / 10}%` }} />}
      {rest}
    </PlotFrame>
  )
  const marginY = heightOf(drawn.marginTicks)

  return (
    <div className="mt-4">
      <Legend>
        <LineKey color={CHART_COLORS.ours}>{name} {pct(margin.pct)} <span className="text-slate-500">{found.basis === 'gross' ? 'ไตรมาส' : '4 ไตรมาส'}ถึง {longDay(margin.end)}</span></LineKey>
        {falls.length > 0 && <BoxKey color={BAND}>ช่วงที่อัตรากำไรลดแรง</BoxKey>}
        {margins.some((m) => m.pct < LOWEST_DRAWN) && <li className="text-slate-500">เส้นที่ต่ำกว่า −100% วาดไว้ที่ −100%</li>}
      </Legend>
      {frame(
        `กราฟ${name}รายไตรมาส ล่าสุด ${pct(margins.at(-1)!.pct)} สูงสุด ${pct(Math.max(...margins.map((m) => m.pct)))} ต่ำสุด ${pct(Math.min(...margins.map((m) => m.pct)))}`,
        drawn.marginTicks, (tick) => `${tick < 0 ? '−' : ''}${Math.abs(tick)}%`,
        drawn.lines.map((line) => (
          <PlotLine key={line[0]!.end} values={line.map((m) => Math.max(LOWEST_DRAWN, m.pct))} scale={{ x: (i) => place(Date.parse(line[i]!.end)) * PLOT_WIDTH, y: marginY }} color={CHART_COLORS.ours} />
        )),
        falls.map((fall) => (
          <span key={fall.high_end} aria-hidden="true" className={`absolute hidden -translate-y-5 text-[11px] font-semibold tabular-nums text-slate-900 sm:inline ${place(Date.parse(fall.high_end)) < 0.02 ? 'pl-1' : '-translate-x-1/2'}`} style={{ left: `${place(Date.parse(fall.high_end)) * 100}%`, top: marginY(fall.high_pct) }}>
            {Math.round(fall.high_pct)}%
          </span>
        )),
      )}
      {price && drawn.priceTicks.length > 1 && (
        <div className="mt-5">
          <Legend>
            <LineKey color={CHART_COLORS.money}>ราคาหุ้น {dollars(price.close)} <span className="text-slate-500">{monthName(price.month)} {price.month.slice(0, 4)}</span></LineKey>
            <li className="text-slate-500">แกนราคาวัดเป็นจำนวนเท่า ไม่ใช่จำนวนดอลลาร์</li>
          </Legend>
          {frame(
            `กราฟราคาหุ้นรายเดือน ล่าสุด ${dollars(prices.at(-1)!.close)}`,
            drawn.priceTicks, (tick) => `$${Number((10 ** tick).toPrecision(1)).toLocaleString('en-US')}`,
            <PlotLine values={prices.map((p) => Math.log10(p.close))} scale={{ x: (i) => place(ofMonth(prices[i]!.month)) * PLOT_WIDTH, y: heightOf(drawn.priceTicks) }} color={CHART_COLORS.money} />,
          )}
        </div>
      )}
    </div>
  )
}

const CELL = 'py-0.5 tabular-nums sm:table-cell sm:border-b sm:border-edge/70 sm:py-2 sm:pr-4'
const NAMES = ['ประกาศผล', 'อัตรากำไร', 'ราคาหลัง 12 เดือน', 'ต่ำสุดระหว่างทาง']

/** A table, and on a phone one card for each fall. */
function Falls({ falls }: { falls: Fall[] }) {
  const cells = (fall: Fall) => [
    fall.known_on ? `${monthName(fall.known_on)} ${fall.known_on.slice(0, 4)}` : 'ไม่ทราบวัน',
    `${pct(fall.high_pct)} → ${pct(fall.low_pct)}${fall.is_over ? '' : ' (ยังไม่ฟื้น)'}`,
    change(fall.price_after_year_pct), change(fall.price_lowest_pct),
  ]
  return (
    <section aria-labelledby="margin-falls-title" className="mt-6">
      <h4 id="margin-falls-title" className="text-sm font-bold text-slate-900">หลังอัตรากำไรสูงสุด ราคาเป็นอย่างไร</h4>
      <table className="mt-2 block w-full max-w-3xl text-left text-sm text-slate-800 sm:table">
        <thead className="hidden text-xs text-slate-600 sm:table-header-group">
          <tr>{NAMES.map((name) => <th key={name} scope="col" className="border-b border-edge py-1.5 pr-4 font-semibold">{name}</th>)}</tr>
        </thead>
        <tbody className="block space-y-2 sm:table-row-group">
          {falls.map((fall) => (
            <tr key={fall.high_end} className="block rounded-xl border border-edge bg-surface-2 p-3 sm:table-row sm:border-0 sm:bg-transparent">
              {cells(fall).map((text, i) => (
                <td key={NAMES[i]} className={`flex justify-between gap-4 ${CELL} ${i === 2 ? 'font-semibold text-slate-900' : ''}`}>
                  <span className="text-xs font-normal text-slate-600 sm:hidden">{NAMES[i]}</span>{text}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-slate-600">วัดจากราคาสิ้นเดือนที่ประกาศผล ไม่รวมปันผล · ต่ำสุดระหว่างทางรู้ได้เมื่อผ่านไปแล้ว จึงให้ดู 12 เดือนเป็นหลัก</p>
    </section>
  )
}

function NormalEarnings({ earnings }: { earnings: NonNullable<MarginCycleDTO['earnings']> }) {
  const { pe_now: now, pe_at_average_profit: average, pe_at_usual_margin: usual } = earnings
  const normal = [average, usual].filter((value) => value != null).sort((a, b) => a - b)
  if (normal.length === 0) return null
  const [low, high] = [normal[0]!, normal.at(-1)!]
  const top = Math.max(high, now ?? 0)
  const row = (name: string, from: number, to: number, text: string, faint: boolean) => (
    <li className="grid grid-cols-[1fr_auto] items-center gap-x-4 gap-y-1 sm:grid-cols-[9rem_1fr_8rem]">
      <span className="text-slate-700">{name}</span>
      <strong className="text-right tabular-nums text-slate-900 sm:order-last">{text}</strong>
      <span aria-hidden="true" className="col-span-2 h-2.5 rounded-full bg-slate-100 sm:col-span-1">
        <span className={`block h-full rounded-full ${to > 0 ? 'min-w-1' : ''} ${faint ? 'bg-sky-300' : 'bg-sky-600'}`} style={{ marginLeft: `${Math.min(99, (from / top) * 100)}%`, width: `${((to - from) / top) * 100}%` }} />
      </span>
    </li>
  )
  return (
    <section aria-labelledby="normal-earnings-title" className="mt-6">
      <h4 id="normal-earnings-title" className="text-sm font-bold text-slate-900">P/E ถ้ากำไรอยู่ระดับปกติ</h4>
      <ul className="mt-2 max-w-3xl space-y-2.5 text-sm">
        {row('จากกำไรปีล่าสุด', 0, now ?? 0, now == null ? 'ขาดทุน' : `${times(now)} เท่า`, false)}
        {row('จากกำไรปกติ', low, high, usualPe(earnings)!, true)}
      </ul>
      <p className="mt-2 text-xs text-slate-600">
        กำไรปกติคิดจาก
        {average != null && ` กำไรเฉลี่ย 5 ปี (${times(average)} เท่า)`}
        {average != null && usual != null && ' และ'}
        {usual != null && ` รายได้ตอนนี้ที่อัตรากำไรสุทธิค่ากลาง 10 ปี (${times(usual)} เท่า)`}
        {' '}เป็นตัวเลขเทียบ ไม่ใช่มูลค่าที่เหมาะสม
      </p>
    </section>
  )
}

/** Where the price to book value is now between its lowest and its highest: it can be read in a year of losses too. */
function BookValue({ book }: { book: NonNullable<MarginCycleDTO['book_value']> }) {
  const all = [book.lowest, book.highest, book.now]
  const [low, high] = [Math.min(...all), Math.max(...all)]
  const at = (value: number) => `${((value - low) / (high - low || 1)) * 100}%`
  const size = (value: number) => value.toFixed(2)
  return (
    <section aria-labelledby="book-value-title" className="mt-6">
      <h4 id="book-value-title" className="text-sm font-bold text-slate-900">ราคาเทียบมูลค่าทางบัญชี (P/B)</h4>
      <p className="mt-1 text-sm text-slate-800">
        ตอนนี้ <strong>{size(book.now)} เท่า</strong>{' '}
        {book.beats_pct >= 100 ? 'สูงกว่าทุกไตรมาส' : book.beats_pct <= 0 ? 'ต่ำกว่าทุกไตรมาส' : `สูงกว่า ${Math.floor(book.beats_pct)}% ของไตรมาส`}ตั้งแต่ปี {book.since.slice(0, 4)} · ค่ากลาง {size(book.usual)} เท่า (ขีดบนแถบ)
      </p>
      <div aria-hidden="true" className="relative mt-3 h-2.5 max-w-3xl rounded-full bg-slate-200">
        <span className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-slate-500" style={{ left: at(book.usual) }} />
        <span className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white bg-sky-600" style={{ left: at(book.now) }} />
      </div>
      <p className="mt-2 flex max-w-3xl flex-wrap justify-between gap-x-4 text-xs tabular-nums text-slate-600">
        <span>ต่ำสุด {size(book.lowest)}</span><span>สูงสุด {size(book.highest)}</span>
      </p>
      <p className="mt-2 text-xs text-slate-600">ใช้ดูได้แม้ตอนขาดทุน แต่การซื้อหุ้นคืนหรือตัดมูลค่าสินทรัพย์ก้อนใหญ่ทำให้เทียบกับอดีตได้ไม่ตรง</p>
    </section>
  )
}

/** In a good year a debt looks small beside the profit, so it stands beside the profit of a usual year too. */
function Debt({ debt }: { debt: NonNullable<MarginCycleDTO['debt']> }) {
  const years = (value: number | null | undefined) => (value == null ? 'ขาดทุน จึงเทียบไม่ได้' : `ใช้ ${times(value)} ปี`)
  const row = (name: string, text: string) => (
    <div className="flex justify-between gap-4 border-b border-edge/70 py-1.5"><dt className="text-slate-700">{name}</dt><dd className="text-right font-semibold tabular-nums text-slate-900">{text}</dd></div>
  )
  return (
    <section aria-labelledby="debt-title" className="mt-6">
      <h4 id="debt-title" className="text-sm font-bold text-slate-900">หนี้เทียบกำไรปกติ</h4>
      {debt.net_debt <= 0
        ? <p className="mt-1 text-sm text-slate-800"><strong>เงินสดมากกว่าหนี้</strong> {billions(-debt.net_debt)}</p>
        : (
          <dl className="mt-1 max-w-3xl text-sm">
            {row('หนี้สุทธิ', billions(debt.net_debt))}
            {row('จ่ายด้วยกำไรปีล่าสุดทั้งหมด', years(debt.years_now))}
            {row('จ่ายด้วยกำไรเฉลี่ย 5 ปี', years(debt.years_at_average))}
          </dl>
        )}
      <p className="mt-2 text-xs text-slate-600">
        กำไรก่อนดอกเบี้ย ภาษี และค่าเสื่อม · ปีที่แย่ที่สุดใน 5 ปี {debt.weakest_profit < 0 ? 'ขาดทุน' : 'กำไร'} {billions(Math.abs(debt.weakest_profit))} · หนี้นับสัญญาเช่าด้วย
      </p>
    </section>
  )
}

const NOTHING = {
  not_us: null,
  no_gross_profit: 'ยังไม่มีข้อมูลสำหรับบริษัทนี้ เพราะงบรายไตรมาสที่ยื่น SEC ไม่มีตัวเลขกำไรที่ใช้เทียบได้ พบบ่อยในธนาคาร ประกัน และบริษัทต่างชาติ จึงบอกไม่ได้ว่าเป็นหุ้นวัฏจักรหรือไม่',
  too_few_quarters: 'ยังมีงบไม่ถึง 20 ไตรมาส จึงยังเทียบกับอดีตไม่ได้',
}

/** Where the gross margin stands against its own past, and what the price did after earlier highs. No signal to sell. */
export function MarginCycle({ ticker }: { ticker: string }) {
  const found = useMarginCycle(ticker)
  if (found?.status === 'not_us') return null
  const count = found?.falls.length ?? 0

  return (
    <section id={MARGIN_CYCLE_ID} aria-labelledby="margin-cycle-title" className="scroll-mt-4 rounded-2xl border border-edge/90 bg-surface/80 p-4 shadow-sm sm:p-5">
      <h3 id="margin-cycle-title" className="text-base font-bold text-slate-900">รอบของอัตรากำไร</h3>
      {found === undefined && <p role="status" className="mt-2 text-sm text-slate-600">กำลังอ่านงบย้อนหลัง ครั้งแรกใช้เวลาหลายวินาที</p>}
      {found === null && <p className="mt-2 text-sm text-slate-600">ดึงงบย้อนหลังไม่ได้ในตอนนี้ ลองเปิดหน้านี้ใหม่ในอีก 10 นาที</p>}
      {found && found.status !== 'ok' && <p className="mt-2 text-sm text-slate-600">{NOTHING[found.status]}</p>}
      {found?.status === 'ok' && (
        <>
          <p className="mt-1 text-sm leading-relaxed text-slate-800">
            {MARGIN[found.basis]}{found.basis === 'gross' ? 'ไตรมาสล่าสุด' : ' 4 ไตรมาสล่าสุด'} <strong>{pct(found.margins.at(-1)!.pct)}</strong> {standing(found)}{' '}
            {found.is_cyclical
              ? <>และ<strong>เป็นหุ้นวัฏจักร</strong> เคยลดแรงมาแล้ว {count} ครั้ง</>
              : count === 1 ? 'และเคยลดแรง 1 ครั้ง' : 'และไม่เคยลดแรงต่อเนื่อง'}
          </p>
          {found.is_old && <p className="mt-1 text-sm text-amber-800">ดึงข้อมูลใหม่ไม่ได้ ตัวเลขนี้เป็นของวันที่ {longDay(found.checked_at)}</p>}
          <Charts key={ticker} found={found} />
          {found.missing.includes('prices') && <p className="mt-3 text-sm text-slate-600">ยังดึงราคาย้อนหลังไม่ได้ ลองเปิดหน้านี้ใหม่ในอีก 10 นาที</p>}
          <div className={`grid gap-x-10 ${count > 0 ? 'xl:grid-cols-2' : ''}`}>
            {count > 0 && <Falls falls={found.falls} />}
            {found.earnings && <NormalEarnings earnings={found.earnings} />}
            {found.book_value && <BookValue book={found.book_value} />}
            {found.debt && <Debt debt={found.debt} />}
          </div>
          <p className="mt-5 border-t border-edge/70 pt-3 text-xs leading-relaxed text-slate-600">
            {found.basis === 'gross'
              ? 'อัตรากำไรขั้นต้น = กำไรขั้นต้น ÷ รายได้ จากงบที่ยื่น SEC · ลดแรง = ต่ำกว่าจุดสูงสุด 15 จุดขึ้นไปติดกัน 3 ไตรมาส'
              : 'บริษัทนี้ไม่แจ้งกำไรขั้นต้น จึงใช้กำไรก่อนดอกเบี้ยและภาษี ÷ รายได้ รวม 4 ไตรมาส จากงบที่ยื่น SEC · ลดแรง = ต่ำกว่าจุดสูงสุด 15 จุดขึ้นไปติดกัน 5 ไตรมาส'}
            {count > 0 && ' · มีไม่กี่ครั้ง จึงเป็นประวัติ ไม่ใช่การทำนาย'} · จะรู้ว่าเป็นจุดสูงสุดก็ต่อเมื่อผ่านไปแล้ว · ไม่ได้ใช้ในคะแนนหุ้นหรือคำแนะนำ
            {!found.is_cyclical && ' · ไม่มีป้ายหุ้นวัฏจักรไม่ได้แปลว่าไม่ใช่ เพราะดูจากอัตรากำไรอย่างเดียว'}
          </p>
        </>
      )}
    </section>
  )
}
