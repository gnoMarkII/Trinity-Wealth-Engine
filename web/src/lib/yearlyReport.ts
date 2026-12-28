import type {
  LateNavDTO,
  PeriodPointDTO,
  PeriodResultDTO,
  YearlyProblemDTO,
  YearlyReportDTO,
} from '../api/types'

const MONTHS = ['ม.ค.', 'ก.พ.', 'มี.ค.', 'เม.ย.', 'พ.ค.', 'มิ.ย.', 'ก.ค.', 'ส.ค.', 'ก.ย.', 'ต.ค.', 'พ.ย.', 'ธ.ค.']
/** Returns closer than this, in percentage points, count as equal. */
const EQUAL_WITHIN = 0.5

/** Month of a date or of YYYY-MM. */
export const monthName = (iso: string): string => MONTHS[Number(iso.slice(5, 7)) - 1] ?? ''
export const shortDay = (iso: string): string => `${Number(iso.slice(8, 10))} ${monthName(iso)}`
export const longDay = (iso: string): string => `${shortDay(iso)} ${iso.slice(0, 4)}`

export function signed(rounded: number, text: string): string {
  if (rounded === 0) return text
  return (rounded > 0 ? '+' : '−') + text
}

export function signedPct(value: number, digits = 1): string {
  const text = Math.abs(value).toFixed(digits)
  return signed(Number(text) * Math.sign(value), `${text}%`)
}

export const baht = (value: number): string => Math.abs(Math.round(value)).toLocaleString('en-US')
export const signedBaht = (value: number): string => signed(Math.round(value), baht(value))

export interface Period {
  key: string
  name: string
  /** Which part of that time the figures cover; empty for a whole year. */
  covers: string
  /** What the holdings of its start are called. */
  startName: string
  /** Its result may still change. */
  running: boolean
  result: PeriodResultDTO
}

/** The last 30 days, each year from the latest, and the whole time; those the report has. */
export function periodsOf(report: YearlyReportDTO): Period[] {
  const periods = report.years.map((year): Period => {
    const running = year.last_day < `${year.year}-12-31`
    const from = year.measured_from.startsWith(`${year.year}-`) ? `เริ่ม ${shortDay(year.measured_from)}` : ''
    return {
      key: String(year.year),
      name: `ปี ${year.year}`,
      covers: [from, running ? `ถึง ${shortDay(year.last_day)}` : ''].filter(Boolean).join(' '),
      startName: 'พอร์ตต้นปี',
      running,
      result: year,
    }
  })
  const other = { startName: 'พอร์ตเดิม', running: false }
  if (report.recent) {
    const covers = `ถึง ${shortDay(report.recent.last_day)}`
    periods.unshift({ ...other, key: 'recent', name: '30 วันล่าสุด', covers, result: report.recent })
  }
  if (report.since_start) {
    const covers = longDay(report.since_start.measured_from)
    periods.push({ ...other, key: 'start', name: 'ตั้งแต่เริ่ม', covers, result: report.since_start })
  }
  return periods
}

type Comparison = 'win' | 'lose' | 'tie'

function compare(ours: number, theirs: number): Comparison {
  if (Math.abs(ours - theirs) < EQUAL_WITHIN) return 'tie'
  return ours > theirs ? 'win' : 'lose'
}

/** The period in one sentence: against the index, then against doing nothing, or where most of the profit came from. */
export function verdictOf({ name, startName, running, result }: Period): string {
  const still = running ? 'ยัง' : ''
  const index = compare(result.portfolio_pct, result.index_pct)
  const againstIndex = { win: `${still}ชนะ S&P 500`, lose: `${still}แพ้ S&P 500`, tie: 'ทำได้พอๆ กับ S&P 500' }[index]

  if (result.held_pct != null) {
    const held = compare(result.portfolio_pct, result.held_pct)
    if (index === 'lose' && held === 'lose') return `${name} ${still}แพ้ทั้ง S&P 500 และการถือ${startName}ไว้เฉยๆ`
    const againstHeld = {
      win: `ดีกว่าถือ${startName}ไว้เฉยๆ`,
      lose: `แพ้การถือ${startName}ไว้เฉยๆ`,
      tie: `พอๆ กับถือ${startName}ไว้เฉยๆ`,
    }[held]
    return `${name} ${againstIndex} ${index === 'lose' || held === 'lose' ? 'แต่' : 'และ'}${againstHeld}`
  }

  const best = result.assets[0]
  if (!best || result.profit <= 0 || best.profit <= result.profit / 2) return `${name} ${againstIndex}`
  return `${name} ${againstIndex} กำไรส่วนใหญ่มาจาก${best.symbol.startsWith('GOLD') ? 'ทองคำ' : ` ${best.symbol}`}`
}

/** Why the index did not return what others quote: they leave out the exchange rate. */
export function indexInBaht({ index_pct, index_usd_pct, usd_thb_pct }: PeriodResultDTO): string {
  const dollar = usd_thb_pct < 0 ? 'ดอลลาร์อ่อนลงเทียบบาท' : 'ดอลลาร์แข็งขึ้นเทียบบาท'
  return `S&P 500 ${signedPct(index_pct)} คิดเป็นบาท มาจากดัชนี ${signedPct(index_usd_pct)} และ${dollar} ${signedPct(usd_thb_pct)}`
}

export interface AssetRow {
  symbol: string
  buys: number
  sells: number
  /** null for an asset sold before the period that only paid its dividend in it. */
  daysHeld: number | null
  profit: number
  dividends: number
}

/** Everything held, traded or paid by in the period, the most traded first. */
export function assetRows({ trading, money, assets }: PeriodResultDTO): AssetRow[] {
  const profits = new Map(assets.map((a) => [a.symbol, a.profit]))
  const dividends = new Map(money.dividends_by_symbol.map((d) => [d.symbol, d.amount]))
  const rows = trading.assets.map(({ symbol, buys, sells, days_held }): AssetRow => ({
    symbol, buys, sells, daysHeld: days_held, profit: profits.get(symbol) ?? 0, dividends: dividends.get(symbol) ?? 0,
  }))
  const listed = new Set(rows.map((row) => row.symbol))
  const paidLater = money.dividends_by_symbol.filter((d) => !listed.has(d.symbol))
  return [...rows, ...paidLater.map(({ symbol, amount }) => ({
    symbol, buys: 0, sells: 0, daysHeld: null, profit: 0, dividends: amount,
  }))]
}

/** 0 on Monday to 6 on Sunday. */
export const weekdayOf = (iso: string): number => (new Date(iso).getUTCDay() + 6) % 7
/** Weeks from Monday to Sunday, counted from the one with 1 January 1970, a Thursday. */
export const weekOf = (iso: string): number => Math.floor((Date.parse(iso) / 86_400_000 + 3) / 7)

export interface DayChange {
  day: string
  profit: number
  /** Of the money that was at work that day. */
  pct: number
}

/** What each day made; together they are the profit of the period. A last day on a weekend goes to the Friday before. */
export function dayChanges(points: PeriodPointDTO[]): DayChange[] {
  const days: DayChange[] = []
  points.forEach((point, i) => {
    const before = points[i - 1]
    const profit = point.profit - (before?.profit ?? 0)
    const growth = (100 + point.portfolio_pct) / (100 + (before?.portfolio_pct ?? 0))
    const previous = days[days.length - 1]
    if (previous && weekdayOf(point.day) > 4) {
      previous.profit += profit
      previous.pct = (100 + previous.pct) * growth - 100
    } else {
      days.push({ day: point.day, profit, pct: (growth - 1) * 100 })
    }
  })
  return days
}

/** A sentence for each earlier day whose NAV still counts, the latest first. */
export function lateNavTexts(navs: LateNavDTO[]): string[] {
  const days = [...new Set(navs.map((nav) => nav.day))].sort().reverse()
  return days.map((day) => {
    const funds = navs.filter((nav) => nav.day === day).map((nav) => nav.symbol)
    return `${funds.join(', ')} ยังใช้ NAV ของ ${shortDay(day)} เพราะยังไม่มีของวันหลังจากนั้น`
  })
}

export function problemText({ reason, symbols }: YearlyProblemDTO): string {
  const names = symbols.join(', ')
  switch (reason) {
    case 'no_trades':
      return 'พอร์ตนี้ยังไม่มีรายการซื้อขาย จึงยังไม่มีผลตอบแทนให้เทียบกับ S&P 500'
    case 'statement':
      return 'พอร์ตนี้คิดมูลค่าจาก Statement ไม่ใช่จากรายการซื้อขาย จึงยังเทียบผลตอบแทนกับ S&P 500 ไม่ได้'
    case 'holdings':
      return `จำนวนที่ถือไม่ตรงกับรายการซื้อขายของ ${names} ตรวจรายการของตัวนี้ในแท็บ Transactions`
    case 'prices':
      return `ดึงราคาปิดย้อนหลังของ ${names} ไม่ได้ ระบบจะลองใหม่เอง`
    case 'split':
      return `${names} แตกพาร์ระหว่างที่ถือ แก้รายการซื้อขายก่อนวันแตกพาร์ให้เป็นจำนวนและราคาหลังแตกพาร์ แล้วระบบจะคิดให้ใหม่`
    case 'totals':
      return `กำไรที่บันทึกไว้ในรายการขายของ ${names} ไม่ตรงกับราคาซื้อขาย ตรวจรายการของตัวนี้ในแท็บ Transactions`
    default:
      return 'คิดผลงานไม่สำเร็จ ระบบจะลองใหม่เอง'
  }
}
