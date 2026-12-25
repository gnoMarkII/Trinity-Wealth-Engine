import type { LateNavDTO, YearlyProblemDTO, YearResultDTO } from '../api/types'

const MONTHS = ['ม.ค.', 'ก.พ.', 'มี.ค.', 'เม.ย.', 'พ.ค.', 'มิ.ย.', 'ก.ค.', 'ส.ค.', 'ก.ย.', 'ต.ค.', 'พ.ย.', 'ธ.ค.']
/** Returns closer than this, in percentage points, count as equal. */
const EQUAL_WITHIN = 0.5

/** Month of a date or of YYYY-MM. */
export const monthName = (iso: string): string => MONTHS[Number(iso.slice(5, 7)) - 1] ?? ''
export const shortDay = (iso: string): string => `${Number(iso.slice(8, 10))} ${monthName(iso)}`

function signed(rounded: number, text: string): string {
  if (rounded === 0) return text
  return (rounded > 0 ? '+' : '−') + text
}

export function signedPct(value: number, digits = 1): string {
  const text = Math.abs(value).toFixed(digits)
  return signed(Number(text) * Math.sign(value), `${text}%`)
}

export const baht = (value: number): string => Math.abs(Math.round(value)).toLocaleString('en-US')
export const signedBaht = (value: number): string => signed(Math.round(value), baht(value))

const isRunning = (year: YearResultDTO): boolean => year.last_day < `${year.year}-12-31`

/** Which part of the year the figures cover; empty for a whole year. */
export function periodOf(year: YearResultDTO): string {
  const from = year.measured_from.startsWith(`${year.year}-`) ? `เริ่ม ${shortDay(year.measured_from)}` : ''
  return [from, isRunning(year) ? `ถึง ${shortDay(year.last_day)}` : ''].filter(Boolean).join(' ')
}

type Comparison = 'win' | 'lose' | 'tie'

function compare(ours: number, theirs: number): Comparison {
  if (Math.abs(ours - theirs) < EQUAL_WITHIN) return 'tie'
  return ours > theirs ? 'win' : 'lose'
}

/** The year in one sentence: against the index, then against doing nothing, or where the first year's profit came from. */
export function verdictOf(year: YearResultDTO): string {
  const name = `ปี ${year.year}`
  const still = isRunning(year) ? 'ยัง' : ''
  const index = compare(year.portfolio_pct, year.index_pct)
  const againstIndex = { win: `${still}ชนะ S&P 500`, lose: `${still}แพ้ S&P 500`, tie: 'ทำได้พอๆ กับ S&P 500' }[index]

  if (year.held_pct != null) {
    const held = compare(year.portfolio_pct, year.held_pct)
    if (index === 'lose' && held === 'lose') return `${name} ${still}แพ้ทั้ง S&P 500 และการถือพอร์ตต้นปีไว้เฉยๆ`
    const againstHeld = {
      win: 'ดีกว่าถือพอร์ตต้นปีไว้เฉยๆ',
      lose: 'แพ้การถือพอร์ตต้นปีไว้เฉยๆ',
      tie: 'พอๆ กับถือพอร์ตต้นปีไว้เฉยๆ',
    }[held]
    return `${name} ${againstIndex} ${index === 'lose' || held === 'lose' ? 'แต่' : 'และ'}${againstHeld}`
  }

  const best = year.assets[0]
  if (!best || year.profit <= 0 || best.profit <= year.profit / 2) return `${name} ${againstIndex}`
  return `${name} ${againstIndex} กำไรส่วนใหญ่มาจาก${best.symbol.startsWith('GOLD') ? 'ทองคำ' : ` ${best.symbol}`}`
}

export interface MoneyPart {
  key: 'start' | 'bought' | 'profit'
  label: string
  amount: number
}

/** What the value at the end is made of, in whole baht that add up to it. */
export function moneyParts(year: YearResultDTO): MoneyPart[] {
  const [start, profit, end] = [year.start_value, year.profit, year.end_value].map(Math.round) as [number, number, number]
  const bought = end - start - profit
  const parts: MoneyPart[] = [
    { key: 'start', label: 'ต้นปี', amount: start },
    { key: 'bought', label: bought < 0 ? 'ขายออกสุทธิ' : 'ซื้อเพิ่มสุทธิ', amount: bought },
    { key: 'profit', label: profit < 0 ? 'ขาดทุน' : 'กำไร', amount: profit },
  ]
  return parts.filter((part) => part.amount !== 0)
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
      return 'พอร์ตนี้ยังไม่มีรายการซื้อขาย จึงยังไม่มีผลงานรายปี'
    case 'statement':
      return 'พอร์ตนี้คิดมูลค่าจาก Statement ไม่ใช่จากรายการซื้อขาย จึงยังทำผลงานรายปีไม่ได้'
    case 'holdings':
      return `จำนวนที่ถือไม่ตรงกับรายการซื้อขายของ ${names} ตรวจรายการของตัวนี้ในแท็บ Transactions`
    case 'prices':
      return `ดึงราคาปิดย้อนหลังของ ${names} ไม่ได้ ระบบจะลองใหม่เอง`
    case 'split':
      return `${names} แตกพาร์ระหว่างที่ถือ แก้รายการซื้อขายก่อนวันแตกพาร์ให้เป็นจำนวนและราคาหลังแตกพาร์ แล้วระบบจะคิดให้ใหม่`
    case 'totals':
      return `กำไรที่บันทึกไว้ในรายการขายของ ${names} ไม่ตรงกับราคาซื้อขาย ตรวจรายการของตัวนี้ในแท็บ Transactions`
    default:
      return 'คิดผลงานรายปีไม่สำเร็จ ระบบจะลองใหม่เอง'
  }
}
