import type { Dash } from '../../lib/plotScale'
import { signedPct } from '../../lib/yearlyReport'

interface Look {
  short: string
  /** The colour in the city */
  color: string
  /** The same colour for lines and text; lighter on the dark panel over the city */
  ink: string
  dash?: Dash
  width?: number
}

/** Each line of the chart has its own colour and, for the benchmarks, its own dash. */
export const LOOKS: Record<string, Look> = {
  'ai-value': { short: 'AI Value', color: '#c2263c', ink: 'light-dark(#c2263c, #ff8291)', width: 2.5 },
  'ai-growth': { short: 'AI Growth', color: '#e052a0', ink: 'light-dark(#e052a0, #ff8ccb)', width: 2.5 },
  'ai-quality': { short: 'AI Quality', color: '#0891b2', ink: 'light-dark(#0891b2, #4fd0ea)', width: 2.5 },
  'ai-macro': { short: 'AI Macro', color: '#85602b', ink: 'light-dark(#85602b, #dcb274)', width: 2.5 },
  'formula-quality': { short: 'สูตร Quality', color: '#257de0', ink: 'light-dark(#257de0, #7fb8ff)', width: 2.5 },
  'formula-value': { short: 'สูตร Value', color: '#0f9f76', ink: 'light-dark(#0f9f76, #4bd6a8)', width: 2.5 },
  monkey: { short: '🐒 ลิงปาเป้า', color: '#e08a00', ink: 'light-dark(#e08a00, #ffb84a)', width: 2.5 },
  spy: { short: 'SPY', color: '#334155', ink: 'light-dark(#334155, #e2e8f0)', dash: 'dashed' },
  'equal-weight': { short: 'น้ำหนักเท่ากัน', color: '#a855f7', ink: 'light-dark(#a855f7, #cf9dff)', dash: 'dotted' },
}

/** A box of the page; the panel over the city is a box already */
export const CARD = 'rounded-2xl border border-edge bg-white p-4 dark:rounded-none dark:border-0 dark:bg-transparent dark:p-0'

export const lookOf = (id: string): Look => LOOKS[id] ?? { short: id, color: '#64748b', ink: 'light-dark(#64748b, #cbd5e1)' }

export const WHY: Record<string, string> = {
  rebalance: 'จัดพอร์ตต้นรอบ',
  event: 'ปรับตามเหตุการณ์',
  drawdown: 'ขายตามเกณฑ์ขาดทุน',
  settlement: 'ปิดบัญชีตามราคาที่ยืนยัน',
}

export const dollars = (value: number, digits = 0): string =>
  `$${value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`

/** Percentage points, with their sign */
export const points = (value: number | null | undefined, digits = 1): string =>
  value == null ? '–' : signedPct(value, digits).replace('%', ' จุด')

export const tone = (value: number): string => (value < 0 ? 'text-rose-700 dark:text-rose-300' : value > 0 ? 'text-emerald-700 dark:text-emerald-300' : 'text-slate-700 dark:text-slate-200')
