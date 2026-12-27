import type { Dash } from '../../lib/plotScale'

interface Look {
  short: string
  color: string
  dash?: Dash
  width?: number
}

/** Each line of the chart has its own colour and, for the benchmarks, its own dash. */
export const LOOKS: Record<string, Look> = {
  'formula-quality': { short: 'สูตร Quality', color: '#257de0', width: 2.5 },
  'formula-value': { short: 'สูตร Value', color: '#0f9f76', width: 2.5 },
  monkey: { short: '🐒 ลิงปาเป้า', color: '#e08a00', width: 2.5 },
  spy: { short: 'SPY', color: '#334155', dash: 'dashed' },
  'equal-weight': { short: 'น้ำหนักเท่ากัน', color: '#a855f7', dash: 'dotted' },
}

export const lookOf = (id: string): Look => LOOKS[id] ?? { short: id, color: '#64748b' }

export const WHY: Record<string, string> = {
  rebalance: 'จัดพอร์ตต้นรอบ',
  drawdown: 'ขายตามเกณฑ์ขาดทุน',
  settlement: 'ปิดบัญชีตามราคาที่ยืนยัน',
}

export const dollars = (value: number, digits = 0): string =>
  `$${value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`

export const tone = (value: number): string => (value < 0 ? 'text-rose-700' : value > 0 ? 'text-emerald-700' : 'text-slate-700')
