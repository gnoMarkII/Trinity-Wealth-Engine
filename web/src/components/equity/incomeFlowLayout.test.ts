import { describe, expect, it } from 'vitest'
import { canBeDrawn, change, itemName, layoutFlow, margins, money, stageName, type Flow, type FlowItem } from './incomeFlowLayout'
import { nameInThai, partName } from './incomeFlowNames'

const item = (label: string, amount: number, kind: FlowItem['kind'] = null): FlowItem => ({ label, amount, kind, change_pct: null })
const FLOW: Flow = {
  currency: 'USD', year_end: '2026-12-31', revenue: 1000e6, revenue_change_pct: 10, split_fits: true,
  stages: [
    { kind: 'operating', amount: 300e6, change_pct: -5, margin_pct: 30, items: [item('', -500e6, 'cost'), item('Freight', -199.9e6), item('', -0.1e6, 'rest')] },
    { kind: 'net', amount: 250e6, change_pct: null, margin_pct: 25, items: [item('', -70e6, 'tax'), item('', 20e6, 'other')] },
  ],
}
const PARTS = [{ kind: 'segment' as const, name: 'Shops', percent: 70 }, { kind: 'segment' as const, name: null, percent: 29.9 }]

describe('layoutFlow', () => {
  it.each([[620, PARTS], [1100, PARTS], [620, []]])('fills every bar with its streams and stays inside %i', (width, parts) => {
    const { nodes, streams, labels, height } = layoutFlow(FLOW, parts, width)
    const bar = (key: string) => nodes.find((n) => n.key === key)!
    expect(bar('operating').height / bar('revenue').height).toBeCloseTo(0.3)
    expect(nodes.filter((n) => n.key.startsWith('part-')).reduce((sum, n) => sum + n.height, 0)).toBeCloseTo(parts.length ? bar('revenue').height : 0)
    // What leaves the operating profit is the tax and what stays
    expect(bar('net').height + bar('net-0').height - bar('net-1').height).toBeCloseTo(bar('operating').height)
    expect(nodes.every((n) => n.x > 0 && n.x < width && n.y >= 0 && n.y + n.height <= height)).toBe(true)
    expect(streams).toHaveLength(nodes.length - 1)
    expect(labels.some((l) => l.name === 'อื่น ๆ')).toBe(false)
  })

  it('keeps the names in one column apart', () => {
    const { labels } = layoutFlow(FLOW, PARTS, 700)
    for (const a of labels) for (const b of labels) if (a !== b && a.x === b.x) expect(Math.abs(a.y - b.y)).toBeGreaterThanOrEqual(32)
  })
})

it('is not drawn in a year with a loss, or when a profit came only from other income', () => {
  expect(canBeDrawn(FLOW)).toBe(true)
  const last = (amount: number, items: FlowItem[]) => ({ ...FLOW, stages: [{ kind: 'net' as const, amount, change_pct: null, margin_pct: 5, items }] })
  expect(canBeDrawn(last(-50e6, [item('', -1050e6, 'cost')]))).toBe(false)
  expect(canBeDrawn(last(50e6, [item('', -1050e6, 'cost'), item('Sale', 100e6)]))).toBe(false)
})

it('names and writes the figures', () => {
  expect([money(402.84e9, 'USD'), money(-3.81e12, 'TWD'), money(46e6, 'DKK')]).toEqual(['$402.8B', '−NT$3.8T', 'DKK 46.0M'])
  expect([change(5.4), change(-5.6), change(null)]).toEqual(['+5%', '−6%', ''])
  expect([itemName(item('', 5, 'tax')), itemName(item('', -5, 'other')), itemName(item('Freight', -5)), itemName(item('', -5))]).toEqual(['ภาษีที่ได้คืน', 'รายจ่ายอื่นนอกธุรกิจหลัก', 'Freight', 'อื่น ๆ'])
  expect(stageName({ kind: 'net', amount: -1, change_pct: null, margin_pct: -1, items: [] })).toBe('ขาดทุนสุทธิ')
})

it('gives the profit of each stage as a share of revenue', () => {
  expect(margins(FLOW)).toBe('ดำเนินงาน 30.0% · สุทธิ 25.0%')
  expect(margins({ ...FLOW, stages: [{ ...FLOW.stages[1]!, margin_pct: -66.7 }] })).toBe('สุทธิ −66.7%')
})

it('names common lines in Thai by where the money goes', () => {
  expect(nameInThai('Total operating expenses', false)).toBe('ค่าใช้จ่ายดำเนินงาน')
  expect(nameInThai('Salaries, wages and benefits', false)).toBe('ค่าจ้างและสวัสดิการ')
  expect(nameInThai('Other income/(loss), net (Note 5)', true)).toBe('รายได้อื่น')
  expect(nameInThai('Other income (expense), net', false)).toBe('ค่าใช้จ่ายอื่น')
  expect(nameInThai('Total non-operating income and expenses', true)).toBe('รายได้อื่นนอกธุรกิจหลัก')
  // Not what the words say, or known to one company alone
  expect([nameInThai('Interest income', false), nameInThai('Medical costs', true), nameInThai('Test fees', false), nameInThai('constructor', false)]).toEqual([undefined, undefined, undefined, undefined])
})

it('parts words that run together and leaves ordinary names', () => {
  expect(['Assetand Wealth Management', 'USConsumer Services', 'Non Us'].map(partName)).toEqual(['Asset and Wealth Management', 'US Consumer Services', 'Non-US'])
  for (const name of ['Brand Management', 'Thailand', 'USA', 'US', 'Asset & Wealth']) expect(partName(name)).toBe(name)
})
