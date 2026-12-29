import type { CompanyProfileDTO } from '../../api/types'
import { nameInThai } from './incomeFlowNames'

export type Flow = NonNullable<CompanyProfileDTO['income_flow']>
export type FlowStage = Flow['stages'][number]
export type FlowItem = FlowStage['items'][number]
export type Part = CompanyProfileDTO['revenue_parts'][number]
export type Tone = 'revenue' | 'profit' | 'cost' | 'rest'

const STAGES: Record<FlowStage['kind'], [gain: string, loss: string]> = {
  gross: ['กำไรขั้นต้น', 'ขาดทุนขั้นต้น'],
  operating: ['กำไรดำเนินงาน', 'ขาดทุนดำเนินงาน'],
  pretax: ['กำไรก่อนภาษี', 'ขาดทุนก่อนภาษี'],
  net: ['กำไรสุทธิ', 'ขาดทุนสุทธิ'],
}
const ITEMS: Record<NonNullable<FlowItem['kind']>, string> = {
  cost: 'ต้นทุนขาย', research: 'วิจัยและพัฒนา', selling_admin: 'ขายและบริหาร', selling: 'ขายและการตลาด', admin: 'บริหารทั่วไป',
  depreciation: 'ค่าเสื่อมราคา', tax: 'ภาษี', interest: 'ดอกเบี้ยจ่าย', minority: 'ส่วนของผู้ถือหุ้นอื่นในบริษัทลูก', other: 'รายได้อื่นนอกธุรกิจหลัก', interest_income: 'ดอกเบี้ยรับ', rest: 'อื่น ๆ',
}
const SIGNS: Record<string, string> = { USD: '$', EUR: '€', GBP: '£', JPY: '¥', CNY: 'CN¥', TWD: 'NT$' }

export const stageName = (s: FlowStage) => STAGES[s.kind][s.amount < 0 ? 1 : 0]
export function itemName(item: FlowItem): string {
  if (item.kind === 'tax' && item.amount > 0) return 'ภาษีที่ได้คืน'
  if (item.kind === 'other' && item.amount < 0) return 'รายจ่ายอื่นนอกธุรกิจหลัก'
  return item.kind ? ITEMS[item.kind] : nameInThai(item.label, item.amount > 0) ?? (item.label || ITEMS.rest)
}

export function money(value: number, currency: string): string {
  const size = Math.abs(value)
  const [by, unit] = size >= 1e12 ? [1e12, 'T'] : size >= 1e9 ? [1e9, 'B'] : [1e6, 'M']
  return `${value < 0 ? '−' : ''}${SIGNS[currency] ?? `${currency} `}${(size / by).toFixed(1)}${unit}`
}
const MARGINS: Record<FlowStage['kind'], string> = { gross: 'ขั้นต้น', operating: 'ดำเนินงาน', pretax: 'ก่อนภาษี', net: 'สุทธิ' }
export const margins = (flow: Flow) =>
  flow.stages.map((s) => `${MARGINS[s.kind]} ${s.margin_pct < 0 ? '−' : ''}${Math.abs(s.margin_pct).toFixed(1)}%`).join(' · ')
export const change = (pct: number | null | undefined) => (pct == null ? '' : `${pct < 0 ? '−' : '+'}${Math.abs(pct).toFixed(0)}%`)

const total = (items: FlowItem[]) => items.reduce((sum, i) => sum + i.amount, 0)

/** Streams can only be drawn when every stage leaves something for the next one. */
export const canBeDrawn = (flow: Flow) =>
  flow.stages.every((s) => s.amount > 0 && s.amount >= total(s.items.filter((i) => i.amount > 0)))

export interface Node { key: string; x: number; y: number; height: number; tone: Tone }
export interface Stream { key: string; d: string; tone: Tone }
/** `room` is how many letters fit beside the bar. */
export interface Label { key: string; x: number; y: number; anchor: 'start' | 'middle' | 'end'; name: string; detail: string; strong: boolean; room: number }
export interface Picture { height: number; nodes: Node[]; streams: Stream[]; labels: Label[] }

export const NARROWEST = 620 // below this the names would run into each other
export const BAR = 12
const REVENUE_HEIGHT = 230
const STEP_UP = 34 // from one stage to the next, so that their names stand clear of each other
const LABEL = 32 // two lines of text
const GAP = 10

/**
 * Money runs from left to right and the profit stays on top. The costs of a stage lie below everything that comes
 * after it, so no stream crosses their names.
 */
export function layoutFlow(flow: Flow, parts: Part[], width: number): Picture {
  const side = width < 850 ? 165 : 215 // room for names on both sides
  const scale = REVENUE_HEIGHT / flow.revenue
  const nodes: Node[] = []
  const streams: Stream[] = []
  const labels: Label[] = []
  const label = (l: Omit<Label, 'room'>) => labels.push({ ...l, room: Math.floor((l.anchor === 'end' ? l.x : width - l.x) / 7) })
  // A line of nearly nothing would only be a name without a bar; the list still has it
  const stages = flow.stages.map((s) => ({ ...s, items: s.items.filter((i) => i.kind !== 'rest' || Math.abs(i.amount) >= flow.revenue / 1000) }))
  const first = parts.length ? side : 70
  const columns = flow.stages.length + (parts.length ? 1 : 0)
  const at = (column: number) => first + ((width - side - first) * column) / columns
  const revenueX = at(parts.length ? 1 : 0)
  const stageX = (i: number) => at(i + (parts.length ? 2 : 1))
  const stream = (key: string, x1: number, y1: number, x2: number, y2: number, size: number, tone: Tone) => {
    const [from, middle] = [x1 + BAR, (x1 + BAR + x2) / 2]
    streams.push({ key, tone, d: `M${from} ${y1}C${middle} ${y1} ${middle} ${y2} ${x2} ${y2}V${y2 + size}C${middle} ${y2 + size} ${middle} ${y1 + size} ${from} ${y1 + size}Z` })
  }

  // Heights are settled from the last stage back, because each one starts lower than the next
  const tops: number[] = []
  const incomeTops: number[] = []
  let top = 48
  for (let i = flow.stages.length - 1; i >= 0; i--) {
    tops[i] = top
    let y = i === flow.stages.length - 1 ? 8 : Math.max(8, top - LABEL)
    incomeTops[i] = y
    for (const item of stages[i]!.items) if (item.amount > 0) y += Math.max(item.amount * scale, LABEL) + GAP
    top = Math.max(top + STEP_UP, y + LABEL + 8)
  }
  const revenueTop = top

  let bottom = 0
  for (let i = flow.stages.length - 1; i >= 0; i--) {
    const stage = stages[i]!
    const x = stageX(i)
    const fromX = i ? stageX(i - 1) : revenueX
    const isLast = i === flow.stages.length - 1
    const height = stage.amount * scale
    const stageTop = tops[i]!
    nodes.push({ key: stage.kind, x, y: stageTop, height, tone: 'profit' })
    const detail = [money(stage.amount, flow.currency), change(stage.change_pct)].filter(Boolean).join(' · ')
    label(isLast
      ? { key: stage.kind, x: x + BAR + 8, y: stageTop + Math.max(height / 2, 12) - 3, anchor: 'start', name: stageName(stage), detail, strong: true }
      : { key: stage.kind, x: x + BAR / 2, y: stageTop - 23, anchor: 'middle', name: stageName(stage), detail, strong: true })

    let into = stageTop
    let y = incomeTops[i]!
    stage.items.forEach((item, n) => {
      if (item.amount <= 0) return
      const size = item.amount * scale
      const key = `${stage.kind}-${n}`
      const tone = item.kind === 'rest' ? 'rest' : 'profit'
      nodes.push({ key, x: fromX, y, height: size, tone })
      stream(key, fromX, y, x, into, size, tone)
      label({ key, x: fromX - 8, y: y + Math.max(size / 2, 10) - 2, anchor: 'end', name: itemName(item), detail: [money(item.amount, flow.currency), change(item.change_pct)].filter(Boolean).join(' · '), strong: false })
      into += size
      y += Math.max(size, LABEL) + GAP
    })

    let from = i ? tops[i - 1]! : revenueTop
    const kept = stageTop + height - into
    stream(`${stage.kind}-main`, fromX, from, x, into, kept, 'profit')
    from += kept
    y = Math.max(bottom, stageTop + Math.max(height, isLast ? LABEL : 0)) + GAP + 8
    stage.items.forEach((item, n) => {
      if (item.amount >= 0) return
      const size = -item.amount * scale
      const key = `${stage.kind}-${n}`
      const tone = item.kind === 'rest' ? 'rest' : 'cost'
      nodes.push({ key, x, y, height: size, tone })
      stream(key, fromX, from, x, y, size, tone)
      label({ key, x: x + BAR + 8, y: y + Math.max(size / 2, 10) - 2, anchor: 'start', name: itemName(item), detail: [money(-item.amount, flow.currency), change(item.change_pct)].filter(Boolean).join(' · '), strong: false })
      from += size
      y += Math.max(size, LABEL) + GAP
    })
    bottom = y
  }

  nodes.push({ key: 'revenue', x: revenueX, y: revenueTop, height: REVENUE_HEIGHT, tone: 'revenue' })
  label({ key: 'revenue', x: revenueX + BAR / 2, y: revenueTop - 23, anchor: 'middle', name: 'รายได้', detail: [money(flow.revenue, flow.currency), change(flow.revenue_change_pct)].filter(Boolean).join(' · '), strong: true })
  // The shares are rounded, so together they may miss the whole by a hair
  const shares = parts.reduce((sum, p) => sum + p.percent, 0)
  let into = revenueTop
  let y = revenueTop
  parts.forEach((part, n) => {
    const size = (part.percent / shares) * REVENUE_HEIGHT
    const tone = part.name ? 'revenue' : 'rest'
    nodes.push({ key: `part-${n}`, x: first, y, height: size, tone })
    stream(`part-${n}`, first, y, revenueX, into, size, tone)
    label({ key: `part-${n}`, x: first - 8, y: y + Math.max(size / 2, 10) - 2, anchor: 'end', name: part.name ?? 'ไม่ได้แยกไว้', detail: `${part.percent.toFixed(1)}%`, strong: false })
    into += size
    y += Math.max(size, LABEL) + GAP
  })
  return { height: Math.max(bottom, y, revenueTop + REVENUE_HEIGHT) + 6, nodes, streams, labels }
}
