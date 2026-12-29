import { change, itemName, layoutFlow, money, stageName, BAR, type Flow, type Part, type Tone } from './incomeFlowLayout'

const FILL: Record<Tone, string> = { revenue: 'fill-sky-500', profit: 'fill-emerald-600', cost: 'fill-rose-500', rest: 'fill-slate-400' }
const BACK: Record<Tone, string> = { revenue: 'bg-sky-500', profit: 'bg-emerald-600', cost: 'bg-rose-500', rest: 'bg-slate-400' }
const short = (name: string, longest: number) => (name.length > longest ? `${name.slice(0, longest - 1).trimEnd()}…` : name)

/** The same figures are in the list for a screen reader, so this is only for the eye. */
export function FlowPicture({ flow, parts, width }: { flow: Flow; parts: Part[]; width: number }) {
  const picture = layoutFlow(flow, parts, width)
  return (
    <svg width={width} height={picture.height} aria-hidden="true" className="block">
      {picture.streams.map((s) => <path key={s.key} d={s.d} className={FILL[s.tone]} fillOpacity={0.22} />)}
      {picture.nodes.map((n) => <rect key={n.key} x={n.x} y={n.y} width={BAR} height={Math.max(n.height, 1.5)} className={FILL[n.tone]} />)}
      {picture.labels.map((l) => (
        <text key={l.key} x={l.x} y={l.y} textAnchor={l.anchor} paintOrder="stroke" strokeWidth={4} strokeLinejoin="round" className="fill-slate-900 stroke-white">
          <title>{l.name}</title>
          <tspan fontSize={l.strong ? 14 : 13} fontWeight={l.strong ? 700 : 500}>{l.anchor === 'middle' ? l.name : short(l.name, l.room)}</tspan>
          <tspan x={l.x} dy={16} fontSize={12} className="fill-slate-600">{l.detail}</tspan>
        </text>
      ))}
    </svg>
  )
}

function Row({ name, amount, pct, flow, tone, strong = false }: { name: string; amount: number; pct?: number | null; flow: Flow; tone: Tone; strong?: boolean }) {
  return (
    <li className="text-sm">
      <div className="flex items-baseline justify-between gap-4">
        <span className={`min-w-0 break-words ${strong ? 'font-bold text-slate-900' : 'text-slate-700'}`}>{name}</span>
        <span className="shrink-0 tabular-nums">
          {pct != null && <span className="mr-2 text-xs text-slate-600">{change(pct)}</span>}
          <span className={strong ? 'font-bold text-slate-900' : 'text-slate-900'}>{money(amount, flow.currency)}</span>
        </span>
      </div>
      <div aria-hidden="true" className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100">
        <div className={`h-full rounded-full ${BACK[tone]}`} style={{ width: `${Math.min(100, (Math.abs(amount) / flow.revenue) * 100)}%` }} />
      </div>
    </li>
  )
}

/** For narrow screens, and for a year with a loss, when more goes out than comes in. */
export function FlowList({ flow }: { flow: Flow }) {
  return (
    <ul aria-label="จากรายได้ถึงกำไร" className="space-y-2.5">
      <Row name="รายได้" amount={flow.revenue} pct={flow.revenue_change_pct} flow={flow} tone="revenue" strong />
      {flow.stages.flatMap((stage) => [
        ...stage.items.map((item, n) => (
          <Row key={`${stage.kind}-${n}`} name={itemName(item)} amount={item.amount} pct={item.change_pct} flow={flow} tone={item.kind === 'rest' ? 'rest' : item.amount > 0 ? 'profit' : 'cost'} />
        )),
        <Row key={stage.kind} name={stageName(stage)} amount={stage.amount} pct={stage.change_pct} flow={flow} tone={stage.amount < 0 ? 'cost' : 'profit'} strong />,
      ])}
    </ul>
  )
}
