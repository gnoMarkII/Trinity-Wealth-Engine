import { useState } from 'react'
import type { ArenaCheckedDTO, ArenaNoteDTO, ArenaTrailDTO } from '../../../api/types'
import { longDay, signedPct } from '../../../lib/yearlyReport'
import Button from '../../ui/Button'
import { points, tone } from '../arenaLabels'
import { foundText, PARTS, STATES } from '../readyLabels'
import { about, MUTED, NOT_KEPT, OUTCOMES, TOPICS, VIEWS } from './historyLabels'
import Events from './Events'
import { Because, Checks, Comments, Moat, More, Portfolio, Rejected, Replies, Step, StockButton, Trades, type OpenStock } from './parts'
import { Economy, Instructions } from './Seen'

function Notes({ notes, chosen, onStock }: { notes: ArenaNoteDTO[]; chosen: Set<string>; onStock: OpenStock }) {
  const [view, setView] = useState<ArenaNoteDTO['view'] | 'own'>('own')
  const has = (v: typeof view) => notes.filter((n) => (v === 'own' ? n.listed : n.view === v))
  return (
    <div className="space-y-3">
      <div role="group" aria-label="เลือกโน้ตที่จะดู" className="flex flex-wrap gap-1.5">
        {(['own', 'want', 'maybe', 'reject'] as const).map((v) => (
          <Button key={v} size="sm" variant={view === v ? 'primary' : 'secondary'} aria-pressed={view === v} onClick={() => setView(v)}>
            {v === 'own' ? 'รายชื่อของตัวเอง' : VIEWS[v]} ({has(v).length})
          </Button>
        ))}
      </div>
      <ul className="grid gap-x-8 gap-y-3 mid:grid-cols-2">
        {has(view).map((n) => (
          <li key={n.symbol} className="min-w-0">
            <p className="flex flex-wrap items-baseline gap-x-2">
              <StockButton symbol={n.symbol} onStock={onStock} />
              <strong className="text-slate-800">{VIEWS[n.view]}</strong>
              {chosen.has(n.symbol) && <span className="rounded bg-sky-100 px-1.5 text-[11px] font-semibold text-sky-900">อยู่ในพอร์ตจริง</span>}
              <span className="min-w-0 truncate text-[11px] text-slate-500">{about(n)}</span>
            </p>
            <p><strong className="text-emerald-700">ข้อดี</strong> {n.good}</p>
            <p><strong className="text-rose-700">ข้อเสีย</strong> {n.bad}</p>
            {n.news && <p><strong>ข่าวและงบที่จะออก</strong> {n.news}</p>}
            {n.moat && <Moat moat={n.moat} />}
            {n.opened.length > 0 && <p className="text-[11px] text-slate-500">เปิดอ่านเพิ่ม: {n.opened.map((t) => TOPICS[t] ?? t).join(', ')}</p>}
          </li>
        ))}
      </ul>
    </div>
  )
}

function FormulaList({ stocks, onStock }: { stocks: ArenaCheckedDTO[]; onStock: OpenStock }) {
  return (
    <ul className="space-y-2.5">
      {stocks.map((s) => (
        <li key={s.symbol}>
          <p className="flex flex-wrap items-baseline gap-x-2">
            <StockButton symbol={s.symbol} onStock={onStock} />
            <strong className="text-slate-800">{OUTCOMES[s.outcome]}</strong>
            <span className="text-[11px] text-slate-500">{about(s)}</span>
          </p>
          {s.why_sold && <p className="font-semibold text-rose-700">{s.why_sold}</p>}
          <Checks stock={s} />
        </li>
      ))}
    </ul>
  )
}

function Formula({ stocks, onStock }: { stocks: ArenaCheckedDTO[]; onStock: OpenStock }) {
  const having = (...outcomes: ArenaCheckedDTO['outcome'][]) => stocks.filter((s) => outcomes.includes(s.outcome))
  const groups = [
    { title: 'ขายออก', stocks: having('sold') },
    { title: 'ซื้อหรือถือต่อ', stocks: having('bought', 'kept') },
    { title: 'ผ่านเกณฑ์แต่ไม่ได้ซื้อ', stocks: having('sector_full', 'no_room') },
    { title: 'ไม่ผ่านเกณฑ์', stocks: having('failed') },
  ]
  return (
    <>
      {groups.filter((g) => g.stocks.length > 0).map((g, i) => (
        <More key={g.title} title={`${g.title} (${g.stocks.length})`} open={i === 0}><FormulaList stocks={g.stocks} onStock={onStock} /></More>
      ))}
    </>
  )
}

const HOW: Partial<Record<ArenaTrailDTO['status'], string>> = {
  undebated: 'วงถกไม่ครบ จึงใช้ร่างแรกเป็นพอร์ตจริง',
  kept: 'AI ส่งพอร์ตไม่ได้ จึงถือพอร์ตเดิมต่อ',
}

function Result({ result }: { result: NonNullable<ArenaTrailDTO['result']> }) {
  const { gain_pct: gain, spy_gain_pct: spy, events_pts: events, debate_pts: debate } = result
  return (
    <p className="tabular-nums">
      <strong className={`text-lg ${tone(gain)}`}>{signedPct(gain)}</strong>
      {spy != null && <> · S&amp;P 500 {signedPct(spy)} · ต่างกัน <strong className={tone(gain - spy)}>{points(gain - spy)}</strong></>}
      {debate != null && <> · การถกให้ผล <strong className={tone(debate)}>{points(debate, 2)}</strong></>}
      {events != null && <> · การปรับตามเหตุการณ์ให้ผล <strong className={tone(events)}>{points(events, 2)}</strong></>}
    </p>
  )
}

/** Why one contestant chose as it did in one round, in the order it happened */
export default function RoundTrail({ trail, onStock }: { trail: ArenaTrailDTO; onStock: OpenStock }) {
  const isAi = trail.contestant.kind === 'ai'
  const rejected = (...steps: string[]) => trail.rejected.filter((a) => steps.some((s) => a.step === s || a.step.startsWith(`${s}-`)))
  const nothing = (step: string) => (rejected(step).some((a) => a.gave_up) ? 'AI ไม่ได้ตอบในขั้นนี้' : NOT_KEPT)
  const chosen = new Set(trail.picks.map((p) => p.symbol))
  const listed = new Set(trail.listed.map((s) => s.symbol))
  const { draft, debate, economy } = trail
  const names = (stocks: { symbol: string }[]) => stocks.map((s, i) => <span key={s.symbol}>{i > 0 && ' · '}<StockButton symbol={s.symbol} onStock={onStock} /></span>)
  const lost = trail.proposed.filter((s) => !listed.has(s.symbol))
  const given = trail.listed.filter((s) => !trail.proposed.some((p) => p.symbol === s.symbol))

  return (
    <ol className="ml-1.5 text-xs leading-relaxed text-slate-700">
      <Step title="สิ่งที่เห็นตอนนั้น" note={`ข้อมูลหุ้นวันที่ ${longDay(trail.list_as_of)}${isAi ? (economy?.report_on ? ` · รายงานเศรษฐกิจวันที่ ${longDay(economy.report_on)}` : ' · ไม่มีรายงานเศรษฐกิจที่ใหม่พอ') : ''}`}>
        {trail.lacking.length > 0 && (
          <p><strong className="text-amber-800">ข้อมูลที่ไม่ครบตอนเริ่ม</strong> {trail.lacking.map((i) => `${PARTS[i.what]} ${STATES[i.state]} (${foundText(i)})`).join(' · ')}</p>
        )}
        {economy && <Economy economy={economy} />}
        {trail.instructions && <Instructions instructions={trail.instructions} who={trail.contestant.id} />}
        {isAi && !economy && <p>ข้อมูลเศรษฐกิจ: {NOT_KEPT}</p>}
        {trail.held.length > 0 && (
          <More title={`พอร์ตก่อนเริ่มรอบ (${trail.held.length} ตัว)`}>
            <ul className="space-y-1.5 tabular-nums">
              {trail.held.map((h) => (
                <li key={h.symbol}>
                  <StockButton symbol={h.symbol} onStock={onStock} /> {h.weight_pct.toFixed(1)}%
                  {h.decided_on && <span className={MUTED}> เลือกเมื่อ {longDay(h.decided_on)}{h.change_since_pct != null && ` · ตั้งแต่นั้น ${signedPct(h.change_since_pct)}`}</span>}
                  {h.bought_because && <span className="block">เหตุผลเดิม: {h.bought_because}</span>}
                </li>
              ))}
            </ul>
          </More>
        )}
      </Step>

      {isAi && (
        <>
          <Step title="หุ้นที่สนใจ" note={trail.listed.length > 0 ? `เสนอ ${trail.proposed.length} ตัว แล้วผลัดกันเลือกกับ AI รายอื่น ได้มา ${trail.listed.length} ตัว` : nothing('shortlist')}>
            {trail.listed.length > 0 && <p>{names(trail.listed)}</p>}
            {given.length > 0 && <p className={MUTED}>ตัวที่ไม่ได้เสนอเอง แต่ได้จากการแบ่งเมื่อรายชื่อไม่พอ: {names(given)}</p>}
            {lost.length > 0 && <More title={`เสนอแต่ไม่ได้ (${lost.length})`}><p>{names(lost)}</p></More>}
            <Rejected answers={rejected('shortlist')} />
          </Step>
          <Step title="ชั่งข้อดีข้อเสีย" note={trail.notes.length > 0 ? `อ่านข้อมูลเต็ม ${trail.notes.length} ตัว รวมหุ้นที่ AI รายอื่นเลือกไว้` : nothing('notes')}>
            {trail.notes.length > 0 && <More title="ดูโน้ตรายตัว"><Notes notes={trail.notes} chosen={chosen} onStock={onStock} /></More>}
            <Rejected answers={rejected('notes')} />
          </Step>
          <Step title="ร่างพอร์ตก่อนถก" note={draft ? `${draft.picks.length} ตัว · ตัวโปรดคือ ${draft.favourite}` : 'รอบนี้ไม่มีร่าง'}>
            {draft && <More title="ดูร่างและเหตุผล"><Portfolio picks={draft.picks} onStock={onStock} /></More>}
            <Rejected answers={rejected('draft')} />
          </Step>
          <Step
            title="คืนถก"
            note={!debate ? 'ไม่ได้ร่วมถก' : debate.moves.length > 0 ? `เปลี่ยนพอร์ต ${debate.moves.length} ตัวหลังถก` : trail.status === 'debated' ? 'ฟังแล้วยืนยันร่างเดิม' : 'ไม่มีการเปลี่ยนพอร์ต'}
          >
            {debate && (
              <>
                {debate.replies.length > 0 && <Replies replies={debate.replies} onStock={onStock} />}
                {debate.because.length > 0 && <Because changes={debate.because} onStock={onStock} />}
                {debate.moves.length > 0 && (
                  <ul className="flex flex-wrap gap-x-4 gap-y-1 tabular-nums">
                    {debate.moves.map((m) => <li key={m.symbol}><StockButton symbol={m.symbol} onStock={onStock} /> {m.from_pct.toFixed(1)}% → {m.to_pct.toFixed(1)}%</li>)}
                  </ul>
                )}
                <More title={`ความเห็นที่พูด (${debate.said.length})`}><Comments comments={debate.said} onStock={onStock} /></More>
                <More title={`ความเห็นที่ได้ฟัง (${debate.heard.length})`}><Comments comments={debate.heard} onStock={onStock} /></More>
              </>
            )}
            <Rejected answers={rejected('comment', 'final')} />
          </Step>
        </>
      )}

      {trail.contestant.kind === 'formula' && (
        <Step title="ตรวจทีละเกณฑ์" note={trail.formula ? `ตรวจ ${trail.formula.looked_at} ตัว` : `ค่าที่ใช้ตรวจ: ${NOT_KEPT}`}>
          {trail.formula && <Formula stocks={trail.formula.stocks} onStock={onStock} />}
        </Step>
      )}

      <Step title="พอร์ตจริง" note={HOW[trail.status] ?? (trail.contestant.kind === 'monkey' ? `สุ่มด้วยเลข ${trail.seed ?? '-'} ไม่มีเหตุผล` : `${trail.picks.length} ตัว ซื้อขายที่ราคาเปิด ${longDay(trail.fill_on)}`)}>
        {trail.picks.length > 0 && (
          <Portfolio picks={trail.picks} onStock={onStock} tag={(symbol) => (isAi && trail.listed.length > 0 && !listed.has(symbol) && !trail.held.some((h) => h.symbol === symbol) ? 'รับมาจากวงถก' : null)} />
        )}
        {trail.trades.length > 0 && <More title={`รายการซื้อขายจำลอง (${trail.trades.length})`}><Trades trades={trail.trades} onStock={onStock} /></More>}
      </Step>

      <Step title="ระหว่างเดือน" note={trail.events.length === 0 ? (trail.contestant.kind === 'formula' ? 'สูตรไม่ปรับตามข่าว' : 'ไม่มีเหตุการณ์ที่เกี่ยวกับรายนี้') : undefined}>
        {trail.events.length > 0 && <Events events={trail.events} revealAfter={trail.reveal_after} />}
      </Step>

      <Step title={trail.result?.finished === false ? 'ผลถึงตอนนี้' : 'ผลของรอบ'} note={trail.result ? undefined : 'รอราคาปิดวันแรก'}>
        {trail.result && <Result result={trail.result} />}
      </Step>
    </ol>
  )
}
