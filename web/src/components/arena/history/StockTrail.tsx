import type { ArenaStockRoundDTO, ArenaStockTrailDTO } from '../../../api/types'
import { longDay, monthName } from '../../../lib/yearlyReport'
import { CARD } from '../arenaLabels'
import { MUTED, OUTCOMES, VIEWS } from './historyLabels'
import Cites from '../Cites'
import Events from './Events'
import { Because, Checks, Comments, Moat, Replies, Step, Trades } from './parts'
import { Seen } from './Seen'

function interest({ proposed, listed, held_pct: held }: ArenaStockRoundDTO): string {
  const start = held != null ? `ถืออยู่แล้ว ${held.toFixed(1)}% · ` : ''
  if (listed) return `${start}${proposed ? 'เสนอเองและได้เข้ารายชื่อ' : 'ไม่ได้เสนอเอง แต่ได้เข้ารายชื่อจากการแบ่ง'}`
  return `${start}${proposed ? 'เสนอแล้ว แต่ไม่ได้เข้ารายชื่อของตัวเอง' : 'ไม่ได้เสนอหุ้นนี้'}`
}

function decided(round: ArenaStockRoundDTO): string {
  if (round.pick) return `${round.held_pct == null ? 'เลือกเข้าพอร์ต' : 'อยู่ในพอร์ตต่อ'} ${round.pick.weight_pct.toFixed(1)}%`
  if (round.status === 'kept') return round.held_pct == null ? 'ไม่ได้ถือ เพราะรอบนี้ใช้พอร์ตเดิม' : 'ถือต่อ เพราะรอบนี้ใช้พอร์ตเดิม'
  return round.held_pct == null ? 'ไม่ได้เลือก' : 'ขายออก'
}

function Round({ round, isAi, revealAfter }: { round: ArenaStockRoundDTO; isAi: boolean; revealAfter: number }) {
  const { data, note, draft, move, pick, formula } = round
  return (
    <section className={CARD}>
      <h3 className="mb-3 text-sm font-bold text-slate-900">รอบ {monthName(round.month)} {round.month.slice(0, 4)} · {decided(round)}</h3>
      <ol className="ml-1.5 text-xs leading-relaxed text-slate-700">
        {isAi && (
          <Step title="ข้อมูลที่เห็น" note={data ? `${data.full ? 'อ่านข้อมูลเต็ม' : 'เห็นแค่ในตารางรวม'}${data.as_of ? ` วันที่ ${longDay(data.as_of)}` : ''}` : 'รอบนี้ไม่ได้เห็นข้อมูลของหุ้นนี้'}>
            {data && <Seen data={data} />}
          </Step>
        )}
        {isAi && <Step title="ความสนใจ" note={interest(round)} />}
        {note && (
          <Step title={`โน้ต: ${VIEWS[note.view]}`}>
            <p><strong className="text-emerald-700">ข้อดี</strong> {note.good}</p>
            <p><strong className="text-rose-700">ข้อเสีย</strong> {note.bad}</p>
            {note.news && <p><strong>ข่าวและงบที่จะออก</strong> {note.news}</p>}
            {note.moat && <Moat moat={note.moat} />}
          </Step>
        )}
        {formula && (
          <Step title={`ผลตรวจเกณฑ์: ${OUTCOMES[formula.outcome]}`} note={formula.why_sold || undefined}><Checks stock={formula} /></Step>
        )}
        {draft && <Step title={`ร่างก่อนถก ${draft.weight_pct.toFixed(1)}%`}><p>{draft.reason}</p><Cites cites={draft.cites} /></Step>}
        {(round.comments.length > 0 || move || round.because.length > 0) && (
          <Step title="ในวงถก" note={move ? `น้ำหนักเปลี่ยน ${move.from_pct.toFixed(1)}% → ${move.to_pct.toFixed(1)}%` : 'น้ำหนักไม่เปลี่ยน'}>
            {round.replies.length > 0 && <Replies replies={round.replies} />}
            {round.because.length > 0 && <Because changes={round.because} />}
            {move && round.because.length === 0 && !round.replies.some((r) => r.convinced) && <p className={MUTED}>AI ไม่ได้บอกเหตุผลเฉพาะของหุ้นนี้</p>}
            {round.comments.length > 0 && <Comments comments={round.comments} />}
          </Step>
        )}
        <Step title={decided(round)} note={pick?.reason || undefined}>
          {pick && pick.cites.length > 0 && <Cites cites={pick.cites} />}
          {round.trades.length > 0 && <Trades trades={round.trades} />}
        </Step>
        {round.events.length > 0 && <Step title="เหตุการณ์ระหว่างเดือน"><Events events={round.events} revealAfter={revealAfter} /></Step>}
      </ol>
    </section>
  )
}

/** One stock with one contestant, through every round of the season */
export default function StockTrail({ trail }: { trail: ArenaStockTrailDTO }) {
  if (trail.rounds.length === 0) return <p className="text-xs text-slate-700">ผู้แข่งรายนี้ไม่ได้เกี่ยวข้องกับ {trail.symbol} ในฤดูกาลนี้</p>
  return (
    <div className="space-y-4">
      {trail.rounds.map((round) => <Round key={round.number} round={round} isAi={trail.contestant.kind === 'ai'} revealAfter={trail.reveal_after} />)}
    </div>
  )
}
