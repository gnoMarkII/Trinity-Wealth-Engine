import type { ArenaPastEventDTO } from '../../../api/types'
import { Event } from '../EventsPanel'
import { Rejected } from './parts'
import { EventSeen } from './Seen'

export default function Events({ events, revealAfter }: { events: ArenaPastEventDTO[]; revealAfter: number }) {
  return (
    <ul className="space-y-3">
      {events.map((e) => (
        <li key={e.number}>
          <ul><Event event={{ ...e, answers: [e.answer], round_number: 0, wide: false, missed: false }} revealAfter={revealAfter} /></ul>
          {e.touched.length > 0 && (
            <div>
              <strong>ข่าวกระทบหุ้นที่ถือ:</strong>
              <ul className="list-disc pl-5">
                {e.touched.map((t) => <li key={t.symbol} className="break-words">{t.symbol} <span className={t.effect === 'worse' ? 'text-rose-700' : 'text-emerald-700'}>{t.effect === 'worse' ? 'แย่ลง' : 'ดีขึ้น'}</span> {t.how}</li>)}
              </ul>
            </div>
          )}
          {e.seen && <EventSeen seen={e.seen} />}
          <Rejected answers={e.rejected} />
        </li>
      ))}
    </ul>
  )
}
