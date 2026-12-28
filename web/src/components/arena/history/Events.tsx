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
          {e.seen && <EventSeen seen={e.seen} />}
          <Rejected answers={e.rejected} />
        </li>
      ))}
    </ul>
  )
}
