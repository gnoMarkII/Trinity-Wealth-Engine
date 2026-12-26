import { useState } from 'react'
import type { JournalEntryDTO } from '../../api/types'
import { westernDayTime } from '../../lib/dateFormat'
import { isOwnNote, readableJournal } from '../../lib/journalEntries'

function Entries({ entries }: { entries: JournalEntryDTO[] }) {
  return (
    <ul className="divide-y divide-slate-100">
      {entries.map((entry, idx) => (
        <li key={`${entry.timestamp}-${idx}`} className="py-3 text-left">
          <div className="font-mono text-[11px] tabular-nums text-slate-500">{westernDayTime(entry.timestamp)}</div>
          <div className="mt-1 whitespace-pre-wrap text-xs leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
            {readableJournal(entry.content)}
          </div>
        </li>
      ))}
    </ul>
  )
}

/** The user's own notes, with what the app recorded by itself behind a button. */
export default function JournalEntryList({ entries, emptyText }: { entries: JournalEntryDTO[]; emptyText: string }) {
  const [showSystem, setShowSystem] = useState(false)
  // The journal file is in the order of writing; a note on an old trade carries the day of the trade.
  const newestFirst = [...entries].sort((a, b) => b.timestamp.localeCompare(a.timestamp))
  const own = newestFirst.filter((e) => isOwnNote(e.content))
  const system = newestFirst.filter((e) => !isOwnNote(e.content))

  return (
    <div>
      {own.length > 0 ? (
        <Entries entries={own} />
      ) : (
        <p className="py-6 text-center text-xs text-slate-500">
          {system.length > 0 ? 'ไม่มีบันทึกที่เขียนเอง มีแต่ข้อความจากระบบ' : emptyText}
        </p>
      )}
      {system.length > 0 && (
        <div className="border-t border-slate-200 pt-2">
          <button
            type="button"
            aria-expanded={showSystem}
            onClick={() => setShowSystem(!showSystem)}
            className="py-1 text-xs font-semibold text-sky-700 hover:underline"
          >
            {showSystem ? 'ซ่อนข้อความจากระบบ' : `ดูข้อความจากระบบ (${system.length})`}
          </button>
          {showSystem && <Entries entries={system} />}
        </div>
      )}
    </div>
  )
}
