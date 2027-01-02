/** Facts the system writes from the figures, so that they are seen even when the AI leaves them out. */
export function ThingsToKnow({ facts }: { facts?: string[] }) {
  if (!facts?.length) return null
  return (
    <section aria-label="ข้อควรรู้" className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm leading-relaxed text-amber-950">
      <p className="font-semibold">ข้อควรรู้ก่อนอ่านบทวิเคราะห์</p>
      <ul className="mt-1 list-disc space-y-1 pl-5">{facts.map((fact) => <li key={fact}>{fact}</li>)}</ul>
      <p className="mt-1.5 text-xs text-amber-900">ระบบเขียนจากตัวเลข ไม่ใช่ความเห็นของ AI</p>
    </section>
  )
}

/** What the check of the text found that does not make it wrong enough to hide. */
export function TextNotes({ notes }: { notes?: string[] }) {
  if (!notes?.length) return null
  return (
    <section aria-label="หมายเหตุของบทวิเคราะห์" className="border-t border-edge/40 pt-2 text-xs leading-relaxed text-slate-600">
      <p className="font-semibold">หมายเหตุจากระบบตรวจข้อความ</p>
      <ul className="list-disc pl-5">{notes.map((note) => <li key={note}>{note}</li>)}</ul>
    </section>
  )
}
