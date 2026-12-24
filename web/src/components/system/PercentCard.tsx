/** A share as a percentage. Rounded down, so 100% always means every one; no share at all when nothing counts yet. */
export default function PercentCard({ label, good, total, detail, empty }: {
  label: string
  good: number
  total: number
  detail: string
  empty: string
}) {
  const percent = total > 0 ? Math.floor((good / total) * 100) : null
  const tone = percent === null || percent >= 90 ? 'bg-emerald-500' : percent >= 70 ? 'bg-amber-400' : 'bg-rose-500'
  return (
    <div className="rounded-2xl border border-edge bg-white px-4 py-3.5">
      <h2 className="text-xs font-semibold text-slate-700">{label}</h2>
      <p className="mt-0.5 text-3xl font-bold tabular-nums text-slate-900">{percent === null ? 'ยังไม่มี %' : `${percent}%`}</p>
      {percent !== null && (
        <div aria-hidden="true" className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-200">
          <div className={`h-full rounded-full ${tone}`} style={{ width: `${percent}%` }} />
        </div>
      )}
      <p className="mt-2 text-xs text-slate-700">{percent === null ? empty : detail}</p>
    </div>
  )
}
