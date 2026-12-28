import { useCallback, useMemo } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { ArenaPastSeasonDTO } from '../api/types'
import { CARD, lookOf } from '../components/arena/arenaLabels'
import { about } from '../components/arena/history/historyLabels'
import RoundTrail from '../components/arena/history/RoundTrail'
import StockTrail from '../components/arena/history/StockTrail'
import { useLoaded, type Loaded } from '../components/arena/history/useLoaded'
import Button from '../components/ui/Button'
import { monthName } from '../lib/yearlyReport'

const SELECT = 'mt-1 block min-h-9 w-full rounded-lg border border-slate-300 bg-white px-2.5 text-xs text-slate-900 focus-visible:outline focus-visible:outline-2 focus-visible:outline-flow-cyan'

const monthYear = (month: string): string => `${monthName(month)} ${month.slice(0, 4)}`
const seasonName = (s: ArenaPastSeasonDTO): string => `${s.practice ? 'รอบซ้อม' : 'ฤดูกาลจริง'} ${monthYear(s.first_month)}${s.status === 'stopped' ? ' (หยุดกลางทาง)' : s.status === 'active' ? ' (กำลังแข่ง)' : ''}`

/** Says what is going on until there is something to show */
function Waiting({ loaded, what }: { loaded: Loaded<unknown>; what: string }) {
  if (!loaded.failed) return <p role="status" className="text-xs text-slate-600">กำลังโหลด{what}...</p>
  return (
    <div role="alert" className="text-xs font-semibold text-rose-800">
      <p className="mb-2">{loaded.missing ?? `โหลด${what}ไม่สำเร็จ`}</p>
      {!loaded.missing && <Button size="sm" variant="secondary" onClick={loaded.retry}>ลองใหม่</Button>}
    </div>
  )
}

/** Looks back at why each contestant decided as it did. What is chosen is kept in the address. */
export default function ArenaHistory() {
  const [params, setParams] = useSearchParams()
  const history = useLoaded(api.getArenaHistory)
  const seasons = useMemo(() => history.found?.seasons.filter((s) => s.rounds.length > 0) ?? [], [history.found])

  // What the address does not say, or says wrongly, falls back to the latest
  const season = seasons.find((s) => String(s.id) === params.get('season')) ?? seasons[0]
  const round = season?.rounds.find((r) => String(r.number) === params.get('round')) ?? season?.rounds[season.rounds.length - 1]
  const who = season?.contestants.find((c) => c.id === params.get('who')) ?? season?.contestants[0]
  const stock = params.get('stock')

  const [seasonId, number, whoId] = [season?.id, round?.number, who?.id]
  const loadRound = useMemo(
    () => (seasonId != null && number != null && whoId && !stock ? () => api.getArenaTrail(seasonId, number, whoId) : null),
    [seasonId, number, whoId, stock],
  )
  const loadStock = useMemo(
    () => (seasonId != null && whoId && stock ? () => api.getArenaStockTrail(seasonId, whoId, stock) : null),
    [seasonId, whoId, stock],
  )
  const trail = useLoaded(loadRound)
  const story = useLoaded(loadStock)

  const go = useCallback((changes: Record<string, string | null>) => {
    setParams((now) => {
      const next = new URLSearchParams(now)
      for (const [name, value] of Object.entries(changes)) {
        if (value == null) next.delete(name)
        else next.set(name, value)
      }
      return next
    })
  }, [setParams])
  const openStock = useCallback((symbol: string) => go({ stock: symbol }), [go])

  return (
    <div className="custom-scrollbar h-full space-y-4 overflow-y-auto p-4 sm:p-5 lg:p-6 xl:p-8">
      <header>
        <Link to="/arena" className="text-xs font-semibold text-sky-800 underline">กลับไปสนามแข่ง</Link>
        <h1 className="mt-1 text-lg font-extrabold tracking-tight text-slate-900">ย้อนดูการตัดสินใจ</h1>
        <p className="mt-0.5 text-xs text-slate-600">ข้อมูลและเหตุผลที่บันทึกไว้ตอนนั้น ไม่ใช่ข้อมูลปัจจุบัน AI บอกได้เท่าที่เขียนไว้เท่านั้น</p>
      </header>

      {!history.found && <Waiting loaded={history} what="รายชื่อฤดูกาล" />}
      {history.found && !season && (
        <p className="rounded-2xl border border-dashed border-edge bg-white p-8 text-center text-sm text-slate-600">ยังไม่มีรอบที่เลือกหุ้นแล้ว เมื่อผู้แข่งเลือกหุ้นรอบแรกเสร็จ จะเปิดดูได้ที่นี่</p>
      )}

      {season && round && who && (
        <>
          <section aria-label="เลือกสิ่งที่จะย้อนดู" className={`${CARD} space-y-3 text-xs`}>
            <div className="grid gap-3 sm:grid-cols-2 lg:max-w-xl">
              <label className="font-semibold text-slate-700">ฤดูกาล
                <select className={SELECT} value={season.id} onChange={(e) => go({ season: e.target.value, round: null, stock: null })}>
                  {seasons.map((s) => <option key={s.id} value={s.id}>{seasonName(s)}</option>)}
                </select>
              </label>
              {!stock && (
                <label className="font-semibold text-slate-700">รอบ
                  <select className={SELECT} value={round.number} onChange={(e) => go({ round: e.target.value })}>
                    {season.rounds.map((r) => <option key={r.number} value={r.number}>รอบ {r.number} · {monthYear(r.month)}</option>)}
                  </select>
                </label>
              )}
            </div>
            <div role="group" aria-label="ผู้แข่ง" className="flex flex-wrap gap-1.5">
              {season.contestants.map((c) => (
                <Button key={c.id} size="sm" variant={c.id === who.id ? 'primary' : 'secondary'} aria-pressed={c.id === who.id} onClick={() => go({ who: c.id })}>{lookOf(c.id).short}</Button>
              ))}
            </div>
          </section>

          {stock ? (
            <section aria-label={`เรื่องของ ${stock}`} className="space-y-3">
              <div className="flex flex-wrap items-center gap-3">
                <Button size="sm" variant="secondary" onClick={() => go({ stock: null })}>กลับไปดูทั้งรอบ</Button>
                <h2 className="text-sm font-bold text-slate-900">{stock} กับ {lookOf(who.id).short}</h2>
                {story.found && (
                  <p className="text-xs text-slate-600">{about(story.found)} · <Link to={`/equity/${encodeURIComponent(stock)}`} className="font-semibold text-sky-800 underline">ข้อมูลปัจจุบัน</Link></p>
                )}
              </div>
              {story.found ? <StockTrail trail={story.found} /> : <Waiting loaded={story} what="เรื่องของหุ้น" />}
            </section>
          ) : (
            <section aria-label="ลำดับการตัดสินใจ" className={CARD}>
              <h2 className="mb-4 text-sm font-bold text-slate-900">{lookOf(who.id).short} · รอบ {monthYear(round.month)}</h2>
              {trail.found ? <RoundTrail key={`${season.id}|${round.number}|${who.id}`} trail={trail.found} onStock={openStock} /> : <Waiting loaded={trail} what="การตัดสินใจ" />}
            </section>
          )}
        </>
      )}
    </div>
  )
}
