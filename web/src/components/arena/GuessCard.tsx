import { useState } from 'react'
import { api, ApiError } from '../../api/client'
import type { ArenaGuessingDTO, ArenaOverviewDTO } from '../../api/types'
import { westernDayTime } from '../../lib/dateFormat'
import Button from '../ui/Button'
import { CARD, lookOf } from './arenaLabels'

const NOBODY = 'nobody'
const SELECT = 'mt-1 block w-full rounded-lg border border-edge dark:border-white/15 bg-white dark:bg-slate-900 px-2 py-2 text-xs text-slate-900 dark:text-white'

const name = (id: string | null | undefined) => (id ? lookOf(id).short : 'ไม่มีใคร')

function Score({ history }: { history: ArenaGuessingDTO['history'] }) {
  const of = (who: 'you' | 'monkey') => {
    const own = history.filter((g) => g.who === who)
    return `แชมป์ถูก ${own.filter((g) => g.champion_right).length} · คนแพ้ลิงถูก ${own.filter((g) => g.below_right).length} จาก ${own.length} รอบ`
  }
  return (
    <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 tabular-nums">
      <dt className="font-semibold">คุณ</dt><dd>{of('you')}</dd>
      <dt className="font-semibold">🐒 ลิง</dt><dd>{of('monkey')}</dd>
    </dl>
  )
}

/** Guess the winner of the round against a monkey that guesses at random. It changes nothing in the contest. */
export default function GuessCard({ guessing, players, onDone }: {
  guessing: ArenaGuessingDTO
  players: ArenaOverviewDTO['players']
  onDone: () => void
}) {
  const [champion, setChampion] = useState('')
  const [below, setBelow] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { round, history } = guessing
  if (!round && history.length === 0) return null

  const send = async () => {
    if (!round) return
    setBusy(true)
    setError(null)
    try {
      await api.guessArenaRound({ round_number: round.number, champion, below_monkey: below === NOBODY ? null : below })
      onDone()
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 409 ? exc.message : 'ส่งคำทายไม่สำเร็จ')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section aria-label="ทายผล" className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
      <h2 className="text-sm font-bold text-slate-900 dark:text-white">ทายผลแข่งกับลิง</h2>
      {round?.mine && (
        <p className="mt-1">รอบที่ {round.number} คุณทายว่า <strong>{name(round.mine.champion)}</strong> เป็นแชมป์ และ <strong>{name(round.mine.below_monkey)}</strong> แพ้ลิง</p>
      )}
      {round && !round.mine && (
        <form
          className="mt-2 flex flex-wrap items-end gap-3"
          onSubmit={(event) => {
            event.preventDefault()
            void send()
          }}
        >
          <label className="font-semibold">
            แชมป์รอบที่ {round.number}
            <select required value={champion} onChange={(e) => setChampion(e.target.value)} className={SELECT}>
              <option value="" disabled>เลือก</option>
              {players.map((p) => <option key={p.id} value={p.id}>{name(p.id)}</option>)}
            </select>
          </label>
          <label className="font-semibold">
            ใครจะแพ้ลิง
            <select required value={below} onChange={(e) => setBelow(e.target.value)} className={SELECT}>
              <option value="" disabled>เลือก</option>
              {players.filter((p) => p.id !== 'monkey').map((p) => <option key={p.id} value={p.id}>{name(p.id)}</option>)}
              <option value={NOBODY}>ไม่มีใครแพ้ลิง</option>
            </select>
          </label>
          <Button size="sm" type="submit" disabled={busy || !champion || !below}>ส่งคำทาย</Button>
          <span className="text-slate-500 dark:text-slate-400">แก้ไม่ได้หลังส่ง ปิดรับ {westernDayTime(round.closes_at)}</span>
        </form>
      )}
      {error && <p role="alert" className="mt-2 font-semibold text-rose-800 dark:text-rose-300">{error}</p>}
      {history.length > 0 && <Score history={history} />}
    </section>
  )
}
