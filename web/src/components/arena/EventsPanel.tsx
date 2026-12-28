import { useEffect, useState, type FormEvent } from 'react'
import { api, ApiError } from '../../api/client'
import type { ArenaEventAnswerDTO, ArenaEventDTO, ArenaEventsDTO } from '../../api/types'
import { westernDayTime } from '../../lib/dateFormat'
import { shortDay, signedPct } from '../../lib/yearlyReport'
import Button from '../ui/Button'
import Cites from './Cites'
import { CARD, lookOf, points, tone } from './arenaLabels'
import { citeText } from './citeLabels'
import { foundText, PARTS, STATES } from './readyLabels'

const INPUT = 'mt-1 w-full rounded-lg border border-slate-300 dark:border-white/15 bg-white dark:bg-slate-900 px-2.5 py-1.5 text-xs text-slate-900 dark:text-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-flow-cyan'
const MUTED = 'text-slate-600 dark:text-slate-300'
const TITLE = 'text-sm font-bold text-slate-900 dark:text-white'

const NOT_ANSWERED: Record<string, string> = {
  failed: 'ส่งคำตอบที่ใช้ไม่ได้ จึงถือพอร์ตเดิม',
  quota: 'ใช้สิทธิ์ปรับครบแล้ว จึงถือพอร์ตเดิม',
  stopped: 'ขายหมดตามเกณฑ์ขาดทุนแล้ว รอรอบหน้า',
  missed: 'พลาด ตอบไม่ทัน',
}

function NewsForm({ onDone }: { onDone: () => void }) {
  const [news, setNews] = useState({ title: '', detail: '', link: '' })
  const [sending, setSending] = useState(false)
  const [note, setNote] = useState<{ text: string; failed: boolean } | null>(null)
  const field = (name: keyof typeof news) => ({
    className: INPUT,
    value: news[name],
    onChange: (event: { target: { value: string } }) => setNews((now) => ({ ...now, [name]: event.target.value })),
  })

  const send = async (event: FormEvent) => {
    event.preventDefault()
    setSending(true)
    setNote(null)
    try {
      await api.announceArenaNews(news)
      setNews({ title: '', detail: '', link: '' })
      setNote({ text: 'ประกาศแล้ว ผู้แข่งจะตอบเมื่อระบบตรวจรอบถัดไป', failed: false })
      onDone()
    } catch (exc) {
      const known = exc instanceof ApiError && exc.status === 409
      setNote({ text: known ? exc.message : 'ประกาศไม่สำเร็จ ตรวจข้อความและลิงก์อีกครั้ง', failed: true })
    } finally {
      setSending(false)
    }
  }

  return (
    <details>
      <summary className="cursor-pointer font-bold text-slate-800 dark:text-slate-100">ประกาศข่าวใหญ่ให้ผู้แข่ง</summary>
      <form onSubmit={send} className="mt-2 space-y-2">
        <p className={MUTED}>AI เห็นเฉพาะข้อความที่พิมพ์ ไม่ได้เปิดลิงก์ ประกาศแล้วแก้ไม่ได้ และใช้สิทธิ์ตอบของทุกราย 1 ครั้ง</p>
        <label className="block font-semibold">หัวข้อข่าว<input required minLength={5} maxLength={160} {...field('title')} /></label>
        <label className="block font-semibold">สาระสำคัญ<textarea rows={3} maxLength={1000} {...field('detail')} /></label>
        <label className="block font-semibold">ลิงก์ข่าว (ไม่ใส่ก็ได้)<input type="url" maxLength={500} placeholder="https://" {...field('link')} /></label>
        <Button type="submit" size="sm" disabled={sending}>ประกาศข่าว</Button>
      </form>
      {note && (
        <p role={note.failed ? 'alert' : 'status'} className={`mt-2 font-semibold ${note.failed ? 'text-rose-700 dark:text-rose-300' : 'text-emerald-700 dark:text-emerald-300'}`}>{note.text}</p>
      )}
    </details>
  )
}

function Answer({ answer, revealAfter }: { answer: ArenaEventAnswerDTO; revealAfter: number }) {
  const { changes, status, why, worth_pts: worth } = answer
  return (
    <li className="py-2">
      <p>
        <span aria-hidden="true" className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: lookOf(answer.id).ink }} />
        <strong className="text-slate-900 dark:text-white">{lookOf(answer.id).short}</strong>{' '}
        {status === 'changed' ? 'ปรับพอร์ต' : status === 'kept' ? 'ถือต่อ' : <span className={MUTED}>{NOT_ANSWERED[status]}</span>}
        {status === 'changed' && (worth == null
          ? <span className={MUTED}> · รอผลครบ {revealAfter} วันทำการ</span>
          : <> · <strong className={`tabular-nums ${tone(worth)}`}>{points(worth, 2)}</strong> เทียบกับไม่ปรับ</>)}
      </p>
      {why && <p className={MUTED}>{why}</p>}
      {changes.map((c) => (
        <div key={c.symbol} className="mt-1 pl-4">
          <strong className={c.to_pct > c.from_pct ? 'text-emerald-700 dark:text-emerald-300' : 'text-rose-700 dark:text-rose-300'}>
            {c.to_pct > c.from_pct ? 'ซื้อ' : 'ขาย'} {c.symbol}
          </strong>{' '}
          <span className="tabular-nums">{c.from_pct.toFixed(1)}% → {c.to_pct.toFixed(1)}%</span>
          {c.why && c.why !== why && <span className={`block ${MUTED}`}>{c.why}</span>}
          <Cites cites={c.cites} />
        </div>
      ))}
      {answer.fill_on && !answer.filled && <p className="mt-1 pl-4 font-semibold">ซื้อขายที่ราคาเปิด {shortDay(answer.fill_on)}</p>}
    </li>
  )
}

export function Event({ event, revealAfter }: { event: ArenaEventDTO; revealAfter: number }) {
  return (
    <li className={CARD}>
      {event.happenings.map((h) => (
        <div key={`${h.kind}${h.symbol}${h.headline}`} className="mb-1">
          <h3 className="font-bold text-slate-900 dark:text-white">{h.headline}</h3>
          <p className={`tabular-nums ${MUTED}`}>
            {[shortDay(h.day), h.name, ...Object.entries(h.facts).map(([name, value]) => citeText({ name, value }))].filter(Boolean).join(' · ')}
          </p>
          {h.detail && <p>{h.detail}</p>}
          {h.link && <a href={h.link} target="_blank" rel="noopener noreferrer" className="font-semibold underline">อ่านข่าว</a>}
          {h.after_pct != null && (
            <p className="tabular-nums">{revealAfter} วันทำการต่อมา {h.symbol ?? 'S&P 500'} <strong className={tone(h.after_pct)}>{signedPct(h.after_pct)}</strong></p>
          )}
        </div>
      ))}
      <p className="text-[11px] text-slate-500 dark:text-slate-400">ระบบพบเมื่อ {westernDayTime(event.found_at)}{event.missed && ' ช้าเกินไป จึงไม่ให้ปรับพอร์ต'}</p>
      {event.lacking.length > 0 && (
        <p className="mt-1 rounded-lg bg-amber-50 px-2 py-1 text-amber-900 dark:bg-amber-400/15 dark:text-amber-100">
          <strong>ข้อมูลไม่ครบ</strong> {event.lacking.map((i) => `${PARTS[i.what]} ${STATES[i.state]} (${foundText(i)})`).join(' · ')}{' '}
          {event.data_pending ? 'กำลังลองดึงใหม่ ไม่เกิน 2 ชั่วโมง' : 'AI จึงตอบด้วยข้อมูลเท่าที่มี'}
        </p>
      )}
      {!event.missed && (event.answers.length > 0
        ? <ul className="mt-1 divide-y divide-edge/60 dark:divide-white/15">{event.answers.map((a) => <Answer key={a.id} answer={a} revealAfter={revealAfter} />)}</ul>
        : <p className={`mt-1 ${MUTED}`}>กำลังรอคำตอบจากผู้แข่ง</p>)}
    </li>
  )
}

/** What happened during the month and who did what about it. `version` changes when the books have moved. */
export default function EventsPanel({ version }: { version: string }) {
  const [state, setState] = useState<{ found: ArenaEventsDTO | null } | null>(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    let cancelled = false
    api
      .getArenaEvents()
      .then((found) => !cancelled && setState({ found }))
      .catch(() => !cancelled && setState((now) => now ?? { found: null }))
    return () => {
      cancelled = true
    }
  }, [version, attempt])
  const again = () => setAttempt((n) => n + 1)

  const found = state?.found
  return (
    <section aria-label="เหตุการณ์ระหว่างเดือน" className="space-y-4 text-xs text-slate-700 dark:text-slate-200">
      <h2 className={TITLE}>เหตุการณ์ระหว่างเดือน</h2>
      {!state && <p className={MUTED}>กำลังโหลด...</p>}
      {state && !found && (
        <div role="alert" className="font-semibold text-rose-800 dark:text-rose-300">
          <p className="mb-2">โหลดเหตุการณ์ไม่สำเร็จ</p>
          <Button size="sm" variant="secondary" onClick={() => { setState(null); again() }}>ลองใหม่</Button>
        </div>
      )}
      {found?.week && (
        <div className={CARD}>
          <h3 className="font-bold text-slate-900 dark:text-white">สรุปสัปดาห์ {shortDay(found.week.first_day)} – {shortDay(found.week.last_day)}</h3>
          <ul className="mt-1 list-disc space-y-0.5 pl-5">{found.week.lines.map((line) => <li key={line}>{line}</li>)}</ul>
        </div>
      )}
      {found?.can_announce && <NewsForm onDone={again} />}
      {found && found.waiting.length > 0 && (
        <ul className="space-y-1">
          {found.waiting.map((w) => (
            <li key={w.title}><strong>{w.title}</strong> <span className={MUTED}>{w.too_late ? 'ประกาศไม่ทันก่อนเริ่มรอบใหม่' : 'รอผู้แข่งตอบ'}</span></li>
          ))}
        </ul>
      )}
      {found && found.events.length === 0 && (
        <p className={MUTED}>ยังไม่มีเหตุการณ์ ระบบคอยดูงบของหุ้นที่ถือ ราคาที่แกว่งผิดปกติ และวันที่ตลาดแกว่งแรง</p>
      )}
      {found && found.events.length > 0 && (
        <ol className="space-y-4">{found.events.map((e) => <Event key={e.number} event={e} revealAfter={found.reveal_after} />)}</ol>
      )}
    </section>
  )
}
