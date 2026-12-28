import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, ApiError } from '../api/client'
import type { ArenaOverviewDTO, ArenaReviewDTO, ArenaSeasonDTO } from '../api/types'
import ArenaChart from '../components/arena/ArenaChart'
import ArenaCity from '../components/arena/ArenaCity'
import { CARD, dollars, lookOf } from '../components/arena/arenaLabels'
import { canDrawCity, firstView, rememberView, type ArenaView } from '../components/arena/city/cityView'
import { playersOf } from '../components/arena/city/cityData'
import CalendarPanel from '../components/arena/CalendarPanel'
import ContestantPanel from '../components/arena/ContestantPanel'
import DebateNight from '../components/arena/DebateNight'
import type { DebateLine } from '../components/arena/debateLines'
import EventsPanel from '../components/arena/EventsPanel'
import GuessCard from '../components/arena/GuessCard'
import HaltedStocks from '../components/arena/HaltedStocks'
import { MEDALS } from '../components/arena/medals'
import SeasonPanel from '../components/arena/SeasonPanel'
import Standings from '../components/arena/Standings'
import WhatToDo from '../components/arena/WhatToDo'
import { Toast } from '../components/common/Toast'
import { AlertTriangleIcon, RefreshIcon } from '../components/ui/AppIcons'
import Button from '../components/ui/Button'
import { TopLoadingRibbon } from '../components/ui/FlowSkeleton'
import Modal from '../components/ui/Modal'
import { westernDayTime } from '../lib/dateFormat'
import { longDay, monthName, signedPct } from '../lib/yearlyReport'

/** The server looks every half hour; after this long something is wrong with it. */
const QUIET_MS = 3 * 3_600_000
/** While a round is being prepared the page looks by itself. */
const LOOK_AGAIN_MS = 20_000

type Tab = 'ranking' | 'calendar' | 'chart' | 'summary' | 'debate' | 'events' | 'guess' | 'rules'
type Action = 'practice' | 'season' | 'stop'
type ToastState = { message: string; type: 'success' | 'error' }

const NAMES = { practice: 'รอบซ้อม', season: 'ฤดูกาลจริง' }
const STATUS = { active: 'กำลังแข่ง', finished: 'จบแล้ว', stopped: 'หยุดกลางทาง' }

function describe(season: ArenaSeasonDTO): string {
  const kind = season.practice ? 'รอบซ้อม ผลไม่นับ' : 'ฤดูกาลจริง'
  return `${kind} · ${STATUS[season.status]} · จบแล้ว ${season.rounds_finished} จาก ${season.round_count} รอบ`
}

function Notes({ season }: { season: ArenaSeasonDTO }) {
  const notes = []
  if (season.status === 'active' && !season.last_run_at) {
    notes.push('ระบบยังไม่ได้ตรวจสนามครั้งแรก ปกติใช้เวลาไม่กี่นาที แล้วกดโหลดใหม่')
  }
  if (season.status === 'active' && season.last_run_at && Date.now() - Date.parse(season.last_run_at) > QUIET_MS) {
    notes.push(`ระบบไม่ได้ตรวจสนามตั้งแต่ ${westernDayTime(season.last_run_at)} ถ้าเพิ่งเปิดแอป รอสักครู่แล้วกดโหลดใหม่ ปกติตรวจทุก 30 นาทีเมื่อเปิดแอปอยู่`)
  }
  if (season.status === 'active' && season.last_error) notes.push(season.last_error)
  if (notes.length === 0) return null
  return (
    <div role="status" className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900 dark:border-amber-300/40 dark:bg-amber-400/15 dark:text-amber-100">
      <AlertTriangleIcon className="mt-px h-4 w-4 shrink-0" aria-hidden="true" />
      <div>{notes.map((note) => <p key={note}>{note}</p>)}</div>
    </div>
  )
}

function ConfirmAction({ action, arena, busy, onCancel, onConfirm }: {
  action: Action
  arena: ArenaOverviewDTO
  busy: boolean
  onCancel: () => void
  onConfirm: () => void
}) {
  const stopping = action === 'stop'
  return (
    <Modal titleId="arena-confirm" onClose={onCancel}>
      <h2 id="arena-confirm" className="text-base font-bold text-slate-900">{stopping ? 'หยุดการแข่งนี้' : `เริ่ม${NAMES[action]}`}</h2>
      <p className="mt-2 text-sm text-slate-700">
        {stopping
          ? 'หยุดทันทีและแข่งต่อจากเดิมไม่ได้ ผลที่ผ่านมายังดูได้จนกว่าจะเริ่มการแข่งใหม่'
          : `${arena.next_start[action] === arena.next_start.practice ? 'ผู้แข่งจะเริ่มเลือกหุ้นทันที ใช้เวลาราว 10 นาที เปิดแอปไว้จนเสร็จ' : 'ผู้แข่งจะเลือกหุ้นก่อนวันแรก'} และได้ราคาเปิดวันที่ ${longDay(arena.next_start[action])} กติกาแก้ไม่ได้หลังเริ่ม`}
      </p>
      <div className="mt-4 flex justify-end gap-2">
        <Button variant="secondary" size="sm" onClick={onCancel}>ยกเลิก</Button>
        <Button variant={stopping ? 'danger' : 'primary'} size="sm" disabled={busy} onClick={onConfirm}>{stopping ? 'หยุดการแข่ง' : 'เริ่ม'}</Button>
      </div>
    </Modal>
  )
}

export default function Arena() {
  const [arena, setArena] = useState<ArenaOverviewDTO | null>(null)
  const [failed, setFailed] = useState(false)
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState<string | null>(null)
  const [action, setAction] = useState<Action | null>(null)
  const [busy, setBusy] = useState(false)
  const [toast, setToast] = useState<ToastState | null>(null)
  const [view, setView] = useState<ArenaView>(firstView)
  const [cityFailed, setCityFailed] = useState(false)
  const [tab, setTab] = useState<Tab>('ranking')
  const [folded, setFolded] = useState(false)
  const [line, setLine] = useState<DebateLine | null>(null)
  const [review, setReview] = useState<{ key: string; found: ArenaReviewDTO | null } | null>(null)
  const [reviewTry, setReviewTry] = useState(0)
  const requestRef = useRef(0)

  const load = useCallback(async () => {
    const id = ++requestRef.current
    setLoading(true)
    try {
      const found = await api.getArena()
      if (requestRef.current !== id) return
      setArena(found)
      setFailed(false)
    } catch {
      if (requestRef.current === id) setFailed(true)
    } finally {
      if (requestRef.current === id) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const openingFor = arena?.season?.opening_for
  useEffect(() => {
    if (!openingFor) return
    const timer = setInterval(() => void load(), LOOK_AGAIN_MS)
    return () => clearInterval(timer)
  }, [openingFor, load])

  const runNow = async () => {
    setBusy(true)
    try {
      await api.runArena()
      setToast({ message: 'สั่งแล้ว ผู้แข่งใช้เวลาเลือกหุ้นราว 10 นาที', type: 'success' })
    } catch (exc) {
      setToast({ message: exc instanceof ApiError && exc.status === 409 ? exc.message : 'ทำรายการไม่สำเร็จ', type: 'error' })
    } finally {
      setBusy(false)
    }
  }

  const switchView = () => {
    const next = view === 'city' ? 'plain' : 'city'
    if (next === 'city' && !canDrawCity()) {
      setCityFailed(true)
      return
    }
    setCityFailed(false)
    setLine(null)
    setView(next)
    rememberView(next)
  }
  // Not remembered: the next visit may well work
  const dropCity = useCallback(() => {
    setCityFailed(true)
    setLine(null)
    setView('plain')
  }, [])

  const confirm = async () => {
    if (!action) return
    setBusy(true)
    try {
      if (action === 'stop') await api.stopArenaSeason()
      else await api.startArenaSeason(action === 'practice')
      setToast({ message: action === 'stop' ? 'หยุดการแข่งแล้ว' : `เริ่ม${NAMES[action]}แล้ว`, type: 'success' })
      setSelected(null)
      await load()
    } catch (exc) {
      setToast({ message: exc instanceof ApiError && exc.status === 409 ? exc.message : 'ทำรายการไม่สำเร็จ', type: 'error' })
    } finally {
      setBusy(false)
      setAction(null)
    }
  }

  const season = arena?.season ?? null
  const isActive = season?.status === 'active'
  const rounds = arena?.rounds ?? []
  const lastRound = rounds[rounds.length - 1]
  const champions = rounds.filter((r) => r.champion)
  const version = `${season?.id}|${season?.booked_to}|${lastRound?.number}`
  const reviewKey = `${version}|${season?.status}`
  const hasReview = season != null
  useEffect(() => {
    if (!hasReview) return
    let cancelled = false
    api
      .getArenaReview()
      .then((found) => !cancelled && setReview({ key: reviewKey, found }))
      .catch(() => !cancelled && setReview({ key: reviewKey, found: null }))
    return () => {
      cancelled = true
    }
  }, [hasReview, reviewKey, reviewTry])
  const reviewed = review?.key === reviewKey ? review : null
  const hasAi = arena?.players.some((p) => p.kind === 'ai') ?? false
  const guessing = arena?.guessing
  const canGuess = guessing != null && (guessing.round != null || guessing.history.length > 0)
  const shown = selected ?? (lastRound ? (arena?.standings[0]?.id ?? 'monkey') : null)
  const pick = (id: string | null) => {
    setLine(null)
    setSelected(id)
    if (id) setFolded(false)
  }
  const openTab = (next: Tab) => {
    setLine(null)
    setTab(next)
    setFolded(false)
  }

  const alerts = (
    <>
      {failed && (
        <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800 dark:border-rose-300/40 dark:bg-rose-950 dark:text-rose-200">
          โหลดสนามไม่สำเร็จ{arena ? ' กำลังแสดงข้อมูลเดิม' : ' กดโหลดใหม่อีกครั้ง'}
        </p>
      )}
      {cityFailed && <p role="status" className="text-xs text-slate-600">เปิดภาพ 3D ไม่ได้ กำลังใช้มุมมองธรรมดา ข้อมูลครบเหมือนกัน</p>}
    </>
  )
  const promise = (
    <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-300">
      <strong className="text-slate-800 dark:text-white">เงินจำลองทั้งหมด</strong> ใช้ดูว่าใครเลือกหุ้นได้ดีกว่าตลาดและดีกว่าการสุ่ม ไม่ใช่คำแนะนำซื้อ
    </p>
  )
  const buttons = (
    <div className="flex flex-wrap items-center gap-2">
      {arena && <Button variant="secondary" size="sm" onClick={switchView}>{view === 'city' ? 'มุมมองธรรมดา' : 'มุมมองเมือง 3D'}</Button>}
      <Button variant="secondary" size="sm" onClick={() => void load()} disabled={loading}>
        <span className="flex items-center gap-1.5">
          <RefreshIcon className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          โหลดใหม่
        </span>
      </Button>
      {season && (
        <Link to="/arena/history" className="rounded-xl border border-sky-200/90 bg-white/85 px-4 py-1.5 text-xs font-medium text-slate-700 shadow-sm hover:border-sky-300 hover:bg-sky-50/70 dark:border-white/20 dark:bg-white/10 dark:text-slate-100 dark:hover:bg-white/20">
          ย้อนดูการตัดสินใจ
        </Link>
      )}
      {isActive && <Button variant="danger" size="sm" onClick={() => setAction('stop')}>หยุดการแข่ง</Button>}
    </div>
  )
  const debate = hasAi && lastRound && <DebateNight key={`${season?.id}|${lastRound.number}`} round={lastRound.number} onSpeak={setLine} />
  const events = season && lastRound && <EventsPanel key={season.id} version={`${version}|${season.last_run_at}`} />
  const retryReview = () => {
    setReview(null)
    setReviewTry((n) => n + 1)
  }
  const summary = hasReview && (lastRound != null || (reviewed?.found?.hall.length ?? 0) > 0) && (
    <SeasonPanel key={season.id} season={season} review={reviewed?.found ?? null} failed={reviewed != null && !reviewed.found} onRetry={retryReview} />
  )
  const start = (
    <>
      {arena && !arena.enabled && (
        <div className={`${CARD} text-xs text-slate-700 dark:text-slate-200`}>
          <h2 className="text-sm font-bold text-slate-900 dark:text-white">สนามถูกปิดไว้</h2>
          <p className="mt-1">ลบ <code>ARENA_ENABLED=false</code> ออกจากไฟล์ .env แล้วเปิดเซิร์ฟเวอร์ใหม่</p>
        </div>
      )}
      {arena && <WhatToDo arena={arena} busy={busy} onStart={setAction} onRun={() => void runNow()} onChange={() => void load()} />}
    </>
  )
  const calendar = arena && <CalendarPanel version={`${version}|${season?.status}|${season?.opening_for}`} />
  const status = season && (
    <p className="text-xs text-slate-600 dark:text-slate-300">
      {describe(season)}
      {season.booked_to && ` · ปิดบัญชีถึง ${longDay(season.booked_to)}`}
      {season.next_round_on && ` · รอบถัดไป ${longDay(season.next_round_on)}`}
      {season.last_run_at && ` · ระบบตรวจล่าสุด ${westernDayTime(season.last_run_at)}`}
    </p>
  )
  const guess = arena && guessing && (
    <GuessCard key={guessing.round?.number} guessing={guessing} players={arena.players} onDone={() => void load()} />
  )
  const waiting = season && arena && (
    <>
      {isActive && <HaltedStocks stocks={arena.halted} onDone={() => void load()} />}
      {!lastRound && isActive && !season.opening_for && season.next_round_on && (
        <p className="rounded-2xl border border-dashed border-edge bg-white p-8 text-center text-sm text-slate-600 dark:border-white/20 dark:bg-transparent dark:text-slate-300">
          รอบแรกใช้ราคาเปิดวันที่ {longDay(season.next_round_on)} ผู้แข่งจะเลือกหุ้นก่อนนั้น
        </p>
      )}
      {lastRound && !arena.chart && (
        <div className="rounded-2xl border border-dashed border-edge bg-white p-6 text-center text-sm text-slate-600 dark:border-white/20 dark:bg-transparent dark:text-slate-300">
          <p>เลือกหุ้นแล้ว ผลวันแรกจะมาหลังตลาดปิดวันที่ {longDay(lastRound.fill_on)}</p>
          <div className="mt-3 flex flex-wrap justify-center gap-2">
            {playersOf(arena).map((id) => (
              <Button key={id} size="sm" variant={shown === id ? 'primary' : 'secondary'} aria-pressed={shown === id} onClick={() => pick(id)}>{lookOf(id).short}</Button>
            ))}
          </div>
        </div>
      )}
    </>
  )
  const early = season?.too_early && arena?.chart && (
    <p className="text-xs font-semibold text-amber-900 dark:text-amber-200">
      ยังเร็วไปที่จะบอกว่าใครเก่ง ต้องครบ {season.rounds_to_rank} รอบก่อน ตอนนี้เป็นอันดับชั่วคราว
    </p>
  )
  const chart = arena?.chart && (
    <section className={CARD}>
      <h2 className="mb-2 text-sm font-bold text-slate-900 dark:text-white">ผลตอบแทนตั้งแต่เริ่ม</h2>
      <ArenaChart chart={arena.chart} standings={arena.standings} />
    </section>
  )
  const records = season && arena?.chart && (
    <>
      {season.rounds_finished > 0 && arena.rivals.length > 0 && (
        <p className="text-xs text-slate-700 dark:text-slate-200">
          <strong>คู่ปรับ:</strong>{' '}
          {arena.rivals.map((r) => `${lookOf(r.ai).short} ชนะ ${r.won} แพ้ ${r.lost}${r.drawn ? ` เสมอ ${r.drawn}` : ''} ต่อ ${lookOf(r.formula).short}`).join(' · ')}
        </p>
      )}
      {champions.length > 0 && (
        <p className="text-xs text-slate-700 dark:text-slate-200">
          <strong>แชมป์ประจำรอบ:</strong>{' '}
          {champions.map((r) => `${monthName(r.month)} ${lookOf(r.champion!).short}`).join(' · ')}
        </p>
      )}
    </>
  )
  const rules = season && (
    <ul className="mt-2 list-disc space-y-1 pl-5">
      <li>เริ่มคนละ {dollars(season.start_cash)} จัดพอร์ตใหม่เดือนละครั้ง ลิงถือ {season.picks} ตัว น้ำหนักเท่ากัน ไม่เกิน {season.per_sector} ตัวต่อ sector</li>
      <li>
        สูตรของเราซื้อหุ้นที่มีกำไร งบไม่มีป้ายเตือน ปันผลโตต่อเนื่องอย่างน้อย {season.buy_dividend_years} ปี และได้คะแนนเทียบใน sector เดียวกัน Quality ตั้งแต่ {season.buy_quality} กับ Value ตั้งแต่ {season.buy_value}
        ถือไม่เกิน {season.picks} ตัว ไม่เกิน {season.per_sector} ตัวต่อ sector เริ่มตัวละเท่ากัน ถ้าผ่านไม่ครบ ที่เหลือเป็นเงินสด
        แล้วถือต่อจน Quality ต่ำกว่า {season.keep_quality} Value ต่ำกว่า {season.keep_value} ปันผลหยุดโต ขาดทุน หรืองบมีป้ายเตือน ตัวที่โตเกิน {season.max_weight_pct}% ตัดเหลือเท่านั้น และไม่ปรับตามข่าวระหว่างเดือน
      </li>
      {hasAi && (
        <li>
          AI ถือ {season.min_picks}–{season.max_picks} ตัว ไม่เกิน {season.max_weight_pct}% ต่อหุ้น และ {season.max_sector_pct}% ต่อ sector ที่เหลือเป็นเงินสดได้
          ทุกรายเห็นข้อมูลชุดเดียวกัน แต่ผลัดกันเลือกหุ้นเข้ารายชื่อของตัวเองคนละ {season.shortlist} ตัว แล้วร่างพอร์ตจากรายชื่อนั้นกับหุ้นที่ถืออยู่ ถกแล้วรับหุ้นของรายอื่นได้ไม่เกิน {season.max_borrowed} ตัว และใช้โมเดล {season.ai_model} ตลอดฤดูกาล
        </li>
      )}
      <li>ทุกคนได้ราคาเปิดวันเดียวกัน เสียค่าซื้อขาย {season.cost_pct.toFixed(2)}% ต่อข้าง ปันผลเข้าเป็นเงินสดก่อนหักภาษี</li>
      {hasAi && (
        <li>
          ระหว่างเดือน AI และลิงปรับพอร์ตได้เมื่อหุ้นที่ถือประกาศงบหรือแกว่งเกิน {season.unusual_move} เท่าของวันปกติ (ไม่เกิน {season.stock_answers} ครั้ง รวม {season.stock_turnover_pct}% ของพอร์ตต่อรอบ)
          และเมื่อ S&P 500 แกว่งเกิน {season.market_move_pct}% VIX ข้าม {season.vix_level} หรือคุณประกาศข่าวใหญ่ (ไม่เกิน {season.wide_answers} ครั้ง ครั้งละ {season.wide_turnover_pct}%) ได้ราคาเปิดถัดไปหลังตอบเสมอ
        </li>
      )}
      <li>ลงจากจุดสูงสุด {season.half_at_pct}% ระบบขายครึ่งหนึ่ง ลงถึง {season.cash_at_pct}% ขายทั้งหมดจนถึงรอบหน้า ตัวเทียบไม่ใช้กฎนี้</li>
      <li>“เทียบ SPY” คือผลตอบแทนที่มากหรือน้อยกว่า SPY เป็นจุดเปอร์เซ็นต์ และเป็นตัวตัดสินอันดับ</li>
      <li>เหรียญประจำรอบ: {MEDALS.map(({ name, rule }) => `${name} ${rule(season)}`).join(' · ')}</li>
      <li>“ชนะพอร์ตสุ่ม” คือชนะกี่เปอร์เซ็นต์ของพอร์ตที่สุ่มหุ้นจากรายชื่อเดียวกัน {season.random_books.toLocaleString()} ชุด ราว 50% แปลว่าไม่ต่างจากโชค</li>
    </ul>
  )
  const dialogs = (
    <>
      {action && arena && <ConfirmAction action={action} arena={arena} busy={busy} onCancel={() => setAction(null)} onConfirm={() => void confirm()} />}
      {toast && <Toast key={toast.message} {...toast} onClose={() => setToast(null)} />}
    </>
  )

  if (arena && view === 'city') {
    const tabs: { id: Tab; name: string }[] = [
      { id: 'ranking', name: 'อันดับ' },
      { id: 'calendar', name: 'ปฏิทิน' },
      ...(chart ? [{ id: 'chart' as const, name: 'กราฟ' }] : []),
      ...(summary ? [{ id: 'summary' as const, name: 'สรุป' }] : []),
      ...(debate ? [{ id: 'debate' as const, name: 'คืนถก' }] : []),
      ...(events ? [{ id: 'events' as const, name: 'เหตุการณ์' }] : []),
      ...(canGuess ? [{ id: 'guess' as const, name: 'ทายผล' }] : []),
      ...(rules ? [{ id: 'rules' as const, name: 'กติกา' }] : []),
    ]
    // A tab can go away when a new round or season starts
    const current = tabs.some((t) => t.id === tab) ? tab : 'ranking'
    const chosen = arena.standings.find((r) => r.id === selected)
    return (
      <>
        <ArenaCity
          arena={arena}
          version={version}
          selected={selected}
          onSelect={pick}
          line={line}
          replay={reviewed?.found?.replay ?? null}
          onFail={dropCity}
          compact={folded || line != null}
          header={(
            <div className="space-y-2">
              <header className="pointer-events-auto w-fit max-w-full rounded-2xl border border-white/15 bg-slate-950/[0.88] px-4 py-3 shadow-xl">
                <h1 className="text-sm font-extrabold tracking-tight text-white mid:text-lg">สนามแข่งพอร์ตหุ้น</h1>
                <div className="hidden mid:block">{promise}</div>
                <div className="mt-2">{buttons}</div>
              </header>
              <div className="pointer-events-auto max-w-xl">{alerts}</div>
            </div>
          )}
        >
          <div className="flex shrink-0 items-center gap-1 border-b border-white/15 p-2">
            {selected ? (
              <>
                <Button size="sm" variant="secondary" onClick={() => pick(null)}>ดูทั้งเมือง</Button>
                <p className="min-w-0 flex-1 truncate px-2 text-sm font-bold text-white">
                  {lookOf(selected).short}{chosen && <span className="tabular-nums"> {signedPct(chosen.gain_pct)}</span>}
                </p>
              </>
            ) : (
              <div role="group" aria-label="รายละเอียดของสนาม" className="flex min-w-0 flex-1 flex-wrap gap-0.5">
                {tabs.map(({ id, name }) => (
                  <button
                    key={id}
                    type="button"
                    aria-pressed={current === id}
                    onClick={() => openTab(id)}
                    className={`min-h-9 rounded-xl px-1.5 text-xs font-semibold ${current === id ? 'bg-white text-slate-900' : 'text-slate-200 hover:bg-white/15'}`}
                  >
                    {name}
                  </button>
                ))}
              </div>
            )}
            {!line && <Button size="sm" variant="ghost" className="shrink-0 !px-2" aria-expanded={!folded} onClick={() => setFolded(!folded)}>{folded ? 'ขยาย' : 'ย่อ'}</Button>}
          </div>
          {!folded && (
            <div key={selected ?? current} className="min-h-0 flex-1 space-y-4 overflow-y-auto overflow-x-hidden p-4 [container-type:inline-size]">
              {selected ? <ContestantPanel id={selected} version={version} standing={chosen} /> : (
                <>
                  {current === 'ranking' && (
                    <>
                      {status}
                      {start}
                      {season && <Notes season={season} />}
                      {waiting}
                      {early}
                      {arena.chart && <Standings rows={arena.standings} selected={selected} onSelect={pick} />}
                      {records}
                    </>
                  )}
                  {current === 'calendar' && (
                    <>
                      {start}
                      {calendar}
                    </>
                  )}
                  {current === 'chart' && chart}
                  {current === 'summary' && summary}
                  {current === 'debate' && debate}
                  {current === 'events' && events}
                  {current === 'guess' && guess}
                  {current === 'rules' && (
                    <section className="text-xs text-slate-200">
                      <h2 className="text-sm font-bold text-white">กติกาและวิธีอ่านผล</h2>
                      {promise}
                      {rules}
                      <p className="mt-3">ในเมือง ทุกตึกและวงแหวน SPY ใช้มาตราส่วนเดียวกัน ความสูงขยายให้เห็นผลต่างชัด ตัวเลขจริงดูจากป้ายและแท็บอันดับ</p>
                    </section>
                  )}
                </>
              )}
            </div>
          )}
        </ArenaCity>
        {dialogs}
      </>
    )
  }

  return (
    <div className="custom-scrollbar h-full space-y-4 overflow-y-auto p-4 sm:p-5 lg:p-6 xl:p-8">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-slate-900">สนามแข่งพอร์ตหุ้น</h1>
          {promise}
        </div>
        {buttons}
      </header>
      {loading && !arena && <TopLoadingRibbon label="กำลังโหลดสนาม..." />}
      {alerts}
      {debate}
      {start}
      {calendar}
      {season && arena && (
        <>
          {status}
          <Notes season={season} />
          {guess}
          {waiting}
          {arena.chart && (
            <>
              {early}
              <section aria-label="อันดับ" className="rounded-2xl border border-edge bg-white [container-type:inline-size]">
                <Standings rows={arena.standings} selected={shown} onSelect={setSelected} />
              </section>
              {chart}
              {records}
            </>
          )}
          {shown && <div className="[container-type:inline-size]"><ContestantPanel id={shown} version={version} standing={arena.standings.find((r) => r.id === shown)} /></div>}
          {summary}
          {events}
          <details className="rounded-2xl border border-edge bg-white px-4 py-3 text-xs text-slate-700">
            <summary className="cursor-pointer font-semibold text-slate-800">กติกาและวิธีอ่านผล</summary>
            {rules}
          </details>
        </>
      )}
      {dialogs}
    </div>
  )
}
