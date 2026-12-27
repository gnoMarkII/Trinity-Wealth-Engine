import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../api/client'
import type { ArenaOverviewDTO, ArenaSeasonDTO } from '../api/types'
import ArenaChart from '../components/arena/ArenaChart'
import { dollars, lookOf } from '../components/arena/arenaLabels'
import ContestantPanel from '../components/arena/ContestantPanel'
import HaltedStocks from '../components/arena/HaltedStocks'
import Standings from '../components/arena/Standings'
import { Toast } from '../components/common/Toast'
import { AlertTriangleIcon, RefreshIcon } from '../components/ui/AppIcons'
import Button from '../components/ui/Button'
import { TopLoadingRibbon } from '../components/ui/FlowSkeleton'
import Modal from '../components/ui/Modal'
import { westernDayTime } from '../lib/dateFormat'
import { longDay, monthName, shortDay } from '../lib/yearlyReport'

/** The scheduled job comes every half hour; after this long something is wrong with it. */
const QUIET_MS = 3 * 3_600_000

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
    notes.push('งานตั้งเวลาของสนามยังไม่เคยทำงาน การแข่งจะเริ่มเมื่อติดตั้งงานนี้แล้ว (scripts/register_arena_task.ps1)')
  }
  if (season.status === 'active' && season.last_run_at && Date.now() - Date.parse(season.last_run_at) > QUIET_MS) {
    notes.push(`งานตั้งเวลาไม่ได้ทำงานตั้งแต่ ${westernDayTime(season.last_run_at)} ปกติทำงานทุก 30 นาทีเมื่อเปิดเครื่อง`)
  }
  if (season.status === 'active' && season.last_error) notes.push(season.last_error)
  if (notes.length === 0) return null
  return (
    <div role="status" className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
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
          : `ผู้แข่งจะเลือกหุ้นวันที่ ${longDay(arena.next_start[action])} และได้ราคาเปิดของวันนั้น กติกาแก้ไม่ได้หลังเริ่ม`}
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
  // Before the first day is booked there is no standing, but the choices can be read
  const players = ['formula-quality', 'formula-value', 'monkey']
  const shown = selected ?? (lastRound ? (arena?.standings[0]?.id ?? 'monkey') : null)

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-slate-900">สนามแข่งพอร์ตหุ้น</h1>
          <p className="mt-0.5 text-xs text-slate-600">
            <strong className="text-slate-800">เงินจำลองทั้งหมด</strong> ใช้ดูว่าใครเลือกหุ้นได้ดีกว่าตลาดและดีกว่าการสุ่ม ไม่ใช่คำแนะนำซื้อ
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="secondary" size="sm" onClick={() => void load()} disabled={loading}>
            <span className="flex items-center gap-1.5">
              <RefreshIcon className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
              โหลดใหม่
            </span>
          </Button>
          {isActive && <Button variant="danger" size="sm" onClick={() => setAction('stop')}>หยุดการแข่ง</Button>}
        </div>
      </header>

      {loading && !arena && <TopLoadingRibbon label="กำลังโหลดสนาม..." />}
      {failed && (
        <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800">
          โหลดสนามไม่สำเร็จ{arena ? ' กำลังแสดงข้อมูลเดิม' : ' กดโหลดใหม่อีกครั้ง'}
        </p>
      )}

      {arena && !arena.enabled && (
        <div className="rounded-2xl border border-edge bg-white p-4 text-xs text-slate-700">
          <h2 className="text-sm font-bold text-slate-900">สนามยังปิดอยู่</h2>
          <p className="mt-1">ตั้ง <code>ARENA_ENABLED=true</code> ในไฟล์ .env แล้วเปิดเซิร์ฟเวอร์ใหม่ จากนั้นติดตั้งงานตั้งเวลาด้วย <code>scripts/register_arena_task.ps1</code></p>
        </div>
      )}
      {arena?.enabled && !isActive && (
        <section className="rounded-2xl border border-edge bg-white p-4 text-xs text-slate-700">
          <h2 className="text-sm font-bold text-slate-900">เริ่มการแข่งใหม่</h2>
          <p className="mt-1">สูตร Quality, สูตร Value และลิงปาเป้า แข่งกันเดือนละรอบ เทียบกับ SPY และพอร์ตที่สุ่มหุ้นมา</p>
          <div className="mt-3 flex flex-wrap gap-2">
            <Button size="sm" variant="secondary" onClick={() => setAction('practice')}>รอบซ้อม เริ่ม {shortDay(arena.next_start.practice)}</Button>
            <Button size="sm" onClick={() => setAction('season')}>ฤดูกาลจริง เริ่ม {shortDay(arena.next_start.season)}</Button>
          </div>
        </section>
      )}

      {season && arena && (
        <>
          <p className="text-xs text-slate-600">
            {describe(season)}
            {season.booked_to && ` · ปิดบัญชีถึง ${longDay(season.booked_to)}`}
            {season.next_round_on && ` · รอบถัดไป ${longDay(season.next_round_on)}`}
            {season.last_run_at && ` · ระบบตรวจล่าสุด ${westernDayTime(season.last_run_at)}`}
          </p>
          <Notes season={season} />
          {isActive && <HaltedStocks stocks={arena.halted} onDone={() => void load()} />}

          {!lastRound && isActive && season.next_round_on && (
            <p className="rounded-2xl border border-dashed border-edge bg-white p-8 text-center text-sm text-slate-600">
              ผู้แข่งจะเลือกหุ้นวันที่ {longDay(season.next_round_on)}
            </p>
          )}
          {lastRound && !arena.chart && (
            <div className="rounded-2xl border border-dashed border-edge bg-white p-6 text-center text-sm text-slate-600">
              <p>เลือกหุ้นแล้ว ผลวันแรกจะมาหลังตลาดปิดวันที่ {longDay(lastRound.fill_on)}</p>
              <div className="mt-3 flex flex-wrap justify-center gap-2">
                {players.map((id) => (
                  <Button key={id} size="sm" variant={shown === id ? 'primary' : 'secondary'} aria-pressed={shown === id} onClick={() => setSelected(id)}>{lookOf(id).short}</Button>
                ))}
              </div>
            </div>
          )}

          {arena.chart && (
            <>
              {season.too_early && (
                <p className="text-xs font-semibold text-amber-900">
                  ยังเร็วไปที่จะบอกว่าใครเก่ง ต้องครบ {season.rounds_to_rank} รอบก่อน ตอนนี้เป็นอันดับชั่วคราว
                </p>
              )}
              <section aria-label="อันดับ" className="rounded-2xl border border-edge bg-white">
                <Standings rows={arena.standings} selected={shown} onSelect={setSelected} />
              </section>
              <section className="rounded-2xl border border-edge bg-white p-4">
                <h2 className="mb-2 text-sm font-bold text-slate-900">ผลตอบแทนตั้งแต่เริ่ม</h2>
                <ArenaChart chart={arena.chart} standings={arena.standings} />
              </section>
              {champions.length > 0 && (
                <p className="text-xs text-slate-700">
                  <strong>แชมป์ประจำรอบ:</strong>{' '}
                  {champions.map((r) => `${monthName(r.month)} ${lookOf(r.champion!).short}`).join(' · ')}
                </p>
              )}
            </>
          )}
          {shown && <ContestantPanel id={shown} version={`${season.id}|${season.booked_to}|${lastRound?.number}`} />}

          <details className="rounded-2xl border border-edge bg-white px-4 py-3 text-xs text-slate-700">
            <summary className="cursor-pointer font-semibold text-slate-800">กติกาและวิธีอ่านผล</summary>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>เริ่มคนละ {dollars(season.start_cash)} ถือ {season.picks} ตัว น้ำหนักเท่ากัน ไม่เกิน {season.per_sector} ตัวต่อ sector จัดพอร์ตใหม่เดือนละครั้ง</li>
              <li>ทุกคนได้ราคาเปิดวันเดียวกัน เสียค่าซื้อขาย {season.cost_pct.toFixed(2)}% ต่อข้าง ปันผลเข้าเป็นเงินสดก่อนหักภาษี</li>
              <li>ลงจากจุดสูงสุด {season.half_at_pct}% ระบบขายครึ่งหนึ่ง ลงถึง {season.cash_at_pct}% ขายทั้งหมดจนถึงรอบหน้า ตัวเทียบไม่ใช้กฎนี้</li>
              <li>“เทียบ SPY” คือผลตอบแทนที่มากหรือน้อยกว่า SPY เป็นจุดเปอร์เซ็นต์ และเป็นตัวตัดสินอันดับ</li>
              <li>“ชนะพอร์ตสุ่ม” คือชนะกี่เปอร์เซ็นต์ของพอร์ตที่สุ่มหุ้นจากรายชื่อเดียวกัน {season.random_books.toLocaleString()} ชุด ราว 50% แปลว่าไม่ต่างจากโชค</li>
            </ul>
          </details>
        </>
      )}

      {action && arena && <ConfirmAction action={action} arena={arena} busy={busy} onCancel={() => setAction(null)} onConfirm={() => void confirm()} />}
      {toast && <Toast key={toast.message} {...toast} onClose={() => setToast(null)} />}
    </div>
  )
}
