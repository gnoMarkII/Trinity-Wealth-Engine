import { useCallback, useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { DataHealthDTO, DataProblemDTO, DataSourceDTO } from '../../api/types'
import { RefreshIcon } from '../ui/AppIcons'
import Button from '../ui/Button'
import { TopLoadingRibbon } from '../ui/FlowSkeleton'
import PercentCard from './PercentCard'

const STATUS: Record<DataSourceDTO['status'], { label: string; tone: string }> = {
  ok: { label: 'ปกติ', tone: 'border-emerald-200 bg-emerald-50 text-emerald-800' },
  partial: { label: 'ได้บางส่วน', tone: 'border-amber-200 bg-amber-50 text-amber-900' },
  saved: { label: 'ใช้ข้อมูลเดิม', tone: 'border-amber-200 bg-amber-50 text-amber-900' },
  failed: { label: 'ล้มเหลว', tone: 'border-rose-200 bg-rose-50 text-rose-800' },
  idle: { label: 'ไม่ได้เรียกช่วงนี้', tone: 'border-slate-200 bg-slate-50 text-slate-700' },
  unknown: { label: 'ยังไม่มีข้อมูล', tone: 'border-slate-200 bg-slate-50 text-slate-700' },
  unchecked: { label: 'ยังไม่ได้ตรวจ', tone: 'border-slate-200 bg-white text-slate-600' },
}
const OUTCOMES: Record<DataProblemDTO['outcome'], string> = {
  failed: 'ดึงไม่ได้',
  saved: 'ใช้ข้อมูลเดิม',
  half: 'ได้มาไม่ครบ',
  suspect: 'ค่าน่าสงสัย',
}
const SHOWN_PROBLEMS = 6

const WHEN = new Intl.DateTimeFormat('th-TH', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
const DAY = new Intl.DateTimeFormat('th-TH', { day: 'numeric', month: 'short', timeZone: 'UTC' })

const FILED: Record<string, string> = { revenue: 'รายได้', operating_profit: 'กำไรดำเนินงาน', profit: 'กำไรสุทธิ', cash_flow: 'กระแสเงินสดจากการดำเนินงาน', shares: 'จำนวนหุ้น' }

function reasonText(reason: string): string {
  if (reason.startsWith('against filing: ')) {
    const newer = /newer (\d{4}-\d\d-\d\d)/.exec(reason)?.[1]
    const differences = [...reason.matchAll(/(\w+) ([+-])(\d+)%/g)].map(([, figure = '', sign, percent]) => (
      `${FILED[figure] ?? figure}${sign === '+' ? 'สูง' : 'ต่ำ'}กว่างบที่บริษัทส่ง ${Number(percent).toLocaleString('en-US')}%`
    ))
    return [...(newer ? [`บริษัทส่งงบถึง ${DAY.format(new Date(newer))} แล้ว แต่ยังใช้งบงวดก่อน`] : []), ...differences].join(', ')
  }
  const moved = /^moved (.+)$/.exec(reason)
  if (moved) return `เปลี่ยน ${moved[1]} จากค่าก่อนหน้า`
  const http = /^HTTP (\d+)$/.exec(reason)
  if (http) {
    if (http[1] === '429') return 'แหล่งข้อมูลจำกัดจำนวนครั้ง'
    if (http[1] === '401' || http[1] === '403') return 'แหล่งข้อมูลไม่อนุญาต'
    return Number(http[1]) >= 500 ? 'ระบบของแหล่งข้อมูลขัดข้อง' : `แหล่งข้อมูลตอบรหัส ${http[1]}`
  }
  if (/RateLimit/i.test(reason)) return 'แหล่งข้อมูลจำกัดจำนวนครั้ง'
  if (/Timeout/i.test(reason)) return 'ตอบช้าเกินกำหนด'
  if (/^(Operational|Database|Permission|OS|BadGzipFile|EOF|FileNotFound|JSONDecode)/.test(reason)) return 'อ่านหรือเขียนไฟล์ในเครื่องไม่ได้'
  if (/Connect|SSL|URLError|gaierror/i.test(reason)) return 'เชื่อมต่อไม่ได้'
  const share = /^(\d+) of (\d+) stocks$/.exec(reason)
  if (share) return `ได้มา ${share[1]} จาก ${share[2]} ตัว`
  if (reason === 'no data' || reason === 'no price' || reason === 'no rate' || reason === 'no accounts') return 'แหล่งข้อมูลไม่ส่งค่ามา'
  return reason ? 'แหล่งข้อมูลปฏิเสธหรือตอบผิดปกติ' : ''
}

function Badge({ source }: { source: DataSourceDTO }) {
  // Part of the answers is only true once there was one.
  const { label, tone } = STATUS[source.status === 'partial' && !source.last_ok_at ? 'failed' : source.status]
  return <span className={`shrink-0 rounded-md border px-2 py-0.5 text-[11px] font-bold ${tone}`}>{label}</span>
}

function History({ source }: { source: DataSourceDTO }) {
  const bad = source.history.filter((d) => d.failed + d.saved > 0).length
  const asked = source.history.filter((d) => d.ok + d.empty + d.saved + d.half + d.suspect + d.failed > 0).length
  if (asked === 0) return null
  const half = source.history.reduce((sum, d) => sum + d.half, 0)
  const summary = bad === 0 ? `ใช้งาน ${asked} วัน ${half > 0 ? 'ดึงได้ทุกวัน' : 'ไม่มีปัญหา'}` : `มีปัญหา ${bad} จาก ${asked} วันที่ใช้งาน`
  return (
    <div>
      <div role="img" aria-label={`30 วันล่าสุด ${summary}`} className="flex h-5 items-stretch gap-[2px]">
        {source.history.map((d) => {
          const good = d.ok + d.empty + d.half + d.suspect
          const problems = d.failed + d.saved
          const tone = !good && !problems ? 'bg-slate-200' : !problems ? 'bg-emerald-500' : good ? 'bg-amber-400' : 'bg-rose-500'
          return (
            <span
              key={d.day}
              title={`${DAY.format(new Date(d.day))}: สำเร็จ ${good} ครั้ง ไม่สำเร็จ ${problems} ครั้ง`}
              className={`w-1.5 rounded-sm ${tone}`}
            />
          )
        })}
      </div>
      <p className="mt-1 text-[11px] text-slate-600">30 วันล่าสุด: {summary}</p>
      {half > 0 && <p className="text-[11px] text-slate-600">แหล่งข้อมูลส่งมาไม่ครบ {half.toLocaleString('en-US')} ครั้ง</p>}
    </div>
  )
}

function Problems({ problems }: { problems: DataProblemDTO[] }) {
  if (problems.length === 0) return null
  const hidden = problems.length - SHOWN_PROBLEMS
  return (
    <ul className="space-y-0.5 text-xs text-slate-800">
      {problems.slice(0, SHOWN_PROBLEMS).map((p) => {
        const reason = reasonText(p.reason)
        return (
          <li key={p.item}>
            {p.item && <strong className="break-all font-semibold">{p.item} </strong>}
            {OUTCOMES[p.outcome]}
            {reason && ` (${reason})`}
            <span className="text-slate-600"> ตั้งแต่ {WHEN.format(new Date(p.since))}</span>
          </li>
        )
      })}
      {hidden > 0 && <li className="text-slate-600">และอีก {hidden} รายการ</li>}
    </ul>
  )
}

function SourceRow({ source, pageNames }: { source: DataSourceDTO; pageNames: Record<string, string> }) {
  const hasTrouble = source.status === 'failed' || source.status === 'saved' || source.status === 'partial'
  return (
    <li className="grid gap-3 px-4 py-3.5 md:grid-cols-[minmax(0,1fr)_15rem] md:items-start md:gap-6">
      <div className="min-w-0 space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="text-sm font-bold text-slate-900">{source.name}</h3>
          <Badge source={source} />
        </div>
        <p className="text-xs text-slate-600">
          จาก {source.provider}{' '}
          {source.pages.length > 0 ? `ใช้ในหน้า ${source.pages.map((p) => pageNames[p] ?? p).join(', ')}` : 'ยังไม่มีหน้าไหนใช้'}
        </p>
        {hasTrouble && <p className="text-xs font-semibold text-slate-900">ผลที่เกิด: {source.impact}</p>}
        {(source.status === 'unknown' || source.status === 'idle') && (
          <p className="text-xs text-slate-800">จะมีผลเมื่อ{source.called}</p>
        )}
        <Problems problems={source.problems} />
      </div>
      <div className="space-y-1.5">
        {source.status !== 'unchecked' && (
          <p className="text-xs text-slate-700">
            {source.last_ok_at ? `ได้ข้อมูลล่าสุด ${WHEN.format(new Date(source.last_ok_at))}` : 'ยังไม่เคยได้ข้อมูล'}
          </p>
        )}
        <History source={source} />
      </div>
    </li>
  )
}

function SourceList({ sources, pageNames }: { sources: DataSourceDTO[]; pageNames: Record<string, string> }) {
  return (
    <ul className="divide-y divide-slate-100">
      {sources.map((s) => <SourceRow key={s.id} source={s} pageNames={pageNames} />)}
    </ul>
  )
}

function QuietGroup({ title, sources, pageNames }: { title: string; sources: DataSourceDTO[]; pageNames: Record<string, string> }) {
  if (sources.length === 0) return null
  return (
    <details className="rounded-2xl border border-edge bg-white">
      <summary className="cursor-pointer rounded-2xl px-4 py-3 text-sm font-bold text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45">
        {title} ({sources.length})
      </summary>
      <SourceList sources={sources} pageNames={pageNames} />
    </details>
  )
}

function Group({ title, sources, pageNames }: { title: string; sources: DataSourceDTO[]; pageNames: Record<string, string> }) {
  if (sources.length === 0) return null
  return (
    <section>
      <h2 className="mb-2 text-sm font-bold text-slate-900">{title} ({sources.length})</h2>
      <div className="rounded-2xl border border-edge bg-white">
        <SourceList sources={sources} pageNames={pageNames} />
      </div>
    </section>
  )
}

export default function DataSourcesPanel() {
  const [data, setData] = useState<DataHealthDTO | null>(null)
  const [failed, setFailed] = useState(false)
  const [loading, setLoading] = useState(true)
  const [page, setPage] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setData(await api.getDataHealth())
      setFailed(false)
    } catch {
      setFailed(true)
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => {
    void load()
  }, [load])

  const pageNames = Object.fromEntries((data?.pages ?? []).map((p) => [p.id, p.name]))
  const sources = (data?.sources ?? []).filter((s) => !page || s.pages.includes(page))
  const problems = sources.filter((s) => s.needs_attention)
  const minor = sources.filter((s) => !s.needs_attention && ['failed', 'saved', 'partial'].includes(s.status))
  const good = sources.filter((s) => s.status === 'ok')
  const waiting = sources.filter((s) => s.status === 'idle' || s.status === 'unknown')
  const unchecked = sources.filter((s) => s.status === 'unchecked')
  const answered = problems.length + minor.length + good.length

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <p className="max-w-2xl text-sm text-slate-700">
          ผลจากการดึงข้อมูลจริงครั้งล่าสุดของแต่ละแหล่ง ระบบไม่ได้ยิงทดสอบเอง แหล่งที่ยังไม่มีใครเปิดใช้จึงยังไม่มีผล
        </p>
        <div className="flex items-center gap-2">
          <select
            aria-label="หน้าเว็บ"
            value={page}
            onChange={(e) => setPage(e.target.value)}
            className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
          >
            <option value="">ทุกหน้า</option>
            {(data?.pages ?? []).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <Button size="sm" variant="secondary" onClick={() => void load()} disabled={loading}>
            <span className="flex items-center gap-1.5 whitespace-nowrap">
              <RefreshIcon className="h-3.5 w-3.5" /> โหลดใหม่
            </span>
          </Button>
        </div>
      </div>

      {loading && !data && <TopLoadingRibbon label="กำลังโหลดสถานะข้อมูล..." />}
      {failed && (
        <p role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs font-semibold text-rose-800">
          โหลดสถานะข้อมูลไม่สำเร็จ{data ? ' ที่เห็นอยู่เป็นผลครั้งก่อน' : ''}
        </p>
      )}
      {data && (
        <PercentCard
          label="แหล่งข้อมูลที่ใช้งานได้ปกติ"
          good={good.length}
          total={answered}
          detail={`ปกติ ${good.length} จาก ${answered} แหล่งที่มีผลแล้ว ไม่นับอีก ${waiting.length + unchecked.length} แหล่งที่ยังไม่รู้ผล`}
          empty="ยังไม่มีผลการดึงข้อมูลให้แสดง"
        />
      )}
      {data && problems.length === 0 && minor.length + good.length > 0 && (
        <p className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm font-semibold text-emerald-900">
          {minor.length > 0
            ? `ยังไม่มีแหล่งที่ขัดข้องต่อเนื่อง มี ${minor.length} แหล่งที่เพิ่งสะดุด`
            : `ไม่พบปัญหาในแหล่งข้อมูลที่มีผลแล้ว ${good.length} แหล่ง`}
        </p>
      )}
      <Group title="ต้องดู" sources={problems} pageNames={pageNames} />
      <Group title="เพิ่งสะดุด" sources={minor} pageNames={pageNames} />
      <Group title="ปกติ" sources={good} pageNames={pageNames} />
      <QuietGroup title="ยังไม่ถูกเรียกใช้ช่วงนี้" sources={waiting} pageNames={pageNames} />
      <QuietGroup title="ระบบตรวจไม่ได้" sources={unchecked} pageNames={pageNames} />
    </div>
  )
}
