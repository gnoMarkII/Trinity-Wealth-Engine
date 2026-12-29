import { useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import type { CompanyProfileDTO } from '../../api/types'
import { longDay } from '../../lib/yearlyReport'
import { Advantage } from './Advantage'
import { FlowList, FlowPicture } from './IncomeFlow'
import { canBeDrawn, margins, NARROWEST } from './incomeFlowLayout'
import { partName } from './incomeFlowNames'

type Kind = CompanyProfileDTO['revenue_parts'][number]['kind']
const KINDS: { key: Kind; label: string }[] = [
  { key: 'segment', label: 'ธุรกิจ' },
  { key: 'product', label: 'สินค้า' },
  { key: 'place', label: 'พื้นที่' },
]

const WIDEST = 1120

/** The list of stocks beside it can be open or closed, so the width of the window says little. */
function useWidth() {
  const ref = useRef<HTMLElement>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    if (!ref.current || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry?.contentRect.width ?? 0)))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])
  return { ref, width: Math.min(width, WIDEST) }
}

function Revenue({ profile }: { profile: CompanyProfileDTO }) {
  const [chosen, setChosen] = useState<Kind | null>(null)
  const { ref, width } = useWidth()
  const kinds = KINDS.filter(({ key }) => profile.revenue_parts.some((p) => p.kind === key))
  // Names such as CMBU say nothing to a reader, so a view with real names comes first
  const isClear = (key: Kind) => profile.revenue_parts.some((p) => p.kind === key && p.name && !/^[A-Z&]{2,5}$/.test(p.name))
  const kind = kinds.find((k) => k.key === chosen) ?? kinds.find((k) => isClear(k.key)) ?? kinds[0]
  const flow = profile.income_flow
  if (!kind && !flow) return null
  const parts = kind ? profile.revenue_parts.filter((p) => p.kind === kind.key).map((p) => ({ ...p, name: p.name && partName(p.name) })) : []
  const isPossible = Boolean(flow && canBeDrawn(flow))
  const isDrawn = isPossible && width >= NARROWEST
  const title = flow ? 'เงินมาจากไหน ไปไหน' : 'รายได้มาจากไหน'
  const year = flow?.year_end ?? profile.revenue_year
  return (
    <section ref={ref} aria-label={title} className="relative">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <h4 className="text-sm font-bold text-slate-900">
          {title}
          {year && <span className="ml-2 text-xs font-normal text-slate-600">ปีบัญชีถึง {longDay(year)}{flow && ' · +/−% คือเทียบปีก่อน'}</span>}
        </h4>
        {kinds.length > 1 ? (
          <div role="group" aria-label="แบ่งรายได้ตาม" className="flex rounded-xl border border-edge bg-surface-2 p-1">
            {kinds.map(({ key, label }) => (
              <button
                key={key}
                type="button"
                aria-pressed={key === kind?.key}
                onClick={() => setChosen(key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 ${
                  key === kind?.key ? 'bg-panel text-teal-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        ) : kind && (
          <span className="text-xs text-slate-600">แบ่งตาม{kind.label}</span>
        )}
      </div>
      {flow && <p className="mt-1 text-xs text-slate-600">กำไรต่อรายได้: <span className="font-semibold tabular-nums text-slate-900">{margins(flow)}</span></p>}
      {flow && !isPossible && <p className="mt-2 text-sm text-slate-700">{flow.stages.at(-1)!.amount < 0 ? 'ปีนี้ขาดทุน ค่าใช้จ่ายมากกว่ารายได้' : 'รายได้อย่างเดียวไม่พอค่าใช้จ่ายบางช่วง ต้องดูรายได้ก้อนอื่นช่วย'}</p>}
      {flow && isDrawn && (
        <div className="mt-3"><FlowPicture flow={flow} parts={flow.split_fits ? parts : []} width={width} /></div>
      )}
      {flow && isPossible && !flow.split_fits && parts.length > 0 && <p className="mt-3 text-xs text-slate-600">บริษัทแยกที่มาของรายได้จากยอดอีกแบบที่ไม่เท่ากับรายได้รวม จึงแสดงแยกจากกัน</p>}
      <div className={`mt-3 grid gap-x-10 gap-y-5 ${flow && !isDrawn && parts.length && width >= NARROWEST ? 'grid-cols-2' : ''}`}>
      {parts.length > 0 && <ul aria-label="สัดส่วนรายได้" className={`space-y-2.5 ${isDrawn && flow?.split_fits ? 'sr-only' : ''}`}>
        {parts.map((p) => (
          <li key={p.name ?? ''} className="text-sm">
            <div className="flex items-baseline justify-between gap-4">
              <span className={`min-w-0 break-words ${p.name ? 'text-slate-800' : 'text-slate-600'}`}>{p.name ?? 'อื่น ๆ หรือไม่ได้แยกไว้'}</span>
              <strong className="tabular-nums text-slate-900">{p.percent.toFixed(1)}%</strong>
            </div>
            <div aria-hidden="true" className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100">
              <div className={`h-full rounded-full ${p.name ? 'bg-section-accent' : 'bg-slate-400'}`} style={{ width: `${Math.min(100, p.percent)}%` }} />
            </div>
          </li>
        ))}
      </ul>}
      {flow && <div className={isDrawn ? 'sr-only' : undefined}><FlowList flow={flow} /></div>}
      </div>
    </section>
  )
}

/** What the company does, where its revenue comes from, what is left of it and how well it did over the years. It loads on its own, because the first time takes seconds. */
export function CompanyProfileCard({ ticker }: { ticker: string }) {
  const [answer, setAnswer] = useState<{ ticker: string; profile: CompanyProfileDTO | null } | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    api.getCompanyProfile(ticker, controller.signal)
      .then((profile) => { if (!controller.signal.aborted) setAnswer({ ticker, profile }) })
      .catch(() => { if (!controller.signal.aborted) setAnswer({ ticker, profile: null }) })
    return () => controller.abort()
  }, [ticker])

  const now = answer?.ticker === ticker ? answer : null
  const profile = now?.profile
  const hasText = Boolean(profile?.summary_th || profile?.business)
  const hasRevenue = Boolean(profile?.revenue_parts.length || profile?.income_flow)
  // A fund or an unknown ticker has nothing to tell
  const past = profile?.advantage
  if (profile && !hasText && !hasRevenue && !past && profile.missing.length === 0) return null

  return (
    <section aria-labelledby="company-profile-title" className="rounded-2xl border border-edge/90 bg-surface/80 p-5 shadow-sm">
      <h3 id="company-profile-title" className="text-base font-bold text-slate-900">บริษัทนี้ทำอะไร</h3>
      {!now && <p role="status" className="mt-2 text-sm text-slate-600">กำลังอ่านข้อมูลบริษัท ครั้งแรกใช้เวลาหลายวินาที</p>}
      {now && !hasText && !hasRevenue && !past && <p className="mt-2 text-sm text-slate-600">ดึงข้อมูลบริษัทไม่ได้ในตอนนี้ ลองเปิดหน้านี้ใหม่ในอีก 10 นาที</p>}
      {profile && (hasText || hasRevenue) && (
        <div className={`mt-2 grid gap-x-10 gap-y-5 ${hasText && hasRevenue && !profile.income_flow ? 'xl:grid-cols-2' : ''}`}>
          {hasText && (
            <div className="space-y-2 text-sm leading-relaxed text-slate-800">
              {profile.industry && <p className="text-xs font-semibold text-slate-600">{profile.industry}</p>}
              {profile.summary_th
                ? <p>{profile.summary_th}</p>
                : <p lang="en">{profile.business}</p>}
              {profile.summary_th && profile.business && (
                <details>
                  <summary className="w-fit cursor-pointer py-1 text-xs font-semibold text-sky-800">สรุปโดย AI ดูต้นฉบับของบริษัท</summary>
                  <p lang="en" className="mt-1 text-slate-700">{profile.business}</p>
                </details>
              )}
            </div>
          )}
          {hasRevenue && <Revenue key={ticker} profile={profile} />}
          {!hasRevenue && profile.missing.includes('revenue') && <p className="text-xs text-slate-600">ยังดึงที่มาของรายได้จาก SEC ไม่ได้</p>}
        </div>
      )}
      {past && <Advantage past={past} />}
      {profile && (hasText || hasRevenue) && profile.missing.includes('advantage') && !past && <p className="mt-4 text-xs text-slate-600">ยังดึงงบย้อนหลังจาก SEC ไม่ได้</p>}
    </section>
  )
}
