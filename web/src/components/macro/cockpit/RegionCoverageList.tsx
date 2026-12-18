import React from 'react'
import type { MacroDashboardDTO } from '../../../api/types'

type RegionalAssessments = NonNullable<MacroDashboardDTO['regional_assessments']>

export interface RegionCoverageListProps {
  assessments?: RegionalAssessments | null
  evaluatedAt?: string | null
  className?: string
}

const CORE_REGIONS = ['United States', 'Thailand', 'Euro Area']

function coverageClass(coverage: number): string {
  if (coverage >= 1) return 'text-emerald-700'
  if (coverage > 0) return 'text-amber-700'
  return 'text-slate-400'
}

/** Shows, per region, how complete the data behind its regime score was and what was missing. */
export const RegionCoverageList: React.FC<RegionCoverageListProps> = ({ assessments, evaluatedAt, className = '' }) => {
  if (!assessments) return null
  const entries = Object.entries(assessments).filter(([, v]) => v && typeof v === 'object')
  if (entries.length === 0) return null

  const rank = (name: string) => {
    const i = CORE_REGIONS.indexOf(name)
    return i === -1 ? CORE_REGIONS.length : i
  }
  entries.sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b))

  const scored = entries.filter(([name, v]) => CORE_REGIONS.includes(name) || (v.coverage ?? 0) > 0)
  const noData = entries.filter(([name, v]) => !CORE_REGIONS.includes(name) && (v.coverage ?? 0) <= 0)

  return (
    <div className={`rounded-lg border border-slate-200 bg-slate-50/70 p-3 space-y-2 ${className}`}>
      <p className="text-[11px] font-semibold text-slate-700">
        ความครบของข้อมูลที่ใช้ให้คะแนนรายภูมิภาค
        {evaluatedAt ? <span className="font-normal text-slate-500"> (ประเมิน {evaluatedAt.slice(0, 10)})</span> : null}
      </p>
      <ul className="space-y-1.5">
        {scored.map(([name, v]) => {
          const coverage = typeof v.coverage === 'number' ? v.coverage : 0
          const state = v.economic_state ?? v.state ?? 'Unknown'
          const gaps = (v.data_gaps ?? []).filter((g) => typeof g === 'string' && g.trim().length > 0)
          return (
            <li key={name} data-testid={`region-coverage-${name}`} className="text-[11px] leading-snug">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <span className="font-semibold text-slate-800">{name}</span>
                <span className="flex items-baseline gap-2">
                  <span className="text-slate-600">{state}</span>
                  <span className={`font-mono font-semibold tabular-nums ${coverageClass(coverage)}`}>
                    {Math.round(coverage * 100)}%
                  </span>
                </span>
              </div>
              {gaps.length > 0 && <p className="text-amber-800">ขาด: {gaps.join(', ')}</p>}
            </li>
          )
        })}
      </ul>
      {noData.length > 0 && (
        <p className="text-[11px] text-slate-500">
          ยังไม่มีข้อมูลพอให้คะแนน: {noData.map(([name]) => name).join(', ')}
        </p>
      )}
    </div>
  )
}
