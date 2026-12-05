import React from 'react'

export interface AllocationItem {
  asset_class: string
  stance: string
  allocation_delta?: string | null
  asset_bucket?: string | null
}

export interface IllustrativeAllocationPieProps {
  allocations?: AllocationItem[]
  overallRegime?: string
  onComparePortfolio?: () => void
  className?: string
}

interface ComputedSlice {
  key: 'usEq' | 'thEq' | 'fi' | 'gold' | 'cash'
  label: string
  amount: number
  color: string
  dotColor: string
  textColor: string
  bgLight: string
  border: string
  note: string
}

interface RegimeWeights {
  usEq: number
  thEq: number
  fi: number
  gold: number
  cash: number
}

function getRegimeBaseWeights(regimeStr?: string): RegimeWeights {
  const lower = (regimeStr || '').toLowerCase()
  if (lower.includes('goldilocks') || lower.includes('expansion')) {
    return { usEq: 36, thEq: 18, fi: 18, gold: 12, cash: 16 }
  }
  if (lower.includes('recession') || lower.includes('slowdown')) {
    return { usEq: 12, thEq: 8, fi: 32, gold: 18, cash: 30 }
  }
  if (lower.includes('stagflation')) {
    return { usEq: 14, thEq: 10, fi: 20, gold: 24, cash: 32 }
  }
  if (lower.includes('reflation')) {
    return { usEq: 26, thEq: 18, fi: 21, gold: 15, cash: 20 }
  }
  return { usEq: 28, thEq: 15, fi: 22, gold: 15, cash: 20 }
}

function resolveSliceNote(
  key: ComputedSlice['key'],
  stance: 'overweight' | 'underweight' | 'neutral',
  regimeStr?: string
): string {
  const isDefensiveRegime =
    (regimeStr || '').toLowerCase().includes('recession') ||
    (regimeStr || '').toLowerCase().includes('stagflation')

  switch (key) {
    case 'usEq':
      if (stance === 'overweight') return 'สภาพแวดล้อมหนุน — ทยอยเพิ่มหุ้นคุณภาพเติบโต'
      if (stance === 'underweight') return 'ลดความเสี่ยงหุ้นแพง — เหลือเฉพาะกลุ่มจำเป็น'
      return isDefensiveRegime ? 'ถือสัดส่วนจำกัด เน้นหุ้นตั้งรับ' : 'คัดหุ้นกำไรแกร่ง ไม่ไล่ราคา'
    case 'thEq':
      if (stance === 'overweight') return 'Valuation น่าสนใจ — ทยอยสะสมหุ้นปันผลดี'
      if (stance === 'underweight') return 'ชะลอเพิ่มน้ำหนัก รอเงินต่างชาติหยุดขาย'
      return 'ราคาไม่แพง แบ่งไม้ทยอยเก็บระยะยาว'
    case 'fi':
      if (stance === 'overweight') return 'ล็อกดอกเบี้ยสูงและช่วยกันความผันผวนพอร์ต'
      if (stance === 'underweight') return 'ถือเฉพาะระยะสั้น ลดความเสี่ยงดอกเบี้ยขึ้น'
      return 'ถือกระจายความเสี่ยงรับกระแสเงินสดสม่ำเสมอ'
    case 'gold':
      if (stance === 'overweight') return 'หลุมหลบภัยเด่น กันความเสี่ยงเงินเฟ้อและภูมิรัฐศาสตร์'
      if (stance === 'underweight') return 'ถือติดพอร์ตขั้นต่ำ เน้นสินทรัพย์สร้างผลตอบแทน'
      return 'ถือเป็นประกันภัยพอร์ตในสัดส่วนสมดุล'
    case 'cash':
      if (stance === 'overweight') return 'สำรองสภาพคล่องสูง ปกป้องเงินต้นและรอช้อน'
      if (stance === 'underweight') return 'ลดเงินสดส่วนเกินเพื่อให้เงินทำงานในสินทรัพย์เสี่ยง'
      return 'สำรองสภาพคล่องเพื่อความยืดหยุ่นยามตลาดย่อ'
  }
}

export const IllustrativeAllocationPie: React.FC<IllustrativeAllocationPieProps> = ({
  allocations = [],
  overallRegime,
  onComparePortfolio,
  className = '',
}) => {
  const base = getRegimeBaseWeights(overallRegime)
  let { usEq, thEq, fi, gold } = base

  const trackedStances: Record<ComputedSlice['key'], 'overweight' | 'underweight' | 'neutral'> = {
    usEq: 'neutral',
    thEq: 'neutral',
    fi: 'neutral',
    gold: 'neutral',
    cash: 'neutral',
  }

  allocations.forEach((a) => {
    const name = (a.asset_class || '').toLowerCase()
    const stanceLower = (a.stance || '').toLowerCase()
    const delta = a.allocation_delta || ''

    let resolvedStance: 'overweight' | 'underweight' | 'neutral' = 'neutral'
    let shift = 0
    if (stanceLower.includes('overweight') || delta.includes('+')) {
      resolvedStance = 'overweight'
      shift = 4
    } else if (stanceLower.includes('underweight') || delta.includes('-')) {
      resolvedStance = 'underweight'
      shift = -4
    }

    if (name.includes('us equities') || name.includes('s&p') || name.includes('nasdaq')) {
      trackedStances.usEq = resolvedStance
      usEq = Math.max(8, Math.min(48, usEq + shift))
    } else if (name.includes('set') || name.includes('thai')) {
      trackedStances.thEq = resolvedStance
      thEq = Math.max(5, Math.min(28, thEq + shift))
    } else if (name.includes('treasur') || name.includes('bond') || name.includes('fixed')) {
      trackedStances.fi = resolvedStance
      fi = Math.max(10, Math.min(40, fi + shift))
    } else if (name.includes('gold') || name.includes('precious')) {
      trackedStances.gold = resolvedStance
      gold = Math.max(5, Math.min(28, gold + shift))
    } else if (name.includes('cash') || name.includes('liquidity') || name.includes('money market')) {
      trackedStances.cash = resolvedStance
    }
  })

  // Balance with cash so total equals exactly 100
  let cash = 100 - (usEq + thEq + fi + gold)
  if (cash < 10) {
    const diff = 10 - cash
    usEq = Math.max(8, usEq - Math.ceil(diff / 2))
    fi = Math.max(10, fi - Math.floor(diff / 2))
    cash = 100 - (usEq + thEq + fi + gold)
  }

  // Distinct 5-category Flow Sky palette (fixes duplicate blue between US Equities & Bonds)
  const slices: ComputedSlice[] = [
    {
      key: 'usEq',
      label: 'หุ้นสหรัฐฯ (S&P 500)',
      amount: usEq,
      color: 'bg-sky-500',
      dotColor: 'bg-sky-500',
      textColor: 'text-sky-950',
      bgLight: 'bg-sky-50/80',
      border: 'border-sky-200',
      note: resolveSliceNote('usEq', trackedStances.usEq, overallRegime),
    },
    {
      key: 'thEq',
      label: 'หุ้นไทย (SET)',
      amount: thEq,
      color: 'bg-emerald-500',
      dotColor: 'bg-emerald-500',
      textColor: 'text-emerald-950',
      bgLight: 'bg-emerald-50/80',
      border: 'border-emerald-200',
      note: resolveSliceNote('thEq', trackedStances.thEq, overallRegime),
    },
    {
      key: 'fi',
      label: 'พันธบัตรรัฐบาล',
      amount: fi,
      color: 'bg-indigo-500',
      dotColor: 'bg-indigo-500',
      textColor: 'text-indigo-950',
      bgLight: 'bg-indigo-50/80',
      border: 'border-indigo-200',
      note: resolveSliceNote('fi', trackedStances.fi, overallRegime),
    },
    {
      key: 'gold',
      label: 'ทองคำ',
      amount: gold,
      color: 'bg-amber-500',
      dotColor: 'bg-amber-500',
      textColor: 'text-amber-950',
      bgLight: 'bg-amber-50/80',
      border: 'border-amber-200',
      note: resolveSliceNote('gold', trackedStances.gold, overallRegime),
    },
    {
      key: 'cash',
      label: 'เงินสด / ตลาดเงิน',
      amount: cash,
      color: 'bg-teal-500',
      dotColor: 'bg-teal-500',
      textColor: 'text-teal-950',
      bgLight: 'bg-teal-50/80',
      border: 'border-teal-200',
      note: resolveSliceNote('cash', trackedStances.cash, overallRegime),
    },
  ]

  return (
    <div className={`min-w-0 overflow-hidden rounded-xl border border-sky-100 bg-white/95 p-4 shadow-sm space-y-3 ${className}`}>
      <div className="space-y-1.5 border-b border-slate-100 pb-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="basis-56 flex-1 min-w-0 font-bold text-slate-900 text-xs sm:text-[13px] flex flex-wrap items-center gap-2">
            <span>ตัวอย่างแบ่งเงินก้อนใหม่ 100 บาท (Illustrative 100-Baht Split)</span>
            {overallRegime && (
              <span className="rounded-full border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-semibold text-sky-900">
                อิงสภาวะ {overallRegime}
              </span>
            )}
          </div>

          {onComparePortfolio && (
            <button
              type="button"
              onClick={onComparePortfolio}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-sky-50/90 px-3 py-1.5 text-xs font-semibold text-sky-900 shadow-sm transition-colors hover:bg-sky-100 shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45"
            >
              <span>เทียบสัดส่วนนี้กับพอร์ตของฉัน</span>
              <span aria-hidden="true">→</span>
            </button>
          )}
        </div>
        <p className="text-[11px] text-slate-500 leading-relaxed">
          ตัวอย่างจำลองเชิงภาพ (Illustrative) ตามสภาวะเศรษฐกิจและ Tactical Stance ล่าสุด ไม่ใช่คำแนะนำสัดส่วนพอร์ตส่วนบุคคล
        </p>
      </div>

      {/* Visual Multi-Segment Bar */}
      <div className="h-4 w-full rounded-full overflow-hidden flex gap-0.5 bg-slate-100 p-0.5">
        {slices.map((s) => (
          <div
            key={s.key}
            className={`h-full ${s.color} transition-all duration-300 first:rounded-l-full last:rounded-r-full`}
            style={{ width: `${s.amount}%` }}
            title={`${s.label}: ${s.amount} บาท (${s.amount}%)`}
          />
        ))}
      </div>

      {/* Chip Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 pt-1">
        {slices.map((s) => (
          <div
            key={s.key}
            className={`rounded-lg border p-2.5 text-xs flex flex-col justify-between ${s.bgLight} ${s.border}`}
          >
            <div>
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-700">
                <span className={`h-2.5 w-2.5 rounded-full shrink-0 ${s.dotColor}`} aria-hidden="true" />
                <span className="truncate">{s.label}</span>
              </div>
              <div className="mt-1 font-mono text-base font-extrabold tabular-nums text-slate-900">
                {s.amount} <span className="font-sans text-[11px] font-normal text-slate-500">บาท</span>
              </div>
            </div>
            <p className="mt-1 text-[11px] text-slate-600 leading-snug" title={s.note}>
              {s.note}
            </p>
          </div>
        ))}
      </div>
    </div>
  )
}
