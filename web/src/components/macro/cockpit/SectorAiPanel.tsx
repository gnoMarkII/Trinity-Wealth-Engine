import React from 'react'
import type { SectorAnalysisDTO } from '../../../api/types'

interface SectorAiPanelProps {
  sectorAnalysis?: SectorAnalysisDTO | Record<string, any> | null
  viewMode?: 'easy' | 'pro'
  onNavigateToUsTab?: () => void
}

const SECTOR_THAI_NAMES: Record<string, string> = {
  XLK: 'เทคโนโลยี',
  XLV: 'การแพทย์',
  XLP: 'สินค้าจำเป็น',
  XLU: 'สาธารณูปโภค',
  XLF: 'การเงิน',
  XLE: 'พลังงาน',
  XLI: 'อุตสาหกรรม',
  XLY: 'สินค้าฟุ่มเฟือย',
  XLB: 'วัตถุดิบ',
  XLRE: 'อสังหาริมทรัพย์',
  XLC: 'สื่อสาร',
}

const METRIC_THAI_LABELS: Record<string, string> = {
  relative_momentum: 'โมเมนตัมเทียบตลาด (RS-Momentum)',
  relative_trend: 'แนวโน้มเทียบตลาด (RS-Ratio)',
  relative_strength: 'ความแข็งแกร่งเทียบตลาด',
  quadrant: 'โซนกลุ่มหุ้น',
  momentum_direction: 'ทิศทางโมเมนตัม',
  '1W_excess_pp': 'ผลตอบแทนเทียบ S&P 500 (1 สัปดาห์)',
  '1M_excess_pp': 'ผลตอบแทนเทียบ S&P 500 (1 เดือน)',
  '3M_excess_pp': 'ผลตอบแทนเทียบ S&P 500 (3 เดือน)',
  '6M_excess_pp': 'ผลตอบแทนเทียบ S&P 500 (6 เดือน)',
  '1Y_excess_pp': 'ผลตอบแทนเทียบ S&P 500 (1 ปี)',
  '1M_absolute_pct': 'ผลตอบแทน 1 เดือน',
  '3M_absolute_pct': 'ผลตอบแทน 3 เดือน',
}

const OPERATOR_THAI: Record<string, string> = {
  '>': 'สูงกว่า',
  '>=': 'ตั้งแต่',
  '<': 'ต่ำกว่า',
  '<=': 'ไม่เกิน',
  crosses_above: 'ตัดขึ้นเหนือ',
  crosses_below: 'ตัดลงต่ำกว่า',
}

const QUADRANT_THAI: Record<string, string> = {
  Leading: 'กำลังพุ่งแรง (Leading)',
  Improving: 'กำลังฟื้นตัว (Improving)',
  Weakening: 'เริ่มแผ่ว (Weakening)',
  Lagging: 'ยังซบเซา (Lagging)',
  rising: 'กำลังเร่งขึ้น (Rising)',
  falling: 'กำลังชะลอลง (Falling)',
  flat: 'ทรงตัว (Flat)',
}

function formatSectorName(ticker: string): string {
  const clean = ticker.trim().toUpperCase()
  const th = SECTOR_THAI_NAMES[clean]
  return th ? `${th} (${clean})` : clean
}

function formatMetricRefThai(metricRef: string): { sectorLabel: string; metricLabel: string } {
  const cleaned = metricRef.replace(/^sector:/i, '').trim()
  const dotIdx = cleaned.indexOf('.')
  if (dotIdx === -1) {
    return { sectorLabel: '', metricLabel: METRIC_THAI_LABELS[cleaned] || cleaned }
  }
  const ticker = cleaned.slice(0, dotIdx)
  const field = cleaned.slice(dotIdx + 1)
  return {
    sectorLabel: formatSectorName(ticker),
    metricLabel: METRIC_THAI_LABELS[field] || field.replace(/_/g, ' '),
  }
}

function formatUnitThai(unit?: string): string {
  const u = (unit || '').trim().toLowerCase()
  if (!u || u === 'category') return ''
  if (u === 'index') return 'จุด (เส้นแกน 100)'
  if (u === 'percentage_points' || u === 'pp') return 'pp'
  if (u === 'percent' || u === '%') return '%'
  return unit || ''
}

function formatWatchCondition(wc: any): { headline: string; reason: string } | null {
  if (typeof wc === 'string') {
    const trimmed = wc.trim()
    return trimmed ? { headline: trimmed, reason: '' } : null
  }
  if (!wc || typeof wc !== 'object') return null

  const metricRef = String(wc.metric_ref || wc.metric || '').trim()
  const rawTicker = String(wc.ticker || '').trim()
  const opRaw = String(wc.operator || '').trim()
  const opThai = OPERATOR_THAI[opRaw] || opRaw
  const threshold = wc.future_threshold
  const unitThai = formatUnitThai(wc.unit)
  const reason = String(wc.reason || wc.reason_th || wc.interpretation_th || '').trim()

  if (metricRef) {
    const { sectorLabel, metricLabel } = formatMetricRefThai(metricRef)
    const thresholdText =
      threshold !== undefined && threshold !== null
        ? `${threshold}${unitThai ? ` ${unitThai}` : ''}`
        : ''
    const parts = [sectorLabel, metricLabel].filter(Boolean).join(' · ')
    const expr = [parts, opThai, thresholdText].filter(Boolean).join(' ')
    return { headline: expr, reason }
  }

  const fallback = `${rawTicker ? `${formatSectorName(rawTicker)} ` : ''}${wc.condition || (threshold !== undefined && threshold !== null ? `ระดับเฝ้าระวัง ${threshold}${unitThai ? ` ${unitThai}` : ''}` : '')}`.trim()
  if (!fallback && !reason) return null
  return { headline: fallback || reason, reason: fallback ? reason : '' }
}

function formatResolvedClaim(m: any): string | null {
  if (typeof m === 'string') {
    const trimmed = m.trim()
    return trimmed || null
  }
  if (!m || typeof m !== 'object') return null

  const metricRef = String(m.metric_ref || '').trim()
  const ticker = String(m.ticker || '').trim()

  let valText = ''
  if (typeof m.numeric_value === 'number' && Number.isFinite(m.numeric_value)) {
    const unitRaw = String(m.unit || '').toLowerCase()
    const sign = unitRaw.includes('point') || unitRaw === 'pp' || unitRaw === '%' ? (m.numeric_value > 0 ? '+' : '') : ''
    const suffix = unitRaw === 'percentage_points' || unitRaw === 'pp' ? ' pp' : unitRaw === 'percent' || unitRaw === '%' ? '%' : ''
    valText = `${sign}${m.numeric_value.toFixed(2)}${suffix}`
  } else if (m.categorical_value) {
    valText = QUADRANT_THAI[String(m.categorical_value)] || String(m.categorical_value)
  } else if (m.value_text || m.formatted_value || m.value !== undefined) {
    valText = String(m.value_text || m.formatted_value || m.value)
  }

  if (metricRef) {
    const { sectorLabel, metricLabel } = formatMetricRefThai(metricRef)
    const left = [sectorLabel || (ticker ? formatSectorName(ticker) : ''), metricLabel]
      .filter(Boolean)
      .join(' · ')
    return valText ? `${left}: ${valText}` : left
  }

  const fallback = `${ticker ? formatSectorName(ticker) : ''}${valText ? `: ${valText}` : ''}`.trim()
  return fallback || null
}

export const SectorAiPanel: React.FC<SectorAiPanelProps> = ({
  sectorAnalysis,
  viewMode = 'easy',
  onNavigateToUsTab,
}) => {
  if (!sectorAnalysis) {
    return (
      <div className="rounded-xl border border-edge bg-panel p-4 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-900 mb-1">
          มุมมองรายกลุ่มอุตสาหกรรม (AI Sector Rotation Analysis)
        </h3>
        <p className="text-xs text-slate-500">
          ยังไม่มีบทวิเคราะห์กลุ่มอุตสาหกรรมจาก AI ในรอบนี้ (ข้อมูลคำนวณ RRG ดูได้ในแท็บสหรัฐอเมริกา)
        </p>
      </div>
    )
  }

  const analysis = sectorAnalysis as Record<string, any>
  const status = analysis.analysis_status || 'available'
  const summaryTh = analysis.summary_th || ''
  const rawMetrics = analysis.resolved_metrics || analysis.fact_claims || []
  const resolvedLabels = (Array.isArray(rawMetrics) ? rawMetrics : [])
    .map(formatResolvedClaim)
    .filter((v): v is string => Boolean(v))
  const rawWatchConditions = Array.isArray(analysis.watch_conditions) ? analysis.watch_conditions : []
  const formattedWatchConditions = rawWatchConditions
    .map(formatWatchCondition)
    .filter((v): v is { headline: string; reason: string } => Boolean(v))
  const snapshotId = analysis.snapshot_id || ''
  const asOfDate = analysis.as_of_date || ''

  return (
    <div className="min-w-0 overflow-hidden rounded-xl border border-sky-100 bg-panel p-4 shadow-sm space-y-3">
      {/* Title & Snapshot Provenance */}
      <div className="space-y-1.5 border-b border-sky-100/70 pb-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="basis-56 flex-1 min-w-0 text-sm font-semibold text-slate-900 flex flex-wrap items-center gap-1.5">
            <span>🔄</span>
            <span>มุมมองรายกลุ่มอุตสาหกรรม (AI Sector Rotation Analysis)</span>
          </h3>
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-slate-500">
            <span className="rounded bg-sky-50 text-sky-800 border border-sky-200 px-2 py-0.5 font-sans font-semibold">
              {status === 'available' ? 'วิเคราะห์แล้ว' : status}
            </span>
            {asOfDate && <span>ณ วันที่ {asOfDate}</span>}
          </div>
        </div>
        <p className="text-xs text-slate-500">
          AI ช่วยอ่านแผนที่หมุนเวียน 11 กลุ่มหุ้นสหรัฐฯ (S&amp;P 500) และสรุปเป็นภาษาคนร่วมกับสภาวะเศรษฐกิจ
        </p>
      </div>

      {/* Thai Narrative Summary */}
      {summaryTh ? (
        <div className="rounded-lg bg-sky-50/60 border border-sky-100/80 p-3 text-xs sm:text-[13px] leading-relaxed text-slate-800">
          <div className="font-semibold text-sky-950 mb-1 text-xs">
            📊 บทสรุปการหมุนเวียนกลุ่มหุ้น (Sector Rotation Narrative):
          </div>
          <p>{summaryTh}</p>
        </div>
      ) : (
        <p className="text-xs text-slate-600">
          กลุ่มอุตสาหกรรมถูกประเมินตามกรอบแนวโน้มและโมเมนตัมเทียบกับดัชนี S&amp;P 500
        </p>
      )}

      {/* Verified Claims / Resolved Metrics */}
      {resolvedLabels.length > 0 && (
        <div className="space-y-1.5 pt-1">
          <span className="text-xs font-semibold text-slate-700 block">
            ตัวเลขกลุ่มหุ้นที่ยืนยันแล้ว:
          </span>
          <div className="flex flex-wrap gap-1.5">
            {resolvedLabels.map((label, idx) => (
              <span
                key={idx}
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 shadow-sm"
              >
                {label}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Watch Conditions (Plain-Thai Trigger + Reason) */}
      {formattedWatchConditions.length > 0 && (
        <div className="rounded-xl bg-amber-50/70 border border-amber-200/80 p-3 text-xs text-amber-950 space-y-2">
          <div>
            <div className="font-semibold flex items-center gap-1.5 text-xs text-amber-900">
              <span>👀</span>
              <span>จุดเปลี่ยนที่ควรจับตา (Watch Conditions)</span>
            </div>
            <p className="text-[11px] text-amber-800/90 mt-0.5">
              เงื่อนไขที่บ่งชี้ว่ากลุ่มหุ้นกำลังเปลี่ยนทิศทาง (เส้นแกน 100 = ระดับเทียบเท่าตลาดรวม S&amp;P 500)
            </p>
          </div>
          <ul className="space-y-1.5">
            {formattedWatchConditions.map((wc, idx) => (
              <li
                key={idx}
                className="rounded-lg border border-amber-200/70 bg-white/85 px-3 py-2 space-y-0.5"
              >
                <div className="font-semibold text-xs text-slate-900">{wc.headline}</div>
                {wc.reason && (
                  <p className="text-xs text-slate-600 leading-relaxed">{wc.reason}</p>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Footer: Actionable Link to US Tab + Snapshot Ref (Pro) */}
      {(snapshotId || onNavigateToUsTab) && (
        <div className="text-[11px] text-slate-500 pt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100">
          {viewMode === 'pro' && snapshotId ? (
            <span className="font-mono">อ้างอิง Snapshot: {snapshotId}</span>
          ) : (
            <span>คำนวณจากข้อมูลราคาตลาดจริงเทียบดัชนี S&amp;P 500</span>
          )}
          {onNavigateToUsTab ? (
            <button
              type="button"
              onClick={onNavigateToUsTab}
              className="font-semibold text-section-accent hover:text-blue-900 hover:underline transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded"
            >
              เปิดดูกราฟแผนที่ 11 กลุ่มในแท็บสหรัฐอเมริกา →
            </button>
          ) : (
            <span>ดูกราฟแผนที่ 11 กลุ่มได้ที่แท็บสหรัฐอเมริกา →</span>
          )}
        </div>
      )}
    </div>
  )
}
