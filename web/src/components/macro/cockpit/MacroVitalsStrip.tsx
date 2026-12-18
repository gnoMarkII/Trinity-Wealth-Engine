import React, { useMemo, useState } from 'react'
import { api } from '../../../api/client'
import type {
  GlobalPolicyRatesResponseDTO,
  MacroDashboardDTO,
  MacroIndicatorDTO,
  MacroIndicatorSeriesDTO,
  TreasuryYieldCurveDTO,
} from '../../../api/types'
import { formatCadenceLabel, formatSpreadDual } from '../explainer/macroFormatters'
import { isIndicatorStale, staleReasonOf } from '../../../lib/macroFreshness'

export interface MacroVitalsStripProps {
  aiData: MacroDashboardDTO | null
  yieldCurve?: TreasuryYieldCurveDTO | null
  globalPolicyRates?: Partial<GlobalPolicyRatesResponseDTO> | null
  viewMode?: 'easy' | 'pro'
  className?: string
}

type VitalStatus = 'positive' | 'warning' | 'danger' | 'info'

interface VitalCardData {
  key: string
  tier: 'core' | 'pro'
  label: string
  valueText: string
  badgeText: string
  status: VitalStatus
  meaning: string
  observedAt: string | null
  cadence: string
  indicatorId: string | null
  unit: string
  whatIsIt: string
  howToRead: string
  impactOnMoney: string
  fallbackBadge?: string | null
  /** Report indicator the displayed value came from (null when live/registry). */
  sourceIndicator?: MacroIndicatorDTO | null
  staleReason?: string | null
}

function parseNumeric(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val
  if (typeof val !== 'string') return null
  const match = val.replace(/,/g, '').match(/-?\d+(\.\d+)?/)
  if (!match) return null
  const num = Number(match[0])
  return Number.isFinite(num) ? num : null
}

function findIndicator(
  indicators: MacroIndicatorDTO[] | undefined,
  patterns: string[]
): MacroIndicatorDTO | null {
  if (!indicators || indicators.length === 0) return null
  for (const pattern of patterns) {
    const needle = pattern.toLowerCase()
    for (const ind of indicators) {
      const hay = `${ind.indicator_id} ${ind.label} ${ind.series_key || ''}`.toLowerCase()
      if (hay.includes(needle)) {
        return ind
      }
    }
  }
  return null
}

/** The indicator itself when its value was parsed and used, otherwise null. */
function indicatorUsed(ind: MacroIndicatorDTO | null): MacroIndicatorDTO | null {
  return ind && parseNumeric(ind.display_value) !== null ? ind : null
}

function findRegistryValue(
  registry: MacroDashboardDTO['observable_registry'],
  patterns: string[]
): { value: number | null; display: string | null; observedAt: string | null; key: string | null } {
  if (!registry) return { value: null, display: null, observedAt: null, key: null }
  const entries = Object.entries(registry)
  for (const pattern of patterns) {
    const needle = pattern.toLowerCase()
    for (const [k, item] of entries) {
      if (!item || isIndicatorStale(item)) continue
      const hay = `${k} ${item.observable_id || ''} ${item.canonical_name || ''}`.toLowerCase()
      if (hay.includes(needle)) {
        const num = parseNumeric(item.value)
        return {
          value: num,
          display: item.value !== undefined && item.value !== null ? String(item.value) : null,
          observedAt: item.observed_at || null,
          key: k,
        }
      }
    }
  }
  return { value: null, display: null, observedAt: null, key: null }
}

function statusDotClass(status: VitalStatus): string {
  switch (status) {
    case 'positive':
      return 'bg-emerald-500'
    case 'warning':
      return 'bg-amber-500'
    case 'danger':
      return 'bg-rose-500'
    default:
      return 'bg-sky-500'
  }
}

function statusBadgeClass(status: VitalStatus): string {
  switch (status) {
    case 'positive':
      return 'border-emerald-200 bg-emerald-50 text-emerald-800'
    case 'warning':
      return 'border-amber-200 bg-amber-50 text-amber-900'
    case 'danger':
      return 'border-rose-200 bg-rose-50 text-rose-800'
    default:
      return 'border-sky-200 bg-sky-50 text-sky-900'
  }
}

function MiniSparkline({ series }: { series: MacroIndicatorSeriesDTO }) {
  const validPoints = (series.points || []).filter(
    (p) => typeof p.value === 'number' && Number.isFinite(p.value)
  )
  if (validPoints.length < 2) {
    return (
      <p className="text-[11px] text-slate-500">
        ยังไม่มีข้อมูลย้อนหลังเพียงพอสำหรับวาดกราฟแนวโน้ม
      </p>
    )
  }

  const firstPoint = validPoints[0]
  const lastPoint = validPoints[validPoints.length - 1]
  if (!firstPoint || !lastPoint) {
    return (
      <p className="text-[11px] text-slate-500">
        ยังไม่มีข้อมูลย้อนหลังเพียงพอสำหรับวาดกราฟแนวโน้ม
      </p>
    )
  }

  const values = validPoints.map((p) => p.value)
  const delta = lastPoint.value - firstPoint.value
  const minVal = Math.min(...values)
  const maxVal = Math.max(...values)
  const span = maxVal - minVal || 1

  const w = 220
  const h = 44
  const pad = 4
  const coords = validPoints.map((p, idx) => {
    const x = pad + (idx / (validPoints.length - 1)) * (w - pad * 2)
    const y = pad + (1 - (p.value - minVal) / span) * (h - pad * 2)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })

  const isUp = delta > 0
  const isFlat = Math.abs(delta) < 0.005
  const strokeColor = isFlat ? '#64748b' : isUp ? '#0284c7' : '#059669'

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-semibold text-slate-700">
          แนวโน้มย้อนหลัง ({series.range === '1y' ? '1 ปี' : '3 เดือน'})
        </span>
        <span
          className={`font-mono font-bold ${
            isFlat ? 'text-slate-600' : isUp ? 'text-sky-700' : 'text-emerald-700'
          }`}
        >
          {isFlat ? 'ทรงตัว (0.00)' : `${delta > 0 ? '↑ +' : '↓ '}${delta.toFixed(2)} ${series.unit || ''}`}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-11 rounded-lg border border-slate-200/80 bg-white p-1"
        role="img"
        aria-label={`กราฟแนวโน้ม ${series.label}`}
      >
        <polyline
          fill="none"
          stroke={strokeColor}
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={coords.join(' ')}
        />
      </svg>
      <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
        <span>{firstPoint.observed_at}</span>
        <span>{lastPoint.observed_at}</span>
      </div>
    </div>
  )
}

export const MacroVitalsStrip: React.FC<MacroVitalsStripProps> = ({
  aiData,
  yieldCurve = null,
  globalPolicyRates = null,
  viewMode = 'easy',
  className = '',
}) => {
  const [expandedKey, setExpandedKey] = useState<string | null>(null)
  const [seriesCache, setSeriesCache] = useState<Record<string, MacroIndicatorSeriesDTO | 'unavailable'>>({})
  const [loadingSeriesKey, setLoadingSeriesKey] = useState<string | null>(null)
  const [seriesRange, setSeriesRange] = useState<'3m' | '1y'>('3m')

  const cards = useMemo<VitalCardData[]>(() => {
    const inds = aiData?.dashboard_indicators ?? []
    const reg = aiData?.observable_registry
    const result: VitalCardData[] = []

    // 1. US Inflation (US CPI -> Core PCE -> US Headline PCE; never non-US CPI such as Euro Area!)
    const cpiInd = findIndicator(inds, ['cpiaucsl', 'us cpi', 'pcepilfe', 'core pce', 'pcepi'])
    const cpiReg = findRegistryValue(reg, ['cpiaucsl', 'us_cpi', 'pcepilfe', 'core pce', 'pcepi'])
    const cpiIndVal = parseNumeric(cpiInd?.display_value)
    const cpiVal = cpiIndVal ?? cpiReg.value
    if (cpiVal !== null) {
      const inflationHay =
        cpiIndVal !== null
          ? `${cpiInd?.indicator_id || ''} ${cpiInd?.label || ''} ${cpiInd?.series_key || ''}`.toLowerCase()
          : (cpiReg.key || '').toLowerCase()
      const isCorePce = inflationHay.includes('pcepilfe') || inflationHay.includes('core pce')
      const isHeadlinePce = !isCorePce && (inflationHay.includes('pcepi') || inflationHay.includes('pce'))
      const inflationLabel = isCorePce
        ? 'เงินเฟ้อพื้นฐานสหรัฐฯ (Core PCE)'
        : isHeadlinePce
          ? 'เงินเฟ้อสหรัฐฯ (US PCE YoY)'
          : 'เงินเฟ้อสหรัฐฯ (US CPI YoY)'
      const status: VitalStatus = cpiVal <= 2.4 ? 'positive' : cpiVal <= 3.4 ? 'warning' : 'danger'
      result.push({
        key: 'us_cpi',
        tier: 'core',
        label: inflationLabel,
        valueText: `${cpiVal.toFixed(2)}%`,
        badgeText: cpiVal <= 2.4 ? 'ใกล้เป้า Fed 2%' : cpiVal <= 3.4 ? 'สูงกว่าเป้า 2%' : 'เงินเฟ้อเร่งตัว',
        status,
        meaning:
          cpiVal <= 2.4
            ? 'ราคาสินค้าเริ่มนิ่ง เปิดทางให้ Fed ผ่อนคลายดอกเบี้ย'
            : 'ของยังแพงกว่าเป้าหมาย Fed ทำให้ดอกเบี้ยอาจลงช้า',
        observedAt: cpiInd?.observed_at || cpiReg.observedAt || null,
        sourceIndicator: indicatorUsed(cpiInd),
        cadence: formatCadenceLabel('Monthly'),
        indicatorId: cpiInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'อัตราการเพิ่มขึ้นของราคาสินค้าและบริการในสหรัฐฯ เทียบกับปีก่อนหน้า',
        howToRead: 'เป้าหมายของ Fed คือ 2.0% — หากสูงกว่า 3% แปลว่าเงินเฟ้อยังดื้อ',
        impactOnMoney: 'เงินเฟ้อสูงทำให้ดอกเบี้ยลดช้า กดดันหุ้นเติบโตที่ราคาแพง แต่ช่วยหนุนทองคำบางช่วง',
      })
    }

    // 2. US Real GDP YoY
    const gdpInd = findIndicator(inds, ['gdpc1', 'real gdp'])
    const gdpReg = findRegistryValue(reg, ['gdpc1', 'us_gdp'])
    const gdpVal = parseNumeric(gdpInd?.display_value) ?? gdpReg.value
    if (gdpVal !== null) {
      const status: VitalStatus = gdpVal >= 2.0 ? 'positive' : gdpVal >= 0.5 ? 'warning' : 'danger'
      result.push({
        key: 'us_gdp',
        tier: 'core',
        label: 'การเติบโตสหรัฐฯ (US Real GDP)',
        valueText: `${gdpVal > 0 ? '+' : ''}${gdpVal.toFixed(2)}%`,
        badgeText: gdpVal >= 2.0 ? 'โตแข็งแรง' : gdpVal >= 0.5 ? 'เริ่มชะลอ' : 'เสี่ยงถดถอย',
        status,
        meaning:
          gdpVal >= 2.0
            ? 'เศรษฐกิจสหรัฐฯ ยังโตได้ดี กำไรบริษัทยังมีแรงหนุน'
            : gdpVal >= 0.5
              ? 'การเติบโตชะลอลง ควรเน้นหุ้นคุณภาพงบแกร่ง'
              : 'เศรษฐกิจอ่อนแอมาก ควรเน้นพันธบัตรและเงินสดตั้งรับ',
        observedAt: gdpInd?.observed_at || gdpReg.observedAt || null,
        sourceIndicator: indicatorUsed(gdpInd),
        cadence: formatCadenceLabel('Quarterly'),
        indicatorId: gdpInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'อัตราการเติบโตของเศรษฐกิจสหรัฐฯ รายปีที่หักผลเงินเฟ้อออกแล้ว',
        howToRead: 'โตเกิน +2.0% คือแข็งแรง, 0–1% คือชะลอตัว, ติดลบคือหดตัว',
        impactOnMoney: 'เศรษฐกิจโตหนุนกำไรตลาดหุ้น หากเริ่มหดตัวควรลดน้ำหนักสินทรัพย์เสี่ยง',
      })
    }

    // 3. Policy Rates (Fed vs BoT) — prefers live BIS data!
    const ratesList = globalPolicyRates?.rates ?? []
    const usRateItem = ratesList.find((r) => r.country === 'US')
    const thRateItem = ratesList.find((r) => r.country === 'TH')
    const fedInd = findIndicator(inds, ['fedfunds', 'fed funds'])
    const fedVal =
      typeof usRateItem?.rate_value === 'number'
        ? usRateItem.rate_value
        : parseNumeric(fedInd?.display_value)
    const botVal = typeof thRateItem?.rate_value === 'number' ? thRateItem.rate_value : null
    const spreadBps =
      typeof globalPolicyRates?.spreads_vs_bot_repo?.US === 'number'
        ? globalPolicyRates.spreads_vs_bot_repo.US
        : typeof aiData?.thailand_market_stance?.policy_spread_bps === 'number'
          ? aiData.thailand_market_stance.policy_spread_bps
          : fedVal !== null && botVal !== null
            ? Math.round((fedVal - botVal) * 100)
            : null
    if (fedVal !== null) {
      const wideSpread = spreadBps !== null && Math.abs(spreadBps) >= 200
      const isPolicyFallback = typeof usRateItem?.rate_value !== 'number'
      const policyFallbackBadge = isPolicyFallback
        ? 'อ้างอิงรายงาน'
        : globalPolicyRates?.is_stale
          ? 'ข้อมูลสำรอง'
          : null
      result.push({
        key: 'policy_rates',
        tier: 'core',
        label: botVal !== null ? 'ดอกเบี้ยนโยบาย (Fed / กนง.)' : 'ดอกเบี้ยนโยบายสหรัฐฯ (Fed)',
        valueText: botVal !== null ? `${fedVal.toFixed(2)}% / ${botVal.toFixed(2)}%` : `${fedVal.toFixed(2)}%`,
        badgeText: spreadBps !== null ? `ต่าง ${formatSpreadDual(spreadBps)}` : 'Fed Funds',
        status: wideSpread ? 'warning' : 'info',
        meaning:
          spreadBps !== null && spreadBps >= 200
            ? 'ดอกเบี้ยสหรัฐฯ สูงกว่าไทยมาก กดดันค่าเงินบาทและเงินทุนไหลออก'
            : 'ส่วนต่างดอกเบี้ยอยู่ในกรอบที่ตลาดรับมือได้',
        observedAt: globalPolicyRates?.as_of_date || fedInd?.observed_at || null,
        sourceIndicator: typeof usRateItem?.rate_value === 'number' ? null : indicatorUsed(fedInd),
        cadence: formatCadenceLabel('Event'),
        indicatorId: fedInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'อัตราดอกเบี้ยมาตรฐานของธนาคารกลางสหรัฐฯ (Fed) เทียบกับธนาคารแห่งประเทศไทย (กนง.)',
        howToRead: 'ส่วนต่างยิ่งกว้าง (+2.00% ขึ้นไป) เงินทุนยิ่งไหลไปพักในดอลลาร์มาก',
        impactOnMoney: 'กระทบค่าเงินบาทโดยตรง — คนไทยที่ซื้อหุ้นนอกควรพิจารณากองทุนแบบ Hedge ค่าเงิน',
        fallbackBadge: policyFallbackBadge,
      })
    }

    // 4. US 10Y Treasury Yield (prefers live yield curve!)
    const liveUs10y = yieldCurve?.yields?.find((y) => y.maturity === '10 Yr')?.yield_percent ?? null
    const tnxInd = findIndicator(inds, ['^tnx', '10-year treasury', 'us_10y'])
    const tnxReg = findRegistryValue(reg, ['_tnx_', '^tnx', '10-year treasury', 'us_10y'])
    const us10yVal = liveUs10y ?? parseNumeric(tnxInd?.display_value) ?? tnxReg.value
    if (us10yVal !== null) {
      const status: VitalStatus = us10yVal >= 5.0 ? 'danger' : us10yVal >= 4.4 ? 'warning' : 'positive'
      const us10yFallbackBadge =
        liveUs10y === null ? 'อ้างอิงรายงาน' : yieldCurve?.is_stale ? 'ข้อมูลสำรอง' : null
      result.push({
        key: 'us_10y',
        tier: 'core',
        label: 'US 10Y Bond Yield',
        valueText: `${us10yVal.toFixed(2)}%`,
        badgeText: us10yVal >= 5.0 ? 'สูงมาก (≥ 5.0%)' : us10yVal >= 4.4 ? 'ค่อนข้างสูง (< 5.0%)' : 'ผ่อนคลาย',
        status,
        meaning:
          us10yVal >= 5.0
            ? 'ต้นทุนดอกเบี้ยโลกสูงทะลุโซนอันตราย กดดันราคาหุ้นแรง'
            : us10yVal >= 4.4
              ? 'ดอกเบี้ยพันธบัตรน่าสนใจ แต่ยังคอยกดดันหุ้นราคาแพง'
              : 'ต้นทุนการเงินโลกผ่อนคลาย เป็นมิตรกับหุ้นและพันธบัตร',
        observedAt: yieldCurve?.observation_date || tnxInd?.observed_at || tnxReg.observedAt || null,
        sourceIndicator: liveUs10y !== null ? null : indicatorUsed(tnxInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: tnxInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'อัตราผลตอบแทนพันธบัตรรัฐบาลสหรัฐฯ อายุ 10 ปี ซึ่งเป็นฐานคิดราคาสินทรัพย์ทั้งโลก',
        howToRead: 'ถ้าพุ่งเกิน 5.0% มักสร้างแรงกดดันหนักต่อตลาดหุ้นทั่วโลก',
        impactOnMoney: 'ดอกเบี้ย 10Y สูงทำให้พันธบัตรให้ผลตอบแทนน่าสนใจขึ้น แต่หุ้นเติบโตมักผันผวน',
        fallbackBadge: us10yFallbackBadge,
      })
    }

    // 5. VIX Fear Index
    const vixInd = findIndicator(inds, ['^vix', 'vix fear', 'vix'])
    const vixReg = findRegistryValue(reg, ['vix'])
    const vixVal = parseNumeric(vixInd?.display_value) ?? vixReg.value
    if (vixVal !== null) {
      const status: VitalStatus = vixVal >= 25 ? 'danger' : vixVal >= 20 ? 'warning' : 'positive'
      result.push({
        key: 'vix',
        tier: 'core',
        label: 'ดัชนีความกลัวโลก (VIX)',
        valueText: vixVal.toFixed(2),
        badgeText: vixVal >= 25 ? 'ตื่นตระหนก (≥ 25)' : vixVal >= 20 ? 'เริ่มกังวล (20–25)' : 'ตลาดสงบ (< 20)',
        status,
        meaning:
          vixVal >= 25
            ? 'ตลาดผันผวนรุนแรงมาก — เปิดโหมดตั้งรับและถือเงินสดสำรองเพิ่ม'
            : vixVal >= 20
              ? 'ความผันผวนเริ่มขยับขึ้น ควรแบ่งไม้ทยอยลงทุน'
              : 'ตลาดหุ้นโลกอยู่ในภาวะสงบปกติ ทยอยลงทุนตามแผนได้',
        observedAt: vixInd?.observed_at || vixReg.observedAt || null,
        sourceIndicator: indicatorUsed(vixInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: vixInd?.indicator_id || null,
        unit: 'จุด',
        whatIsIt: 'ดัชนีวัดความคาดหวังความผันผวนของตลาดหุ้น S&P 500 ในอีก 30 วันข้างหน้า',
        howToRead: '< 20 = สงบปกติ, 20–25 = เริ่มกังวล, > 25 = ตลาดตื่นตระหนก',
        impactOnMoney: 'ช่วง VIX เกิน 25 ห้ามทุ่มซื้อหรือใช้มาร์จิ้น ให้เก็บเงินสดรอจังหวะตลาดนิ่ง',
      })
    }

    // 6. USD/THB FX Rate
    const fxInd = findIndicator(inds, ['thb=x', 'usd/thb', 'thb_x'])
    const fxReg = findRegistryValue(reg, ['thb_x', 'usd_thb', 'usd/thb'])
    const fxVal = parseNumeric(fxInd?.display_value) ?? fxReg.value
    if (fxVal !== null) {
      const status: VitalStatus = fxVal >= 35.5 ? 'warning' : fxVal <= 32.5 ? 'positive' : 'info'
      result.push({
        key: 'usd_thb',
        tier: 'core',
        label: 'ค่าเงินบาท (USD/THB)',
        valueText: `${fxVal.toFixed(2)} ฿`,
        badgeText: fxVal >= 35.5 ? 'บาทอ่อนค่า' : fxVal <= 32.5 ? 'บาทแข็งค่า' : 'แกว่งตัวสมดุล',
        status,
        meaning:
          fxVal >= 35.5
            ? 'บาทอ่อนช่วยพยุงราคาทองคำไทยและหุ้นส่งออก แต่ลงทุนนอกต้นทุนสูงขึ้น'
            : fxVal <= 32.5
              ? 'บาทแข็งช่วยซื้อสินทรัพย์นอกถูกลง แต่ทองไทยอาจขึ้นช้ากว่าทองโลก'
              : 'ค่าเงินบาทเคลื่อนไหวในกรอบปกติ ควรเช็กนโยบาย Hedge กองทุนนอก',
        observedAt: fxInd?.observed_at || fxReg.observedAt || null,
        sourceIndicator: indicatorUsed(fxInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: fxInd?.indicator_id || null,
        unit: '฿',
        whatIsIt: 'อัตราแลกเปลี่ยน 1 ดอลลาร์สหรัฐฯ เท่ากับกี่บาทไทย',
        howToRead: 'ตัวเลขสูงขึ้น = บาทอ่อน (ซื้อของนอกแพงขึ้น แต่ทองไทยแพงขึ้น), ตัวเลขลดลง = บาทแข็ง',
        impactOnMoney: 'มีผลโดยตรงต่อกำไร/ขาดทุนอัตราแลกเปลี่ยนของหุ้นสหรัฐฯ และราคาทองคำแท่งในไทย',
      })
    }

    // --- Pro Institutional Vitals (3 extra cards shown in Pro Mode) ---

    // 7. HY Credit Spread (OAS)
    const hyInd = findIndicator(inds, ['bamlh0a0hym2', 'high yield bond spread', 'hy_oas'])
    const hyReg = findRegistryValue(reg, ['bamlh0a0hym2', 'high yield bond spread', 'hy_oas'])
    const hyVal = parseNumeric(hyInd?.display_value) ?? hyReg.value
    if (hyVal !== null) {
      const status: VitalStatus = hyVal >= 5.0 ? 'danger' : hyVal >= 4.0 ? 'warning' : 'positive'
      result.push({
        key: 'hy_oas',
        tier: 'pro',
        label: 'ส่วนต่างหุ้นกู้เสี่ยงสูง (HY OAS)',
        valueText: `${hyVal.toFixed(2)}%`,
        badgeText: hyVal >= 5.0 ? 'ตึงตัวสูง (≥ 5%)' : hyVal >= 4.0 ? 'เริ่มขยายตัว' : 'ตลาดสินเชื่อปกติ',
        status,
        meaning:
          hyVal >= 5.0
            ? 'ตลาดหุ้นกู้เอกชนเริ่มกังวลความเสี่ยงผิดนัดชำระหนี้ — สัญญาณเตือนแรงกว่า VIX'
            : 'ตลาดสินเชื่อภาคเอกชนยังแข็งแรง ไม่พบสัญญาณตึงตัวผิดปกติ',
        observedAt: hyInd?.observed_at || hyReg.observedAt || null,
        sourceIndicator: indicatorUsed(hyInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: hyInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'ส่วนต่างดอกเบี้ยที่บริษัทอันดับเครดิตต่ำ (High Yield) ต้องจ่ายเพิ่มเหนือพันธบัตรรัฐบาลสหรัฐฯ',
        howToRead: '< 3.5% = ตลาดสินเชื่อผ่อนคลาย, > 5.0% = สัญญาณเตือนความเสี่ยงวิกฤตสินเชื่อ',
        impactOnMoney: 'เป็นสัญญาณเตือนภัยระยะกลางที่แม่นยำกว่า VIX หากพุ่งแรงควรลดหุ้นวัฏจักรทันที',
      })
    }

    // 8. 10Y Real Yield (TIPS)
    const tipsInd = findIndicator(inds, ['dfii10', 'real yield', 'tips'])
    const tipsReg = findRegistryValue(reg, ['dfii10', 'real yield', 'tips'])
    const tipsVal = parseNumeric(tipsInd?.display_value) ?? tipsReg.value
    if (tipsVal !== null) {
      const status: VitalStatus = tipsVal >= 2.2 ? 'warning' : tipsVal >= 1.0 ? 'info' : 'positive'
      result.push({
        key: 'real_yield_10y',
        tier: 'pro',
        label: 'ดอกเบี้ยแท้จริง 10 ปี (TIPS Real Yield)',
        valueText: `${tipsVal.toFixed(2)}%`,
        badgeText: tipsVal >= 2.0 ? 'สูงมาก (≥ 2.0%)' : 'ระดับปานกลาง',
        status,
        meaning:
          tipsVal >= 2.0
            ? 'พันธบัตรรัฐบาลให้ผลตอบแทนชนะเงินเฟ้อคุ้มค่า แต่กดดันทองคำและหุ้นเทคฯ ราคาแพง'
            : 'ต้นทุนดอกเบี้ยแท้จริงไม่ตึงเกินไป หนุนสินทรัพย์เติบโตและทองคำ',
        observedAt: tipsInd?.observed_at || tipsReg.observedAt || null,
        sourceIndicator: indicatorUsed(tipsInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: tipsInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'ผลตอบแทนพันธบัตรสหรัฐฯ 10 ปี หลังหักความคาดหวังเงินเฟ้อออกแล้ว (TIPS)',
        howToRead: 'ยิ่งสูงเกิน 2.0% แปลว่าถือพันธบัตรได้ผลตอบแทนจริงคุ้มมาก เป็นคู่แข่งสำคัญของหุ้นและทองคำ',
        impactOnMoney: 'ตัวชี้ชะตาสำคัญของทองคำและหุ้น Growth — เมื่อ Real Yield พีคแล้วเริ่มลงมักหนุนทั้งคู่แรง',
      })
    }

    // 9. S&P 500 Equity Risk Premium (ERP)
    const erpInd = findIndicator(inds, ['obs_erp_gspc', 'equity risk premium', 'erp'])
    const erpReg = findRegistryValue(reg, ['obs_erp_gspc', 'equity risk premium', 'erp'])
    const erpVal = parseNumeric(erpInd?.display_value) ?? erpReg.value
    if (erpVal !== null) {
      const status: VitalStatus = erpVal < 0.5 ? 'warning' : erpVal >= 2.0 ? 'positive' : 'info'
      result.push({
        key: 'sp500_erp',
        tier: 'pro',
        label: 'ส่วนชดเชยความเสี่ยงหุ้นสหรัฐฯ (ERP)',
        valueText: `${erpVal > 0 ? '+' : ''}${erpVal.toFixed(2)}%`,
        badgeText: erpVal < 0.5 ? 'หุ้นแพงเทียบพันธบัตร' : erpVal >= 2.0 ? 'คุ้มความเสี่ยง' : 'สมดุล',
        status,
        meaning:
          erpVal < 0.5
            ? 'ผลตอบแทนคาดหวังของ S&P 500 แทบไม่สูงกว่าพันธบัตร — เน้นคัดตัวคุณภาพ ไม่ไล่ซื้อทั้งดัชนี'
            : 'หุ้นสหรัฐฯ ยังให้ส่วนชดเชยความเสี่ยงเหนือพันธบัตรอย่างเหมาะสม',
        observedAt: erpInd?.observed_at || erpReg.observedAt || null,
        sourceIndicator: indicatorUsed(erpInd),
        cadence: formatCadenceLabel('Daily'),
        indicatorId: erpInd?.indicator_id || null,
        unit: '%',
        whatIsIt: 'ส่วนต่างระหว่าง Earnings Yield ของ S&P 500 ลบด้วย US 10Y Treasury Yield',
        howToRead: 'ยิ่งใกล้ 0 หรือติดลบ แปลว่าหุ้นแพงมากเมื่อเทียบกับถือพันธบัตรที่ปลอดภัยกว่า',
        impactOnMoney: 'ช่วยเตือนไม่ให้ไล่ซื้อดัชนีหุ้นแพงเกินไปเมื่อพันธบัตรให้ผลตอบแทนใกล้เคียงกัน',
      })
    }

    // A value read from a stale report indicator keeps its number but loses its
    // good/bad colour and says why, instead of looking current.
    return result.map((card) =>
      isIndicatorStale(card.sourceIndicator)
        ? {
            ...card,
            status: 'info' as VitalStatus,
            fallbackBadge: 'เกินรอบ',
            staleReason: staleReasonOf(card.sourceIndicator),
          }
        : card
    )
  }, [aiData, yieldCurve, globalPolicyRates])

  const visibleCards = useMemo(
    () => (viewMode === 'pro' ? cards : cards.filter((c) => c.tier === 'core')),
    [cards, viewMode]
  )

  const loadSeriesForCard = async (card: VitalCardData, range: '3m' | '1y') => {
    if (!card.indicatorId || !api.getMacroIndicatorSeries) return
    const cacheKey = `${card.indicatorId}:${range}`
    if (seriesCache[cacheKey]) return
    setLoadingSeriesKey(cacheKey)
    try {
      const res = await api.getMacroIndicatorSeries(card.indicatorId, range)
      setSeriesCache((prev) => ({ ...prev, [cacheKey]: res }))
    } catch {
      setSeriesCache((prev) => ({ ...prev, [cacheKey]: 'unavailable' }))
    } finally {
      setLoadingSeriesKey((prev) => (prev === cacheKey ? null : prev))
    }
  }

  const handleToggleCard = (card: VitalCardData) => {
    const nextKey = expandedKey === card.key ? null : card.key
    setExpandedKey(nextKey)
    if (nextKey && card.indicatorId) {
      void loadSeriesForCard(card, seriesRange)
    }
  }

  const handleRangeChange = (card: VitalCardData, nextRange: '3m' | '1y') => {
    setSeriesRange(nextRange)
    if (card.indicatorId) {
      void loadSeriesForCard(card, nextRange)
    }
  }

  if (visibleCards.length === 0) return null

  return (
    <section
      aria-label="ตัวเลขหัวใจเศรษฐกิจมหภาค (Macro Vitals)"
      className={`rounded-2xl border border-sky-100 bg-panel p-4 sm:p-5 shadow-sm space-y-3.5 ${className}`}
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1.5 border-b border-sky-100/80 pb-2.5">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm sm:text-base font-bold text-slate-900 tracking-tight">
              ตัวเลขหัวใจเศรษฐกิจ (Macro Vitals)
            </h2>
            <span className="rounded-full border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-semibold text-sky-900">
              {viewMode === 'pro' ? `แสดง ${visibleCards.length} ตัว (รวม Pro)` : `สรุป ${visibleCards.length} ตัวหลัก`}
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            เช็กชีพจรเศรษฐกิจใน 10 วินาที ทั้งเงินเฟ้อ การเติบโต ดอกเบี้ย ความกลัวตลาด และค่าเงินบาท
          </p>
        </div>
        <span className="text-[11px] font-medium text-sky-800 bg-sky-50/80 border border-sky-100 rounded-lg px-2.5 py-1 w-fit shrink-0">
          คลิกที่การ์ดเพื่อดูกราฟแนวโน้มและวิธีอ่าน ▾
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {visibleCards.map((card) => {
          const isOpen = expandedKey === card.key
          const cacheKey = card.indicatorId ? `${card.indicatorId}:${seriesRange}` : null
          const seriesEntry = cacheKey ? seriesCache[cacheKey] : undefined
          const isLoadingSeries = cacheKey !== null && loadingSeriesKey === cacheKey

          return (
            <div
              key={card.key}
              className={`min-w-0 overflow-hidden rounded-xl border transition-all ${
                isOpen
                  ? 'border-sky-300 bg-white shadow-md ring-1 ring-sky-200/70'
                  : 'border-slate-200/80 bg-slate-50/75 hover:border-sky-300 hover:bg-white hover:shadow-sm'
              }`}
            >
              <button
                type="button"
                onClick={() => handleToggleCard(card)}
                aria-expanded={isOpen}
                className="w-full p-3.5 text-left space-y-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded-xl"
              >
                <div className="flex items-start justify-between gap-2 min-w-0">
                  <span className="text-xs font-semibold text-slate-700 leading-snug break-words min-w-0">
                    {card.label}
                  </span>
                  <span
                    className={`text-xs font-bold text-slate-400 transition-transform shrink-0 ${
                      isOpen ? 'rotate-180 text-sky-700' : ''
                    }`}
                    aria-hidden="true"
                  >
                    ▾
                  </span>
                </div>

                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="font-mono text-lg font-extrabold tabular-nums text-slate-900">
                    {card.valueText}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${statusBadgeClass(
                      card.status
                    )}`}
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${statusDotClass(card.status)}`} />
                    <span>{card.badgeText}</span>
                  </span>
                </div>

                <p className="text-xs text-slate-600 leading-snug">{card.meaning}</p>

                <div className="flex flex-wrap items-center justify-between gap-1.5 pt-1.5 border-t border-slate-200/60 text-[11px] text-slate-500">
                  <span>{card.cadence}</span>
                  <div className="flex items-center gap-1.5">
                    {card.fallbackBadge && (
                      <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                        {card.fallbackBadge}
                      </span>
                    )}
                    <span className="font-mono tabular-nums">
                      {card.observedAt ? `As of ${card.observedAt}` : 'ไม่ทราบวันที่ข้อมูล'}
                    </span>
                  </div>
                </div>
              </button>

              {isOpen && (
                <div className="px-3.5 pb-3.5 pt-2 border-t border-sky-100 bg-sky-50/35 rounded-b-xl space-y-2.5 text-xs">
                  {card.staleReason && (
                    <p role="status" className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                      <span className="font-semibold">ข้อมูลเกินรอบอัปเดต:</span> {card.staleReason}
                    </p>
                  )}
                  {/* Lazy Sparkline + Period Delta */}
                  {card.indicatorId && (
                    <div className="rounded-lg border border-sky-100 bg-white/90 p-2.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold text-slate-600">ช่วงเวลาย้อนหลัง:</span>
                        <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                          {(['3m', '1y'] as const).map((r) => (
                            <button
                              key={r}
                              type="button"
                              onClick={() => handleRangeChange(card, r)}
                              className={`rounded px-2 py-0.5 font-semibold transition-colors ${
                                seriesRange === r
                                  ? 'bg-sky-600 text-white'
                                  : 'text-slate-600 hover:text-slate-900'
                              }`}
                            >
                              {r === '3m' ? '3 เดือน' : '1 ปี'}
                            </button>
                          ))}
                        </div>
                      </div>
                      {isLoadingSeries ? (
                        <div className="h-11 rounded-lg bg-slate-100 animate-pulse" />
                      ) : seriesEntry && seriesEntry !== 'unavailable' ? (
                        <MiniSparkline series={seriesEntry} />
                      ) : (
                        <p className="text-[11px] text-slate-500">
                          ยังไม่มีข้อมูลอนุกรมเวลาย้อนหลังสำหรับตัวชี้วัดนี้
                        </p>
                      )}
                    </div>
                  )}

                  {/* 3-Part Plain-Thai Guide */}
                  <div className="space-y-1.5 text-[11px] leading-relaxed">
                    <div className="rounded-lg bg-white/90 border border-sky-100 p-2">
                      <span className="font-bold text-sky-900 block">มันคืออะไร:</span>
                      <span className="text-slate-700">{card.whatIsIt}</span>
                    </div>
                    <div className="rounded-lg bg-white/90 border border-amber-100 p-2">
                      <span className="font-bold text-amber-900 block">วิธีดู:</span>
                      <span className="text-slate-700">{card.howToRead}</span>
                    </div>
                    <div className="rounded-lg bg-white/90 border border-emerald-100 p-2">
                      <span className="font-bold text-emerald-900 block">กระทบเงินเรายังไง:</span>
                      <span className="text-slate-700">{card.impactOnMoney}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </section>
  )
}
