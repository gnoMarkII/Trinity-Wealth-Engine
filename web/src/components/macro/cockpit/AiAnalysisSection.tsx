import React, { useState } from 'react'
import type {
  GlobalPolicyRatesResponseDTO,
  MacroDashboardDTO,
  TreasuryYieldCurveDTO,
} from '../../../api/types'
import RegimeProbabilityChart from '../../RegimeProbabilityChart'
import PortfolioStanceBar from '../../PortfolioStanceBar'
import WarningPanel from '../../WarningPanel'
import { stanceCategory, type StanceCategory } from '../../../lib/stance'
import { SourceProvenanceBadge } from './SourceProvenanceBadge'
import { SectorAiPanel } from './SectorAiPanel'
import { MacroVitalsStrip } from './MacroVitalsStrip'
import { RegionCoverageList } from './RegionCoverageList'
import { ContextTooltip } from '../explainer/ContextTooltip'
import { TrafficLightSubtitle, type TrafficStatus } from '../explainer/TrafficLightSubtitle'
import { SafetyShieldBanner } from '../explainer/SafetyShieldBanner'
import { IllustrativeAllocationPie } from '../explainer/IllustrativeAllocationPie'
import { SectionGuideHeader } from '../explainer/SectionGuideHeader'
import { formatSpreadDual } from '../explainer/macroFormatters'

interface AiAnalysisSectionProps {
  aiData: MacroDashboardDTO | null
  yieldCurve?: TreasuryYieldCurveDTO | null
  globalPolicyRates?: Partial<GlobalPolicyRatesResponseDTO> | null
  aiLoading?: boolean
  aiError?: string | null
  viewMode?: 'easy' | 'pro'
  onComparePortfolio?: () => void
  onNavigateToUsTab?: () => void
}

const STANCE_CLASS: Record<StanceCategory, string> = {
  overweight: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  underweight: 'bg-rose-50 text-rose-700 border-rose-200',
  neutral: 'bg-surface-strong text-slate-700 border-edge',
}

function confidenceBadgeClass(confidence?: string): string {
  const c = (confidence || '').toLowerCase()
  if (c === 'high') return 'border-emerald-200 bg-emerald-50 text-emerald-700'
  if (c === 'medium') return 'border-amber-200 bg-amber-50 text-amber-700'
  if (c === 'low') return 'border-rose-200 bg-rose-50 text-rose-700'
  return 'border-edge bg-surface text-slate-600'
}

function formatConfidenceThai(confidence?: string): string {
  const c = (confidence || '').trim().toLowerCase()
  if (c === 'high') return 'มั่นใจสูง (High)'
  if (c === 'medium') return 'ปานกลาง (Medium)'
  if (c === 'low') return 'ต่ำ (Low)'
  return confidence || ''
}

function formatEvidenceDimensionThai(dimension?: string): { thai: string; raw: string } {
  const raw = (dimension || '').trim()
  const key = raw.toLowerCase()
  const map: Record<string, string> = {
    growth: 'การเติบโตเศรษฐกิจ',
    inflation: 'เงินเฟ้อ',
    liquidity: 'สภาพคล่องและดอกเบี้ย',
    'risk sentiment': 'อารมณ์ความเสี่ยงตลาด',
    risk: 'อารมณ์ความเสี่ยงตลาด',
    'regional inflation risk': 'ความเสี่ยงเงินเฟ้อภูมิภาค',
    policy: 'นโยบายการเงิน',
    valuation: 'ระดับราคาตลาด',
  }
  return { thai: map[key] || '', raw }
}

function formatEvidenceSignalThai(signal?: string): string {
  const raw = (signal || '').trim()
  const key = raw.toLowerCase()
  const map: Record<string, string> = {
    expansion: 'ขยายตัว (Expansion)',
    elevated: 'อยู่ในระดับสูง (Elevated)',
    tightening: 'ตึงตัว/คุมเข้ม (Tightening)',
    easing: 'ผ่อนคลาย (Easing)',
    neutral: 'เป็นกลาง (Neutral)',
    divergent: 'สวนทางกันระหว่างภูมิภาค (Divergent)',
    cooling: 'เริ่มชะลอลง (Cooling)',
    contraction: 'หดตัว (Contraction)',
    risk_on: 'เปิดรับความเสี่ยง (Risk-On)',
    risk_off: 'หลีกเลี่ยงความเสี่ยง (Risk-Off)',
  }
  return map[key] || raw
}

function getMitigationPlainThaiTip(strategy?: string | null): string | null {
  const lower = (strategy || '').toLowerCase()
  if (!lower) return null
  if (lower.includes('put option') || lower.includes('put spread') || lower.includes('option')) {
    return 'การซื้อ Put Option คือการซื้อ "ประกันขาลง" ให้พอร์ต — หากไม่ได้เทรด Options ให้ใช้การชะลอซื้อหุ้นและเพิ่มสัดส่วนเงินสด/ทองคำสำรองเมื่อถึงจุด Trigger แทน'
  }
  if (lower.includes('short') || lower.includes('inverse')) {
    return 'หากไม่ได้เล่นฝั่ง Short ให้ใช้วิธีลดน้ำหนักสินทรัพย์เสี่ยงและพักเงินในกองทุนตลาดเงินหรือทองคำแทน'
  }
  if (lower.includes('hedge')) {
    return 'เน้นลดแรงกระแทกพอร์ตชั่วคราวเมื่อถึงจุด Trigger โดยไม่จำเป็นต้องขายล้างพอร์ตหลักระยะยาว'
  }
  return null
}

const cardClass =
  'min-w-0 overflow-hidden space-y-2.5 rounded-xl border border-sky-100 bg-panel p-4 shadow-[0_4px_20px_rgba(14,165,233,0.03)] backdrop-blur-sm transition-all duration-150 hover:border-sky-200 hover:shadow-sm'

interface AssetExplainer {
  status: TrafficStatus
  subtitle: string
  tooltipTitle: string
  whatIsIt: string
  howToRead: string
  impactOnMoney: string
  fxHedgeNote?: string
}

function isThaiOrFxAsset(asset: { asset_class?: string; region?: string | null; asset_bucket?: string | null }): boolean {
  if (asset.region === 'Thailand' || asset.asset_bucket === 'fx') return true
  const nameLower = (asset.asset_class || '').toLowerCase()
  return (
    nameLower.includes('usd/thb') ||
    nameLower.includes('usd vs thb') ||
    nameLower.includes('set ') ||
    nameLower.includes('thailand') ||
    nameLower.includes('thai ') ||
    nameLower.includes('baht') ||
    nameLower.includes('thb') ||
    nameLower.includes('gta')
  )
}

/**
 * Dynamic asset explainer keyed by BOTH assetClass and real AI stance
 * so beginner subtitles NEVER contradict Overweight / Underweight badges.
 */
function getAssetExplainer(assetClass: string, stance: string): AssetExplainer | null {
  const name = (assetClass || '').toLowerCase()
  const cat = stanceCategory(stance)

  if (name.includes('us equities') || name.includes('s&p') || name.includes('nasdaq')) {
    if (cat === 'overweight') {
      return {
        status: 'positive',
        subtitle: 'สภาพแวดล้อมเอื้อต่อหุ้นสหรัฐฯ: ทยอยเพิ่มน้ำหนักในกลุ่มคุณภาพที่กำไรเติบโตต่อเนื่อง',
        tooltipTitle: 'หุ้นสหรัฐฯ (US Equities & ERP)',
        whatIsIt: 'ตลาดหุ้นสหรัฐฯ (เช่น S&P 500) ซึ่งเป็นตลาดหุ้นหลักที่ใหญ่ที่สุดของโลก',
        howToRead: 'เมื่อเศรษฐกิจโตและดอกเบี้ยไม่กดดันหนัก หุ้นเติบโตคุณภาพดีมักทำผลตอบแทนโดดเด่น',
        impactOnMoney: 'เพิ่มน้ำหนักแบบทยอยสะสมในหุ้นใหญ่กำไรจริง ควบคู่การดูนโยบาย Hedge ค่าเงิน',
        fxHedgeNote: '💵 คนไทยที่ลงทุนหุ้นสหรัฐฯ ควรเช็กนโยบายป้องกันความเสี่ยงค่าเงิน (Hedge FX) ของกองทุน',
      }
    }
    if (cat === 'underweight') {
      return {
        status: 'warning',
        subtitle: 'ระมัดระวัง/ลดน้ำหนักหุ้นสหรัฐฯ: ความเสี่ยงด้านราคาหรือกำไรสูงกว่าผลตอบแทนคาดหวัง ไม่ควรไล่ราคา',
        tooltipTitle: 'หุ้นสหรัฐฯ (US Equities & ERP)',
        whatIsIt: 'ตลาดหุ้นสหรัฐฯ (เช่น S&P 500) และส่วนชดเชยความเสี่ยงเทียบพันธบัตร (ERP)',
        howToRead: 'เมื่อ ERP ต่ำหรือเศรษฐกิจเสี่ยงชะลอ การถือหุ้นแพงมีความเสี่ยงปรับฐานสูงกว่าพันธบัตร',
        impactOnMoney: 'ชะลอการซื้อไล่ราคา เน้นลดความเสี่ยงหรือคัดเฉพาะหุ้นตั้งรับคุณภาพสูง',
        fxHedgeNote: '💵 คนไทยควรเช็กนโยบาย Hedge ค่าเงินเพื่อไม่ให้ขาดทุนอัตราแลกเปลี่ยนซ้ำซ้อน',
      }
    }
    return {
      status: 'info',
      subtitle: 'คงน้ำหนักสมดุลในหุ้นสหรัฐฯ: เน้นเลือกหุ้นรายตัวที่งบแกร่ง ไม่ไล่ซื้อช่วงราคาพุ่งแรง',
      tooltipTitle: 'หุ้นสหรัฐฯ (US Equities & ERP)',
      whatIsIt: 'ตลาดหุ้นสหรัฐฯ (เช่น S&P 500) และตัวชี้วัดมูลค่าเทียบดอกเบี้ยพันธบัตร',
      howToRead: 'โหมด Neutral แปลว่ายังมีทั้งแรงหนุนจากกำไรและแรงกดดันจากดอกเบี้ย/ราคา',
      impactOnMoney: 'คงสัดส่วนเดิมและรอจังหวะตลาดย่อตัวค่อยทยอยสะสมเพิ่ม',
      fxHedgeNote: '💵 คนไทยควรพิจารณากองทุนที่มีนโยบาย Hedge ค่าเงินตามความผันผวนของบาท',
    }
  }

  if (name.includes('set') || name.includes('thai') || name.includes('thailand')) {
    if (cat === 'overweight') {
      return {
        status: 'positive',
        subtitle: 'ตลาดหุ้นไทยน่าสนใจเพิ่มน้ำหนัก: ราคาไม่แพง มีปันผลรองรับและมีโอกาสฟื้นตัว',
        tooltipTitle: 'ตลาดหุ้นไทย (SET Index)',
        whatIsIt: 'ดัชนีตลาดหลักทรัพย์แห่งประเทศไทยและระดับอัตราส่วน P/E & เงินปันผล',
        howToRead: 'P/E ต่ำและเงินปันผลสูงกว่า 3.5% สะท้อน Margin of Safety ที่ดี',
        impactOnMoney: 'เหมาะกับการทยอยสะสมหุ้นไทยพื้นฐานดีปันผลสม่ำเสมอ',
      }
    }
    if (cat === 'underweight') {
      return {
        status: 'warning',
        subtitle: 'ชะลอการเพิ่มหุ้นไทย: รอสัญญาณเงินต่างชาติและกำไรบริษัทฟื้นตัวชัดเจนก่อน',
        tooltipTitle: 'ตลาดหุ้นไทย (SET Index)',
        whatIsIt: 'ดัชนีตลาดหลักทรัพย์แห่งประเทศไทย',
        howToRead: 'แม้ราคาไม่แพง แต่หากกระแสเงินต่างชาติยังไหลออกอาจต้องรอจังหวะก่อนเร่งซื้อ',
        impactOnMoney: 'ชะลอการลงเงินก้อนใหญ่ในหุ้นไทย เน้นถือเฉพาะหุ้นปันผลแข็งแรง',
      }
    }
    return {
      status: 'info',
      subtitle: 'หุ้นไทยราคาย่อมเยา มีปันผลรองรับ: ทยอยแบ่งไม้สะสมเฉพาะตัวพื้นฐานดี',
      tooltipTitle: 'ตลาดหุ้นไทย (SET Index)',
      whatIsIt: 'ดัชนีตลาดหลักทรัพย์แห่งประเทศไทย และระดับอัตราส่วน P/E & เงินปันผล',
      howToRead: 'ระดับ P/E ต่ำและเงินปันผลสูงกว่า 3.5% ถือว่า Valuation ไม่แพงและมีส่วนเผื่อความปลอดภัย',
      impactOnMoney: 'เหมาะกับการทยอยสะสมทีละไม้สำหรับพอร์ตระยะยาว',
    }
  }

  if (name.includes('treasur') || name.includes('bond') || name.includes('fixed income')) {
    if (cat === 'underweight') {
      return {
        status: 'warning',
        subtitle: 'ลดน้ำหนักพันธบัตรระยะยาว: เสี่ยงราคาผันผวนหากเงินเฟ้อหรือดอกเบี้ยขยับขึ้น',
        tooltipTitle: 'พันธบัตรรัฐบาลสหรัฐฯ (US Treasuries)',
        whatIsIt: 'ตราสารหนี้ที่ออกโดยรัฐบาลสหรัฐฯ',
        howToRead: 'เมื่อดอกเบี้ยปรับขึ้น ราคาพันธบัตรระยะยาวมักปรับลดลง',
        impactOnMoney: 'เน้นถือตราสารหนี้ระยะสั้นเพื่อลดความผันผวนของราคา',
      }
    }
    return {
      status: 'positive',
      subtitle:
        cat === 'overweight'
          ? 'เด่นสำหรับเพิ่มน้ำหนัก: ดอกเบี้ยแท้จริงคุ้มค่า ได้กระแสเงินสดมั่นคงและเป็นเกราะกันพอร์ต'
          : 'ถือรักษาสมดุลพอร์ต: รับดอกเบี้ยสม่ำเสมอและช่วยลดแรงเหวี่ยงของตลาดหุ้น',
      tooltipTitle: 'พันธบัตรรัฐบาลสหรัฐฯ (US Treasuries)',
      whatIsIt: 'ตราสารหนี้ที่ออกโดยรัฐบาลสหรัฐฯ ซึ่งให้ผลตอบแทนดอกเบี้ยสม่ำเสมอและมีความเสี่ยงผิดนัดชำระหนี้ต่ำสุด',
      howToRead: 'หาก Real Yield (ผลตอบแทนหักเงินเฟ้อ) เกิน 2.0% ถือว่าให้ผลตอบแทนคุ้มค่ามาก',
      impactOnMoney: 'ช่วยล็อกดอกเบี้ยสูงและมีโอกาสสร้างกำไรส่วนต่างราคาเมื่อดอกเบี้ยปรับลง',
    }
  }

  if (name.includes('gold') || name.includes('precious')) {
    return {
      status: cat === 'overweight' ? 'positive' : cat === 'underweight' ? 'warning' : 'info',
      subtitle:
        cat === 'overweight'
          ? 'เด่นสำหรับประกันความเสี่ยงพอร์ต: ได้แรงหนุนจากความไม่แน่นอนโลก/ดอกเบี้ยขาลง'
          : cat === 'underweight'
            ? 'ลดสัดส่วนทองคำส่วนเกิน: ตลาดเปิดรับความเสี่ยงและดอกเบี้ยแท้จริงสูงกดดันทอง'
            : 'ถือทองคำเป็นประกันภัยพอร์ต 10–15%: กระจายความเสี่ยงภูมิรัฐศาสตร์และเงินเฟ้อ',
      tooltipTitle: 'ทองคำแท่ง (Gold Spot & GTA)',
      whatIsIt: 'สินทรัพย์ปลอดภัยสากลที่ไม่มีความเสี่ยงคู่สัญญา และเป็นเกราะป้องกันความเสี่ยงสงคราม/เงินเฟ้อ',
      howToRead: 'ทองคำไม่จ่ายดอกเบี้ย จึงเด่นยามดอกเบี้ยแท้จริงลดลงหรือมีความตึงเครียดภูมิรัฐศาสตร์',
      impactOnMoney: 'ควรมีติดพอร์ตเป็นประกันภัยตามสัดส่วน ไม่ทุ่มเก็งกำไรด้วยเงินทั้งหมด',
    }
  }

  if (name.includes('cash') || name.includes('liquidity') || name.includes('money market')) {
    return {
      status: cat === 'overweight' ? 'positive' : 'neutral',
      subtitle:
        cat === 'overweight'
          ? 'เพิ่มเงินสด/กองทุนตลาดเงินสำรอง: ปกป้องเงินต้นและรอจังหวะช้อนซื้อสินทรัพย์คุณภาพ'
          : cat === 'underweight'
            ? 'ลดเงินสดส่วนเกิน: ทยอยนำเงินไปทำงานในสินทรัพย์ที่ให้ผลตอบแทนดีกว่า'
            : 'สำรองเงินสด/กองทุนตลาดเงินตามแผน: รักษาความยืดหยุ่นของพอร์ต',
      tooltipTitle: 'เงินสดและสินทรัพย์สภาพคล่อง (Cash & Liquidity)',
      whatIsIt: 'เงินฝาก กองทุนตลาดเงินระยะสั้น (Money Market) ที่มีความเสี่ยงต่ำและถอนได้ทันที',
      howToRead: 'ช่วงตลาดผันผวนควรถือเงินสดสำรอง 15–30% เสมอ',
      impactOnMoney: 'เงินสดคือกระสุนสำรองที่ทำให้เราไม่ต้องถูกบีบให้ขายหุ้นขาดทุนยามตลาดตก',
    }
  }

  if (name.includes('usd') && name.includes('thb')) {
    return {
      status: cat === 'overweight' ? 'warning' : 'info',
      subtitle:
        cat === 'overweight'
          ? 'ดอลลาร์มีแรงหนุนแข็งค่ากว่าบาท: ถือสินทรัพย์ USD หรือทองคำไทยจะได้แรงพยุงค่าเงิน'
          : cat === 'underweight'
            ? 'บาทมีแนวโน้มแข็งค่าขึ้น: การลงทุนหุ้นนอกควรเน้นกองทุนที่ Hedge ค่าเงิน'
            : 'ค่าเงิน USD/THB แกว่งตัวในกรอบ: ติดตามส่วนต่างดอกเบี้ย Fed–กนง. ประกอบ',
      tooltipTitle: 'อัตราแลกเปลี่ยน USD/THB',
      whatIsIt: 'ทิศทางค่าเงินดอลลาร์สหรัฐฯ เทียบกับเงินบาทไทย',
      howToRead: 'Overweight USD vs THB แปลว่าดอลลาร์มีแนวโน้มแข็งค่า (บาทอ่อน)',
      impactOnMoney: 'ช่วยตัดสินใจเรื่องการป้องกันความเสี่ยงค่าเงิน (FX Hedge) สำหรับกองทุนต่างประเทศ',
    }
  }

  return null
}

function synthesizeThaiNarrative(
  marketStance?: MacroDashboardDTO['thailand_market_stance'],
  thaiAssets?: MacroDashboardDTO['asset_allocation']
): string | null {
  if (marketStance?.rationale && marketStance.rationale.trim().length > 0) {
    return marketStance.rationale
  }

  const parts: string[] = []
  if (marketStance?.valuation?.pe_ratio) {
    const peStr = `SET Index ซื้อขายที่ระดับ P/E ${marketStance.valuation.pe_ratio.toFixed(2)} เท่า`
    const divStr = marketStance.valuation.dividend_yield
      ? ` (ปันผล ${marketStance.valuation.dividend_yield.toFixed(2)}%)`
      : ''
    parts.push(peStr + divStr)
  }
  if (marketStance?.market_breadth?.advance_decline_ratio) {
    const ad = marketStance.market_breadth.advance_decline_ratio
    const sent = marketStance.market_breadth.sentiment
    parts.push(`ความกว้างตลาด (A/D) อยู่ที่ ${ad.toFixed(2)}x${sent ? ` (${sent})` : ''}`)
  }
  if (
    marketStance?.investor_flow?.foreign_net_mb !== undefined &&
    marketStance?.investor_flow?.foreign_net_mb !== null
  ) {
    const fFlow = marketStance.investor_flow.foreign_net_mb
    const fAct = fFlow > 0 ? 'ต่างชาติซื้อสุทธิ' : 'ต่างชาติขายสุทธิ'
    parts.push(
      `${fAct} ${fFlow > 0 ? '+' : ''}${fFlow.toLocaleString(undefined, {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
      })} ลบ.`
    )
  }
  if (
    marketStance?.policy_spread_bps !== undefined &&
    marketStance?.policy_spread_bps !== null
  ) {
    parts.push(`ส่วนต่างดอกเบี้ย Fed–กนง. อยู่ที่ ${formatSpreadDual(marketStance.policy_spread_bps)}`)
  }
  if (thaiAssets && thaiAssets.length > 0) {
    const recs = thaiAssets.map((a) => `${a.asset_class} (${a.stance})`).join(', ')
    parts.push(`มุมมองสินทรัพย์ไทย: ${recs}`)
  }

  return parts.length > 0 ? parts.join(' • ') : null
}

export const AiAnalysisSection: React.FC<AiAnalysisSectionProps> = ({
  aiData,
  yieldCurve = null,
  globalPolicyRates = null,
  aiLoading = false,
  aiError = null,
  viewMode = 'easy',
  onComparePortfolio,
  onNavigateToUsTab,
}) => {
  const [stanceFilter, setStanceFilter] = useState<'all' | 'overweight' | 'underweight' | 'neutral'>('all')
  const [regionFilter, setRegionFilter] = useState<'all' | 'global' | 'th'>('all')

  // Strictly Local Expand accordions — never mutate Global Easy/Pro switch!
  const [localEvidenceOpen, setLocalEvidenceOpen] = useState(false)
  const [localProStrategyOpen, setLocalProStrategyOpen] = useState(false)

  const showEvidenceBlock = viewMode === 'pro' || localEvidenceOpen
  const showProStrategyBlock = viewMode === 'pro' || localProStrategyOpen

  if (aiLoading) {
    return (
      <div className="rounded-2xl border border-sky-100 bg-white/80 p-8 text-center text-xs text-slate-500 animate-pulse">
        กำลังโหลดบทวิเคราะห์ภาพรวมเศรษฐกิจจาก AI...
      </div>
    )
  }

  if (!aiData) {
    return (
      <div className="space-y-4">
        <MacroVitalsStrip
          aiData={null}
          yieldCurve={yieldCurve}
          globalPolicyRates={globalPolicyRates}
          viewMode={viewMode}
        />
        <div className="rounded-2xl border border-dashed border-slate-200 bg-slate-50/60 p-6 text-center text-xs text-slate-500">
          {aiError ||
            'ยังไม่มีบทวิเคราะห์ภาพรวมเศรษฐกิจจาก AI ในคลัง สามารถกดปุ่ม "อัปเดตบทวิเคราะห์" ที่กล่องสรุปด้านบนเพื่อเริ่มงาน'}
        </div>
      </div>
    )
  }

  const assetAllocations = aiData.asset_allocation ?? []
  const pairTrades = aiData.pair_trades ?? []
  const riskScenarios = aiData.risk_scenarios ?? []

  // Single unified filter (region + stance) so Thai & FX assets are NEVER rendered twice!
  const filteredAssets = assetAllocations.filter((a) => {
    const matchStance = stanceFilter === 'all' || stanceCategory(a.stance) === stanceFilter
    const isThai = isThaiOrFxAsset(a)
    const matchRegion =
      regionFilter === 'all' || (regionFilter === 'th' ? isThai : !isThai)
    return matchStance && matchRegion
  })

  const thaiAssets = assetAllocations.filter((a) => isThaiOrFxAsset(a))

  const thaiReferences = (aiData.report_references ?? []).filter((ref) => {
    const text = `${ref.title} ${ref.summary} ${ref.publisher}`.toLowerCase()
    return (
      text.includes('ไทย') ||
      text.includes('บาท') ||
      text.includes('thailand') ||
      text.includes('thai') ||
      text.includes('set') ||
      text.includes('bot') ||
      text.includes('กนง') ||
      text.includes('ประชาชาติ') ||
      text.includes('bangkok post')
    )
  })

  const marketStance = aiData.thailand_market_stance
  const thaiNarrative = synthesizeThaiNarrative(marketStance, thaiAssets)

  return (
    <div className="space-y-6">
      <WarningPanel warnings={aiData.warnings} />

      {/* 1. Core Macro Vitals Strip (6 Core + 3 Pro Institutional Vitals with On-Click Sparkline) */}
      <MacroVitalsStrip
        aiData={aiData}
        yieldCurve={yieldCurve}
        globalPolicyRates={globalPolicyRates}
        viewMode={viewMode}
      />

      {/* 2. Unified Asset Allocation & 100-Baht Illustrative Split (With Action Bridge to /portfolio) */}
      <div className="rounded-xl border border-edge bg-panel p-4 sm:p-5 shadow-sm space-y-5">
        <SectionGuideHeader
          headingAs="h3"
          title="คำแนะนำจัดสรรสัดส่วนสินทรัพย์ (Asset Stance — รวมโลกและไทยชุดเดียว)"
          whatText="เช็กว่าสินทรัพย์แต่ละประเภทควรเพิ่มน้ำหนัก คงเดิม หรือลดน้ำหนักสำหรับเงินก้อนใหม่"
          whyText="ช่วยกระจายเงินตามรอบเศรษฐกิจโดยไม่ต้องล้างพอร์ตเกษียณหลักทิ้ง"
          tooltip={{
            title: 'การจัดสรรสัดส่วนสินทรัพย์ (Asset Stance)',
            whatIsIt: 'การปรับน้ำหนักการลงทุนตามรอบเศรษฐกิจสำหรับเงินก้อนใหม่ โดยไม่ล้างพอร์ตหลักระยะยาว',
            howToRead: 'Overweight = เพิ่มน้ำหนัก, Neutral = คงสัดส่วนเดิม, Underweight = ลดน้ำหนัก',
            impactOnMoney: 'ลดความเสี่ยงจากการลงเงินผิดวัฏจักร และเน้นสินทรัพย์ที่ได้เปรียบในรอบปัจจุบัน',
          }}
          rightSlot={<SourceProvenanceBadge origin="ai" evaluatedAt={aiData.evaluated_at} compact />}
        />

        {/* TAA vs SAA Safety Shield */}
        <SafetyShieldBanner
          type="taa"
          customMessage="คำแนะนำในหน้านี้เป็นแบบ Tactical Asset Allocation (TAA) หรือการปรับเอียงน้ำหนักตามรอบเศรษฐกิจ 3–6 เดือน สำหรับ 'เงินก้อนใหม่' หรือ 'เงินส่วนยืดหยุ่น' ไม่ใช่การเทขายล้างพอร์ตหลักระยะยาว (Core Portfolio) ทิ้ง"
        />

        {/* Regime-Aware 100-Baht Split + Stance Bar */}
        {assetAllocations.length > 0 && (
          <div className="space-y-4">
            <IllustrativeAllocationPie
              allocations={assetAllocations}
              overallRegime={aiData.overall_regime}
              onComparePortfolio={onComparePortfolio}
            />
            <div className="rounded-xl border border-edge bg-surface p-3">
              <PortfolioStanceBar allocations={assetAllocations} />
            </div>
          </div>
        )}

        {/* Unified Region + Stance Filter Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div className="flex flex-wrap w-fit max-w-full gap-1 rounded-lg border border-edge bg-surface p-1" role="group" aria-label="กรองตามภูมิภาค">
            {(
              [
                { key: 'all', label: 'ทุกภูมิภาค' },
                { key: 'global', label: 'สหรัฐฯ / โลก' },
                { key: 'th', label: 'ไทย & ค่าเงิน' },
              ] as const
            ).map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => setRegionFilter(item.key)}
                aria-pressed={regionFilter === item.key}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  regionFilter === item.key
                    ? 'bg-section-accent text-white shadow-sm font-semibold'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap w-fit max-w-full gap-1 rounded-lg border border-edge bg-surface p-1" role="group" aria-label="กรองตามมุมมอง">
            {(['all', 'overweight', 'underweight', 'neutral'] as const).map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => setStanceFilter(key)}
                aria-pressed={stanceFilter === key}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  stanceFilter === key
                    ? 'bg-sky-600 text-white shadow-sm font-semibold'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {key === 'all' ? 'ทั้งหมด' : key.charAt(0).toUpperCase() + key.slice(1)}
              </button>
            ))}
          </div>
        </div>

        {/* Asset Cards Grid (Dynamic Stance-Synced Explainers) */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {filteredAssets.map((a, idx) => {
            const explainer = getAssetExplainer(a.asset_class, a.stance)
            return (
              <div key={idx} className={cardClass}>
                <div className="space-y-2 min-w-0">
                  {/* Row 1: Asset Name + Explainer Tooltip (full width, clean wrap) */}
                  <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                    <h4 className="font-semibold text-slate-900 text-xs sm:text-[13px] leading-snug break-words">
                      {a.asset_class}
                    </h4>
                    {explainer && (
                      <ContextTooltip
                        title={explainer.tooltipTitle}
                        whatIsIt={explainer.whatIsIt}
                        howToRead={explainer.howToRead}
                        impactOnMoney={explainer.impactOnMoney}
                      />
                    )}
                  </div>

                  {/* Row 2: Bucket/Region + Stance/Confidence Badges (wraps cleanly inside card) */}
                  <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1.5 min-w-0">
                    <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 min-w-0 text-[11px] text-slate-500">
                      {a.asset_bucket && (
                        <span className="font-medium uppercase tracking-wider">
                          {a.asset_bucket}
                        </span>
                      )}
                      {a.region && (
                        <span className="font-medium whitespace-nowrap">• {a.region}</span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-1 max-w-full">
                      <span
                        className={`rounded-md border px-2 py-0.5 text-[11px] font-bold uppercase whitespace-nowrap ${
                          STANCE_CLASS[stanceCategory(a.stance)]
                        }`}
                      >
                        {a.stance}
                      </span>
                      {a.confidence && (
                        <span
                          className={`rounded-md border px-1.5 py-0.5 text-[11px] font-semibold whitespace-nowrap ${confidenceBadgeClass(
                            a.confidence
                          )}`}
                        >
                          {a.confidence}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {explainer && (
                  <div className="space-y-1.5">
                    <TrafficLightSubtitle status={explainer.status} text={explainer.subtitle} />
                    {explainer.fxHedgeNote && (
                      <div className="text-[11px] text-teal-900 bg-teal-50/80 rounded-md p-1.5 border border-teal-100 font-medium leading-relaxed">
                        {explainer.fxHedgeNote}
                      </div>
                    )}
                  </div>
                )}

                <p className="text-xs text-slate-600 leading-relaxed break-words">{a.rationale}</p>
                {(a.supporting_data ?? []).length > 0 && (
                  <div className="pt-1 text-[11px] text-slate-500 break-words">
                    <span className="font-semibold text-slate-600">ข้อมูลสนับสนุน: </span>
                    {a.supporting_data.join(', ')}
                  </div>
                )}
                {a.allocation_delta && (
                  <div className="text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-1.5 border-t border-slate-100 pt-1.5">
                    <span>การปรับสัดส่วน:</span>
                    <span className="font-semibold text-slate-800">{a.allocation_delta}</span>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>

      {/* 3. Assessed 4 Regime Scenarios + Concise Thailand Narrative (Compact 2-Col Summary) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
        <div className="rounded-xl border border-edge bg-panel p-4 shadow-sm lg:col-span-6 space-y-3">
          <SectionGuideHeader
            headingAs="h3"
            title="ฉากทัศน์สภาวะเศรษฐกิจ 4 แบบ (Assessed Scenarios)"
            whatText="ดูน้ำหนักหลักฐานว่าเศรษฐกิจตอนนี้เทไปทางฉากทัศน์ไหนมากที่สุด"
            whyText="ถ้าอันดับ 1 ไม่ได้ทิ้งขาด แปลว่าตลาดก้ำกึ่งควรทยอยแบ่งไม้ลงทุน"
            tooltip={{
              title: 'ฉากทัศน์สภาวะเศรษฐกิจ 4 แบบ (4 Macro Scenarios)',
              whatIsIt: 'การจัดหมวดเศรษฐกิจตามการเติบโตและเงินเฟ้อ: Goldilocks, Reflation, Stagflation, Recession',
              howToRead: 'ช่องที่ได้คะแนนสูงสุดคือสมมติฐานหลัก ส่วนช่องรองคือความเสี่ยงที่ต้องเผื่อใจไว้',
              impactOnMoney: 'ช่วยให้ไม่ทุ่มสุดตัวในทางเดียวและเตรียมแผนรับมือกรณีเศรษฐกิจพลิกผัน',
            }}
          />
          <RegimeProbabilityChart probabilities={aiData.regime_probabilities} />
          <RegionCoverageList assessments={aiData.regional_assessments} evaluatedAt={aiData.evaluated_at} />
        </div>

        <div className="rounded-xl border border-sky-100 bg-panel p-4 shadow-sm lg:col-span-6 space-y-3">
          <SectionGuideHeader
            headingAs="h3"
            title="🇹🇭 บทสรุปมุมมองตลาดทุนไทย (AI Thailand Summary)"
            whatText="สรุปสภาวะตลาดหุ้นไทยและข่าวสารเศรษฐกิจในประเทศที่ AI ใช้อ้างอิงรอบนี้"
            whyText="มุมมองสินทรัพย์ไทยและค่าเงินอยู่ในกริดด้านบนแล้ว (กรองปุ่ม 'ไทย & ค่าเงิน' ได้ทันที)"
          />
          {thaiNarrative ? (
            <div className="rounded-xl border border-sky-100 bg-sky-50/60 p-3.5 text-xs text-slate-700 leading-relaxed">
              {thaiNarrative}
            </div>
          ) : (
            <p className="text-xs text-slate-500 italic bg-slate-50/70 p-3 rounded-lg border border-slate-100">
              ยังไม่มีบทสรุป AI สำหรับตลาดทุนไทยในรอบนี้ (ดูข้อมูลสดและ Hard Data ได้ที่แท็บประเทศไทย)
            </p>
          )}

          {thaiReferences.length > 0 && (
            <div className="space-y-1.5 pt-1">
              <h4 className="text-xs font-semibold text-slate-700">ข่าวเศรษฐกิจไทยที่ AI ใช้อ้างอิง:</h4>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {thaiReferences.slice(0, 4).map((ref, idx) => (
                  <a
                    key={idx}
                    href={ref.url}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-lg border border-slate-100 bg-slate-50/70 p-2.5 transition-all hover:bg-white hover:shadow-sm group block"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px] text-slate-500 font-mono mb-0.5">
                      <span className="font-semibold text-sky-700 break-words">{ref.publisher || 'ข่าวเศรษฐกิจ'}</span>
                      {ref.age_hours !== null && <span className="shrink-0">{ref.age_hours} ชม. ที่แล้ว</span>}
                    </div>
                    <div className="text-xs font-semibold text-slate-900 group-hover:text-sky-700 line-clamp-1">
                      {ref.title}
                    </div>
                  </a>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 4. Local-Expand Deep Evidence Accordion (Auto-open in Pro Mode; Local toggle in Easy Mode) */}
      <div className="rounded-2xl border border-slate-200/90 bg-white/90 p-4 shadow-sm">
        <button
          type="button"
          onClick={() => setLocalEvidenceOpen((prev) => !prev)}
          aria-expanded={showEvidenceBlock}
          className="flex items-center justify-between w-full text-left text-xs sm:text-sm font-semibold text-slate-800 hover:text-sky-700 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded-lg"
        >
          <span className="flex flex-wrap items-center gap-2">
            <span>🔍 เหตุผลประกอบเชิงลึก (หลักฐาน 5 มิติ • สมมติฐานหลัก • สรุปกลุ่มอุตสาหกรรม)</span>
            <span className="text-[11px] font-normal text-slate-500">
              {viewMode === 'pro'
                ? '(เปิดอัตโนมัติในโหมดเจาะลึก)'
                : localEvidenceOpen
                  ? '(คลิกเพื่อย่อเฉพาะส่วนนี้)'
                  : '(คลิกเพื่อขยายดูเฉพาะส่วนนี้)'}
            </span>
          </span>
          <span className="font-mono text-xs text-sky-700 shrink-0">{showEvidenceBlock ? '▲' : '▼'}</span>
        </button>

        {showEvidenceBlock && (
          <div className="mt-4 pt-4 border-t border-slate-100 space-y-5">
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
              {(aiData.key_assumptions ?? []).length > 0 && (
                <div className="rounded-xl border border-edge bg-panel p-4 shadow-sm lg:col-span-5">
                  <h4 className="text-sm font-semibold text-slate-900">สมมติฐานหลัก (Key Assumptions)</h4>
                  <p className="text-xs text-slate-500 mt-0.5 mb-2.5">
                    เงื่อนไขตั้งต้นที่แผนลงทุนข้างบนอิงอยู่ — หากข่าวจริงเปลี่ยนจนข้อใดไม่เป็นจริง ควรกดอัปเดตบทวิเคราะห์รอบใหม่
                  </p>
                  <ul className="space-y-1.5 list-disc list-inside text-xs text-slate-700">
                    {aiData.key_assumptions.map((item, idx) => (
                      <li key={idx} className="leading-relaxed">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {(aiData.regime_evidence ?? []).length > 0 && (
                <div className="rounded-xl border border-edge bg-panel p-4 shadow-sm lg:col-span-7">
                  <h4 className="text-sm font-semibold text-slate-900 mb-0.5">หลักฐาน 5 มิติ (5-Dimension Evidence)</h4>
                  <p className="text-xs text-slate-500 mb-3">
                    การตีความตัวเลขเศรษฐกิจ 5 ด้านที่ AI ใช้สรุปสภาวะเศรษฐกิจรอบนี้ พร้อมระดับความมั่นใจในแต่ละด้าน
                  </p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {(aiData.regime_evidence ?? []).map((re, idx) => {
                      const dim = formatEvidenceDimensionThai(re.dimension)
                      return (
                        <div key={idx} className="rounded-lg border border-edge bg-slate-50/70 p-3 text-xs space-y-1">
                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                            <span className="font-semibold text-slate-800 text-xs">
                              {dim.thai ? (
                                <>
                                  {dim.thai}{' '}
                                  <span className="font-normal text-slate-500">({dim.raw})</span>
                                </>
                              ) : (
                                dim.raw
                              )}
                            </span>
                            <span
                              className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${confidenceBadgeClass(
                                re.confidence
                              )}`}
                            >
                              {formatConfidenceThai(re.confidence)}
                            </span>
                          </div>
                          <div className="font-semibold text-slate-900 text-xs sm:text-[13px]">
                            {formatEvidenceSignalThai(re.signal)}
                          </div>
                          <p className="text-xs text-slate-600 leading-relaxed">{re.evidence}</p>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>

            <SectorAiPanel
              sectorAnalysis={aiData.sector_analysis}
              viewMode={viewMode}
              onNavigateToUsTab={onNavigateToUsTab}
            />
          </div>
        )}
      </div>

      {/* 5. Local-Expand Pro Strategy Accordion (Pair Trades, Tail Risks, Quant vs Narrative) */}
      {(pairTrades.length > 0 || riskScenarios.length > 0 || aiData.divergence_note) && (
        <div className="rounded-2xl border border-slate-200/90 bg-white/90 p-4 shadow-sm">
          <button
            type="button"
            onClick={() => setLocalProStrategyOpen((prev) => !prev)}
            aria-expanded={showProStrategyBlock}
            className="flex items-center justify-between w-full text-left text-xs sm:text-sm font-semibold text-slate-800 hover:text-sky-700 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45 rounded-lg"
          >
            <span className="flex flex-wrap items-center gap-2">
              <span>⚡ กลยุทธ์ขั้นสูง &amp; ความเสี่ยงหางแถว (Pair Trades • Tail Risks • Quant vs Narrative)</span>
              <span className="text-[11px] font-normal text-slate-500">
                {viewMode === 'pro'
                  ? '(เปิดอัตโนมัติในโหมดเจาะลึก)'
                  : localProStrategyOpen
                    ? '(คลิกเพื่อย่อเฉพาะส่วนนี้)'
                    : '(สำหรับนักลงทุนเชิงรุก — คลิกขยายดูเฉพาะส่วนนี้)'}
              </span>
            </span>
            <span className="font-mono text-xs text-sky-700 shrink-0">{showProStrategyBlock ? '▲' : '▼'}</span>
          </button>

          {showProStrategyBlock && (
            <div className="mt-4 pt-4 border-t border-slate-100 space-y-5">
              {(pairTrades.length > 0 || riskScenarios.length > 0) && (
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                  {pairTrades.length > 0 && (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-start gap-1.5">
                        <div className="min-w-0 flex-1">
                          <h4 className="text-sm font-semibold text-slate-900">
                            กลยุทธ์จับคู่การเทรด (Tactical Pair Trades)
                          </h4>
                          <p className="text-xs text-slate-500">
                            Long สินทรัพย์แกร่ง / Short สินทรัพย์อ่อนแอกว่า (สำหรับพอร์ตเชิงรุก)
                          </p>
                        </div>
                        <ContextTooltip
                          title="กลยุทธ์จับคู่การเทรด (Pair Trades)"
                          whatIsIt="การซื้อสินทรัพย์ที่คาดว่าจะแกร่งกว่า (Long) ควบคู่กับขายสินทรัพย์ที่คาดว่าจะอ่อนกว่า (Short)"
                          howToRead="ทำกำไรจากส่วนต่างผลตอบแทนสัมพัทธ์โดยลดความเสี่ยงทิศทางตลาดรวม"
                          impactOnMoney="เหมาะกับเงินส่วนเก็งกำไรระดับมืออาชีพ มือใหม่ไม่จำเป็นต้องเทรดตาม"
                        />
                      </div>
                      <div className="space-y-2.5">
                        {pairTrades.map((pt, idx) => (
                          <div key={idx} className={cardClass}>
                            <div className="font-semibold text-xs sm:text-[13px] text-slate-900">
                              Long <span className="text-emerald-600">{pt.long_leg}</span> / Short{' '}
                              <span className="text-rose-600">{pt.short_leg}</span>
                            </div>
                            <p className="text-xs text-slate-600 leading-relaxed">{pt.thesis}</p>
                            {pt.catalyst && (
                              <p className="text-[11px] text-sky-800 bg-sky-50/70 rounded p-2 mt-1">
                                <span className="font-semibold">ตัวเร่งที่ต้องรอ (Catalyst):</span> {pt.catalyst}
                              </p>
                            )}
                            <p className="text-[11px] text-slate-600 bg-slate-50/90 border border-slate-200/70 rounded p-2 leading-relaxed">
                              <span className="font-semibold text-slate-800">💡 สำหรับคนไม่เล่น Short:</span>{' '}
                              หากจะเลือกลงทุนฝั่งซื้อ ให้เอียงน้ำหนักไปทาง{' '}
                              <span className="font-semibold text-emerald-700">{pt.long_leg}</span> มากกว่า{' '}
                              <span className="font-semibold text-slate-800">{pt.short_leg}</span>
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {riskScenarios.length > 0 && (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-start gap-1.5">
                        <div className="min-w-0 flex-1">
                          <h4 className="text-sm font-semibold text-slate-900">
                            การบริหารความเสี่ยงหางแถว (Tail Risk Scenarios)
                          </h4>
                          <p className="text-xs text-slate-500">
                            แผนสำรองฉุกเฉินสำหรับเหตุการณ์ไม่คาดฝันระดับโลก (โอกาสเกิดน้อย แต่กระทบรุนแรง)
                          </p>
                        </div>
                        <ContextTooltip
                          title="ความเสี่ยงหางแถว (Tail Risk)"
                          whatIsIt="ความเสี่ยงจากเหตุการณ์ไม่คาดฝันที่เกิดขึ้นยากแต่สร้างความเสียหายรุนแรง"
                          howToRead="ดูเงื่อนไขกระตุ้น (Trigger) และกลยุทธ์รับมือ (Mitigation Strategy)"
                          impactOnMoney="ช่วยให้เตรียมแผนรับมือล่วงหน้า ไม่ตื่นตระหนกขายที่จุดต่ำสุด"
                        />
                      </div>
                      <div className="space-y-2.5">
                        {riskScenarios.map((rs, idx) => {
                          const plainTip = getMitigationPlainThaiTip(rs.mitigation_strategy)
                          return (
                            <div key={idx} className={cardClass}>
                              <div className="font-semibold text-xs sm:text-[13px] text-slate-900">{rs.tail_risk}</div>
                              {rs.mitigation_strategy && (
                                <p className="text-xs text-slate-700 leading-relaxed">
                                  <span className="font-semibold text-slate-800">แผนรับมือ:</span>{' '}
                                  {rs.mitigation_strategy}
                                </p>
                              )}
                              {plainTip && (
                                <p className="text-[11px] text-slate-600 bg-slate-50/90 border border-slate-200/70 rounded p-2 leading-relaxed">
                                  <span className="font-semibold text-slate-800">💡 ภาษาคน:</span> {plainTip}
                                </p>
                              )}
                              <div className="rounded bg-amber-50/80 border border-amber-200/70 p-2 text-xs text-amber-900">
                                <span className="font-semibold">จุดเตือนเริ่มใช้แผน (Trigger):</span>{' '}
                                {rs.trigger_to_activate}
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {aiData.divergence_note && (
                <div className="rounded-xl border border-blue-100 bg-blue-50/50 p-3.5 text-xs text-blue-950 leading-relaxed space-y-1">
                  <div className="font-semibold text-blue-900">
                    📡 ความสอดคล้องของตัวเลขกับข่าวสาร (Quant vs Narrative Note):
                  </div>
                  <p className="text-[11px] text-slate-500">
                    ตรวจเช็กว่าตัวเลขสถิติ (Quant) กับข่าวสาร/นโยบายตลาด (Narrative) ชี้ไปทางเดียวกันหรือขัดแย้งกันอยู่
                  </p>
                  <p className="text-slate-700 pt-0.5">{aiData.divergence_note}</p>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
