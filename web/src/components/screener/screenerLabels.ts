import type { ScreenerRecipe, ScreenerStockDTO } from '../../api/types'

export const RECIPES: Record<ScreenerRecipe, { label: string; description: string }> = {
  quality: { label: 'คุณภาพ', description: 'กำไรดีและสม่ำเสมอ หนี้ต่ำ และไม่อยู่ในกลุ่มแพงสุดของ sector' },
  value: { label: 'ราคาถูก', description: 'ราคาถูกเทียบกำไรและทรัพย์สิน โดยตัดบริษัทคุณภาพต่ำสุดออก' },
  growth: { label: 'เติบโต', description: 'รายได้โตต่อเนื่อง คุณภาพดี และราคาแข็งแรงในรอบปี' },
  dividend: { label: 'ปันผล', description: 'ปันผลอย่างน้อย 2% เพิ่มขึ้นต่อเนื่อง และมีเงินพอจ่าย' },
}

export const isRecipe = (value: string | null): value is ScreenerRecipe => value !== null && value in RECIPES

export const SECTORS: Record<string, string> = {
  'Basic Materials': 'วัสดุพื้นฐาน',
  'Communication Services': 'สื่อสาร',
  'Consumer Cyclical': 'สินค้าฟุ่มเฟือย',
  'Consumer Defensive': 'สินค้าจำเป็น',
  Energy: 'พลังงาน',
  'Financial Services': 'การเงิน',
  Healthcare: 'สุขภาพ',
  Industrials: 'อุตสาหกรรม',
  'Real Estate': 'อสังหาริมทรัพย์',
  Technology: 'เทคโนโลยี',
  Utilities: 'สาธารณูปโภค',
}

const FACTORS: Record<string, string> = {
  operating_profitability_5y: 'กำไรดำเนินงานต่อสินทรัพย์ 5 ปี',
  gross_profitability_5y: 'กำไรขั้นต้นต่อสินทรัพย์ 5 ปี',
  profit_stability: 'กำไรสม่ำเสมอ',
  low_liabilities: 'หนี้สินต่ำ',
  cash_backed_profit: 'กำไรเป็นเงินสดจริง',
  roe_5y: 'ROE 5 ปี',
  earnings_yield_5y: 'กำไรเฉลี่ย 5 ปีเทียบราคา',
  ev_ebitda: 'EV/EBITDA ต่ำ',
  pe: 'P/E ต่ำ',
  pb: 'P/B ต่ำ',
  revenue_cagr_5y: 'รายได้โต 5 ปี',
  revenue_growth_ttm: 'รายได้โตล่าสุด',
  momentum_12_1: 'ราคาแข็งแรง 12 เดือน',
  quality: 'คะแนนคุณภาพ',
  dividend_yield: 'อัตราปันผล',
  dividend_growth_years: 'จำนวนปีที่ปันผลโต',
  dividend_cover_5y: 'เงินพอจ่ายปันผล 5 ปี',
}
export const factorLabel = (name: string) => FACTORS[name] ?? name

/** `warn` flags question the rank itself; the others only describe the data. */
const FLAGS: Record<string, { label: string; hint: string; warn: boolean }> = {
  peak_earnings: { label: 'กำไรสูงผิดปกติ', hint: 'กำไรปีล่าสุดสูงกว่าค่าเฉลี่ย 5 ปีมาก อาจเป็นจุดสูงสุดของรอบ', warn: true },
  falling_earnings: { label: 'กำไรร่วง', hint: 'กำไรปีล่าสุดต่ำกว่าครึ่งของค่าเฉลี่ย 5 ปี', warn: true },
  losing_money: { label: 'ยังขาดทุน', hint: 'งบปีล่าสุดขาดทุนจากการดำเนินงาน (หรือขาดทุนสุทธิ ถ้าไม่มีกำไรดำเนินงาน)', warn: true },
  weak_price: { label: 'ราคาอ่อนแรง', hint: 'ราคารอบ 12 เดือนอยู่ในกลุ่มอ่อนสุด 20% ของ sector', warn: true },
  pe_differs_from_accounts: { label: 'P/E ไม่ตรงงบ', hint: 'P/E ของ Yahoo ต่างจากที่คิดจากงบปีล่าสุดเกิน 3 เท่า ควรตรวจกำไรพิเศษ', warn: true },
  non_operating_gain: { label: 'มีกำไรพิเศษ', hint: 'กำไรสุทธิสูงกว่ากำไรจากการดำเนินงานมาก', warn: true },
  size_changed: { label: 'ขนาดเปลี่ยนมาก', hint: 'สินทรัพย์ไตรมาสล่าสุดต่างจากงบปีล่าสุดมาก อาจควบรวม แยกธุรกิจ หรือเพิ่มทุน งบย้อนหลังจึงอาจไม่ใช่ภาพของบริษัทวันนี้', warn: true },
  earnings_soon: { label: 'ใกล้ประกาศงบ', hint: 'ประกาศงบภายใน 14 วันนับจากวันที่จัดอันดับ', warn: false },
  foreign_currency_accounts: { label: 'งบสกุลอื่น', hint: 'บริษัทรายงานงบเป็นสกุลที่ไม่ใช่ดอลลาร์', warn: false },
  cover_from_yahoo: { label: 'เงินปันผลจาก Yahoo', hint: 'เงินพอจ่ายปันผลคิดจากงบ Yahoo เพราะข้อมูลใน SEC ไม่ครบ ส่วนอื่นยังใช้งบ SEC', warn: false },
  profit_from_yahoo: { label: 'กำไรดำเนินงานจาก Yahoo', hint: 'กำไรก่อนดอกเบี้ยและภาษีคิดจากงบ Yahoo เพราะข้อมูลใน SEC ไม่ครบ ส่วนอื่นยังใช้งบ SEC', warn: false },
  accounts_from_yahoo: { label: 'งบจาก Yahoo', hint: 'ไม่ได้ใช้งบจาก SEC โดยตรง', warn: false },
}
export const flagInfo = (name: string) => FLAGS[name] ?? { label: name, hint: '', warn: false }

const REASONS: Record<string, string> = {
  too_expensive: 'อยู่ในกลุ่มแพงสุด 20% ของ sector',
  price_unknown: 'ไม่มีข้อมูลความถูกแพง',
  not_enough_data: 'ข้อมูลไม่พอคิดคะแนน',
  history_too_short: 'งบย้อนหลังไม่พอ',
  low_quality: 'คุณภาพอยู่ในกลุ่มต่ำสุด 30%',
  quality_unknown: 'คิดคะแนนคุณภาพไม่ได้',
  growth_not_steady: 'รายได้โตไม่ต่อเนื่อง',
  yield_too_low: 'ปันผลต่ำกว่า 2%',
  dividend_not_growing: 'ปันผลไม่ได้โตต่อเนื่อง 5 ปี',
  dividend_cut: 'เพิ่งลดปันผล',
  dividend_history_unknown: 'ไม่มีประวัติการจ่ายปันผลล่าสุด',
  revenue_unknown: 'ไม่มีข้อมูลรายได้ครบทุกปี',
  cover_unknown: 'ไม่รู้ว่ามีเงินพอจ่ายปันผลไหม',
  dividend_not_covered: 'เงินไม่พอจ่ายปันผล',
  revenue_shrinking: 'รายได้ 3 ปีหดตัว',
  preferred_share: 'หุ้นบุริมสิทธิ',
  fund: 'กองทุนปิด',
  reit: 'REIT',
  too_small: 'มูลค่าต่ำกว่า $2 พันล้าน',
  illiquid: 'ซื้อขายน้อยกว่า $10 ล้านต่อวัน',
  outside_universe: 'ไม่อยู่ในกลุ่มหุ้นสหรัฐที่นำมาเทียบ',
  other_share_class: 'หุ้นอีกคลาสของบริษัทเดียวกัน',
}
export const reasonLabel = (name: string) => REASONS[name] ?? name

/** The two factors that lift the score most. */
export function strengths(stock: ScreenerStockDTO): string[] {
  return stock.factors
    .filter((f) => f.percentile != null && f.percentile >= 70)
    .sort((a, b) => b.weight * (b.percentile ?? 0) - a.weight * (a.percentile ?? 0))
    .slice(0, 2)
    .map((f) => factorLabel(f.name))
}

const percent = (value: number | null | undefined) => (value == null ? null : `${(value * 100).toFixed(1)}%`)
const times = (value: number | null | undefined) => (value == null ? null : `${value.toFixed(1)} เท่า`)

export function keyFigures(stock: ScreenerStockDTO): Array<{ label: string; value: string }> {
  const m = stock.metrics
  const figures: Array<[string, string | null]> = [
    ['P/E (Yahoo)', times(stock.trailing_pe)],
    ['P/E จากงบปีล่าสุด', times(m.latest_year_pe)],
    ['P/B จากงบปีล่าสุด', times(m.latest_year_pb)],
    ['กำไรเฉลี่ย 5 ปีเทียบราคา', percent(m.earnings_yield_5y)],
    ['ROE 5 ปี', percent(m.roe_5y)],
    ['รายได้โตต่อปี', percent(m.revenue_cagr_5y)],
    ['ราคา 12 เดือน (ไม่นับเดือนล่าสุด)', percent(m.momentum_12_1)],
    ['อัตราปันผล', stock.dividend_yield_pct == null ? null : `${stock.dividend_yield_pct.toFixed(2)}%`],
    ['เงินเทียบปันผลที่จ่าย', times(m.dividend_cover_5y)],
  ]
  return figures.flatMap(([label, value]) => (value === null ? [] : [{ label, value }]))
}

export function formatMarketCap(value: number | null | undefined): string {
  if (value == null) return '-'
  return value >= 1e12 ? `$${(value / 1e12).toFixed(2)}T` : `$${(value / 1e9).toFixed(1)}B`
}

/** Company accounts, in the currency they were filed in. */
export function formatAccountsAmount(value: number | null | undefined, currency: string): string {
  if (value == null) return '-'
  const size = Math.abs(value)
  const text = size >= 1e9 ? `${(value / 1e9).toLocaleString('en-US', { maximumFractionDigits: 1 })}B` : `${(value / 1e6).toFixed(1)}M`
  return currency === 'USD' ? `${value < 0 ? '-' : ''}$${text.replace('-', '')}` : `${text} ${currency}`
}

/** Watchlists may hold BRK.B where the screener says BRK-B. */
export const symbolKey = (symbol: string) => symbol.trim().toUpperCase().replace('.', '-')
