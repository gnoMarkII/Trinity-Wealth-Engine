import type { ArenaCiteDTO } from '../../api/types'

const NAMES: Record<string, string> = {
  price_usd: 'ราคา', pe: 'P/E', earnings_yield_5y_pct: 'กำไรเฉลี่ย 5 ปีต่อราคา', dividend_yield_pct: 'ปันผล', momentum_12_1_pct: 'ราคาขึ้นใน 12 เดือน',
  value_score: 'คะแนน Value', quality_score: 'คะแนน Quality', growth_score: 'คะแนน Growth', momentum_score: 'คะแนน Momentum',
  dividend_score: 'คะแนนปันผล', solvency_score: 'คะแนนฐานะการเงิน',
  revenue_growth_pct: 'รายได้โต', net_income_growth_pct: 'กำไรโต', recent_revenue_growth_pct: 'รายได้ไตรมาสล่าสุดโต', recent_net_income_growth_pct: 'กำไรไตรมาสล่าสุดโต', operating_margin_pct: 'อัตรากำไรดำเนินงาน', gross_margin_pct: 'อัตรากำไรขั้นต้น',
  roic_pct: 'ROIC', roe_pct: 'ROE', fcf_yield_pct: 'กระแสเงินสดอิสระต่อราคา', fcf_margin_pct: 'กระแสเงินสดอิสระต่อรายได้',
  cash_flow_to_net_income: 'เงินสดต่อกำไร', interest_coverage: 'กำไรต่อดอกเบี้ย', net_debt_to_ebitda: 'หนี้สุทธิต่อ EBITDA', warnings: 'จำนวนคำเตือน',
  fair_value_upside_pct: 'ส่วนต่างจากมูลค่าที่ประเมิน', growth_in_price_pct: 'การเติบโตที่ราคาคาดไว้', analyst_upside_pct: 'ส่วนต่างจากเป้านักวิเคราะห์',
  pe_vs_peers_pct: 'P/E เทียบคู่แข่ง', eps_estimate_change_30d_pct: 'ประมาณการกำไรใน 30 วัน', insider_net_buying_usd_m: 'ผู้บริหารซื้อสุทธิ',
  price_vs_200d_avg_pct: 'ราคาเทียบเฉลี่ย 200 วัน', beta: 'Beta',
  roe_5y_pct: 'ROE เฉลี่ย 5 ปี', operating_profitability_5y_pct: 'ความสามารถทำกำไรเฉลี่ย 5 ปี', profitability_5y_vs_sector_pts: 'ความสามารถทำกำไรเทียบค่ากลางของกลุ่ม',
  operating_margin_low_3y_pct: 'อัตรากำไรดำเนินงานต่ำสุดใน 3 ปี', operating_margin_spread_3y_pts: 'อัตรากำไรดำเนินงานแกว่งใน 3 ปี',
  gross_margin_change_3y_pts: 'อัตรากำไรขั้นต้นเปลี่ยนใน 3 ปี',
  bear_target_usd: 'ราคาประเมินกรณีแย่', base_target_usd: 'ราคาประเมินกรณีกลาง', bull_target_usd: 'ราคาประเมินกรณีดี',
  book_value_model_today_usd: 'มูลค่าวันนี้จากทุนต่อหุ้น', book_value_model_today_low_usd: 'มูลค่าต่ำสุดจากทุนต่อหุ้น',
  book_value_model_today_high_usd: 'มูลค่าสูงสุดจากทุนต่อหุ้น', book_value_model_on_average_profit_usd: 'มูลค่าถ้าใช้กำไรเฉลี่ย 3 ปี',
  book_value_model_target_usd: 'ราคาประเมินจากมูลค่าบัญชี', cost_of_capital_pct: 'ต้นทุนเงินทุน', far_future_share_pct: 'มูลค่าที่มาจากอนาคตไกล',
  exit_multiple_target_usd: 'ราคาประเมินจากตัวคูณ', revenue_usd_m: 'รายได้', free_cash_flow_usd_m: 'กระแสเงินสดอิสระ', capex_usd_m: 'เงินลงทุน',
  analysts: 'จำนวนนักวิเคราะห์', target_low_usd: 'เป้าต่ำสุด', target_mean_usd: 'เป้าเฉลี่ย', target_high_usd: 'เป้าสูงสุด',
  eps_raised_minus_cut_30d: 'ปรับประมาณการขึ้นลบลง', bought_usd_m_90d: 'ผู้บริหารซื้อใน 90 วัน', sold_usd_m_90d: 'ผู้บริหารขายใน 90 วัน',
  sold_by_plan_usd_m_90d: 'ขายตามแผนล่วงหน้าใน 90 วัน', purchases_90d: 'จำนวนครั้งที่ผู้บริหารซื้อ', sales_90d: 'จำนวนครั้งที่ผู้บริหารขาย',
  insiders_own_pct: 'ผู้บริหารถือหุ้น', short_interest_pct: 'หุ้นที่ถูกขายชอร์ต', peer_count: 'จำนวนคู่แข่งที่เทียบ', peer_score: 'คะแนนเทียบคู่แข่ง',
  fed_funds_rate_pct: 'ดอกเบี้ย Fed', cpi_yoy_pct: 'เงินเฟ้อ CPI', core_pce_yoy_pct: 'เงินเฟ้อ Core PCE', producer_prices_yoy_pct: 'เงินเฟ้อผู้ผลิต', unemployment_pct: 'ว่างงาน',
  jobless_claims_weekly: 'ขอสวัสดิการว่างงานรายสัปดาห์', real_gdp_yoy_pct: 'GDP โต', retail_sales_yoy_pct: 'ค้าปลีกโต', consumer_sentiment: 'ความเชื่อมั่นผู้บริโภค',
  treasury_2y_pct: 'พันธบัตร 2 ปี', treasury_10y_pct: 'พันธบัตร 10 ปี', treasury_10y_minus_2y_pts: 'พันธบัตร 10 ปีลบ 2 ปี', real_yield_10y_pct: 'ผลตอบแทนแท้จริง 10 ปี',
  eps_usd: 'กำไรต่อหุ้น', eps_expected_usd: 'ที่คาดไว้', eps_surprise_pct: 'ต่างจากคาด', move_pct: 'ราคาเปลี่ยน', index_move_pct: 'S&P 500',
  move_vs_index_pts: 'ต่างจาก S&P 500', normal_move_pts: 'ระยะปกติต่อวัน', times_normal: 'แรงเทียบวันปกติ (เท่า)', vix_close: 'VIX วันนั้น', vix_before: 'VIX วันก่อน', change_since_round_pct: 'ราคาตั้งแต่ต้นรอบ', index_since_round_pct: 'SPY ตั้งแต่ต้นรอบ',
  weight_pct: 'น้ำหนักในพอร์ต', cash_pct: 'เงินสด', earlier_reports: 'งบครั้งก่อน ๆ ที่นับ', rose_after_pct: 'ขึ้นหลังงบ',
  median_after_5_sessions_pct: 'ผลกลางหลังงบ 5 วัน', worst_after_5_sessions_pct: 'แย่สุดหลังงบ 5 วัน',
  high_yield_spread_pts: 'ส่วนต่างหุ้นกู้เสี่ยงสูง', vix: 'VIX', dollar_index: 'ดัชนีดอลลาร์', oil_wti_usd: 'น้ำมัน WTI', gold_usd_oz: 'ทองคำต่อออนซ์',
}

/** Views of the same revenue; they do not add up to more than one hundred each */
export const PART_KINDS: Record<string, string> = { segment: 'ธุรกิจ', product: 'สินค้า', place: 'พื้นที่' }

export const valueName = (name: string): string => NAMES[name] ?? name.replace(/_/g, ' ')

/** A value an AI contestant quoted, such as "statements.revenue_growth_pct_2026", in words. */
export function citeText({ name, value }: ArenaCiteDTO): string {
  if (name.startsWith('announced_')) return `ตัวเลขในข่าว ${value.toLocaleString('en-US')}`
  const part = /^(segment|product|place)_pct\.(.+)$/.exec(name)
  if (part) return `${PART_KINDS[part[1]!]}${part[2] === 'other or not split' ? 'อื่น ๆ' : ` ${part[2]}`} ${value}% ของรายได้`
  const bare = name.replace(/^((valuation|statements|estimates|insiders|peers)\.|event\d+_)/, '')
  const [, base = bare, year] = /^(.*?)(?:_(\d{4}))?$/.exec(bare) ?? []
  const label = `${valueName(base)}${year ? ` ปี ${year}` : ''}`
  const size = Math.abs(value).toLocaleString('en-US', { maximumFractionDigits: Math.abs(value) < 1 ? 4 : 2 })
  const sign = value < 0 ? '−' : ''
  if (/_usd_m(_|$)/.test(base)) return `${label} ${sign}$${size} ล้าน`
  if (/_usd(_|$)/.test(base)) return `${label} ${sign}$${size}`
  if (base.endsWith('_pct')) return `${label} ${sign}${size}%`
  return `${label} ${sign}${size}${base.endsWith('_pts') ? ' จุด' : ''}`
}
