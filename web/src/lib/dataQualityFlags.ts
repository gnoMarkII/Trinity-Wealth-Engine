export type FlagCategory = 'critical_fallback' | 'model_methodology' | 'market_warning' | 'low_impact_fallback'

export interface FormattedFlag {
  rawCode: string
  label: string
  subtext?: string
  category: FlagCategory
}

export const CATEGORY_CONFIG: Record<
  FlagCategory,
  {
    title: string
    badgeText: string
    badgeBg: string
    badgeTextClass: string
    borderClass: string
    iconBgClass: string
    iconColorClass: string
    containerBgClass: string
  }
> = {
  critical_fallback: {
    title: 'ข้อจำกัดข้อมูลและค่าสำรอง (Data Limitations & Fallbacks)',
    badgeText: 'Critical Fallback',
    badgeBg: 'bg-rose-100',
    badgeTextClass: 'text-rose-800',
    borderClass: 'border-rose-200',
    iconBgClass: 'bg-rose-100',
    iconColorClass: 'text-rose-600',
    containerBgClass: 'bg-rose-50/50',
  },
  model_methodology: {
    title: 'สมมติฐานแบบจำลอง (Model Methodology)',
    badgeText: 'Methodology',
    badgeBg: 'bg-sky-100',
    badgeTextClass: 'text-sky-800',
    borderClass: 'border-sky-200',
    iconBgClass: 'bg-sky-100',
    iconColorClass: 'text-sky-600',
    containerBgClass: 'bg-sky-50/40',
  },
  market_warning: {
    title: 'สภาวะตลาด (Market Context Warning)',
    badgeText: 'Market Context',
    badgeBg: 'bg-amber-100',
    badgeTextClass: 'text-amber-800',
    borderClass: 'border-amber-200',
    iconBgClass: 'bg-amber-100',
    iconColorClass: 'text-amber-600',
    containerBgClass: 'bg-amber-50/40',
  },
  low_impact_fallback: {
    title: 'ข้อสังเกตและข้อมูลสำรองผลกระทบต่ำ (Low Impact / Notes)',
    badgeText: 'Informational',
    badgeBg: 'bg-slate-100',
    badgeTextClass: 'text-slate-700',
    borderClass: 'border-slate-200',
    iconBgClass: 'bg-slate-100',
    iconColorClass: 'text-slate-600',
    containerBgClass: 'bg-slate-50/50',
  },
}

const KNOWN_FLAGS: Record<string, { label: string; subtext?: string; category: FlagCategory }> = {
  // dcf_valuation.py
  'hardcoded_us_risk_free:dcf': {
    label: 'ใช้อัตราดอกเบี้ย Risk-Free อ้างอิง (4.25%)',
    subtext: 'ไม่พบข้อมูลอัตราดอกเบี้ยพันธบัตรรัฐบาลสหรัฐฯ 10 ปีในระบบ จึงใช้อัตราดอกเบี้ยสำรองในการคำนวณ DCF',
    category: 'critical_fallback',
  },
  'hardcoded_th_risk_free:dcf': {
    label: 'ใช้อัตราดอกเบี้ย Risk-Free ไทยอ้างอิง (2.75%)',
    subtext: 'ไม่พบข้อมูลพันธบัตรรัฐบาลไทย 10 ปีล่าสุด จึงใช้อัตราดอกเบี้ยสำรอง',
    category: 'critical_fallback',
  },
  'hardcoded_country_risk_premium:dcf': {
    label: 'ใช้ Country Risk Premium อ้างอิง (1.75%)',
    subtext: 'ใช้อัตราความเสี่ยงประเทศสำรองตามตาราง Damodaran',
    category: 'critical_fallback',
  },
  'hardcoded_cost_of_debt:dcf': {
    label: 'ใช้ Cost of Debt อ้างอิง (5.0%)',
    subtext: 'ไม่พบข้อมูลดอกเบี้ยจ่ายจริง จึงใช้ค่าประมาณการสำรอง (หากสัดส่วนหนี้ต่ำจะกระทบ WACC น้อย)',
    category: 'low_impact_fallback',
  },
  'kd_clamped:dcf': {
    label: 'จำกัดช่วง Cost of Debt (2%-15%)',
    subtext: 'ปรับอัตราดอกเบี้ยจ่ายให้อยู่ในกรอบมาตรฐานการคำนวณ',
    category: 'low_impact_fallback',
  },
  'wacc_below_terminal_growth:dcf': {
    label: 'WACC ต่ำกว่าอัตราเติบโต Terminal Growth',
    subtext: 'WACC มีค่าน้อยกว่าหรือเท่ากับอัตราการเติบโตระยะยาว ไม่สามารถใช้ Gordon Growth Model โดยตรง',
    category: 'critical_fallback',
  },
  'eps_proxy_base_growth:dcf': {
    label: 'ใช้ YoY EPS Growth เป็นตัวแทน FCF Base Growth',
    subtext: 'ประมาณการการเติบโตระยะยาว 5 ปีของ Free Cash Flow จากอัตราการเติบโต EPS',
    category: 'model_methodology',
  },
  'generic_base_growth_assumption:dcf': {
    label: 'ใช้ Base Growth อ้างอิง 5.0%',
    subtext: 'ไม่พบข้อมูล EPS Growth จึงใช้สมมติฐานการเติบโตมาตรฐาน 5%',
    category: 'model_methodology',
  },
  'rich_market_valuation_low_erp:dcf': {
    label: 'Equity Risk Premium (ERP) ของตลาดค่อนข้างต่ำ (<1.5%)',
    subtext: 'ผลตอบแทนชดเชยความเสี่ยงหุ้นเทียบกับพันธบัตรแคบลง สะท้อนสภาวะตลาด Valuation ตึงตัว',
    category: 'market_warning',
  },
  'negative_fcf_dcf_unavailable:dcf': {
    label: 'ไม่สามารถคำนวณ DCF ได้ (FCF ติดลบ)',
    subtext: 'กระแสเงินสดเสรีเป็นลบ จึงไม่สามารถประเมินมูลค่าด้วย DCF ได้',
    category: 'critical_fallback',
  },
  'beta_unavailable_dcf_unavailable:dcf': {
    label: 'ไม่สามารถคำนวณ DCF ได้ (ไม่พบค่า Beta)',
    subtext: 'ไม่มีข้อมูลความผันผวนเทียบกับตลาด (Beta) ทำให้คำนวณ Cost of Equity (Ke) ไม่ได้',
    category: 'critical_fallback',
  },

  // ownership.py
  '10b51_unfiltered:insider_signal': {
    label: 'ข้อมูล Insider ไม่ได้แยกแผน 10b5-1',
    subtext: 'รายการซื้อขายของผู้บริหารรวมทั้งการซื้อขายตามแผนล่วงหน้า (10b5-1) และแบบสมัครใจ',
    category: 'low_impact_fallback',
  },
  'insider_date_unavailable:insider_signal': {
    label: 'ไม่มีข้อมูลวันที่ในรายการ Insider',
    subtext: 'ไม่สามารถกรองรายการเฉพาะ 90 วันล่าสุดได้',
    category: 'critical_fallback',
  },

  // quant_scoring.py
  'negative_earnings:pe_undefined': {
    label: 'ไม่สามารถคำนวณ P/E ได้ (กำไรติดลบ)',
    subtext: 'บริษัทมีผลขาดทุนสุทธิ ทำให้ไม่สามารถประเมินมูลค่าผ่าน P/E Ratio ได้',
    category: 'critical_fallback',
  },
  'missing_growth_data:growth': {
    label: 'ข้อมูลการเติบโตไม่เพียงพอ',
    subtext: 'ขาดข้อมูลรายได้หรือกำไรย้อนหลังสำหรับคำนวณ Growth Score',
    category: 'critical_fallback',
  },
  'missing_dividend_data:dividend': {
    label: 'ข้อมูลเงินปันผลไม่เพียงพอ',
    subtext: 'ขาดข้อมูลการจ่ายเงินปันผลหรืออัตราตอบแทนปันผล',
    category: 'low_impact_fallback',
  },
  'unsustainable_payout:dividend': {
    label: 'อัตราจ่ายปันผลสูงเกินความยั่งยืน (>100%)',
    subtext: 'เงินปันผลที่จ่ายสูงกว่ากำไรสุทธิ มีความเสี่ยงที่จะลดการจ่ายปันผลในอนาคต',
    category: 'market_warning',
  },
  'missing_solvency_data:solvency': {
    label: 'ข้อมูลความมั่นคงทางการเงินไม่เพียงพอ',
    subtext: 'ขาดข้อมูลงบการเงินสำหรับคำนวณ Solvency Score',
    category: 'critical_fallback',
  },
  'high_leverage_risk:solvency': {
    label: 'ความเสี่ยงภาระหนี้สินสูง',
    subtext: 'สัดส่วนหนี้สินต่อทุน (D/E) หรือ Net Debt/EBITDA อยู่ในระดับสูงกว่ามาตรฐาน',
    category: 'market_warning',
  },
  'missing_liquidity_data:liquidity': {
    label: 'ข้อมูลสภาพคล่องการซื้อขายไม่เพียงพอ',
    subtext: 'ไม่พบข้อมูลมูลค่าการซื้อขายเฉลี่ยรายวัน (ADTV)',
    category: 'critical_fallback',
  },
  'low_liquidity:liquidity': {
    label: 'สภาพคล่องการซื้อขายค่อนข้างต่ำ',
    subtext: 'มูลค่าการซื้อขายเฉลี่ยรายวันต่ำกว่าเกณฑ์ อาจมีขีดจำกัดในการเข้าซื้อหรือขายออก',
    category: 'market_warning',
  },
  'insufficient_dimensions:composite': {
    label: 'มิติการประเมินไม่ครบถ้วน',
    subtext: 'มิติคำนวณ Score ไม่ครบ จึงมีการปรับ re-normalize น้ำหนักที่เหลือ',
    category: 'model_methodology',
  },
  'missing_fcf_quality_data:fcf_quality': {
    label: 'ข้อมูลคุณภาพกระแสเงินสดไม่เพียงพอ',
    subtext: 'ขาดข้อมูลงบกระแสเงินสดสำหรับประเมิน FCF Quality',
    category: 'critical_fallback',
  },
  'missing_debt_quality_data:debt_quality': {
    label: 'ข้อมูลคุณภาพหนี้สินไม่เพียงพอ',
    subtext: 'ขาดข้อมูลดอกเบี้ยจ่ายหรือภาระหนี้สำหรับประเมิน Debt Quality',
    category: 'critical_fallback',
  },
  'high_debt_risk:debt_quality': {
    label: 'ความเสี่ยงคุณภาพหนี้สินสูง',
    subtext: 'ความสามารถในการชำระดอกเบี้ย (Interest Coverage) ต่ำกว่าเกณฑ์ความปลอดภัย',
    category: 'market_warning',
  },

  // peer_valuation.py
  'missing_own_pe:peer_relative': {
    label: 'ไม่สามารถเปรียบเทียบ P/E กับกลุ่มได้ (ไม่มี P/E ตนเอง)',
    subtext: 'หุ้นมี P/E ติดลบหรือไม่พบค่า P/E จึงไม่สามารถเปรียบเทียบกับกลุ่มอุตสาหกรรมได้',
    category: 'critical_fallback',
  },
  'insufficient_peers:peer_relative': {
    label: 'จำนวนหุ้นเปรียบเทียบในกลุ่มไม่เพียงพอ',
    subtext: 'มีหุ้นคู่แข่งในกลุ่มเดียวกันน้อยกว่าเกณฑ์ที่ใช้ประเมิน Peer Relative Score',
    category: 'model_methodology',
  },

  // quant_engine.py
  'insufficient_periods:growth': {
    label: 'รอบข้อมูลงบการเงินย้อนหลังไม่เพียงพอ',
    subtext: 'ข้อมูลงบการเงินในอดีตมีน้อยกว่า 2 ช่วงเวลา ไม่สามารถคำนวณ YoY Growth ได้',
    category: 'critical_fallback',
  },
  'non_annual_period_gap:growth': {
    label: 'ระยะเวลาเปรียบเทียบงบการเงินไม่ใช่งวดปีเต็ม',
    subtext: 'งวดเวลาของข้อมูลเปรียบเทียบไม่อยู่ในรอบ 12 เดือนเต็ม',
    category: 'model_methodology',
  },

  // Institutional Upgrades (Market Data, Macro Linkage, DCF Bounds & Capital Allocation)
  'quote_ohlcv_mismatch:market_data': {
    label: 'ราคา Quote ล่าสุดไม่ตรงกับราคาปิด OHLCV',
    subtext: 'ราคาซื้อขายล่าสุดแตกต่างจากราคาปิดสิ้นวันของข้อมูลแท่งเทียน ระบบจึงตรึงการวิเคราะห์ไว้ที่ราคาปิดสิ้นวัน (EOD Close)',
    category: 'market_warning',
  },
  'share_dilution_risk:capital_allocation': {
    label: 'ความเสี่ยงการเกิด Share Dilution (การเจือจางหุ้น)',
    subtext: 'บริษัทมีการออกหุ้นเพิ่มทุนหรือหุ้นใหม่มากกว่าการซื้อหุ้นคืน ทำให้จำนวนหุ้นหมุนเวียนเพิ่มขึ้นต่อเนื่อง',
    category: 'market_warning',
  },
  'macro_regime_headwind:scorecard': {
    label: 'สภาวะมหภาคส่งผลต้าน (Macro Regime Headwind)',
    subtext: 'สภาวะมหภาค (อัตราดอกเบี้ย, ความผันผวน, หรือสภาพคล่อง) ไม่เอื้อต่อกลุ่มอุตสาหกรรมนี้ ทำให้มีการปรับลดคะแนนความเชื่อมั่น',
    category: 'market_warning',
  },
  'implied_growth_above_upper_bound:dcf': {
    label: 'อัตราเติบโตแฝง (Implied Growth) สูงกว่ากรอบบน',
    subtext: 'ราคาตลาดสะท้อนสมมติฐานการเติบโตที่สูงเกินกว่าช่วงปกติของการประเมินมูลค่า DCF',
    category: 'model_methodology',
  },
  'implied_growth_below_lower_bound:dcf': {
    label: 'อัตราเติบโตแฝง (Implied Growth) ต่ำกว่ากรอบล่าง',
    subtext: 'ราคาตลาดสะท้อนสมมติฐานการเติบโตที่ต่ำผิดปกติหรือมีส่วนลดมูลค่าสูงมาก',
    category: 'model_methodology',
  },
  'in_margin_of_safety_buy_zone:dcf': {
    label: 'ราคาหุ้นอยู่ในโซน Margin of Safety (DCF)',
    subtext: 'ราคาตลาดต่ำกว่ามูลค่าที่แท้จริงตามเกณฑ์ส่วนเผื่อเพื่อความปลอดภัย',
    category: 'low_impact_fallback',
  },
  'tax_policy:US_FEDERAL_STATUTORY_21PCT': {
    label: 'ใช้อัตราภาษีนิติบุคคลสหรัฐฯ (21%)',
    subtext: 'คำนวณอัตราภาษีมาตรฐาน US Federal Statutory Tax Rate 21%',
    category: 'model_methodology',
  },
  'operating_margin_proxy:dcf': {
    label: 'ใช้อัตรากำไรจากการดำเนินงานเป็นตัวแทน',
    subtext: 'ใช้อัตรากำไรจากการดำเนินงานเฉลี่ยเพื่อประมาณการกระแสเงินสด',
    category: 'model_methodology',
  },
  'cyclical_peak_margin_normalized:dcf': {
    label: 'ปรับ Normalized อัตรากำไรช่วงวัฏจักรพีค',
    subtext: 'ปรับลดอัตรากำไรให้อยู่ในระดับค่าเฉลี่ยวัฏจักรระยะยาว',
    category: 'model_methodology',
  },
  'cyclical_trough_margin_normalized:dcf': {
    label: 'ปรับ Normalized อัตรากำไรช่วงวัฏจักรต่ำสุด',
    subtext: 'ปรับเพิ่มอัตรากำไรให้อยู่ในระดับค่าเฉลี่ยวัฏจักรระยะยาว',
    category: 'model_methodology',
  },
  'high_terminal_value_dependency:dcf': {
    label: 'สัดส่วน Terminal Value สูง (>80%)',
    subtext: 'มูลค่ากิจการส่วนใหญ่พึ่งพากระแสเงินสดในระยะยาวหลังปีที่ 5',
    category: 'model_methodology',
  },
  'aggressive_implied_exit_multiple:dcf': {
    label: 'Implied Exit Multiple ค่อนข้างสูง',
    subtext: 'ตัวคูณมูลค่ากิจการที่สะท้อนจากราคาตลาดอยู่ในระดับสูง',
    category: 'market_warning',
  },
  'extreme_terminal_exit_ebitda:dcf': {
    label: 'Terminal Exit EBITDA Multiple อยู่ในระดับสูงมาก',
    subtext: 'ตัวคูณ Exit EBITDA เกินเกณฑ์มาตรฐานอุตสาหกรรม',
    category: 'market_warning',
  },
  'depressed_terminal_exit_ebitda:dcf': {
    label: 'Terminal Exit EBITDA Multiple อยู่ในระดับต่ำมาก',
    subtext: 'ตัวคูณ Exit EBITDA ต่ำกว่าเกณฑ์มาตรฐานอุตสาหกรรม',
    category: 'market_warning',
  },
  'valuation_not_actionable:scorecard': {
    label: 'ผลประเมิน DCF เป็นเพียงข้อมูลประกอบ (Non-actionable)',
    subtext: 'เนื่องจากข้อจำกัดทางคณิตศาสตร์หรือข้อมูลพื้นฐาน จึงไม่นำผล DCF ไปใช้เป็นเกณฑ์ตัดสินใจหลัก',
    category: 'model_methodology',
  },
  'non_actionable_dcf:valuation': {
    label: 'DCF ไม่สามารถใช้ตัดสินใจได้ (Non-actionable)',
    subtext: 'ผลประเมิน DCF มีสมมติฐานที่ไม่สมบูรณ์ จึงจัดเป็นเพียงข้อมูลประกอบ',
    category: 'model_methodology',
  },
  'macro_stale_publication:us_10y': {
    label: 'ข้อมูลอัตราผลตอบแทนพันธบัตรสหรัฐฯ 10 ปีไม่อัพเดท',
    subtext: 'วันที่เผยแพร่ข้อมูล US 10Y ล่าสุดไม่เป็นปัจจุบัน',
    category: 'critical_fallback',
  },
  'macro_stale_publication:erp': {
    label: 'ข้อมูล Equity Risk Premium ไม่อัพเดท',
    subtext: 'วันที่เผยแพร่ข้อมูล ERP ล่าสุดไม่เป็นปัจจุบัน',
    category: 'critical_fallback',
  },
  'macro_publication_future_leak:us_10y': {
    label: 'ข้อมูลพันธบัตรสหรัฐฯ 10 ปีมีวันที่ในอนาคต',
    subtext: 'พบความผิดปกติของ timestamp ในชุดข้อมูลอัตราผลตอบแทนพันธบัตร',
    category: 'critical_fallback',
  },
  'stale_ohlcv:target_eod_missing': {
    label: 'ข้อมูลราคาปิดแท่งเทียน (EOD) ล่าสุดขาดหาย',
    subtext: 'ไม่พบราคาปิดสิ้นวันของรอบการซื้อขายล่าสุด ระบบใช้ราคาปิดก่อนหน้า',
    category: 'market_warning',
  },
  'stale_ohlcv:stale_one_session': {
    label: 'ข้อมูลราคาแท่งเทียนย้อนหลัง 1 รอบการซื้อขาย',
    subtext: 'ข้อมูลราคาซื้อขายยังไม่ได้ปรับปรุงเป็นรอบล่าสุด',
    category: 'market_warning',
  },
  'stale_ohlcv:market_data': {
    label: 'ข้อมูลราคาตลาดแท่งเทียนไม่อัพเดท',
    subtext: 'ชุดข้อมูล OHLCV ล่าช้ากว่าข้อมูลราคาตลาดปัจจุบัน',
    category: 'market_warning',
  },
  'missing_operating_margin:dcf': {
    label: 'ข้อมูล Operating Margin ไม่เพียงพอ',
    subtext: 'ขาดข้อมูลอัตรากำไรจากการดำเนินงานสำหรับใช้ในการคำนวณ DCF',
    category: 'critical_fallback',
  },
  'unknown_financial_source_tier:dcf': {
    label: 'ไม่ทราบระดับความน่าเชื่อถือของข้อมูลงบการเงิน',
    subtext: 'ที่มาของงบการเงินไม่ได้ระบุ authoritative tier',
    category: 'low_impact_fallback',
  },
  'unknown_financial_period_type:dcf': {
    label: 'ไม่ทราบประเภทงวดเวลาของงบการเงิน',
    subtext: 'งวดเวลาไม่ได้ระบุเป็นรอบปี (FY) หรือรอบไตรมาส (TTM)',
    category: 'low_impact_fallback',
  },
  'invalidation:macro_inputs_stale_or_misaligned': {
    label: 'ข้อมูลปัจจัยมหภาคไม่อัพเดทหรือไม่สอดคล้อง',
    subtext: 'ปัจจัยมหภาคที่ใช้คำนวณ WACC และ Cost of Capital มีความล่าช้า',
    category: 'critical_fallback',
  },
  'non_actionable_macro_anomaly:reverse_dcf': {
    label: 'พบความผิดปกติของปัจจัยมหภาคใน Reverse DCF',
    subtext: 'ผลการคำนวณ Reverse DCF ได้รับผลกระทบจากความผิดปกติของตัวแปรมหภาค',
    category: 'critical_fallback',
  },
  'wacc_below_terminal_growth:reverse_dcf': {
    label: 'WACC ต่ำกว่า Terminal Growth ใน Reverse DCF',
    subtext: 'ต้นทุนทางการเงินต่ำกว่าสมมติฐานการเติบโตระยะยาวในการถอดรหัสราคาตลาด',
    category: 'critical_fallback',
  },
  'execution_exception': {
    label: 'เกิดข้อผิดพลาดในการประมวลผล',
    subtext: 'ระบบพบข้อผิดพลาดระหว่างการรันโมเดลเชิงปริมาณ',
    category: 'critical_fallback',
  },
}

const STALE_REASON_LABELS: Record<string, string> = {
  insufficient_trading_history: 'ประวัติราคาซื้อขายไม่เพียงพอ',
  fetch_error: 'ดึงข้อมูลย้อนหลังไม่สำเร็จ',
  zero_benchmark_variance: 'ความผันผวนของดัชนีอ้างอิงเป็นศูนย์',
}

const METRIC_LABELS_TH: Record<string, string> = {
  beta: 'Beta',
  volatility: 'Volatility',
  mdd: 'Max Drawdown',
  technical_indicators: 'ตัวชี้วัดทางเทคนิค (Momentum)',
  price_percentile: 'Price Percentile',
}

export interface BackendFlagLabel {
  label: string
  subtext?: string | null
  category: FlagCategory
}

export function parseDataQualityFlag(
  rawFlag: string,
  backendLabels?: Record<string, BackendFlagLabel> | null
): FormattedFlag {
  const fromBackend = backendLabels?.[rawFlag]
  if (fromBackend && fromBackend.label) {
    return {
      rawCode: rawFlag,
      label: fromBackend.label,
      subtext: fromBackend.subtext ?? undefined,
      category: fromBackend.category,
    }
  }

  const known = KNOWN_FLAGS[rawFlag]
  if (known) {
    return {
      rawCode: rawFlag,
      label: known.label,
      subtext: known.subtext,
      category: known.category,
    }
  }

  // Fallback parser for dynamically formatted flags (e.g. "insufficient_trading_history:beta")
  const [code, domain] = rawFlag.split(':')
  const category: FlagCategory =
    rawFlag.includes('insufficient') || rawFlag.includes('unavailable') || rawFlag.includes('error')
      ? 'critical_fallback'
      : 'low_impact_fallback'

  if (code && domain && STALE_REASON_LABELS[code] && METRIC_LABELS_TH[domain]) {
    return {
      rawCode: rawFlag,
      label: `ไม่สามารถคำนวณ ${METRIC_LABELS_TH[domain]} ได้`,
      subtext: STALE_REASON_LABELS[code],
      category,
    }
  }

  const cleanCode = code ? code.replace(/_/g, ' ') : rawFlag
  return {
    rawCode: rawFlag,
    label: `${cleanCode}${domain ? ` (${domain.toUpperCase()})` : ''}`,
    category,
  }
}

