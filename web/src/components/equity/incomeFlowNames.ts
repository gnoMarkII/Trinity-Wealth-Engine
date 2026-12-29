/** Names in Thai for lines that many companies report. A line of one company alone keeps the company's own words. */
const COSTS: Record<string, string> = {
  'operating expenses': 'ค่าใช้จ่ายดำเนินงาน', 'operating costs and expenses': 'ค่าใช้จ่ายดำเนินงาน', 'costs and expenses': 'ต้นทุนและค่าใช้จ่าย',
  'cost of revenues': 'ต้นทุนขาย', 'cost of revenue': 'ต้นทุนขาย', 'service expenses': 'ค่าใช้จ่ายในการให้บริการ', 'operations and support': 'ปฏิบัติการและดูแลลูกค้า',
  'compensation and benefits': 'ค่าจ้างและสวัสดิการ', 'compensation expense': 'ค่าจ้างและสวัสดิการ', 'salaries and employee benefits': 'ค่าจ้างและสวัสดิการ',
  'salaries and related costs': 'ค่าจ้างและสวัสดิการ', 'salaries wages and benefits': 'ค่าจ้างและสวัสดิการ', personnel: 'ค่าจ้างและสวัสดิการ',
  'provision for credit losses': 'สำรองหนี้เสีย', 'provisions for credit losses': 'สำรองหนี้เสีย', 'provision for credit losses on loans': 'สำรองหนี้เสีย',
  'transaction and loan losses': 'ผลเสียหายจากธุรกรรมและเงินกู้',
  'other operating and administrative': 'ดำเนินงานและบริหารอื่น', 'landing fees and other rents': 'ค่าลงจอดและค่าเช่า', 'regional carrier expense': 'ค่าสายการบินภูมิภาคที่ร่วมบิน',
  'medical costs': 'ค่ารักษาพยาบาล', 'health care costs': 'ค่ารักษาพยาบาล', 'supplies expense': 'ค่าวัสดุและเวชภัณฑ์',
  'losses and loss adjustment expenses': 'ค่าสินไหมทดแทน', 'losses and loss expenses': 'ค่าสินไหมทดแทน', 'policy acquisition costs': 'ค่าใช้จ่ายในการหาลูกค้าประกัน',
  'aircraft fuel and related taxes': 'ค่าน้ำมันเครื่องบินและภาษี', 'fuel purchased power and interchange': 'ค่าเชื้อเพลิงและซื้อไฟฟ้า',
  'crude oil and product purchases': 'ซื้อน้ำมันดิบและผลิตภัณฑ์', 'production and manufacturing expenses': 'ค่าใช้จ่ายในการผลิต',
  'exploration costs': 'ค่าสำรวจ', 'exploration expenses including dry holes': 'ค่าสำรวจ', 'lease operating expenses': 'ค่าดำเนินงานแหล่งผลิต',
  'gathering processing and transportation costs': 'รวบรวม แปรรูป และขนส่ง', 'gathering processing and transportation expenses': 'รวบรวม แปรรูป และขนส่ง',
  'gathering transportation and processing': 'รวบรวม แปรรูป และขนส่ง', 'production taxes': 'ภาษีการผลิต',
  'taxes other than income': 'ภาษีอื่นที่ไม่ใช่ภาษีเงินได้', 'taxes other than income taxes and other': 'ภาษีอื่นที่ไม่ใช่ภาษีเงินได้', 'other taxes and duties': 'ภาษีและอากรอื่น',
  'other taxes': 'ภาษีอื่น', 'real estate taxes': 'ภาษีอสังหาริมทรัพย์',
  marketing: 'การตลาด', 'marketing costs': 'การตลาด', 'marketing and promotion': 'การตลาดและโฆษณา', 'advertising and promotion': 'การตลาดและโฆษณา',
  'marketing and business development': 'การตลาดและพัฒนาธุรกิจ', 'sales and distribution costs': 'ขายและจัดจำหน่าย', 'administrative costs': 'บริหารทั่วไป',
  'professional fees': 'ค่าที่ปรึกษาและวิชาชีพ', 'professional services': 'ค่าที่ปรึกษาและวิชาชีพ', 'professional and outside services': 'ค่าที่ปรึกษาและจ้างภายนอก', 'contracted services': 'ค่าจ้างภายนอก',
  'technology and infrastructure': 'เทคโนโลยีและโครงสร้างพื้นฐาน', 'technology and content expenses': 'เทคโนโลยีและเนื้อหา', 'technology communications and equipment expense': 'เทคโนโลยี สื่อสาร และอุปกรณ์',
  'communications and technology': 'สื่อสารและเทคโนโลยี', 'information processing and communications': 'ระบบข้อมูลและสื่อสาร',
  occupancy: 'ค่าอาคารสถานที่', 'occupancy expense': 'ค่าอาคารสถานที่', 'occupancy and equipment': 'อาคารสถานที่และอุปกรณ์', 'lease and rental expense': 'ค่าเช่า', 'repairs and maintenance': 'ค่าซ่อมบำรุง',
  fulfillment: 'คลังสินค้าและจัดส่ง', 'fulfillment expenses': 'คลังสินค้าและจัดส่ง', 'programming and production': 'ค่ารายการและการผลิต',
  depreciation: 'ค่าเสื่อมราคา', 'depreciation and amortization': 'ค่าเสื่อมราคาและตัดจำหน่าย', amortization: 'ค่าตัดจำหน่ายสินทรัพย์ไม่มีตัวตน',
  'amortization of intangibles': 'ค่าตัดจำหน่ายสินทรัพย์ไม่มีตัวตน', 'amortization of purchased intangibles': 'ค่าตัดจำหน่ายสินทรัพย์ไม่มีตัวตน',
  'goodwill impairment': 'ด้อยค่าความนิยม', 'impairment of goodwill': 'ด้อยค่าความนิยม', impairments: 'ด้อยค่าสินทรัพย์', 'impairment of assets': 'ด้อยค่าสินทรัพย์',
  restructuring: 'ปรับโครงสร้าง', 'restructuring and other': 'ปรับโครงสร้างและอื่น ๆ', 'restructuring and other charges': 'ปรับโครงสร้างและอื่น ๆ', 'restructuring and impairment charges': 'ปรับโครงสร้างและด้อยค่า',
  'impairment restructuring and other costs': 'ปรับโครงสร้างและด้อยค่า', 'litigation provision': 'สำรองคดีความ',
  interest: 'ดอกเบี้ยจ่าย', 'interest expense': 'ดอกเบี้ยจ่าย', 'interest and debt expense': 'ดอกเบี้ยจ่าย', 'finance expense': 'ค่าใช้จ่ายทางการเงิน', 'income and other tax expense': 'ภาษี',
}
const GAINS: Record<string, string> = {
  'interest income': 'ดอกเบี้ยรับ', 'interest and investment income': 'ดอกเบี้ยและรายได้จากการลงทุน', 'financial income': 'รายได้ทางการเงิน',
  'gain on dispositions': 'กำไรจากการขายกิจการและสินทรัพย์', 'gain on sales of real estate': 'กำไรจากการขายอสังหาริมทรัพย์', 'income from unconsolidated entities': 'ส่วนแบ่งกำไรบริษัทร่วม',
  'profit from equity method investments': 'ส่วนแบ่งกำไรบริษัทร่วม', 'equity income': 'ส่วนแบ่งกำไรบริษัทร่วม', 'equity method earnings': 'ส่วนแบ่งกำไรบริษัทร่วม', 'equity in the income of investees': 'ส่วนแบ่งกำไรบริษัทร่วม',
  'investment gains': 'กำไรจากเงินลงทุน', 'gains on equity investments': 'กำไรจากเงินลงทุน', 'gains on strategic investments': 'กำไรจากเงินลงทุน',
}
const OTHER = /^(others?( (operating|non operating))?( (income|expenses?|charges))?|other income (and expenses?|deductions)|other general operating)$/
const OUTSIDE = /^(other )?non operating (income|expenses?)( and expenses?)?$/
const INTEREST_AND_OTHER = /^interest and other( (income|expenses?))?$/

/** Notes in brackets and words such as "total" and "net" say nothing about what the line is. */
const plain = (label: string) => label.toLowerCase().replace(/\([^)]*(\)|$)/g, ' ').replace(/[^a-z]+/g, ' ').replace(/\b(total|net)\b/g, ' ').replace(/ +/g, ' ').trim()

/** Whether money came in or went out decides, because a label often says both. */
export function nameInThai(label: string, isIncome: boolean): string | undefined {
  const name = plain(label)
  if (OUTSIDE.test(name)) return isIncome ? 'รายได้อื่นนอกธุรกิจหลัก' : 'รายจ่ายอื่นนอกธุรกิจหลัก'
  if (INTEREST_AND_OTHER.test(name)) return isIncome ? 'ดอกเบี้ยและรายได้อื่น' : 'ดอกเบี้ยและรายจ่ายอื่น'
  if (OTHER.test(name)) return isIncome ? 'รายได้อื่น' : 'ค่าใช้จ่ายอื่น'
  const names = isIncome ? GAINS : COSTS
  return Object.hasOwn(names, name) ? names[name] : undefined
}

/** Some names come from tags whose words run together. Only known beginnings are parted, so Brand and Thailand stay whole. */
export const partName = (name: string) => name
  .replace(/\b(Asset|Banking|Commercial|Consumer|Investment|Products|Services|Software)and\b/g, '$1 and')
  .replace(/\bUS(?=[A-Z][a-z])/g, 'US ')
  .replace(/\bNon Us\b/g, 'Non-US')
