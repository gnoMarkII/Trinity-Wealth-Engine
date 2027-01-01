import type { ArenaCheckDTO, ArenaCheckedDTO, ArenaInstructionsDTO, ArenaMoatDTO, ArenaNoteDTO } from '../../../api/types'
import { SECTORS } from '../../screener/screenerLabels'
import { lookOf } from '../arenaLabels'
import { citeText } from '../citeLabels'

export const MUTED = 'text-slate-600'
export const NOT_KEPT = 'ไม่ได้บันทึกไว้'

export const VIEWS: Record<ArenaNoteDTO['view'], string> = { want: 'อยากได้', maybe: 'อาจจะ', reject: 'ไม่เอา' }

export const MOATS: Record<ArenaMoatDTO['size'], string> = { wide: 'กว้าง', narrow: 'แคบ', none: 'ไม่มี', unclear: 'ยังบอกไม่ได้' }

export const MOAT_FROM: Record<ArenaMoatDTO['sources'][number], string> = {
  brand: 'แบรนด์', switching: 'ลูกค้าย้ายยาก', network: 'ยิ่งมีคนใช้ยิ่งมีค่า', cost: 'ต้นทุนต่ำกว่า', licence: 'สิทธิบัตรหรือใบอนุญาต',
}

export const OUTCOMES: Record<ArenaCheckedDTO['outcome'], string> = {
  bought: 'ซื้อใหม่', kept: 'ถือต่อ', sold: 'ขายออก', failed: 'ไม่ผ่านเกณฑ์', sector_full: 'ผ่านเกณฑ์ แต่กลุ่มนี้เต็มแล้ว', no_room: 'ผ่านเกณฑ์ แต่พอร์ตเต็มหรือเงินหมด',
}

export const TOPICS: Record<string, string> = {
  valuation: 'การประเมินมูลค่า', statements: 'งบย้อนหลัง', estimates: 'ประมาณการนักวิเคราะห์', insiders: 'ผู้บริหารซื้อขาย', peers: 'เทียบคู่แข่ง',
}

export const INSTRUCTIONS: Record<ArenaInstructionsDTO['parts'][number]['name'], string> = {
  common: 'กติกากลาง เหมือนกันทุกราย', school: 'แนวคิดของรายนี้', shortlist: 'ขั้นเสนอรายชื่อ', notes: 'ขั้นเขียนโน้ต', draft: 'ขั้นร่างพอร์ต',
  comment: 'ขั้นถก', final: 'ขั้นตัดสินใจหลังถก', event: 'ขั้นตอบเหตุการณ์ระหว่างเดือน',
}

export const SCHOOLS: Record<string, string> = {
  'ai-value': 'ซื้อธุรกิจที่ราคาถูกกว่ามูลค่าชัดเจน เผื่อไว้สำหรับการคาดผิด และระวังหุ้นถูกที่ธุรกิจกำลังแย่ลง',
  'ai-growth': 'ซื้อธุรกิจที่รายได้และกำไรโตเร็วต่อเนื่อง ก่อนที่ราคาจะรับการเติบโตไปหมด',
  'ai-quality': 'ซื้อธุรกิจที่ทำผลตอบแทนจากเงินทุนได้สูงทุกปี หนี้น้อย และราคาสมเหตุผล',
  'ai-macro': 'เริ่มจากภาวะเศรษฐกิจ เลือกกลุ่มที่เหมาะกับเดือนนั้น แล้วค่อยเลือกบริษัทในกลุ่ม',
}

export const REGIMES: Record<string, string> = {
  Goldilocks: 'เศรษฐกิจโต เงินเฟ้อต่ำ', Reflation: 'เศรษฐกิจโต เงินเฟ้อสูงขึ้น', Stagflation: 'เศรษฐกิจชะลอ เงินเฟ้อสูง', Recession: 'เศรษฐกิจถดถอย',
}

export const STAGES: Record<string, string> = { Leading: 'กำลังนำ', Weakening: 'เริ่มแผ่ว', Lagging: 'ตามหลัง', Improving: 'กำลังฟื้น' }

export const sectorName = (sector: string | null | undefined): string => (sector ? (SECTORS[sector] ?? sector) : '')

export const about = ({ name, sector }: { name: string; sector?: string | null | undefined }): string => [name, sectorName(sector)].filter(Boolean).join(' · ')

const plain = (value: number): string => value.toLocaleString('en-US', { maximumFractionDigits: 1 })

/** One bar of the house formula: what was needed and what the stock had */
export function checkText({ name, value, limit }: ArenaCheckDTO, marks: string[]): string {
  const had = value == null ? 'ไม่มีข้อมูล' : plain(value)
  switch (name) {
    case 'quality': return `Quality ${had} (ต้องถึง ${limit})`
    case 'value': return `Value ${had} (ต้องถึง ${limit})`
    case 'dividend_years': return `ปันผลโตต่อเนื่อง ${had}${value == null ? '' : ' ปี'} (ต้องถึง ${limit} ปี)`
    case 'pays_dividend': return value == null ? 'ไม่มีข้อมูลปันผล' : value > 0 ? `จ่ายปันผล ${plain(value)}%` : 'ไม่จ่ายปันผล'
    case 'makes_profit': return value == null ? 'ไม่มีข้อมูลกำไร' : value > 0 ? 'มีกำไร' : 'ขาดทุน'
    case 'sound_profit': return marks.length > 0 ? `งบมีป้ายเตือน: ${marks.join(', ')}` : 'งบไม่มีป้ายเตือน'
  }
}

export function stepName(step: string): string {
  if (step.startsWith('notes-')) return `โน้ตชุดที่ ${step.slice(6)}`
  if (step.startsWith('event-')) return 'คำตอบต่อเหตุการณ์'
  return { shortlist: 'รายชื่อที่เสนอ', draft: 'ร่างพอร์ต', comment: 'ความเห็นในวงถก', final: 'พอร์ตหลังถก' }[step] ?? step
}

const percent = (text: string): string => `${Number(text)}%`
/** What a value is called, without the value */
export const valueName = (name: string): string => citeText({ name, value: 0 }).replace(/ \$?0(%| ล้าน| จุด)?$/, '')
const schools = (text: string): string => text.replace(/(value|growth|quality|macro) on (\S+?)(?=,|$)/g, (_, school: string, symbol: string) => `${lookOf(`ai-${school}`).short} เรื่อง ${symbol}`)

/** The server words these for the AI that has to correct its answer. What is not known here stays as it is. */
const PROBLEMS: [RegExp, (...found: string[]) => string][] = [
  [/^only (\d+) of the (\d+) stocks can be used with at most (\d+) of one sector, at least (\d+) are needed.*$/, (usable, all, most, least) => `ใช้ได้ ${usable} จาก ${all} ตัว เพราะรับไม่เกิน ${most} ตัวต่อกลุ่ม แต่ต้องได้อย่างน้อย ${least} ตัว`],
  [/^only (\d+) of the (\d+) stocks can be used, because a list takes at most (\d+) of one sector\. Missing: at least (\d+).*$/, (usable, all, most, missing) => `ใช้ได้ ${usable} จาก ${all} ตัว เพราะรับไม่เกิน ${most} ตัวต่อกลุ่ม ขาดอีกอย่างน้อย ${missing} ตัว`],
  [/^(\S+): moat must be unclear.*$/, (symbol) => `${symbol} ตัดสิน moat ทั้งที่ไม่มีคำอธิบายธุรกิจ`],
  [/^touched must say.*missing: (.+)$/, (symbols) => `ไม่ได้บอกว่าข่าวกระทบหุ้นที่ถือบางตัวอย่างไร: ${symbols}`],
  [/^(\S+): no news, though.*$/, (symbol) => `${symbol} มีข่าวแต่ไม่ได้เขียนถึง`],
  [/^(\S+): results come on .*$/, (symbol) => `${symbol} จะประกาศงบในรอบนี้ แต่ไม่ได้บอกว่าทำไมถึงถือข้าม`],
  [/^(\S+): warnings not answered: .*$/, (symbol) => `${symbol} มีคำเตือน แต่ไม่ได้บอกว่าทำไมถึงยอมรับ`],
  [/^(\S+): no moat_why$/, (symbol) => `${symbol} ไม่ได้ให้เหตุผลเรื่อง moat`],
  [/^(\S+): moat_from must say.*$/, (symbol) => `${symbol} ไม่ได้บอกว่า moat มาจากอะไร`],
  [/^(\S+): moat: (.+)$/, (symbol, problem) => `เรื่อง moat: ${problemTexts([`${symbol}: ${problem}`])[0]}`],
  [/^not in the table: (.+)$/, (symbols) => `เสนอหุ้นที่ไม่มีในตาราง: ${symbols}`],
  [/^same stock twice:? ?(.*)$/, (symbols) => `ใส่หุ้นซ้ำ${symbols ? `: ${symbols}` : ''}`],
  [/^no note about (.+)$/, (symbols) => `ไม่ได้เขียนโน้ตของ ${symbols}`],
  [/^not among the cards: (.+)$/, (symbols) => `เขียนโน้ตของหุ้นที่ไม่ได้ให้อ่าน: ${symbols}`],
  [/^more than one note about the same stock$/, () => 'เขียนโน้ตหุ้นเดิมซ้ำ'],
  [/^wanted one comment about each of (.+)$/, (symbols) => `ต้องมีความเห็นตัวละหนึ่งข้อ: ${symbols}`],
  [/^(\d+) stocks, wanted (\d+) to (\d+)$/, (count, least, most) => `เลือก ${count} ตัว ต้องอยู่ระหว่าง ${least}–${most} ตัว`],
  [/^weights add up to ([\d.]+)%, more than the portfolio$/, (sum) => `น้ำหนักรวม ${percent(sum)} เกินทั้งพอร์ต`],
  [/^weight must be above zero$/, () => 'มีหุ้นที่น้ำหนักเป็นศูนย์หรือติดลบ'],
  [/^\S+: (.+) adds up to ([\d.]+)%, limit ([\d.]+)%$/, (sector, sum, limit) => `กลุ่ม${sectorName(sector)}รวม ${percent(sum)} เกินเพดาน ${percent(limit)}`],
  [/^(\S+): above the limit of one stock, ([\d.]+)%$/, (symbol, limit) => `${symbol} เกินเพดาน ${percent(limit)} ต่อหุ้น`],
  [/^(\S+): not on the list$/, (symbol) => `${symbol} ไม่อยู่ในรายชื่อที่ซื้อได้`],
  [/^(\S+): no reason$/, (symbol) => `${symbol} ไม่ได้ให้เหตุผล`],
  [/^(\S+): quote at least (\d+) different values$/, (symbol, least) => `${symbol} อ้างตัวเลขไม่ครบ ${least} ค่า`],
  [/^(\S+): (\S+) has no number here.*$/, (symbol, name) => `${symbol} อ้างค่าที่ไม่มีข้อมูล: ${valueName(name)}`],
  [/^(\S+): (\S+) is (\S+), not (\S+)$/, (symbol, name, real, said) => `${symbol} อ้าง ${valueName(name)} เป็น ${said} แต่ข้อมูลจริงคือ ${real}`],
  [/^(\S+): (\S+) in the text is not a value of this stock$/, (symbol, number) => `${symbol === 'why' ? 'เหตุผลรวม' : symbol} เขียนเลข ${number} ซึ่งไม่มีในข้อมูล`],
  [/^(\S+): not one of the stocks you may change$/, (symbol) => `${symbol} ไม่ใช่หุ้นที่ปรับได้ในเหตุการณ์นี้`],
  [/^(\S+): weight below zero$/, (symbol) => `${symbol} น้ำหนักติดลบ`],
  [/^(\S+): (\S+)% is what you hold, leave it out$/, (symbol, weight) => `${symbol} ถืออยู่ ${percent(weight)} แล้ว ไม่ต้องใส่`],
  [/^(\S+): may only be reduced$/, (symbol) => `${symbol} ลดได้อย่างเดียว`],
  [/^(\S+): (\S+)%, limit of one stock (\S+)%$/, (symbol, weight, limit) => `${symbol} ${percent(weight)} เกินเพดาน ${percent(limit)} ต่อหุ้น`],
  [/^\S+: (.+) would be (\S+)%, limit (\S+)%$/, (sector, sum, limit) => `กลุ่ม${sectorName(sector)}จะเป็น ${percent(sum)} เกินเพดาน ${percent(limit)}`],
  [/^(\d+) stocks, at most (\d+)$/, (count, most) => `ถือรวม ${count} ตัว เกิน ${most} ตัว`],
  [/^changes add up to (\S+)%, at most (\S+)%$/, (sum, most) => `ปรับรวม ${percent(sum)} เกินสิทธิ์ที่เหลือ ${percent(most)}`],
  [/^buys (\S+)% but only (\S+)% is free.*$/, (sum, free) => `ซื้อ ${percent(sum)} แต่มีเงินเหลือ ${percent(free)} รวมที่ขายในคำตอบนี้แล้ว`],
  [/^favourite must be one of.*$/, () => 'หุ้นตัวโปรดไม่ได้อยู่ในพอร์ต'],
  [/^the answer could not be read$/, () => 'อ่านคำตอบไม่ได้'],
  [/^why is empty$/, () => 'ไม่ได้ให้เหตุผลรวม'],
  [/^(\d+) stocks of others \((.+)\), at most (\d+)$/, (count, symbols, most) => `รับหุ้นของรายอื่น ${count} ตัว (${symbols}) เกิน ${most} ตัว`],
  [/^taken from may_borrow without naming.*: (.+)$/, (symbols) => `รับหุ้นของรายอื่นโดยไม่บอกว่าเชื่อใคร: ${symbols}`],
  [/^replies must answer each of must_answer once: (.+)$/, (asked) => `ต้องตอบข้อค้านให้ครบข้อละครั้ง: ${schools(asked)}`],
  [/^(\S+): convinced by (\w+), so it must weigh less than the (\S+)% of the draft$/, (symbol, school, weight) => `${symbol} บอกว่าเชื่อ ${lookOf(`ai-${school}`).short} แต่ไม่ได้ลดจาก ${percent(weight)}`],
  [/^changes must name at least one comment.*: (.+)$/, (comments) => `เปลี่ยนพอร์ตโดยไม่บอกว่าเชื่อความเห็นไหน จากที่มี ${schools(comments)}`],
]

export function problemTexts(problems: string[]): string[] {
  const texts = problems.map((problem) => {
    for (const [pattern, say] of PROBLEMS) {
      const found = pattern.exec(problem)
      if (found) return say(...found.slice(1))
    }
    return problem
  })
  // A sector above its limit is reported once for every stock in it
  return [...new Set(texts)]
}
