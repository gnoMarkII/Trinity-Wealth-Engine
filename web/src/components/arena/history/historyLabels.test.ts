import { describe, expect, it } from 'vitest'
import { checkText, problemTexts, stepName } from './historyLabels'

describe('reasons an answer was rejected', () => {
  it.each([
    ['only 12 of the 15 stocks can be used with at most 4 of one sector, at least 15 are needed: name more of other sectors', 'ใช้ได้ 12 จาก 15 ตัว เพราะรับไม่เกิน 4 ตัวต่อกลุ่ม แต่ต้องได้อย่างน้อย 15 ตัว'],
    ['only 9 of the 15 stocks can be used, because a list takes at most 4 of one sector. Missing: at least 6, better 16. Name no more of Energy. Open: Utilities up to 4', 'ใช้ได้ 9 จาก 15 ตัว เพราะรับไม่เกิน 4 ตัวต่อกลุ่ม ขาดอีกอย่างน้อย 6 ตัว'],
    ['AAA: moat: quote at least 2 different values', 'เรื่อง moat: AAA อ้างตัวเลขไม่ครบ 2 ค่า'],
    ['AAA: moat_from must say where the moat comes from', 'AAA ไม่ได้บอกว่า moat มาจากอะไร'],
    ['no note about AAA, BBB', 'ไม่ได้เขียนโน้ตของ AAA, BBB'],
    ['same stock twice', 'ใส่หุ้นซ้ำ'],
    ['AAA: Financial Services adds up to 40.0000%, limit 30.00%', 'กลุ่มการเงินรวม 40% เกินเพดาน 30%'],
    ['AAA: valuation.far_future_share_pct has no number here, use a value that has one', 'AAA อ้างค่าที่ไม่มีข้อมูล: มูลค่าที่มาจากอนาคตไกล'],
    ['AAA: roic_pct is 12.5, not 20', 'AAA อ้าง ROIC เป็น 20 แต่ข้อมูลจริงคือ 12.5'],
    ['AAA: 85 in the text is not a value of this stock', 'AAA เขียนเลข 85 ซึ่งไม่มีในข้อมูล'],
    ['changes must name at least one comment by another school that changed your mind: growth on AAA, macro on BRK.B', 'เปลี่ยนพอร์ตโดยไม่บอกว่าเชื่อความเห็นไหน จากที่มี AI Growth เรื่อง AAA, AI Macro เรื่อง BRK.B'],
    ['replies must answer each of must_answer once: macro on AAA, value on BRK.B', 'ต้องตอบข้อค้านให้ครบข้อละครั้ง: AI Macro เรื่อง AAA, AI Value เรื่อง BRK.B'],
    ['AAA: convinced by macro, so it must weigh less than the 10% of the draft', 'AAA บอกว่าเชื่อ AI Macro แต่ไม่ได้ลดจาก 10%'],
    ['buys 12.5% but only 3% is free, sales in this answer included', 'ซื้อ 12.5% แต่มีเงินเหลือ 3% รวมที่ขายในคำตอบนี้แล้ว'],
    ['AAA: results come on 2027-01-28, before held_until. Say in "reason" why', 'AAA จะประกาศงบในรอบนี้ แต่ไม่ได้บอกว่าทำไมถึงถือข้าม'],
    ['AAA: warnings not answered: กระแสเงินสดอิสระติดลบ. Name the most serious one in "reason"', 'AAA มีคำเตือน แต่ไม่ได้บอกว่าทำไมถึงยอมรับ'],
    ['AAA: no news, though its card has headlines', 'AAA มีข่าวแต่ไม่ได้เขียนถึง'],
  ])('%s', (problem, text) => expect(problemTexts([problem])).toEqual([text]))

  it('says a sector limit once and keeps what it does not know', () => {
    const over = (symbol: string) => `${symbol}: Technology adds up to 36.0000%, limit 30.00%`
    expect(problemTexts([over('AAA'), over('BBB'), 'something new'])).toEqual(['กลุ่มเทคโนโลยีรวม 36% เกินเพดาน 30%', 'something new'])
  })
})

it('words the bars of the formula', () => {
  expect(checkText({ name: 'quality', passed: false, value: null, limit: 70 }, [])).toBe('Quality ไม่มีข้อมูล (ต้องถึง 70)')
  expect(checkText({ name: 'dividend_years', passed: true, value: 12, limit: 5 }, [])).toBe('ปันผลโตต่อเนื่อง 12 ปี (ต้องถึง 5 ปี)')
  expect(checkText({ name: 'sound_profit', passed: false, value: null, limit: null }, ['กำไรลดลง'])).toBe('งบมีป้ายเตือน: กำไรลดลง')
  expect(stepName('notes-3')).toBe('โน้ตชุดที่ 3')
})
