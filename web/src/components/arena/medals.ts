import type { ArenaMedalDTO, ArenaSeasonDTO } from '../../api/types'

interface Medal {
  kind: ArenaMedalDTO['kind']
  icon: string
  name: string
  rule: (season: ArenaSeasonDTO) => string
}

/** The limits are fixed when a season starts, so nobody can fit them to the result. */
export const MEDALS: Medal[] = [
  { kind: 'timely', icon: '🔄', name: 'กลับตัวทัน', rule: (s) => `การปรับพอร์ตตามเหตุการณ์ทั้งรอบรวมกันช่วยอย่างน้อย ${s.medal_answer_pts} จุด` },
  {
    kind: 'steady', icon: '🧊', name: 'มือนิ่ง',
    rule: (s) => `หุ้นที่ถือต่อหลังเหตุการณ์ชนะ SPY เฉลี่ยอย่างน้อย ${s.medal_hold_pts} จุดใน ${s.reveal_after} วันทำการ ถ้าเป็นเหตุการณ์ทั้งตลาด ดูว่า SPY ขึ้นเท่านั้นหรือไม่`,
  },
  { kind: 'stubborn', icon: '🪨', name: 'ดื้อถูกเรื่อง', rule: (s) => `ถือหุ้นที่รายอื่นค้านตอนถก แล้วหุ้นเหล่านั้นชนะ SPY เฉลี่ยอย่างน้อย ${s.medal_month_pts} จุดทั้งรอบ` },
  { kind: 'monkey', icon: '🙈', name: 'เสียท่าลิง', rule: () => 'ผลตอบแทนรอบนั้นแพ้ลิงปาเป้า' },
]
