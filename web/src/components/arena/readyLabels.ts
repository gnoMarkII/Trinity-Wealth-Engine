import type { ArenaReadyItemDTO } from '../../api/types'
import { longDay } from '../../lib/yearlyReport'
import { valueName } from './citeLabels'

export const PARTS: Record<ArenaReadyItemDTO['what'], string> = {
  list: 'รายชื่อหุ้นจาก Screener',
  books: 'ผลของรอบก่อน',
  economy: 'รายงานเศรษฐกิจ',
  numbers: 'ตัวเลขเศรษฐกิจ',
  sectors: 'กลุ่มหุ้น',
  calendar: 'ปฏิทินเศรษฐกิจ',
  stocks: 'ข้อมูลหุ้นรายตัว',
}

export const STATES: Record<ArenaReadyItemDTO['state'], string> = { ready: 'พร้อม', old: 'เก่า', partial: 'ขาดบางส่วน', missing: 'ไม่มี' }

/** What was found of one part, such as "46 จาก 48 · ไม่มี ABC, XYZ". */
export function foundText(item: ArenaReadyItemDTO): string {
  if (item.what === 'books') return item.state === 'ready' ? 'ปิดบัญชีครบ' : 'ปิดบัญชีไม่ครบ พอร์ตที่ถืออาจไม่ใช่ล่าสุด'
  const parts = []
  if (item.of != null) parts.push(`${item.have} จาก ${item.of}`)
  else if (item.have != null) parts.push(`${item.have.toLocaleString('en-US')} ${item.what === 'calendar' ? 'รายการ' : 'ตัว'}`)
  if (item.on) parts.push(longDay(item.on))
  if (item.names.length > 0) parts.push(`ไม่มี ${item.names.map((n) => (item.what === 'numbers' ? valueName(n) : n)).join(', ')}`)
  if (item.thin.length > 0) parts.push(`ข้อมูลบาง ${item.thin.join(', ')}`)
  return parts.join(' · ')
}
