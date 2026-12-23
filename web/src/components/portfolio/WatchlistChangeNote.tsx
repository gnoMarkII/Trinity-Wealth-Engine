import type { WatchlistChangeDTO } from '../../api/types'
import { formatThaiShortDate } from '../../lib/dateFormat'
import { RECIPES, flagInfo, reasonLabel } from '../screener/screenerLabels'

function statusText({ status, recipe, rank, reason }: WatchlistChangeDTO): string {
  const name = `สูตร${RECIPES[recipe].label}`
  switch (status) {
    case 'on_list':
      return `ยังผ่านเกณฑ์${name} (อันดับ ${rank})`
    case 'off_list':
      return `ยังไม่ผ่านเกณฑ์${name}เหมือนวันที่เพิ่ม (อันดับ ${rank})`
    case 'left_list':
      return `หลุดเกณฑ์${name} (อันดับ ${rank})`
    case 'not_ranked':
      return `ไม่เข้า${name}แล้ว${reason ? `: ${reasonLabel(reason)}` : ''}`
    case 'recipe_changed':
      return `ไม่ผ่าน${name}รุ่นใหม่ อาจเป็นเพราะสูตรเปลี่ยน${reason ? `: ${reasonLabel(reason)}` : ''}`
    case 'not_compared':
      return 'ไม่อยู่ในกลุ่มหุ้นที่นำมาคัดแล้ว'
  }
}

/** How a stock picked from the screener has changed since the day it was added. */
export default function WatchlistChangeNote({ change }: { change: WatchlistChangeDTO }) {
  return (
    <div
      className={`mt-1 w-56 text-[11px] font-normal ${change.needs_attention ? 'text-amber-900' : 'text-slate-500'}`}
      title={`เพิ่มจากอันดับ ${change.picked_rank} วันที่ ${formatThaiShortDate(change.picked_on)}`}
    >
      <div className={change.needs_attention ? 'font-semibold' : undefined}>{statusText(change)}</div>
      {change.new_warnings.length > 0 && <div>ป้ายเตือนใหม่: {change.new_warnings.map((f) => flagInfo(f).label).join(', ')}</div>}
    </div>
  )
}
