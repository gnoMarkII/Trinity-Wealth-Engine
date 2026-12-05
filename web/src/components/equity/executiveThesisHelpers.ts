export function getStanceBadgeStyle(stance: string = 'UNKNOWN') {
  switch (stance.toUpperCase()) {
    case 'BREAKOUT_BUY':
      return {
        bg: 'bg-emerald-500/10 text-emerald-700 border-emerald-300/80',
        dot: 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.6)]',
        label: 'BREAKOUT BUY (คำสั่งซื้อ Breakout)',
      }
    case 'ACCUMULATE_NOW':
    case 'BUY':
      return {
        bg: 'bg-emerald-500/10 text-emerald-700 border-emerald-300/80',
        dot: 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.6)]',
        label: 'ACCUMULATE NOW (คำสั่งซื้อในโซน)',
      }
    case 'ACCUMULATE_ON_DIP':
      return {
        bg: 'bg-sky-500/10 text-sky-700 border-sky-300/80',
        dot: 'bg-sky-500 shadow-[0_0_8px_rgba(14,165,233,0.6)]',
        label: 'ACCUMULATE ON DIP (แผนตั้งรับ — ยังไม่ใช่คำสั่งซื้อ)',
      }
    case 'TRIM':
      return {
        bg: 'bg-amber-500/10 text-amber-700 border-amber-300/80',
        dot: 'bg-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.6)]',
        label: 'TRIM (ลดพอร์ต)',
      }
    case 'AVOID':
    case 'SELL':
    case 'REDUCE':
      return {
        bg: 'bg-rose-500/10 text-rose-700 border-rose-300/80',
        dot: 'bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.6)]',
        label: stance === 'REDUCE' ? 'REDUCE (ลดสัดส่วน)' : 'AVOID (ชะลอการลงทุน)',
      }
    case 'HOLD':
    case 'HOLD_WAIT':
      return {
        bg: 'bg-sky-500/10 text-sky-700 border-sky-300/80',
        dot: 'bg-sky-500 shadow-[0_0_8px_rgba(14,165,233,0.6)]',
        label: 'HOLD / WAIT (ถือรอจังหวะ)',
      }
    default:
      return {
        bg: 'bg-slate-500/10 text-slate-700 border-slate-300',
        dot: 'bg-slate-400',
        label: stance || 'NEUTRAL',
      }
  }
}
