import type { ActualHoldingDTO } from '../../api/types'
import { thaiDayMonth } from '../../lib/dateFormat'
import { isCoop } from '../../lib/coop'
import { isPvdHolding } from '../../lib/pvdPresentation'

/** Which day the prices are from, funds apart from the rest; the oldest one of each group, as it limits the total. */
export function priceDateLabel(holdings: readonly ActualHoldingDTO[]): string | null {
  const priced = holdings.filter((h) => h.asset_type !== 'Cash' && !isPvdHolding(h) && !isCoop(h.asset_type) && h.market_value_thb > 0)
  const oldest = (group: ActualHoldingDTO[]) => group.map((h) => h.price_as_of).filter((d): d is string => !!d).sort()[0]
  const funds = priced.filter((h) => h.asset_type === 'Fund')
  const others = priced.filter((h) => h.asset_type !== 'Fund')
  const othersName = [others.some((h) => h.asset_type !== 'Gold') && 'หุ้น', others.some((h) => h.asset_type === 'Gold') && 'ทอง']
    .filter(Boolean)
    .join('/')
  const parts = ([[othersName, oldest(others)], ['กองทุน', oldest(funds)]] as const)
    .filter(([, day]) => day)
    .map(([name, day]) => `${name} ${thaiDayMonth(day!)}`.replaceAll(' ', '\u00a0'))
  return parts.length > 0 ? `ราคา (เวลาไทย) ${parts.join(' · ')}` : null
}

/**
 * ตรวจสอบว่าผลการอัปเดตราคาของสินทรัพย์/FX สำเร็จหรือไม่
 * สำเร็จ: มีราคาตัวเลข (เช่น "146.92 USD", "32.9100 (live)"), "ok", "updated", "cached"
 * ล้มเหลว: มีคำว่า "fail", "error", "timeout", "no_data"
 */
export function isPriceRefreshSuccess(status: string | undefined | null): boolean {
  if (!status) return false
  const lower = status.toLowerCase()
  if (lower.trimStart().startsWith('statement nav')) return false
  if (lower.includes('(kept')) return false // an unlikely new rate was held back
  if (
    lower.includes('fail') ||
    lower.includes('error') ||
    lower.includes('timeout') ||
    lower.includes('no_data')
  ) {
    return false
  }
  return (
    lower.includes('ok') ||
    lower.includes('updated') ||
    lower.includes('cached') ||
    lower.includes('live') ||
    lower.includes('fallback') ||
    /\d+(\.\d+)?/.test(status)
  )
}
