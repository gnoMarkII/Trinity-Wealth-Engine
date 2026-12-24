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
