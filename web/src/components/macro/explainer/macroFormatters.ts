/**
 * Plain-Thai human-readable formatters for Macro technical units (bps, sigma, A/D, cadence).
 * Used across Macro Cockpit cards so beginners see both familiar % / plain meaning and pro units.
 */

export function formatSpreadDual(bps: number | null | undefined): string {
  if (bps === null || bps === undefined || !Number.isFinite(bps)) {
    return '—'
  }
  const sign = bps > 0 ? '+' : bps < 0 ? '−' : ''
  const absBps = Math.abs(bps)
  const pct = Number.isInteger(absBps) ? (absBps / 100).toFixed(2) : (absBps / 100).toFixed(3)
  const bpsStr = Number.isInteger(absBps) ? absBps.toString() : absBps.toFixed(1)
  return `${sign}${pct}% (${sign}${bpsStr} bps)`
}

export function formatSigmaPlain(val: number | null | undefined): {
  valueText: string
  plainLabel: string
  isElevated: boolean
} {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return { valueText: '—', plainLabel: 'รอข้อมูล', isElevated: false }
  }
  const isElevated = val > 0
  const prefix = val > 0 ? '+' : ''
  return {
    valueText: `${prefix}${val.toFixed(2)} σ`,
    plainLabel: isElevated ? 'ตึงตัวกว่าค่าเฉลี่ย' : 'ผ่อนคลายกว่าค่าเฉลี่ย',
    isElevated,
  }
}

export function formatBreadthPlain(
  gainers: number,
  losers: number
): {
  ratioText: string
  plainLabel: string
  status: 'positive' | 'danger' | 'neutral'
} {
  if (losers <= 0) {
    if (gainers > 0) {
      return { ratioText: '—', plainLabel: 'หุ้นขึ้นนำเกือบทั้งตลาด', status: 'positive' }
    }
    return { ratioText: '—', plainLabel: 'รอข้อมูล', status: 'neutral' }
  }
  const ratio = gainers / losers
  const ratioText = `${ratio.toFixed(2)}x`
  if (ratio >= 1.2) {
    return {
      ratioText,
      plainLabel: 'หุ้นขึ้นมากกว่าหุ้นลง (บรรยากาศตลาดแข็งแรง)',
      status: 'positive',
    }
  }
  if (ratio <= 0.8) {
    return {
      ratioText,
      plainLabel: 'หุ้นลงมากกว่าหุ้นขึ้น (แรงขายกระจายวงกว้าง)',
      status: 'danger',
    }
  }
  return {
    ratioText,
    plainLabel: 'หุ้นขึ้นและลงใกล้เคียงกัน (ตลาดแกว่งออกข้าง)',
    status: 'neutral',
  }
}

export function formatCadenceLabel(frequency?: string | null): string {
  const lower = (frequency || '').toLowerCase()
  if (lower.includes('quarter')) return 'รายไตรมาส'
  if (lower.includes('month')) return 'รายเดือน'
  if (lower.includes('week')) return 'รายสัปดาห์'
  if (lower.includes('event')) return 'ตามรอบประชุม'
  if (lower.includes('daily') || lower.includes('day')) return 'รายวัน'
  return frequency || 'ล่าสุด'
}
