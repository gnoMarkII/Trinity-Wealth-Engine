import type * as THREE from 'three'
import type { OHLCVCandleDTO } from '../../api/types'

export type StagePick =
  | { kind: 'avatar'; speakerId: string }
  | { kind: 'desk'; speakerId: string }
  | { kind: 'candle'; index: number }
  | { kind: 'holo' }

/** Invisible hit volumes carry one of these in `userData` */
export interface PickUserData {
  speakerId?: string
  workstationSpeakerId?: string
  candleIndex?: number
  holoFocus?: boolean
}

export function pickKey(pick: StagePick | null): string {
  if (!pick) return ''
  if (pick.kind === 'candle') return `candle:${pick.index}`
  if (pick.kind === 'holo') return 'holo'
  return `${pick.kind}:${pick.speakerId}`
}

/**
 * Chooses what the pointer means from hits sorted near -> far.
 * The hologram is see-through, so a candle or a guru behind it wins over its large hit volume.
 */
export function resolvePick(
  hits: ReadonlyArray<Pick<THREE.Intersection, 'object'>>,
): StagePick | null {
  let holo: StagePick | null = null
  for (const { object } of hits) {
    const ud = object.userData as PickUserData
    if (ud.candleIndex !== undefined) return { kind: 'candle', index: ud.candleIndex }
    if (ud.speakerId) return { kind: 'avatar', speakerId: ud.speakerId }
    if (ud.workstationSpeakerId) return { kind: 'desk', speakerId: ud.workstationSpeakerId }
    if (ud.holoFocus) holo = { kind: 'holo' }
  }
  return holo
}

/**
 * Daily bars are stamped at local midnight of their exchange. Shifting by half a day before
 * reading the UTC date gives the right trading day for US, Thai and other Asian markets alike.
 */
export function formatBarDate(timestampMs: number): string {
  return new Intl.DateTimeFormat('th-TH', {
    timeZone: 'UTC',
    day: 'numeric',
    month: 'short',
    year: '2-digit',
  }).format(new Date(timestampMs + 12 * 3_600_000))
}

export function describeBar(
  bar: OHLCVCandleDTO,
  ticker?: string | null,
  currency?: string | null,
): { title: string; lines: string[] } {
  const n = (v: number) =>
    v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
  return {
    title: [ticker?.toUpperCase(), formatBarDate(bar.timestamp)].filter(Boolean).join(' · '),
    lines: [
      `เปิด ${n(bar.open)}  ปิด ${n(bar.close)}`,
      `สูง ${n(bar.high)}  ต่ำ ${n(bar.low)}`,
      `ราคาปรับปันผลแล้ว${currency ? ` (${currency})` : ''}`,
    ],
  }
}
