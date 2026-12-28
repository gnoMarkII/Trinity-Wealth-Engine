import type { ArenaCiteDTO, ArenaTalkDTO, ArenaTalkerDTO } from '../../api/types'
import { lookOf } from './arenaLabels'

export interface DebateLine {
  speaker: string
  /** What is being talked about; null when a speaker closes with the final decision */
  symbol: string | null
  stance: 'for' | 'against' | null
  text: string
  cites: ArenaCiteDTO[]
}

const STATUS = {
  undebated: 'วงถกไม่ครบ ใช้ร่างเดิมเป็นพอร์ตจริง',
  kept: 'ส่งพอร์ตไม่ได้ในรอบนี้ ถือพอร์ตเดิมต่อ',
}

const pct = (value: number) => `${value.toLocaleString('en-US', { maximumFractionDigits: 1 })}%`

function closing({ status, moves, because, tease }: ArenaTalkerDTO): string {
  const decision =
    status !== 'debated' ? STATUS[status]
    : moves.length === 0 ? 'ฟังแล้ว ยืนตามร่างเดิม'
    : `ปรับพอร์ตหลังถก: ${moves.map((m) => `${m.symbol} ${pct(m.from_pct)} → ${pct(m.to_pct)}`).join(', ')}`
  const reasons = because.map((b) => `${b.symbol} เปลี่ยนเพราะ ${lookOf(b.contestant).short}: ${b.why}`)
  return [decision, ...reasons, tease && `“${tease}”`].filter(Boolean).join('\n')
}

/** Stock by stock, everybody in turn, and then what each of them decided. */
export function debateLines({ stocks, players }: ArenaTalkDTO): DebateLine[] {
  return [
    ...stocks.flatMap(({ symbol }) =>
      players.flatMap((p) =>
        p.comments.filter((c) => c.symbol === symbol).map((c) => ({ speaker: p.id, symbol, stance: c.stance, text: c.text, cites: c.cites })),
      ),
    ),
    ...players.map((p) => ({ speaker: p.id, symbol: null, stance: null, text: closing(p), cites: [] })),
  ]
}
