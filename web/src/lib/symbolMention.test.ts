import { describe, expect, it } from 'vitest'
import { mentionsSymbol } from './symbolMention'

describe('mentionsSymbol', () => {
  it('does not find a short ticker inside another word', () => {
    expect(mentionsSymbol('**[SCB ADV- CLEANUP]** ลบคำสั่ง', 'V')).toBe(false)
    expect(mentionsSymbol('[TRANSACTION VOIDED] GOLD-99.99', 'V')).toBe(false)
    expect(mentionsSymbol('[REMOVE KT-ASIAG-A]', 'A')).toBe(false)
    expect(mentionsSymbol('BRK.B', 'B')).toBe(false)
  })

  it('finds the ticker however the journal writes it', () => {
    expect(mentionsSymbol('**[NOTE] V**\nถือต่อ', 'V')).toBe(true)
    expect(mentionsSymbol('[BUY V] | qty +1', 'V')).toBe(true)
    expect(mentionsSymbol('[V](../Holdings/V.md)', 'V')).toBe(true)
    expect(mentionsSymbol('ซื้อVเพิ่ม', 'V')).toBe(true)
    expect(mentionsSymbol('ขาย V.', 'V')).toBe(true)
  })

  it('handles tickers with punctuation', () => {
    for (const s of ['SCBGVALUE(E)', 'SCBS&P500E', 'GOLD-99.99', 'BRK.B']) expect(mentionsSymbol(`[BUY ${s}] ok`, s)).toBe(true)
  })
})
