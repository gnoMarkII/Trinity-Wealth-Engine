import { describe, expect, it } from 'vitest'
import { isOwnNote, readableJournal } from './journalEntries'

describe('isOwnNote', () => {
  it.each([
    '**[DIME BATCH IMPORT]** Successfully imported 3 trades',
    '**[TRANSACTION VOIDED]** AAPL (tx_1) reversed by tx_2',
    '**[TRANSACTION EDITED]** AAPL (tx_1)',
    '**[TRANSACTIONS PURGED]** ลบประวัติธุรกรรมทั้งหมดของ KT-ASIAG-A (9 รายการ) ออกจากระบบ',
    '**[LEDGER REPLAY]** USD | 27 symbols | THB cost basis at historical FX',
    '**[SCB ADV- CLEANUP]** ลบคำสั่งล่วงหน้า (Advance Order) 2 รายการ',
    '**[TRADE NOTE UPDATED]** tx_1',
    '**[EDIT TRANSACTION - PG]** tx_43f635391238 (BUY 2.13386 @ 140.59 USD)',
    '**[REMOVE KT-ASIAG-A]** ลบสินทรัพย์ออกจากพอร์ตโดยตรง — [KT-ASIAG-A](../../Holdings/KT-ASIAG-A.md)',
    '**[INCOME EDITED - Dividend (AAPL)]** amount: 1 → 2 | cash 1.00 -> 2.00',
    '**[INCOME NOTE - Dividend (AAPL)]** +12.00 THB',
    '**[CASH FLOW NOTE]** DEPOSIT 290,000.00 THB',
    '**[CASH FLOW NOTE]** DEPOSIT 300.00 USD — Auto top-up for PG buy trade',
    '**[CASH FLOW NOTE]** WITHDRAW 300.00 USD — ยกเลิกรายการ 2026-10-06',
    '**[TRADE NOTE - AAPL]** BUY 10 @ 150.0000 USD',
    '**[TRADE NOTE - AAPL]** BUY 10 @ 150.0000 USD — [AAPL](../../Holdings/AAPL.md)',
    '**[TRADE NOTE - AAPL]** BUY 10 @ 150.0000 USD — AAPL',
    '**[EDIT AAPL]** units: 1 → 2\n\nReason: (no reason given)',
  ])('leaves out %s', (content) => {
    expect(isOwnNote(content)).toBe(false)
  })

  it.each([
    '**[TRADE NOTE - PG]** BUY 2.13386 @ 140.5900 USD — เพิ่มหุ้น Defensive',
    '**[TRADE NOTE - PG]** BUY 2.13386 @ 140.5900 USD — เพิ่มหุ้น Defensive — [PG](../PG.md)',
    '**[CASH FLOW NOTE]** DEPOSIT 100.00 THB — โบนัสปลายปี',
    '**[EDIT AAPL]** units: 1 → 2 — [AAPL](../AAPL.md)\n\nReason: ปรับให้ตรงกับโบรกเกอร์',
    '**[NOTE] AAPL**\nรอดูงบ',
    '**[BUY] AAPL** ซื้อที่แนวรับ',
    '**[MISTAKE]** ไล่ราคา',
    'วันนี้ไม่ทำอะไร',
  ])('keeps %s', (content) => {
    expect(isOwnNote(content)).toBe(true)
  })
})

it('shows an entry without Markdown marks', () => {
  expect(readableJournal('**[NOTE] AAPL** ดู [AAPL](../a.md) กับ [[Holdings/MSFT|MSFT]] และ [[NVDA]]')).toBe(
    '[NOTE] AAPL ดู AAPL กับ MSFT และ NVDA'
  )
})
