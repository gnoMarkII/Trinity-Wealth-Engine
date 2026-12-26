/** Messages the app writes by itself. Anything not listed here counts as the user's own note. */
const SYSTEM_TAG =
  /^\*\*\[(DIME BATCH IMPORT|TRANSACTIONS? (VOIDED|EDITED|PURGED)|LEDGER REPLAY|SCB ADV- CLEANUP|TRADE NOTE UPDATED|EDIT TRANSACTION - |REMOVE |INCOME (EDITED|DELETED) - )/

/** Written by the app too, but these can carry words the user typed in a form. */
const RECORD_TAG = /^\*\*\[(TRADE NOTE - |CASH FLOW NOTE|INCOME NOTE - )/
const EDIT_TAG = /^\*\*\[EDIT /

const AUTOMATIC_NOTE = /^(Auto top-up for .+ buy trade|ยกเลิกรายการ \d{4}-\d{2}-\d{2})$/

/** Text without Markdown marks: links become their label, bold marks go. */
export function readableJournal(content: string): string {
  return content
    .replace(/\[\[(?:[^\]|]*\|)?([^\]|]+)\]\]/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\*\*/g, '')
    .trim()
}

/** Whether an entry holds something the user wrote, not only what the app recorded. */
export function isOwnNote(content: string): boolean {
  const text = content.trim()
  if (SYSTEM_TAG.test(text)) return false
  if (EDIT_TAG.test(text)) {
    const reason = text.match(/\n\s*Reason:\s*([\s\S]*)$/)?.[1]?.trim()
    return Boolean(reason) && reason !== '(no reason given)'
  }
  if (RECORD_TAG.test(text)) {
    const symbol = text.match(/^\*\*\[TRADE NOTE - ([^\]]+)\]/)?.[1]
    // The first part is the record itself; the app may add a link to the asset at the end.
    return text
      .split(' — ')
      .slice(1)
      .map(readableJournal)
      .some((part) => part !== '' && part !== symbol && !AUTOMATIC_NOTE.test(part))
  }
  return true
}
