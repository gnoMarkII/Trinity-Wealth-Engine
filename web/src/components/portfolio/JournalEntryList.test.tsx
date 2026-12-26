import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import JournalEntryList from './JournalEntryList'

const note = { timestamp: '2026-01-08 12:00:00', content: '**[NOTE] PG** เพิ่มหุ้น Defensive' }
const system = { timestamp: '2026-12-17 09:01:01', content: '**[TRANSACTION VOIDED]** PG (tx_1) reversed by tx_2' }

it('shows own notes and opens what the app recorded on request', () => {
  render(<JournalEntryList entries={[system, note]} emptyText="ว่าง" />)
  expect(screen.getByText('[NOTE] PG เพิ่มหุ้น Defensive')).toBeInTheDocument()
  expect(screen.queryByText(/TRANSACTION VOIDED/)).not.toBeInTheDocument()

  fireEvent.click(screen.getByRole('button', { name: 'ดูข้อความจากระบบ (1)' }))
  expect(screen.getByText('[TRANSACTION VOIDED] PG (tx_1) reversed by tx_2')).toBeInTheDocument()
})

it('puts the newest note first', () => {
  const older = { timestamp: '2025-09-08 12:00:00', content: 'เก่า' }
  render(<JournalEntryList entries={[older, note]} emptyText="ว่าง" />)
  expect(screen.getAllByRole('listitem').map((li) => li.textContent)).toEqual([
    expect.stringContaining('Defensive'),
    expect.stringContaining('เก่า'),
  ])
})

it('says when only the app wrote something, and when nothing is there', () => {
  const { rerender } = render(<JournalEntryList entries={[system]} emptyText="ว่าง" />)
  expect(screen.getByText('ไม่มีบันทึกที่เขียนเอง มีแต่ข้อความจากระบบ')).toBeInTheDocument()
  rerender(<JournalEntryList entries={[]} emptyText="ว่าง" />)
  expect(screen.getByText('ว่าง')).toBeInTheDocument()
  expect(screen.queryByRole('button')).not.toBeInTheDocument()
})
