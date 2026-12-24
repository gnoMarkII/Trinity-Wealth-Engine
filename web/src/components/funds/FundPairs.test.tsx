import { fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import type { FundOverlapItemDTO } from '../../api/types'
import FundCorrelationMatrix, { type FundPair } from './FundCorrelationMatrix'
import FundOverlapPanel from './FundOverlapPanel'

const symbols = ['F1', 'F2', 'F3']
const correlation = (symbol_a: string, symbol_b: string, value: number | null) => ({
  symbol_a, symbol_b, correlation: value, common_weeks: 100, warning_th: value === null ? 'ข้อมูลไม่พอ' : null,
})
// The least weight of all three funds is 1%, which is not what F1 and F2 share.
const overlaps: FundOverlapItemDTO[] = [
  { name: 'NVIDIA', ticker: 'NVDA', weights_by_symbol: { F1: 8, F2: 6, F3: 1 }, overlap_weight_pct: 1 },
  { name: 'Apple', ticker: 'AAPL', weights_by_symbol: { F1: 5, F3: 4 }, overlap_weight_pct: 4 },
]

function Both() {
  const [pair, setPair] = useState<FundPair | null>(null)
  return (
    <>
      <FundCorrelationMatrix
        symbols={symbols}
        correlations={[correlation('F1', 'F2', 0.92), correlation('F1', 'F3', 0.1), correlation('F2', 'F3', null)]}
        correlationWindow="3Y"
        selected={pair}
        onSelect={setPair}
      />
      <FundOverlapPanel symbols={symbols} overlaps={overlaps} pair={pair} onClearPair={() => setPair(null)} />
    </>
  )
}

describe('fund pairs', () => {
  it('explains the pair under the pointer or the keyboard focus', () => {
    render(<Both />)
    fireEvent.mouseEnter(screen.getByRole('button', { name: /^F1 กับ F2/ }))
    expect(screen.getByText(/ขึ้นลงแทบพร้อมกัน.*100 สัปดาห์/)).toBeInTheDocument()
    fireEvent.focus(screen.getByRole('button', { name: /^F1 กับ F3/ }))
    expect(screen.getByText(/แทบไม่เกี่ยวข้องกัน/)).toBeInTheDocument()
    fireEvent.focus(screen.getByRole('button', { name: /^F2 กับ F3/ }))
    expect(screen.getByText('ข้อมูลไม่พอ')).toBeInTheDocument()
  })

  it('shows what a chosen pair both hold, with both weights and no figure of other funds', () => {
    render(<Both />)
    fireEvent.click(screen.getByRole('button', { name: /^F1 กับ F2/ }))
    const table = within(screen.getAllByRole('table')[1]!)
    expect(table.getByText('NVIDIA')).toBeInTheDocument()
    expect(table.queryByText('Apple')).not.toBeInTheDocument()
    expect(table.getAllByRole('cell').slice(1).map((c) => c.textContent)).toEqual(['8.00%', '6.00%'])
    fireEvent.click(screen.getByRole('button', { name: 'ดูทุกกองทุน' }))
    expect(screen.getByText('Apple')).toBeInTheDocument()
  })

  it('does not claim that a pair shares nothing at all', () => {
    render(<FundOverlapPanel symbols={symbols} overlaps={[overlaps[1]!]} pair={['F1', 'F2']} onClearPair={() => {}} />)
    expect(screen.getByText(/ในรายการหลักที่กองทุนเปิดเผย แต่อาจซ้ำกันในส่วนที่ไม่ได้เปิดเผย/)).toBeInTheDocument()
  })
})
