import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { TransactionItemDTO } from '../../api/types'
import AssetTransactionsTable from './AssetTransactionsTable'

const trades = Array.from({ length: 60 }, (_, i) => ({
  transaction_id: `t${i}`, timestamp: '2026-03-05 12:00:00', symbol: `SYM${i}`, action: 'BUY', units: 1, price: 10,
  currency: 'THB', cost_thb: 10, notes: '',
})) as unknown as TransactionItemDTO[]

const show = (phone: boolean) => {
  vi.stubGlobal('matchMedia', () => ({ matches: phone, addEventListener() {}, removeEventListener() {} }))
  render(<AssetTransactionsTable portfolioId="default" transactions={trades} summary={null} loading={false} active onRefresh={async () => {}} />)
}

afterEach(() => vi.unstubAllGlobals())

describe('AssetTransactionsTable', () => {
  it('starts with ten trades on a phone and keeps the number chosen there', () => {
    show(true)
    expect(screen.getByText(/See 1-\s*10 from 60/)).toBeInTheDocument()
    fireEvent.change(screen.getByDisplayValue('10'), { target: { value: '25' } })
    expect(screen.getByText(/See 1-\s*25 from 60/)).toBeInTheDocument()
  })

  it('starts with fifty on a big screen, with the day written as elsewhere on the page', () => {
    show(false)
    expect(screen.getByText(/See 1-\s*50 from 60/)).toBeInTheDocument()
    expect(screen.getAllByText('5 มี.ค. 2026')).toHaveLength(50)
  })
})
