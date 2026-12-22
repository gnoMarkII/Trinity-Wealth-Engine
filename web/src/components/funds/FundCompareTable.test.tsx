import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { FundCompareItemDTO } from '../../api/types'
import FundCompareTable from './FundCompareTable'

function fund(symbol: string, return1y: number, extra: Partial<FundCompareItemDTO> = {}): FundCompareItemDTO {
  return {
    symbol,
    status: 'OK',
    currency: 'THB',
    is_stale: false,
    dividend_policy: 'PAYING',
    return_basis: 'TOTAL_RETURN',
    dividend_data_quality: 'COMPLETE',
    data_quality: 'FULL',
    returns: { return_1y_pct: return1y },
    risk: { risk_free_rate_pct: 2.0 },
    ...extra,
  }
}

describe('FundCompareTable', () => {
  it('highlights the best return when dividends are complete, even for paying funds', () => {
    render(<FundCompareTable funds={[fund('A', 10), fund('B', 5)]} timeframe="3Y" />)
    expect(screen.getByText('+10.00%')).toHaveClass('text-emerald-800')
    expect(screen.getAllByText('รวมปันผล')).toHaveLength(2)
  })

  it('suppresses return highlights and names the fund when its dividends are partial', () => {
    const partial = fund('B', 5, { dividend_data_quality: 'PARTIAL', caveat_message_th: 'ข้อมูลเงินปันผลอาจไม่ครบ' })
    render(<FundCompareTable funds={[fund('A', 10), partial]} timeframe="3Y" />)
    expect(screen.getByText('+10.00%')).not.toHaveClass('text-emerald-800')
    expect(screen.getByText(/ข้อมูลเงินปันผลอาจไม่ครบ/)).toBeInTheDocument()
  })
})
