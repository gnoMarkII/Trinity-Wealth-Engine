import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import type { ReverseDCFResultDTO } from '../../../api/types'
import { parts } from '../../../test/parts'
import { BankValuePanel } from './BankValuePanel'

const basis = {
  country: 'สมมติ',
  country_risk_premium_pct: 3,
  risk_free_rate_pct: 4,
  equity_risk_premium_pct: 5,
  beta: 1.2,
  cost_of_equity_pct: 13,
  book_value_per_share: 12.5,
  reported_roe_pct: 14,
  used_roe_pct: 11.5,
  average_roe_pct: 9,
  value_low: 10,
  value_high: 12.05,
  value_on_average_roe: 8,
  values_disagree: true,
}
const show = (changed: object, value: number | null = 11) =>
  render(
    <BankValuePanel
      currency="$"
      reverseDcf={parts<ReverseDCFResultDTO>({ alternative_intrinsic_value: value, bank_value_basis: { ...basis, ...changed } })}
    />,
  )

describe('BankValuePanel', () => {
  it('shows the range, the cost of equity and the country', () => {
    show({})
    expect(screen.getByText('$10.00 – $12.05')).toBeInTheDocument()
    expect(screen.getByText('$8.00')).toBeInTheDocument()
    expect(screen.getByText('13.0%')).toBeInTheDocument()
    expect(screen.getByText('พันธบัตรรัฐบาล 10 ปี 4.00% + beta 1.20 × 5.00% + ความเสี่ยงประเทศ')).toBeInTheDocument()
    expect(screen.getByText('ความเสี่ยงประเทศ (สมมติ)')).toBeInTheDocument()
    expect(screen.getByText(/ตามงบ 14.0% หลังตัดเงินเฟ้อ/)).toBeInTheDocument()
    expect(screen.getByText(/ให้มูลค่าคนละฝั่งของราคา/)).toBeInTheDocument()
  })

  it('says nothing about inflation or two sides when neither matters', () => {
    show({ used_roe_pct: 14, values_disagree: false })
    expect(screen.queryByText(/หลังตัดเงินเฟ้อ/)).not.toBeInTheDocument()
    expect(screen.queryByText(/คนละฝั่งของราคา/)).not.toBeInTheDocument()
  })

  it('leaves out the country when it adds no risk', () => {
    show({ country_risk_premium_pct: 0 })
    expect(screen.getByText('พันธบัตรรัฐบาล 10 ปี 4.00% + beta 1.20 × 5.00%')).toBeInTheDocument()
    expect(screen.queryByText(/ความเสี่ยงประเทศ/)).not.toBeInTheDocument()
  })

  it('keeps the cost of equity of a bank without a value', () => {
    show({ value_low: null, value_high: null, value_on_average_roe: null, values_disagree: false }, null)
    expect(screen.getByText('13.0%')).toBeInTheDocument()
    expect(screen.queryByText('ช่วงมูลค่า')).not.toBeInTheDocument()
    expect(screen.queryByText('ทุนต่อหุ้น')).not.toBeInTheDocument()
  })

  it('is not there for other companies', () => {
    const { container } = render(<BankValuePanel currency="$" reverseDcf={parts<ReverseDCFResultDTO>({})} />)
    expect(container).toBeEmptyDOMElement()
    expect(show({ cost_of_equity_pct: null }).container).toBeEmptyDOMElement()
  })
})
