import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import SmartMoneyFlowGauge from './SmartMoneyFlowGauge'
import type { InsiderConvictionDTO, SmartMoneyFlagsDTO } from '../../api/types'
import { parts } from '../../test/parts'

describe('SmartMoneyFlowGauge', () => {
  const mockSmartMoney: SmartMoneyFlagsDTO = {
    insider_signal: 'neutral',
    insider_buy_count_90d: 0,
    insider_sell_count_90d: 0,
    institutional_ownership_pct: 84.2,
    insider_ownership_pct: 1.5,
    short_interest_pct: 2.1,
    short_squeeze_risk: false,
    overall_smart_money_flag: 'bullish_signal',
  }

  it('renders institutional ownership, short interest, and smart money badge', () => {
    render(<SmartMoneyFlowGauge smartMoney={mockSmartMoney} />)

    expect(screen.getByTestId('smart-money-flow-gauge')).toBeInTheDocument()
    expect(screen.getByText('84.2%')).toBeInTheDocument()
    expect(screen.getByText('2.10%')).toBeInTheDocument()
    expect(screen.getByText('🟢 Smart Money Accumulation')).toBeInTheDocument()
  })

  it('shows insider open-market selling count and value when present', () => {
    render(
      <SmartMoneyFlowGauge
        smartMoney={mockSmartMoney}
        insider={parts<InsiderConvictionDTO>({
          open_market_p_count_90d: 0,
          open_market_p_value_usd: 0,
          open_market_s_count_90d: 4,
          open_market_s_value_usd: 2500000,
        })}
      />
    )
    expect(screen.getByText(/ขาย \(Code S 90D\): 4 รายการ \(\$2\.50M\)/)).toBeInTheDocument()
  })
})
