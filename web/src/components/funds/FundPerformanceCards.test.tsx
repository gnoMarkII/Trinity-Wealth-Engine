import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { FundPerformanceDTO } from '../../api/types'
import FundPerformanceCards from './FundPerformanceCards'

const basePerf: FundPerformanceDTO = {
  symbol: 'PVD_US_EQ',
  name_th: 'กองทุนเปิดหุ้นสหรัฐ (จ่ายเงินปันผล)',
  resolved_proxy_symbol: 'K-USXNDQ-A(A)',
  resolution_source: 'PLAN_OVERRIDE',
  latest_nav: 15.1234,
  latest_nav_date: '2026-12-18',
  daily_percent_change: 1.25,
  currency: 'THB',
  currency_source: 'DEFAULT',
  timeframe: '3Y',
  effective_start_date: '2024-01-02',
  effective_end_date: '2026-12-18',
  observations: 720,
  data_quality: 'FULL',
  is_stale: true,
  fetched_at: '2026-12-10T00:00:00Z',
  return_basis: 'NAV_PRICE_ONLY',
  dividend_data_quality: 'UNAVAILABLE',
  dividend_policy: 'PAYING',
  caveat_message_th: 'กองทุนนี้มีนโยบายจ่ายเงินปันผล ผลตอบแทนที่แสดงคำนวณจากส่วนต่าง NAV เท่านั้น (ไม่รวมเงินปันผล)',
  is_held_in_portfolio: true,
  portfolio_weight_pct: 12.5,
  returns: {
    return_1m_pct: 2.1,
    return_3m_pct: 5.4,
    return_6m_pct: 8.8,
    return_ytd_pct: 14.2,
    return_1y_pct: 16.5,
    cagr_3y_pct: 11.3,
    cagr_5y_pct: null,
    since_inception_cagr_pct: 10.1,
  },
  risk: {
    annualized_vol_pct: 18.4,
    max_drawdown_pct: -22.5,
    max_drawdown_peak_date: '2024-07-10',
    max_drawdown_trough_date: '2024-08-05',
    recovery_days: 90,
    sharpe_proxy: 0.51,
    risk_free_rate_pct: 2.0,
  },
  nav_series: [],
}

describe('FundPerformanceCards', () => {
  it('renders returns, timeframe-labeled risk metrics, proxy, stale, and dividend warning', () => {
    render(<FundPerformanceCards data={basePerf} />)

    expect(screen.getByText('15.1234')).toBeInTheDocument()
    expect(screen.getByText('+1.25%')).toBeInTheDocument()
    expect(screen.getByText('+16.50%')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument() // cagr_5y_pct null
    expect(screen.getByText('Annualized Vol (3Y)')).toBeInTheDocument()
    expect(screen.getByText('Max Drawdown (3Y)')).toBeInTheDocument()
    expect(screen.getByText('Sharpe Proxy (3Y)')).toBeInTheDocument()
    expect(screen.getByText(/Proxy: K-USXNDQ-A\(A\)/)).toBeInTheDocument()
    expect(screen.getByText(/ข้อมูล cache เก่า/)).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('นโยบายจ่ายเงินปันผล')
    expect(screen.getByText(/ถืออยู่ในพอร์ต 12.50%/)).toBeInTheDocument()
  })

  it('shows LIMITED coverage badge and hides Sharpe note for short timeframe', () => {
    render(
      <FundPerformanceCards
        data={{
          ...basePerf,
          timeframe: 'YTD',
          data_quality: 'LIMITED',
          dividend_policy: 'NON_PAYING',
          caveat_message_th: null,
          is_stale: false,
          risk: { ...(basePerf.risk ?? {}), risk_free_rate_pct: 2.0, sharpe_proxy: null },
        }}
        compact
      />,
    )

    expect(screen.getByText(/ข้อมูลตั้งแต่ 2024-01-02/)).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByText('ใช้เฉพาะช่วง ≥ 1Y')).toBeInTheDocument()
  })

  it('labels total returns and shows a complete-dividend caveat as a note, not an alert', () => {
    render(
      <FundPerformanceCards
        data={{
          ...basePerf,
          return_basis: 'TOTAL_RETURN',
          dividend_data_quality: 'COMPLETE',
          caveat_message_th: 'ผลตอบแทนรวมเงินปันผลแล้ว',
        }}
      />,
    )
    expect(screen.getByText('รวมเงินปันผล (Total Return)')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    expect(screen.getByRole('note')).toHaveTextContent('ผลตอบแทนรวมเงินปันผลแล้ว')
  })
})
