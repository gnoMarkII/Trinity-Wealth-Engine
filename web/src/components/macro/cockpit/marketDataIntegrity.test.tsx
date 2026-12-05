import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { ThailandMacroSection } from './ThailandMacroSection'
import { CrossBorderSection } from './CrossBorderSection'
import { FedBotRatePair } from './FedBotRatePair'
import { YieldCurveChart } from './YieldCurveChart'
import { OfrStressBar } from './OfrStressBar'
import { CryptoLiquidityCard } from '../CryptoLiquidityCard'
import { MetalsCotCard } from '../MetalsCotCard'
import { CommodityVolCard } from '../CommodityVolCard'
import { TreasuryAuctionDemandCard } from '../TreasuryAuctionDemandCard'

describe('Macro market data integrity', () => {
  it('preserves fractional basis points in dual % + bps format from the policy rate provider', () => {
    render(
      <FedBotRatePair
        ratesData={{
          as_of_date: '2026-10-04',
          rates: [
            { country: 'US', rate_value: 3.625 },
            { country: 'TH', rate_value: 1.0 },
          ],
          spreads_vs_bot_repo: { US: 262.5 },
        }}
      />
    )
    expect(screen.getAllByText(/\+2\.625% \(\+262\.5 bps\)/).length).toBeGreaterThanOrEqual(1)
    expect(screen.queryByText(/\+263 bps/)).not.toBeInTheDocument()
  })

  it('uses refreshed Thai provider values ahead of older AI report with zero duplicate cards', () => {
    render(
      <ThailandMacroSection
        flow={{
          market: 'SET',
          as_of: '2026-10-02',
          total_value: 1,
          source: 'Settrade',
          is_stale: false,
          investors: [{ investor_type: 'foreign', buy_value: 0, sell_value: 850e6, net_value: -850e6 }],
        }}
        breadth={{
          market: 'SET',
          as_of: '2026-10-02',
          gainers: 265,
          losers: 158,
          unchanged: 228,
          source: 'Settrade',
          is_stale: false,
        }}
        valuation={{
          market: 'SET',
          as_of: '2026-10-02',
          pe_ratio: 15.64,
          source: 'Settrade',
          is_stale: false,
        }}
        gold={{
          source: 'GTA',
          unit: 'THB',
          announced_at: '2026-10-04',
          is_stale: false,
          bar: { buy: 65750, sell: 65950 },
          ornament: { buy: 64430, sell: 66750 },
        }}
        globalPolicyRates={{ as_of_date: '2026-10-04', spreads_vs_bot_repo: { US: 262.5 } }}
        aiData={
          {
            evaluated_at: '2026-10-01',
            regional_assessments: {
              Thailand: { economic_state: 'Reflation', data_gaps: [], confidence: 0.9 },
            },
            thailand_market_stance: {
              investor_flow: { foreign_net_mb: 1234 },
              market_breadth: { advance_decline_ratio: 0.5 },
              valuation: { pe_ratio: 27 },
              physical_gold: { bar_sell_thb: 50000 },
              policy_spread_bps: 275,
            },
          } as any
        }
      />
    )
    expect(screen.getByText('-850.0 ล้านบาท')).toBeInTheDocument()
    // Rendered ONCE each (zero duplicate 5-card strip!)
    expect(screen.getAllByText('1.68x')).toHaveLength(1)
    expect(screen.getAllByText('15.64x')).toHaveLength(1)
    expect(screen.getByText(/65,950/)).toBeInTheDocument()
    expect(screen.queryByText('27.00x')).not.toBeInTheDocument()
    expect(screen.queryByText(/50,000/)).not.toBeInTheDocument()
  })

  it('renders nullable Thai snapshot metrics cleanly without crashing', () => {
    render(
      <ThailandMacroSection
        flow={null}
        breadth={null}
        valuation={null}
        gold={null}
        aiData={
          {
            evaluated_at: '2026-10-01',
            thailand_market_stance: {
              investor_flow: { foreign_net_mb: null },
              market_breadth: { advance_decline_ratio: null },
              valuation: { pe_ratio: null },
              physical_gold: { bar_sell_thb: null },
            },
          } as any
        }
      />
    )
    expect(screen.getAllByText('รอข้อมูล').length).toBeGreaterThan(0)
  })

  it('distinguishes zero foreign net flow from unavailable data and renders live Thai gold equation', () => {
    const { rerender } = render(
      <CrossBorderSection
        globalPolicyRates={null}
        yieldCurve={null}
        gold={{
          source: 'GTA',
          unit: 'THB',
          announced_at: '2026-10-04',
          is_stale: false,
          bar: { buy: 42000, sell: 42100 },
          ornament: { buy: 41000, sell: 42600 },
        }}
        aiData={
          {
            dashboard_indicators: [
              { indicator_id: 'fx', label: 'USD/THB', display_value: '34.50', series_key: 'THB=X' },
              { indicator_id: 'gold', label: 'Gold Spot', display_value: '$2,650', series_key: 'GC=F' },
            ],
          } as any
        }
        flow={{
          market: 'SET',
          as_of: '2026-10-02',
          total_value: 0,
          source: 'Settrade',
          is_stale: false,
          investors: [{ investor_type: 'foreign', buy_value: 0, sell_value: 0, net_value: 0 }],
        }}
      />
    )
    expect(screen.getByText('0.0 M')).toBeInTheDocument()
    expect(screen.getByText('34.50 ฿')).toBeInTheDocument()
    expect(screen.getByText('$2,650')).toBeInTheDocument()
    expect(screen.getByText(/42,100 ฿/)).toBeInTheDocument()

    rerender(<CrossBorderSection globalPolicyRates={null} yieldCurve={null} flow={null} />)
    expect(screen.queryByText('+— M')).not.toBeInTheDocument()
    expect(screen.queryByText('0.0 M')).not.toBeInTheDocument()
  })

  it('does not display invalid fiscal registry evidence as current Thai debt', () => {
    render(
      <ThailandMacroSection
        flow={null}
        breadth={null}
        valuation={null}
        gold={null}
        aiData={
          {
            evaluated_at: '2026-10-04',
            observable_registry: {
              obs_th_debt_to_gdp_mof: { value: '66.09', is_valid: false, status: 'stale' },
              obs_th_public_debt_mof: { value: '12,595,731.58', is_valid: false, status: 'stale' },
            },
          } as any
        }
      />
    )
    expect(screen.queryByText('66.09%')).not.toBeInTheDocument()
    expect(screen.getAllByText('รอข้อมูล MOF')).toHaveLength(2)
  })

  it('shows zero ETF flow, stale status, bilingual regime label, and source date for crypto data', () => {
    render(
      <CryptoLiquidityCard
        data={{
          etf_daily_net_inflow_usd: 0,
          top_stablecoins: [],
          liquidity_regime: 'Contracting Liquidity',
          as_of_date: '2026-10-02',
          fetched_at: 0,
          source: 'DeFiLlama',
          is_stale: true,
          stale_reason: 'Benchmark unavailable',
          limitations: 'Partial coverage',
        }}
      />
    )
    expect(screen.getByText('+$0.0M')).toBeInTheDocument()
    expect(screen.getByText(/สภาพคล่องหดตัว \(Contracting Liquidity\)/)).toBeInTheDocument()
    expect(screen.getByText(/Benchmark unavailable/)).toBeInTheDocument()
    expect(screen.getByText(/ข้อมูล ณ 2026-10-02/)).toBeInTheDocument()
    expect(screen.getByText('Partial coverage')).toBeInTheDocument()
    expect(screen.queryByText(/Level 1 Proxy/i)).not.toBeInTheDocument()
  })

  it('keeps crypto failures visible on the dashboard', () => {
    render(<CryptoLiquidityCard data={null} error="Provider unavailable" />)
    expect(screen.getByRole('status')).toHaveTextContent('Provider unavailable')
  })

  it('falls back transparently to verified AI Thailand snapshot when live Settrade feeds are unavailable without fabricating counts', () => {
    render(
      <ThailandMacroSection
        flow={null}
        breadth={null}
        valuation={null}
        gold={null}
        error="มีข้อมูลตลาดไทย 3 รายการที่ไม่สามารถดึงได้"
        aiData={
          {
            evaluated_at: '2026-12-01T21:34:35',
            dashboard_indicators: [
              { indicator_id: 'obs_set_flow_foreign', label: 'SET Foreign Flow', display_value: '-192.07', observed_at: '2026-12-01' },
            ],
            thailand_market_stance: {
              investor_flow: {
                foreign_net_mb: -192.07,
                institution_net_mb: 1402.82,
                prop_net_mb: -1205.91,
                retail_net_mb: -4.84,
              },
              market_breadth: {
                advance_decline_ratio: 1.27,
                sentiment: 'bullish',
              },
              valuation: {
                pe_ratio: 13.65,
                pbv_ratio: 1.34,
                dividend_yield: 4.34,
              },
            },
          } as any
        }
      />
    )

    // Verified snapshot flow, breadth A/D ratio, and valuation are rendered cleanly
    expect(screen.getByText('-192.1 ล้านบาท')).toBeInTheDocument()
    expect(screen.getByText('+1,402.8 ล้านบาท')).toBeInTheDocument()
    expect(screen.getByText('1.27x')).toBeInTheDocument()
    expect(screen.getByText('13.65x')).toBeInTheDocument()
    expect(screen.getByText('1.34x')).toBeInTheDocument()
    expect(screen.getByText('4.34%')).toBeInTheDocument()

    // Explicit provenance notice and zero fabricated buy/sell legs or gainers/losers counts
    expect(screen.getAllByText(/อ้างอิงจากรายงานล่าสุด/).length).toBeGreaterThanOrEqual(3)
    expect(screen.queryByText(/ซื้อ: 0\.0 M/)).not.toBeInTheDocument()
    expect(screen.getByText(/ระบบไม่จำลองจำนวนหุ้นรายตัว/)).toBeInTheDocument()
  })

  it('falls back to verified AI snapshot in CrossBorderSection when live yieldCurve, flow, or GTA gold is unavailable and labels every fallback card', () => {
    render(
      <CrossBorderSection
        globalPolicyRates={null}
        yieldCurve={null}
        flow={null}
        gold={null}
        aiData={
          {
            evaluated_at: '2026-12-01T21:34:35',
            dashboard_indicators: [
              { indicator_id: 'obs_tnx', label: '10-Year Treasury Yield (^TNX)', display_value: '4.9960%', observed_at: '2026-12-01', series_key: '^TNX' },
              { indicator_id: 'obs_t10y2y', label: '10Y-2Y Yield Spread (T10Y2Y)', display_value: '0.19 % pts', observed_at: '2026-11-30', series_key: 'T10Y2Y' },
            ],
            thailand_market_stance: {
              investor_flow: { foreign_net_mb: -192.07 },
              physical_gold: { bar_sell_thb: 58550 },
            },
          } as any
        }
      />
    )

    expect(screen.getByText('5.00%')).toBeInTheDocument()
    expect(screen.getByText(/\+0\.19% \(\+19 bps\)/)).toBeInTheDocument()
    expect(screen.getByText('-192.1 M')).toBeInTheDocument()
    expect(screen.getByText(/58,550 ฿/)).toBeInTheDocument()
    // All 3 fallback boxes (US 10Y, Foreign Flow, GTA Gold) show explicit fallback badges with date
    expect(screen.getAllByText(/อ้างอิงรายงานล่าสุด \(2026-12-01\)/)).toHaveLength(3)
  })

  it('shows explicit stale/fallback banners and dates on MOF Public Debt and ThaiBMA cards when live feeds degrade', () => {
    render(
      <ThailandMacroSection
        flow={null}
        breadth={null}
        valuation={null}
        gold={null}
        thaiPublicDebt={{
          reporting_month: '2026-08-31',
          total_debt_thb: 13_191_837_860_000,
          debt_to_gdp_pct: 67.94,
          source: 'สบน. (MOF)',
          is_stale: true,
          stale_reason: 'Official PDMO report date exceeds 90-day window',
        }}
        thaiYieldCurve={null}
        aiData={
          {
            evaluated_at: '2026-12-01',
            regional_assessments: {
              Thailand: {
                economic_state: 'Stagflation',
                data_gaps: [],
                confidence: 0.9,
                thai_yield_curve: { yield_2y: 1.21, yield_10y: 1.97, spread_10y_2y_bps: 76.5 },
              },
            },
            observable_registry: {
              obs_th_gov_10y_2y_spread: { value: '76.5', observed_at: '2026-12-01', is_valid: true },
            },
          } as any
        }
      />
    )

    expect(screen.getByText(/MOF \(ข้อมูลสำรอง\/ล้าสมัย\)/)).toBeInTheDocument()
    expect(screen.getByText(/ข้อมูลสำรอง\/เกินรอบความสด ณ/)).toBeInTheDocument()
    expect(screen.getAllByText('2026-08-31').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText(/ThaiBMA \(อ้างอิงรายงาน\)/)).toBeInTheDocument()
    expect(screen.getByText(/ฟีดสด ThaiBMA ขัดข้องชั่วคราว/)).toBeInTheDocument()
  })

  it('displays explicit on-card stale/fallback banners across all remaining provider cards when is_stale is true', () => {
    render(
      <div>
        <YieldCurveChart
          data={{
            observation_date: '2026-12-01',
            yields: [
              { maturity: '2 Yr', yield_percent: 4.86 },
              { maturity: '10 Yr', yield_percent: 5.07 },
            ],
            spread_10y_2y_bps: 21,
            fetched_at: 1796280000,
            source: 'US Treasury',
            unit: '%',
            is_stale: true,
            stale_reason: 'Serving cached US Treasury CSV',
          }}
        />
        <OfrStressBar fsiValue={-1.65} asOfDate="2026-11-30" isStale />
        <MetalsCotCard
          commodity="gold"
          commodityCode="088691"
          asOfDate="2026-11-24"
          publishedAt="2026-12-03"
          openInterest={373563}
          netManagedMoney={101411}
          percentile52w={21.2}
          managedMoney={{ class_name: 'Managed Money', long_contracts: 122882, short_contracts: 21471, net_contracts: 101411 }}
          swapDealers={{ class_name: 'Swap Dealers', long_contracts: 20899, short_contracts: 194578, net_contracts: -173679 }}
          producerMerchant={{ class_name: 'Producer', long_contracts: 12801, short_contracts: 19922, net_contracts: -7121 }}
          isStale
        />
        <CommodityVolCard
          indices={[
            {
              index_symbol: 'GVZ',
              underlying_instrument: 'GLD ETF Options',
              close_date: '2026-12-01',
              implied_volatility: 28.26,
              sample_count: 252,
              regime_label: 'elevated',
              source: 'Cboe',
              as_of_date: '2026-12-01',
              fetched_at: 1796280000,
              is_stale: true,
              stale_reason: 'Cboe upstream timeout',
              limitations: [],
            },
          ]}
        />
        <TreasuryAuctionDemandCard
          demandNote={{
            security_type: 'Note',
            security_term: '10-Year',
            latest_auction_date: '2026-08-12',
            latest_bid_to_cover_ratio: 2.53,
            latest_high_yield: 4.683,
            sample_count: 8,
            source: 'US Treasury Fiscal Data',
            as_of_date: '2026-08-12',
            fetched_at: 1796280000,
            is_stale: true,
            stale_reason: 'Fiscal Data cache served',
            limitations: [],
          }}
        />
        <FedBotRatePair
          ratesData={{
            as_of_date: '2026-12-01',
            is_stale: true,
            rates: [
              { country: 'US', rate_value: 3.875 },
              { country: 'TH', rate_value: 1.0 },
            ],
            spreads_vs_bot_repo: { US: 287.5 },
          }}
        />
        <ThailandMacroSection
          flow={null}
          breadth={null}
          valuation={null}
          gold={{
            source: 'GTA',
            unit: 'THB',
            announced_at: '02/12/2569',
            is_stale: true,
            stale_reason: 'GTA endpoint offline',
            bar: { buy: 58700, sell: 58900 },
            ornament: { buy: 57600, sell: 59700 },
          }}
        />
      </div>
    )

    // Every single one of the 7 cards surfaces a role="status" stale banner
    expect(screen.getAllByRole('status').length).toBeGreaterThanOrEqual(7)
    expect(screen.getByText(/Serving cached US Treasury CSV/)).toBeInTheDocument()
    expect(screen.getByText(/OFR \(ข้อมูลสำรอง\)/)).toBeInTheDocument()
    expect(screen.getByText(/Cboe upstream timeout/)).toBeInTheDocument()
    expect(screen.getByText(/Fiscal Data cache served/)).toBeInTheDocument()
    expect(screen.getByText(/BIS \(ข้อมูลสำรอง\)/)).toBeInTheDocument()
    expect(screen.getByText(/GTA endpoint offline/)).toBeInTheDocument()
  })
})
