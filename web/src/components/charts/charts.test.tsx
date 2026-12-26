import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { RadialGauge } from './RadialGauge'
import { OptionsOiStrikeLadder } from './OptionsOiStrikeLadder'
import { PolicyRateComparisonBar } from './PolicyRateComparisonBar'
import { TreemapChart } from './TreemapChart'
import { StackedAreaChart } from './StackedAreaChart'
import { BubbleChart } from './BubbleChart'
import { OptionsVolSmile } from './OptionsVolSmile'
import { NasdaqConsensusCard } from '../equity/NasdaqConsensusCard'
import { MetalsCotCard } from '../macro/MetalsCotCard'

describe('Terminal V2 Phase 3 Institutional Charts', () => {
  it('RadialGauge renders stress index, categories, and T-2 lag note', () => {
    render(
      <RadialGauge
        title="US Financial Stress Index"
        subtitle="Office of Financial Research (OFR)"
        value={-0.25}
        min={-3.0}
        max={3.0}
        unit="σ"
        asOfDate="2026-09-24"
        dataLagNote="T-2 Business Days Lag"
        subItems={[
          { label: 'Credit', value: -0.09 },
          { label: 'Equity valuation', value: -0.05 },
          { label: 'Safe assets', value: -0.04 },
          { label: 'Funding', value: -0.04 },
          { label: 'Volatility', value: -0.03 },
        ]}
      />
    )

    expect(screen.getByText('US Financial Stress Index')).toBeInTheDocument()
    expect(screen.getByText('2026-09-24')).toBeInTheDocument()
    expect(screen.getByText('T-2 Business Days Lag')).toBeInTheDocument()
    expect(screen.getByText('-0.25')).toBeInTheDocument()
    expect(screen.getByText('Credit')).toBeInTheDocument()
    expect(screen.getByText('Equity valuation')).toBeInTheDocument()
  })

  it('OptionsOiStrikeLadder renders call/put open interest and invariant note', () => {
    const strikes = [
      { strike: 120, callOi: 5000, putOi: 2000 },
      { strike: 125, callOi: 15000, putOi: 8000 },
      { strike: 130, callOi: 12000, putOi: 18000 },
    ]

    render(
      <OptionsOiStrikeLadder
        symbol="NVDA"
        strikes={strikes}
        currentPrice={124.5}
        maxPainStrike={125.0}
        expirationDate="2026-10-16"
      />
    )

    expect(screen.getByText(/NVDA Options Open Interest by Strike/i)).toBeInTheDocument()
    expect(screen.getByText('Exp: 2026-10-16')).toBeInTheDocument()
    expect(screen.getByText('0.88')).toBeInTheDocument()
    expect(screen.getByText(/Max Pain is calculated from cumulative open interest/i)).toBeInTheDocument()
    expect(screen.getAllByText('$125.0').length).toBeGreaterThanOrEqual(1)
  })

  it('PolicyRateComparisonBar renders 12 countries with spreads vs BOT', () => {
    const rates = [
      { country: 'TH', rateValue: 2.5, rateType: '1-Day Bilateral Repo', effectiveDate: '2026-09-18' },
      { country: 'US', rateValue: 5.0, rateType: 'Federal Funds Target', effectiveDate: '2026-09-18' },
      { country: 'XM', rateValue: 3.5, rateType: 'Deposit Facility Rate', effectiveDate: '2026-09-18' },
    ]
    const spreads = { US: 250, XM: 100, TH: 0 }

    render(
      <PolicyRateComparisonBar
        rates={rates}
        spreadsVsBotRepo={spreads}
        botRepoRate={2.5}
      />
    )

    expect(screen.getByText('Global Central Bank Policy Rates')).toBeInTheDocument()
    expect(screen.getByText('2.50% (1D Repo)')).toBeInTheDocument()
    expect(screen.getByText('+250 bps vs BOT')).toBeInTheDocument()
    expect(screen.getByText('Federal Funds Target')).toBeInTheDocument()
  })

  it('MetalsCotCard separates Tuesday as-of-date from Friday published date', () => {
    render(
      <MetalsCotCard
        commodity="gold"
        commodityCode="088691"
        asOfDate="2026-09-22"
        publishedAt="2026-09-25"
        openInterest={480000}
        netManagedMoney={202800}
        percentile52w={85.5}
        managedMoney={{
          class_name: 'Managed Money',
          long_contracts: 245100,
          short_contracts: 42300,
          net_contracts: 202800,
          change_long: 5200,
          change_short: -1800,
        }}
        swapDealers={{
          class_name: 'Swap Dealers',
          long_contracts: 120000,
          short_contracts: 145000,
          net_contracts: -25000,
        }}
        producerMerchant={{
          class_name: 'Producer/Merchant',
          long_contracts: 78500,
          short_contracts: 298000,
          net_contracts: -219500,
        }}
      />
    )

    expect(screen.getByText(/Futures Positioning \(CFTC COT\)/i)).toBeInTheDocument()
    expect(screen.getByText('As of: 2026-09-22 (Tue)')).toBeInTheDocument()
    expect(screen.getByText('Pub: 2026-09-25 (Fri)')).toBeInTheDocument()
    expect(screen.getAllByText('+202,800').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('85.5%')).toBeInTheDocument()
  })

  it('NasdaqConsensusCard handles full coverage and graceful no_coverage', () => {
    const { rerender } = render(
      <NasdaqConsensusCard
        symbol="NVDA"
        coverageStatus="full"
        hasEarningsSurprise={true}
        hasAnalystRatings={true}
        upcomingEarnings={{
          earnings_date: '2026-11-18',
          date_status: 'confirmed',
          fiscal_quarter: 'Q3',
        }}
        ratings={{
          consensus: 'Strong Buy',
          analyst_count: 42,
          target_price_mean: 155.0,
          broker_names: ['Goldman Sachs', 'Morgan Stanley'],
        }}
        surpriseHistory={[
          {
            fiscal_quarter_end: 'Jul 2026',
            date_reported: '2026-08-26',
            eps: 0.68,
            consensus_eps: 0.64,
            surprise_pct: 6.25,
          },
        ]}
      />
    )

    expect(screen.getByText(/NVDA Sell-Side Consensus & Earnings/i)).toBeInTheDocument()
    expect(screen.getByText('CONFIRMED')).toBeInTheDocument()
    expect(screen.getByText('2026-11-18')).toBeInTheDocument()
    expect(screen.getByText('Strong Buy')).toBeInTheDocument()
    expect(screen.getByText('$155.00')).toBeInTheDocument()
    expect(screen.getByText('+6.3%')).toBeInTheDocument()

    // Test graceful no_coverage fallback
    rerender(
      <NasdaqConsensusCard
        symbol="MICROCAP"
        coverageStatus="no_coverage"
        hasEarningsSurprise={false}
        hasAnalystRatings={false}
      />
    )

    expect(screen.getByText('No Coverage')).toBeInTheDocument()
    expect(screen.getByText(/No sell-side analyst ratings/i)).toBeInTheDocument()
  })

  // ==========================================================================
  // Terminal V2 Phase 4 Chart Primitives Tests
  // ==========================================================================

  it('TreemapChart fills its room with a tile for each item, as large as its share', () => {
    const values = [400, 250, 150, 90, 60, 30, 20]
    render(<TreemapChart items={values.toReversed().map((value) => ({ id: `A${value}`, value, group: 'Stock', gain: null }))} />)

    const tiles = within(screen.getByRole('list', { name: 'สัดส่วนของแต่ละตัว' })).getAllByRole('listitem')
    const boxes = tiles.map(({ style }) => {
      const [left, top, width, height] = [style.left, style.top, style.width, style.height].map(parseFloat) as [number, number, number, number]
      return { left, top, right: left + width, bottom: top + height, area: width * height }
    })
    expect(tiles.map((tile) => tile.textContent)).toEqual(values.map((value) => expect.stringContaining(`A${value}`)))
    const room = { width: Math.max(...boxes.map((box) => box.right)), height: Math.max(...boxes.map((box) => box.bottom)) }
    boxes.forEach((box, i) => {
      expect(box.area / (room.width * room.height)).toBeCloseTo(values[i]! / 1000)
      for (const other of boxes.slice(i + 1)) {
        const [across, down] = [Math.min(box.right, other.right) - Math.max(box.left, other.left), Math.min(box.bottom, other.bottom) - Math.max(box.top, other.top)]
        expect(Math.min(across, down)).toBeLessThan(1e-6)
      }
    })
  })

  it('TreemapChart lists the names that do not fit in their tile', () => {
    const items = [['BIG', 900], ['A-VERY-LONG-FUND-NAME', 90], ['TINY', 5]].map(([id, value]) => ({
      id: id as string, value: value as number, group: 'Fund', gain: 1,
    }))
    render(<TreemapChart items={items} />)
    const below = within(screen.getByRole('list', { name: 'ตัวที่ช่องเล็กเกินจะเขียนชื่อ' })).getAllByRole('listitem')
    expect(below.map((row) => row.textContent)).toEqual(['A-VERY-LONG-FUND-NAME9.0%', 'TINY0.5%'])
    expect(within(screen.getByRole('list', { name: 'สัดส่วนของแต่ละตัว' })).getAllByRole('listitem')).toHaveLength(3)
  })

  it('StackedAreaChart renders area layers, mode toggle, and empty state', () => {
    const data = [
      { date: '2026-09-01', values_by_category: { public: 28000, intragov: 7000 } },
      { date: '2026-09-02', values_by_category: { public: 28100, intragov: 7020 } },
    ]
    const categories = [
      { key: 'public', label: 'Debt Held by Public', color: '#38bdf8' },
      { key: 'intragov', label: 'Intragovernmental Holdings', color: '#fbbf24' },
    ]

    const { rerender } = render(
      <StackedAreaChart
        data={data}
        categories={categories}
        title="US Debt Composition"
        unit="B USD"
      />
    )

    expect(screen.getByText('US Debt Composition')).toBeInTheDocument()
    expect(screen.getByText('Debt Held by Public')).toBeInTheDocument()
    expect(screen.getByText('Intragovernmental Holdings')).toBeInTheDocument()
    expect(screen.getByText('100% Share')).toBeInTheDocument()

    // Empty state
    rerender(<StackedAreaChart data={[]} categories={categories} title="US Debt Composition" />)
    expect(screen.getByText(/No historical series data available/i)).toBeInTheDocument()
  })

  it('BubbleChart renders bubbles with axes labels, scaling, and empty state', () => {
    const data = [
      { id: 'nvda', label: 'NVDA', x: 25.5, y: 55.0, size: 3100 },
      { id: 'aapl', label: 'AAPL', x: 12.0, y: 32.0, size: 3400 },
    ]

    const { rerender } = render(
      <BubbleChart
        data={data}
        title="Valuation vs Growth"
        xLabel="Sales Growth %"
        yLabel="Forward P/E"
        sizeLabel="Market Cap ($B)"
        xUnit="%"
        sizeUnit="B"
      />
    )

    expect(screen.getByText('Valuation vs Growth')).toBeInTheDocument()
    expect(screen.getByText(/Sales Growth %/i)).toBeInTheDocument()
    expect(screen.getByText(/Forward P\/E/i)).toBeInTheDocument()
    expect(screen.getByText('NVDA')).toBeInTheDocument()
    expect(screen.getByText('AAPL')).toBeInTheDocument()

    // Empty state
    rerender(
      <BubbleChart
        data={[]}
        title="Valuation vs Growth"
        xLabel="Sales Growth"
        yLabel="P/E"
        sizeLabel="Cap"
      />
    )
    expect(screen.getByText(/ยังไม่มีข้อมูลพอสำหรับแสดงแผนที่/)).toBeInTheDocument()
  })

  it('BubbleChart opens a bubble by click or keyboard and keeps scores within their limits', () => {
    const onBubbleClick = vi.fn()
    render(
      <BubbleChart
        data={[
          { id: 'A', label: 'A', x: 2, y: 98, size: 5 },
          { id: 'B', label: 'B', x: 90, y: 10, size: 9 },
        ]}
        xLabel="ความถูก"
        yLabel="คุณภาพ"
        sizeLabel="มูลค่า"
        limits={[0, 100]}
        selectedId="B"
        onBubbleClick={onBubbleClick}
      />
    )
    const a = screen.getByRole('button', { name: /^A:/ })
    fireEvent.click(a)
    fireEvent.keyDown(a, { key: 'Enter' })
    fireEvent.keyDown(a, { key: ' ' })
    fireEvent.keyDown(a, { key: 'Tab' })
    expect(onBubbleClick).toHaveBeenCalledTimes(3)
    expect(screen.getByRole('button', { name: /^B:/ })).toHaveAttribute('aria-pressed', 'true')
    const ticks = Array.from(document.querySelectorAll('svg > g > line + text')).map((t) => parseFloat(t.textContent ?? ''))
    expect(Math.min(...ticks)).toBe(0)
    expect(Math.max(...ticks)).toBe(100)
  })

  it('OptionsVolSmile renders call/put IV smile and handles insufficient quotes gracefully', () => {
    const contracts = [
      { strike: 120, side: 'call' as const, implied_volatility: 0.28 },
      { strike: 120, side: 'put' as const, implied_volatility: 0.32 },
      { strike: 125, side: 'call' as const, implied_volatility: 0.24 },
      { strike: 125, side: 'put' as const, implied_volatility: 0.26 },
      { strike: 130, side: 'call' as const, implied_volatility: 0.22 },
      { strike: 130, side: 'put' as const, implied_volatility: 0.23 },
    ]

    const { rerender } = render(
      <OptionsVolSmile
        symbol="NVDA"
        expiry="2026-10-16"
        currentPrice={124.5}
        contracts={contracts}
        delayMinutes={15}
      />
    )

    expect(screen.getByText(/NVDA Implied Volatility Smile/i)).toBeInTheDocument()
    expect(screen.getByText('2026-10-16')).toBeInTheDocument()
    expect(screen.getByText(/Call Implied Volatility/i)).toBeInTheDocument()
    expect(screen.getByText(/Put Implied Volatility/i)).toBeInTheDocument()
    expect(screen.getByText(/Spot: \$124.50/i)).toBeInTheDocument()
    expect(screen.getByText(/Delayed by 15m/i)).toBeInTheDocument()

    // Graceful insufficient quotes (< 3 strikes)
    rerender(
      <OptionsVolSmile
        symbol="NVDA"
        expiry="2026-10-16"
        contracts={[{ strike: 120, side: 'call', implied_volatility: 0.25 }]}
      />
    )

    expect(screen.getByText(/Insufficient implied volatility quotes to render smile/i)).toBeInTheDocument()
  })
})
