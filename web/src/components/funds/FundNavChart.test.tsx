import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import FundNavChart from './FundNavChart'

const samplePoints = [
  { date: '2026-01-02', nav: 10.0, drawdown_pct: 0.0 },
  { date: '2026-03-02', nav: 11.0, drawdown_pct: 0.0 },
  { date: '2026-06-02', nav: 10.45, drawdown_pct: -5.0 },
  { date: '2026-12-02', nav: 12.0, drawdown_pct: 0.0 },
]

describe('FundNavChart', () => {
  it('renders SVG chart, switches timeframe, and toggles drawdown sub-strip', () => {
    const onTimeframeChange = vi.fn()
    render(
      <FundNavChart
        points={samplePoints}
        timeframe="3Y"
        onTimeframeChange={onTimeframeChange}
        currency="THB"
      />,
    )

    expect(screen.getByRole('img', { name: /กราฟ NAV ย้อนหลังช่วง 3Y/ })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: '1Y' }))
    expect(onTimeframeChange).toHaveBeenCalledWith('1Y')

    fireEvent.click(screen.getByRole('button', { name: 'Drawdown' }))
    expect(screen.getByRole('img', { name: /กราฟ Drawdown ช่วง 3Y/ })).toBeInTheDocument()
  })

  it('shows empty state and loading skeleton', () => {
    const { rerender } = render(
      <FundNavChart points={[]} timeframe="1Y" onTimeframeChange={() => {}} loading />,
    )
    expect(screen.getByLabelText('กำลังโหลดกราฟ NAV')).toBeInTheDocument()

    rerender(<FundNavChart points={[]} timeframe="1Y" onTimeframeChange={() => {}} />)
    expect(screen.getByText(/ไม่มีข้อมูลประวัติ NAV/)).toBeInTheDocument()
  })

  it('hides Retry button on 404 and shows Retry button on 503', () => {
    const onRetry = vi.fn()
    const { rerender } = render(
      <FundNavChart
        points={[]}
        timeframe="3Y"
        onTimeframeChange={() => {}}
        errorMessage="ไม่พบข้อมูล"
        errorStatus={404}
        onRetry={onRetry}
      />,
    )
    expect(screen.queryByRole('button', { name: /Retry/ })).not.toBeInTheDocument()

    rerender(
      <FundNavChart
        points={[]}
        timeframe="3Y"
        onTimeframeChange={() => {}}
        errorMessage="แหล่งข้อมูลไม่พร้อม"
        errorStatus={503}
        onRetry={onRetry}
      />,
    )
    fireEvent.click(screen.getByRole('button', { name: /Retry/ }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('shows floating tooltip with numbers and fund label when hovering single or compare chart', () => {
    const { rerender } = render(
      <FundNavChart
        points={samplePoints}
        timeframe="1Y"
        onTimeframeChange={() => {}}
        currency="THB"
        symbolLabel="SCBS&P500E"
      />,
    )

    const surface = screen.getByTestId('fund-nav-chart-surface')
    vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 640,
      height: 200,
      right: 640,
      bottom: 200,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    })
    fireEvent.mouseMove(surface, { clientX: 626 })
    const singleTooltip = screen.getByRole('tooltip')
    expect(singleTooltip).toHaveTextContent('2026-12-02')
    expect(singleTooltip).toHaveTextContent('SCBS&P500E')
    expect(singleTooltip).toHaveTextContent('12.0000 THB')
    expect(singleTooltip).toHaveTextContent('+20.00%')

    rerender(
      <FundNavChart
        points={[]}
        timeframe="3Y"
        onTimeframeChange={() => {}}
        compareSeries={[
          { date: '2026-01-02', values: { 'B-GLOBAL': 100.0, IVV: 100.0 } },
          { date: '2026-12-02', values: { 'B-GLOBAL': 112.5, IVV: 118.2 } },
        ]}
        compareSymbols={['B-GLOBAL', 'IVV']}
      />,
    )

    const cmpSurface = screen.getByTestId('fund-nav-chart-surface')
    vi.spyOn(cmpSurface, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 640,
      height: 200,
      right: 640,
      bottom: 200,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    })
    fireEvent.mouseMove(cmpSurface, { clientX: 626 })
    const cmpTooltip = screen.getByRole('tooltip')
    expect(cmpTooltip).toHaveTextContent('2026-12-02')
    expect(cmpTooltip).toHaveTextContent('B-GLOBAL')
    expect(cmpTooltip).toHaveTextContent('112.50')
    expect(cmpTooltip).toHaveTextContent('+12.50%')
    expect(cmpTooltip).toHaveTextContent('IVV')
    expect(cmpTooltip).toHaveTextContent('118.20')
    expect(cmpTooltip).toHaveTextContent('+18.20%')
  })
})

