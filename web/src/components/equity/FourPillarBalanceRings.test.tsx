import { render, screen, fireEvent } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import FourPillarBalanceRings from './FourPillarBalanceRings'

describe('FourPillarBalanceRings', () => {
  it('renders all four pillars with scores and weights', () => {
    render(
      <FourPillarBalanceRings
        fundamentalScore={74.3}
        guidanceScore={35.0}
        valuationScore={72.5}
        executionReadiness={4.3}
        isReweighted={false}
      />
    )

    expect(screen.getByTestId('four-pillar-rings')).toBeInTheDocument()
    expect(screen.getByText('74.3')).toBeInTheDocument()
    expect(screen.getByText('35.0')).toBeInTheDocument()
    expect(screen.getByText('72.5')).toBeInTheDocument()
    expect(screen.getByText('43')).toBeInTheDocument() // 4.3 * 10
    expect(screen.getByText('Inv 40% · Biz 55%')).toBeInTheDocument()
    expect(screen.getByText('Inv 30% · Biz 45%')).toBeInTheDocument()
    expect(screen.getByText('Inv 30% · Biz 0%')).toBeInTheDocument()
  })

  it('handles reweighted mode where valuation is excluded', () => {
    render(
      <FourPillarBalanceRings
        fundamentalScore={74.3}
        guidanceScore={35.0}
        valuationScore={72.5}
        executionReadiness={4.3}
        isReweighted={true}
        reweightingMetadata={{
          excluded_pillars: ['valuation'],
          reason: 'Share count could not be confirmed',
        }}
      />
    )

    expect(screen.getByText('55% Wt (Reweighted)')).toBeInTheDocument()
    expect(screen.getByText('45% Wt (Reweighted)')).toBeInTheDocument()
    expect(screen.getByText('0% (Excluded)')).toBeInTheDocument()
    expect(screen.getByText('Info')).toBeInTheDocument()
  })

  it('shows management credibility strip with penalty status, Earnings Call link, and humanized setup reason', () => {
    const onViewEarningsCall = vi.fn()
    render(
      <FourPillarBalanceRings
        fundamentalScore={74.3}
        guidanceScore={58.0}
        valuationScore={70.0}
        executionReadiness={4.3}
        managementCredibilityScore={63.0}
        dataQualityFlags={['management_credibility_penalty:scorecard']}
        onViewEarningsCall={onViewEarningsCall}
        executionBreakdown={{ stage: 35, setup_reason: 'pre_trigger_structure_intact' }}
      />
    )

    expect(screen.getByText(/63\/100/)).toBeInTheDocument()
    expect(screen.getByText('หักคะแนน')).toBeInTheDocument()
    expect(screen.getByText(/โครงสร้างยังไม่เสีย — รอสัญญาณ/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /ดู Earnings Call/ }))
    expect(onViewEarningsCall).toHaveBeenCalledTimes(1)
  })
})
