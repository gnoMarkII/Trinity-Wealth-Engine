import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { RegionCoverageList } from './RegionCoverageList'

describe('RegionCoverageList', () => {
  it('lists core regions first with coverage and missing data, and groups regions without data', () => {
    render(
      <RegionCoverageList
        evaluatedAt="2026-12-13T16:02:29"
        assessments={{
          Japan: { economic_state: 'Unknown', coverage: 0.33, data_gaps: ['Japan Inflation (CPI/PCE)'] },
          GB: { economic_state: 'Unknown', coverage: 0, data_gaps: ['GB Growth'] },
          'United States': { economic_state: 'Reflation', coverage: 1, data_gaps: [] },
        }}
      />
    )
    const items = screen.getAllByTestId(/region-coverage-/)
    expect(items[0]).toHaveTextContent('United States')
    expect(items[0]).toHaveTextContent('100%')
    expect(screen.getByTestId('region-coverage-Japan')).toHaveTextContent('33%')
    expect(screen.getByText(/ขาด: Japan Inflation/)).toBeInTheDocument()
    expect(screen.getByText(/ยังไม่มีข้อมูลพอให้คะแนน: GB/)).toBeInTheDocument()
    expect(screen.getByText(/ประเมิน 2026-12-13/)).toBeInTheDocument()
  })

  it('renders nothing without assessments', () => {
    const { container } = render(<RegionCoverageList assessments={undefined} />)
    expect(container).toBeEmptyDOMElement()
  })
})
