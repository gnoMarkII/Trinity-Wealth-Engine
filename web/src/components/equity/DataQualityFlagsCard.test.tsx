import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { DataQualityFlagsCard } from './DataQualityFlagsCard'

describe('DataQualityFlagsCard', () => {
  const mockFlags = [
    'hardcoded_us_risk_free:dcf',
    'eps_proxy_base_growth:dcf',
    'hardcoded_cost_of_debt:dcf',
  ]

  it('renders consolidated flags and summary chips in compact panel', () => {
    render(<DataQualityFlagsCard flags={mockFlags} />)

    expect(screen.getByText('Data Quality & Model Assumptions')).toBeInTheDocument()
    expect(screen.getByText('3')).toBeInTheDocument()
    expect(screen.getByText(/1 Fallback/)).toBeInTheDocument()
    expect(screen.getByText(/1 Methodology/)).toBeInTheDocument()
    expect(screen.getByText(/1 Note/)).toBeInTheDocument()
  })

  it('toggles expand and collapse view on click', () => {
    render(<DataQualityFlagsCard flags={mockFlags} />)

    const toggleBtn = screen.getByRole('button', { name: /ย่อแถบ/ })
    fireEvent.click(toggleBtn)

    expect(screen.getByRole('button', { name: /ขยายดูรายละเอียด/ })).toBeInTheDocument()
  })

  it('returns null when flags are empty', () => {
    const { container } = render(<DataQualityFlagsCard flags={[]} />)
    expect(container.firstChild).toBeNull()
  })

  it('prefers backend flagLabels over local KNOWN_FLAGS fallback', () => {
    render(
      <DataQualityFlagsCard
        flags={['dcf_unified_with_reverse:dcf']}
        flagLabels={{
          'dcf_unified_with_reverse:dcf': {
            label: 'ปรับใช้ฐาน DCF เดียวกับ Reverse DCF',
            subtext: 'ใช้ชุดสมมติฐานกระแสเงินสดเดียวกันเพื่อให้ตัวเลขสอดคล้องกัน',
            category: 'low_impact_fallback',
          },
        }}
      />
    )

    expect(screen.getByText('ปรับใช้ฐาน DCF เดียวกับ Reverse DCF')).toBeInTheDocument()
    expect(screen.getByText('ใช้ชุดสมมติฐานกระแสเงินสดเดียวกันเพื่อให้ตัวเลขสอดคล้องกัน')).toBeInTheDocument()
  })
})
