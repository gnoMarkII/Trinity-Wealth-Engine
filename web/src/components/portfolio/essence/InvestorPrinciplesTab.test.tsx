import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import InvestorPrinciplesTab from './InvestorPrinciplesTab'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: {
    getInterviewConfig: vi.fn(),
    getCurrentConfirmedEssence: vi.fn(),
    getCurrentEssenceSession: vi.fn(),
    getEssenceSession: vi.fn(),
    getEssenceSummary: vi.fn(),
    getFinancialContext: vi.fn(),
    getCurrentConfirmedAxis: vi.fn(),
    startEssenceSession: vi.fn(),
    confirmEssence: vi.fn(),
    getLatestAxisDraft: vi.fn(),
    getLatestBucketPlan: vi.fn(),
    previewBucketPlan: vi.fn(),
    getActualGoals: vi.fn(),
  },
}))

describe('InvestorPrinciplesTab', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(api.getInterviewConfig).mockResolvedValue({
      interview_version: '1.0',
      prompt_version: '1.0',
      questions_count: 10,
      options_per_question: 4,
      topics: ['life_goals'],
    })
    vi.mocked(api.getCurrentConfirmedEssence).mockRejectedValue(new Error('Not found'))
    vi.mocked(api.getCurrentEssenceSession).mockRejectedValue(new Error('Not found'))
    vi.mocked(api.getFinancialContext).mockResolvedValue({
      snapshot_id: 'fc-1',
      portfolio_id: 'default',
      horizon_years: '5-10 ปี',
      unknown_fields: [],
      as_of: '2026-10-08',
      source: 'user_reported',
      readiness_issues: [],
      is_ready_for_numeric_policy: true,
    })
    vi.mocked(api.getCurrentConfirmedAxis).mockRejectedValue(new Error('Not found'))
  })

  it('renders 3 milestones in the top stepper and defaults to Milestone 1 welcome', async () => {
    render(<InvestorPrinciplesTab portfolioId="default" />)

    await waitFor(() => {
      expect(screen.getByText('ค้นหาแก่นแท้ (Essence)')).toBeInTheDocument()
      expect(screen.getByText('สร้างแกนหลัก (Axis)')).toBeInTheDocument()
      expect(screen.getByText('ออกแบบ Buckets')).toBeInTheDocument()
    })

    // Welcome card content
    expect(screen.getByText('ค้นหาแก่นแท้ในการลงทุนของคุณ')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /เริ่มค้นหาแก่นแท้/i })).toBeInTheDocument()
  })

  it('shows a confirmed essence and an applied plan as done, and moves on without confirming again', async () => {
    vi.mocked(api.getCurrentEssenceSession).mockResolvedValue({ session_id: 's-1', is_complete: true, answers_count: 10 } as any)
    vi.mocked(api.getEssenceSummary).mockResolvedValue({
      summary_id: 'sum-1', session_id: 's-1', statement: 'แก่นแท้', claims: [], unresolved_topics: [], coverage_report: [], revision: 1,
    })
    vi.mocked(api.getCurrentConfirmedEssence).mockResolvedValue({
      confirmation_id: 'c-1', session_id: 's-1', scope: 'workspace', statement: 'แก่นแท้',
      accepted_claims: [], unresolved_topics: [], confirmed_at_iso: '2026-10-11T03:28:45Z',
    } as any)
    vi.mocked(api.getLatestBucketPlan).mockResolvedValue({
      draft_id: 'd-1', portfolio_id: 'default', status: 'applied', revision: 4, purpose_buckets: [], mapping_weights: [], remapping: [],
    } as any)
    render(<InvestorPrinciplesTab portfolioId="default" />)

    expect(await screen.findByText('✓ นำไปใช้แล้ว')).toBeInTheDocument()
    expect(screen.queryByText(/ร่างรอการทบทวน/)).not.toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: /สร้างแกนหลักต่อ/ }))
    await waitFor(() => expect(screen.queryByRole('button', { name: /สร้างแกนหลักต่อ/ })).not.toBeInTheDocument())
    expect(api.confirmEssence).not.toHaveBeenCalled()
  })

  it('switches to Milestone 2 when Axis tab is clicked', async () => {
    render(<InvestorPrinciplesTab portfolioId="default" />)

    await waitFor(() => {
      expect(screen.getByText('สร้างแกนหลัก (Axis)')).toBeInTheDocument()
    })

    const axisTabBtn = screen.getByText('สร้างแกนหลัก (Axis)').closest('button')!
    fireEvent.click(axisTabBtn)

    // Should ask for confirmed essence first if not confirmed
    await waitFor(() => {
      expect(screen.getByText(/กรุณาค้นหาและยืนยันแก่นแท้การลงทุนก่อน/i)).toBeInTheDocument()
    })
  })

  it('switches to Milestone 3 when Buckets tab is clicked', async () => {
    render(<InvestorPrinciplesTab portfolioId="default" />)

    await waitFor(() => {
      expect(screen.getByText('ออกแบบ Buckets')).toBeInTheDocument()
    })

    const bucketsTabBtn = screen.getByText('ออกแบบ Buckets').closest('button')!
    fireEvent.click(bucketsTabBtn)

    // Should ask for confirmed axis first
    await waitFor(() => {
      expect(screen.getByText(/ต้องยืนยันแกนหลักการลงทุนของพอร์ตนี้ก่อน/i)).toBeInTheDocument()
    })
  })

  it('preserves viewport scroll position without jumping main to top when Milestone stepper tabs are clicked', async () => {
    const scrollToMock = vi.fn()
    const main = document.createElement('main')
    main.scrollTo = scrollToMock
    document.body.appendChild(main)

    render(<InvestorPrinciplesTab portfolioId="default" />)

    await waitFor(() => {
      expect(screen.getByText('ออกแบบ Buckets')).toBeInTheDocument()
    })

    const bucketsTabBtn = screen.getByText('ออกแบบ Buckets').closest('button')!
    fireEvent.click(bucketsTabBtn)

    await waitFor(() => {
      expect(screen.getByText(/ต้องยืนยันแกนหลักการลงทุนของพอร์ตนี้ก่อน/i)).toBeInTheDocument()
    })

    const axisTabBtn = screen.getByText('สร้างแกนหลัก (Axis)').closest('button')!
    fireEvent.click(axisTabBtn)

    expect(scrollToMock).not.toHaveBeenCalled()

    document.body.removeChild(main)
  })

  it('renders custom portfolioName on milestone 2 and 3 cards instead of raw portfolioId', async () => {
    render(<InvestorPrinciplesTab portfolioId="port_b9daad" portfolioName="กองทุนสำรองเลี้ยงชีพ" />)

    await waitFor(() => {
      const elements = screen.getAllByText(/เฉพาะกองทุนสำรองเลี้ยงชีพ/)
      expect(elements.length).toBeGreaterThanOrEqual(2)
    })
    expect(screen.queryByText(/port_b9daad/)).not.toBeInTheDocument()
  })
})
