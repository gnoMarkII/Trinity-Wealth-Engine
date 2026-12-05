import { useState } from 'react'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { MacroNotebookLMExport } from './MacroNotebookLMExport'
import { api, ApiError } from '../../../api/client'
import type { MacroNotebookLMExportResponseDTO, MacroNotebookLMExportStatusDTO } from '../../../api/types'

vi.mock('../../../api/client', () => {
  class MockApiError extends Error {
    status: number
    constructor(status: number, message: string) {
      super(message)
      this.status = status
    }
  }

  return {
    api: {
      getLatestMacroNotebookLMExport: vi.fn(),
      getMacroNotebookLMExport: vi.fn(),
      exportMacroToNotebookLM: vi.fn(),
      retryMacroNotebookLMExport: vi.fn(),
    },
    ApiError: MockApiError,
  }
})

describe('MacroNotebookLMExport', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('renders initial export button when no previous export exists', async () => {
    vi.mocked(api.getLatestMacroNotebookLMExport).mockRejectedValueOnce(
      new ApiError(404, 'Not found')
    )

    render(<MacroNotebookLMExport />)

    await waitFor(() => {
      expect(
        screen.getByRole('button', { name: /ส่งข้อมูล Macro ไป NotebookLM/i })
      ).toBeInTheDocument()
    })
  })

  it('triggers export API when initial button is clicked', async () => {
    vi.mocked(api.getLatestMacroNotebookLMExport).mockResolvedValueOnce(null)
    const mockExportResponse: MacroNotebookLMExportResponseDTO = {
      export_id: 'export_001',
      job_id: 'job_001',
      state: 'queued',
      stage: 'initialized',
      message: 'Export queued',
    }
    const mockStatusResponse: MacroNotebookLMExportStatusDTO = {
      export_id: 'export_001',
      job_id: 'job_001',
      mode: 'all_retained',
      state: 'queued',
      stage: 'initialized',
      snapshot_at: '2026-10-05T09:30:00Z',
      bundle_hash: 'hash123',
      notebooks: [],
      counts: {},
      source_results: [],
      coverage: {
        strategy_report_present: true,
        historical_reports_count: 1,
        catalog_notes_count: 5,
        indicator_series_count: 2,
        market_observables_cached: 13,
        market_observables_total: 13,
        thailand_hard_data_present: true,
        sector_rotation_present: true,
        news_events_count: 1,
      },
      warnings: [],
      can_retry: false,
    }
    vi.mocked(api.exportMacroToNotebookLM).mockResolvedValueOnce(mockExportResponse)
    vi.mocked(api.getMacroNotebookLMExport).mockResolvedValueOnce(mockStatusResponse)

    render(<MacroNotebookLMExport />)

    const btn = await screen.findByRole('button', { name: /ส่งข้อมูล Macro ไป NotebookLM/i })
    await userEvent.click(btn)

    expect(api.exportMacroToNotebookLM).toHaveBeenCalledWith({ mode: 'all_retained' })
    expect(screen.getByText(/กำลังส่งออก Macro/i)).toBeInTheDocument()
  })

  it('renders "เปิด NotebookLM เพื่อค้นคว้า" link when status is completed', async () => {
    const mockCompleted: MacroNotebookLMExportStatusDTO = {
      export_id: 'export_002',
      job_id: 'job_002',
      mode: 'all_retained',
      state: 'completed',
      stage: 'completed',
      snapshot_at: '2026-10-05T09:30:00Z',
      bundle_hash: 'hash1234567890',
      notebooks: [
        {
          notebook_id: 'nb_001',
          title: 'Macro Strategy Intelligence',
          url: 'https://notebooklm.google.com/notebook/nb_001',
          status: 'ready',
          source_count: 9,
        },
      ],
      counts: {},
      source_results: [
        { file_name: '00-research-guide.md', title: 'Guide', status: 'ok' },
        { file_name: '01-current-macro-report.md', title: 'Report', status: 'ok' },
      ],
      coverage: {
        strategy_report_present: true,
        historical_reports_count: 1,
        catalog_notes_count: 5,
        indicator_series_count: 2,
        market_observables_cached: 13,
        market_observables_total: 13,
        thailand_hard_data_present: true,
        sector_rotation_present: true,
        news_events_count: 1,
      },
      warnings: [],
      can_retry: false,
    }
    vi.mocked(api.getLatestMacroNotebookLMExport).mockResolvedValueOnce(mockCompleted)

    render(<MacroNotebookLMExport />)

    const link = await screen.findByRole('link', { name: /เปิด NotebookLM เพื่อค้นคว้า/i })
    expect(link).toBeInTheDocument()
    expect(link).toHaveAttribute('href', 'https://notebooklm.google.com/notebook/nb_001')
    expect(link).toHaveAttribute('target', '_blank')
    expect(link).toHaveAttribute('rel', 'noopener noreferrer')

    // Click details trigger button to view coverage checklist
    const detailsBtn = screen.getByRole('button', { name: /2\/2 แหล่ง/i })
    await userEvent.click(detailsBtn)

    expect(screen.getByText(/NotebookLM Research Bundle/i)).toBeInTheDocument()
    expect(screen.getByText(/00: คู่มือแนวทางการค้นคว้า/i)).toBeInTheDocument()
    expect(screen.getByText(/01: รายงานภาพรวมเศรษฐกิจ Macro ปัจจุบัน/i)).toBeInTheDocument()
  })

  it('renders retry button when export status is failed', async () => {
    const mockFailed: MacroNotebookLMExportStatusDTO = {
      export_id: 'export_003',
      job_id: 'job_003',
      mode: 'all_retained',
      state: 'failed',
      stage: 'failed',
      snapshot_at: '2026-10-05T09:30:00Z',
      bundle_hash: 'hash_err',
      notebooks: [],
      counts: {},
      source_results: [],
      coverage: {
        strategy_report_present: false,
        historical_reports_count: 0,
        catalog_notes_count: 0,
        indicator_series_count: 0,
        market_observables_cached: 0,
        market_observables_total: 13,
        thailand_hard_data_present: false,
        sector_rotation_present: false,
        news_events_count: 0,
      },
      warnings: [],
      error: 'MCP timeout on source upload',
      can_retry: true,
    }
    vi.mocked(api.getLatestMacroNotebookLMExport).mockResolvedValueOnce(mockFailed)
    vi.mocked(api.retryMacroNotebookLMExport).mockResolvedValueOnce({
      export_id: 'export_003',
      state: 'queued',
      stage: 'initialized',
      message: 'Retry queued',
    })
    vi.mocked(api.getMacroNotebookLMExport).mockResolvedValueOnce({
      ...mockFailed,
      state: 'queued',
    })

    render(<MacroNotebookLMExport />)

    expect(await screen.findByText(/ส่งออกไม่สำเร็จ/i)).toBeInTheDocument()
    const retryBtn = screen.getByRole('button', { name: /ลองใหม่/i })
    await userEvent.click(retryBtn)

    expect(api.retryMacroNotebookLMExport).toHaveBeenCalledWith('export_003')
  })

  it('shows warnings, error explanation, and marks split document family failed if a partition fails', async () => {
    const mockPartial: MacroNotebookLMExportStatusDTO = {
      export_id: 'export_004',
      job_id: 'job_004',
      mode: 'all_retained',
      state: 'partial',
      stage: 'verifying',
      snapshot_at: '2026-10-05T09:30:00Z',
      bundle_hash: 'hash_partial',
      notebooks: [],
      counts: { total_sources: 3 },
      source_results: [
        { file_name: '00-research-guide.md', title: 'Research Guide', status: 'ready' },
        { file_name: 'observables-global-001-part-001.md', title: 'Global Observables P1', status: 'ready' },
        { file_name: 'observables-global-001-part-002.md', title: 'Global Observables P2', status: 'failed' },
      ],
      coverage: {
        strategy_report_present: true,
        historical_reports_count: 1,
        catalog_notes_count: 1,
        indicator_series_count: 1,
        market_observables_cached: 13,
        market_observables_total: 13,
        thailand_hard_data_present: true,
        sector_rotation_present: true,
        news_events_count: 1,
      },
      warnings: ['Missing V2 series archive'],
      error: 'Readback mismatch on observables-global-001-part-002.md',
      can_retry: true,
    }
    vi.mocked(api.getLatestMacroNotebookLMExport).mockResolvedValueOnce(mockPartial)

    render(<MacroNotebookLMExport />)

    const failedBadge = await screen.findByRole('button', { name: /ส่งออกไม่สำเร็จ/i })
    await userEvent.click(failedBadge)

    expect(screen.getByText(/ข้อสังเกตความสมบูรณ์ของข้อมูล:/i)).toBeInTheDocument()
    expect(screen.getByText(/Missing V2 series archive/i)).toBeInTheDocument()
    expect(screen.getByText(/Readback mismatch on observables-global-001-part-002\.md/i)).toBeInTheDocument()
    expect(screen.getByText(/05: ตัวชี้วัดตลาดโลก & สินค้าโภคภัณฑ์ \(2 ส่วน\)/i)).toBeInTheDocument()
    expect(screen.getByText('failed')).toBeInTheDocument()

    // Popover must portal to document.body (escaping parent backdrop-blur stacking contexts),
    // stay clamped within viewport bounds, and dismiss cleanly on Escape
    const popover = screen.getByTestId('notebooklm-details-popover')
    expect(popover.parentElement).toBe(document.body)
    expect(popover.style.position).toBe('fixed')
    expect(parseFloat(popover.style.left)).toBeGreaterThanOrEqual(12)

    await userEvent.keyboard('{Escape}')
    expect(screen.queryByTestId('notebooklm-details-popover')).not.toBeInTheDocument()
  })

  it('does not get stuck in submitting state or duplicate buttons when parent passes inline onNotify during re-export', async () => {
    const completedSnapshot: MacroNotebookLMExportStatusDTO = {
      export_id: 'export_prev',
      job_id: 'job_prev',
      mode: 'all_retained',
      state: 'ready',
      stage: 'completed',
      snapshot_at: '2026-12-05T01:00:00Z',
      bundle_hash: 'hash_prev',
      notebooks: [
        {
          notebook_id: 'nb_prev',
          title: 'Macro Prev',
          url: 'https://notebooklm.google.com/notebook/nb_prev',
          status: 'ready',
          source_count: 15,
        },
      ],
      counts: {},
      source_results: [{ file_name: '00-research-guide.md', title: 'Guide', status: 'success' }],
      coverage: {
        strategy_report_present: true,
        historical_reports_count: 1,
        catalog_notes_count: 5,
        indicator_series_count: 80,
        market_observables_cached: 21,
        market_observables_total: 26,
        thailand_hard_data_present: true,
        sector_rotation_present: true,
        news_events_count: 1,
      },
      warnings: [],
      can_retry: false,
    }
    const newReadySnapshot: MacroNotebookLMExportStatusDTO = {
      ...completedSnapshot,
      export_id: 'export_new',
      job_id: 'job_new',
      state: 'ready',
    }

    vi.mocked(api.getLatestMacroNotebookLMExport).mockResolvedValue(completedSnapshot)
    vi.mocked(api.exportMacroToNotebookLM).mockResolvedValue({
      export_id: 'export_new',
      job_id: 'job_new',
      state: 'queued',
      stage: 'dispatched',
      message: 'Export queued',
    })
    vi.mocked(api.getMacroNotebookLMExport).mockResolvedValue(newReadySnapshot)

    function ParentWithInlineNotify() {
      const [toast, setToast] = useState<string | null>(null)
      return (
        <div>
          <MacroNotebookLMExport onNotify={(msg) => setToast(msg)} />
          {toast && <div data-testid="parent-toast">{toast}</div>}
        </div>
      )
    }

    render(<ParentWithInlineNotify />)

    const detailsBtn = await screen.findByRole('button', { name: /1\/1 แหล่ง/i })
    await userEvent.click(detailsBtn)
    await userEvent.click(screen.getByRole('button', { name: /ส่งออกชุดข้อมูลใหม่/i }))

    await waitFor(() => {
      expect(screen.getByTestId('parent-toast')).toBeInTheDocument()
      expect(screen.getByRole('link', { name: /เปิด NotebookLM เพื่อค้นคว้า/i })).toBeInTheDocument()
    })

    // Must NEVER stay stuck showing spinner alongside the completed button, and must NOT refetch latest on parent re-render
    expect(screen.queryByText(/กำลังส่งออก Macro|กำลังเตรียมส่งออก Macro/i)).not.toBeInTheDocument()
    expect(api.getLatestMacroNotebookLMExport).toHaveBeenCalledTimes(1)
  })
})
