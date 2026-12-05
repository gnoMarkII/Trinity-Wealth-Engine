import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { MemoryRouter } from 'react-router-dom'
import ManagerAdvisor from './ManagerAdvisor'
import { api, streamAdvisorChat } from '../api/client'

vi.mock('../api/client', () => ({
  ApiError: class ApiError extends Error {},
  api: {
    listAdvisorSessions: vi.fn(),
    createAdvisorSession: vi.fn(),
    getAdvisorMessages: vi.fn(),
    getSandboxState: vi.fn(),
    getHermesSyncStatus: vi.fn(),
    getActiveAgentStatus: vi.fn(),
    getJobStatus: vi.fn(),
    getJobOutputs: vi.fn(),
    openAgentJobStream: vi.fn(),
    resumeJob: vi.fn(),
    listKanbanCards: vi.fn().mockResolvedValue([]),
  },
  streamAdvisorChat: vi.fn(),
}))

describe('ManagerAdvisor Page', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    vi.mocked(api.listKanbanCards).mockResolvedValue([])
    vi.mocked(api.openAgentJobStream).mockImplementation(
      () =>
        ({
          onmessage: null,
          onerror: null,
          addEventListener: vi.fn(),
          close: vi.fn(),
        }) as unknown as EventSource
    )
    vi.mocked(api.getJobOutputs).mockResolvedValue({
      job_id: 'job-default',
      status: 'awaiting_approval',
      executive_summary: '',
      executive_summary_created_at: 0,
      specialists: [],
      last_seq: 0,
      error_message: null,
    })
    vi.mocked(api.getJobStatus).mockResolvedValue({
      job_id: 'job-default',
      status: 'awaiting_approval',
      card_id: null,
      error_message: null,
      current_node: null,
      interrupt_payload: null,
      log_count: 0,
      created_at: 1700000000,
      updated_at: 1700000000,
    })
    vi.mocked(api.getActiveAgentStatus).mockResolvedValue({
      running: false,
      flow: null,
      node: null,
      job_id: null,
    })
    vi.mocked(api.listAdvisorSessions).mockResolvedValue([
      {
        id: 'session_1',
        title: 'พอร์ตหลัก 2026',
        created_at: '2026-10-31T00:00:00Z',
        updated_at: '2026-10-31T00:00:00Z',
        message_count: 2,
      },
    ])
    vi.mocked(api.getAdvisorMessages).mockResolvedValue([
      {
        id: 'msg_1',
        session_id: 'session_1',
        role: 'user',
        content: 'ภาพรวมพอร์ตเป็นอย่างไรบ้าง?',
        citations: ['@Portfolio'],
        created_at: '2026-10-31T00:00:00Z',
      },
      {
        id: 'msg_2',
        session_id: 'session_1',
        role: 'assistant',
        content: 'พอร์ตการลงทุนของคุณมีสัดส่วนสมดุลดีครับ',
        citations: ['@Portfolio'],
        created_at: '2026-10-31T00:00:01Z',
      },
    ])
  })

  it('renders top navigation and chat messages', async () => {
    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    expect(screen.getByText('Trinity AI Advisor')).toBeInTheDocument()
    expect(screen.getByText('พร้อมให้คำปรึกษา')).toBeInTheDocument()

    await waitFor(() => {
      expect(screen.getByText('ภาพรวมพอร์ตเป็นอย่างไรบ้าง?')).toBeInTheDocument()
      expect(screen.getByText('พอร์ตการลงทุนของคุณมีสัดส่วนสมดุลดีครับ')).toBeInTheDocument()
    })
  })

  it('renders prompt composer with clean context pills and omits hardcoded stock pills', () => {
    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    expect(screen.getByPlaceholderText(/ปรึกษาการลงทุน/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '@Portfolio' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '@Macro' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '@Digest' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '@Essence' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '$NVDA' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '$AAPL' })).not.toBeInTheDocument()
    expect(screen.getByText('ส่งคำถาม')).toBeInTheDocument()
  })

  it('renders 3-mode workspace switcher, unified live status pill, and right-hand panel tabs without duplicate Morning Review button', async () => {
    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    expect(screen.getByTestId('workspace-mode-switcher')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Chat Focus/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Split Desk/i })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: /Board Focus/i })).toBeInTheDocument()

    expect(screen.getByText('บอร์ดงาน')).toBeInTheDocument()
    expect(screen.getByText('Trinity Swarm')).toBeInTheDocument()
    expect(screen.getByText('Morning Delta')).toBeInTheDocument()
    expect(screen.getByTestId('live-status-pill')).toHaveTextContent('บอร์ด & Swarm')
    expect(screen.queryByText('Morning Review')).not.toBeInTheDocument()
  })

  it('switches across Chat Focus, Split Desk, and Board Focus with collapsible Hermes Copilot Dock', async () => {
    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    // Default Split Desk shows right panel
    expect(screen.getByTestId('manager-right-panel')).toBeInTheDocument()

    // Switch to Chat Focus -> hides right panel
    fireEvent.click(screen.getByRole('button', { name: /Chat Focus/i }))
    expect(screen.queryByTestId('manager-right-panel')).not.toBeInTheDocument()

    // Switch to Board Focus -> full board + Hermes Mini-Copilot Dock
    fireEvent.click(screen.getByRole('button', { name: /Board Focus/i }))
    expect(screen.getByTestId('manager-right-panel')).toBeInTheDocument()
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()

    // Collapse Hermes Copilot Dock
    fireEvent.click(screen.getByRole('button', { name: 'ซ่อน Hermes Copilot Dock' }))
    expect(screen.queryByTestId('board-copilot-dock')).not.toBeInTheDocument()

    // Re-open Hermes Copilot Dock via top bar toggle
    fireEvent.click(screen.getByTestId('toggle-copilot-dock-btn'))
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()
  })

  it('renders Unified HITL Action Strip for awaiting approval card and safely approves pre_run_approval in 1 click', async () => {
    const nowSec = Math.floor(Date.now() / 1000)
    vi.mocked(api.listKanbanCards).mockResolvedValue([
      {
        card_id: 'card-ap-99',
        title: 'อัปเดต Macro Regime รายสัปดาห์',
        prompt: 'อัปเดตเศรษฐกิจมหภาค',
        flow: 'macro',
        scope: 'both',
        column_name: 'approval',
        display_seq: 9,
        discord_notify: false,
        is_verified: true,
        created_at: nowSec - 60,
        updated_at: nowSec - 30,
        job_id: 'job-ap-99',
      },
    ])
    vi.mocked(api.getJobStatus).mockResolvedValue({
      job_id: 'job-ap-99',
      status: 'awaiting_approval',
      card_id: 'card-ap-99',
      error_message: null,
      current_node: null,
      interrupt_payload: {
        type: 'pre_run_approval',
        title: 'อัปเดต Macro Regime รายสัปดาห์',
        instruction: 'อัปเดตเศรษฐกิจมหภาค',
        flow: 'macro',
      },
      log_count: 0,
      created_at: nowSec - 60,
      updated_at: nowSec - 30,
    })
    vi.mocked(api.resumeJob).mockResolvedValue({
      job_id: 'job-ap-99',
      status: 'queued',
      card_id: 'card-ap-99',
      error_message: null,
      current_node: null,
      interrupt_payload: null,
      log_count: 0,
      created_at: nowSec - 60,
      updated_at: nowSec,
    })

    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByTestId('unified-action-strip')).toBeInTheDocument()
    })

    expect(screen.getByTestId('live-status-pill')).toHaveTextContent('1 รออนุมัติ')
    fireEvent.click(screen.getByRole('button', { name: 'อนุมัติทันที' }))

    await waitFor(() => {
      expect(api.getJobStatus).toHaveBeenCalledWith('job-ap-99')
      expect(api.resumeJob).toHaveBeenCalledWith('job-ap-99', [], [], undefined, undefined, 'approve')
    })
  })

  it('pins done Kanban card into Composer with follow-up chips and sends enriched context cleanly', async () => {
    const nowSec = Math.floor(Date.now() / 1000)
    vi.mocked(api.listKanbanCards).mockResolvedValue([
      {
        card_id: 'card-done-12',
        title: 'เจาะลึก Valuation หุ้น MSFT',
        prompt: 'วิเคราะห์ DCF และ Cloud margin ของ MSFT',
        flow: 'equity',
        scope: 'both',
        column_name: 'done',
        display_seq: 12,
        discord_notify: false,
        is_verified: true,
        created_at: nowSec - 3600,
        updated_at: nowSec - 120,
        job_id: 'job-done-12',
      },
    ])
    vi.mocked(api.getJobOutputs).mockResolvedValue({
      job_id: 'job-done-12',
      status: 'done',
      executive_summary: 'MSFT Azure เติบโตแข็งแกร่งและมี FCF margin สูง',
      executive_summary_created_at: nowSec - 120,
      specialists: [],
      last_seq: 1,
      error_message: null,
    })
    vi.mocked(streamAdvisorChat).mockImplementation(async () => {})

    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(screen.getByTestId('unified-action-strip')).toBeInTheDocument()
    })

    // Click "คุยผลลัพธ์ต่อ" on the done Action Strip -> pins card into Composer
    const strip = screen.getByTestId('unified-action-strip')
    fireEvent.click(strip.querySelector('button:nth-of-type(2)')!)

    const pinnedBar = await screen.findByTestId('composer-pinned-cards')
    expect(pinnedBar).toHaveTextContent('#AG-12')
    expect(pinnedBar).toHaveTextContent('เจาะลึก Valuation หุ้น MSFT')

    // Click contextual 1-click follow-up chip
    const followUpBtn = screen.getByRole('button', { name: 'สรุปประเด็นสำคัญและจุดเสี่ยงหลัก' })
    fireEvent.click(followUpBtn)

    await waitFor(() => {
      expect(api.getJobOutputs).toHaveBeenCalledWith('job-done-12')
      expect(streamAdvisorChat).toHaveBeenCalledWith(
        'session_1',
        expect.stringContaining('MSFT Azure เติบโตแข็งแกร่ง'),
        [],
        expect.any(Function),
        expect.any(Function),
        expect.any(Function),
        expect.any(AbortSignal),
        expect.any(Function),
        expect.any(Function),
        expect.any(Function)
      )
    })

    // Visible user bubble shows concise follow-up question rather than raw markdown blob
    expect(screen.getByText('สรุปประเด็นสำคัญและจุดเสี่ยงหลัก')).toBeInTheDocument()
  })

  it('preserves typed composer draft and avoids Kanban remount across Split Desk <-> Board Focus and dock toggle', async () => {
    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    await waitFor(() => {
      expect(api.listKanbanCards).toHaveBeenCalledTimes(1)
    })

    const textarea = screen.getByPlaceholderText(/ปรึกษาการลงทุน/i)
    fireEvent.change(textarea, { target: { value: 'คำถามที่กำลังพิมพ์ค้างไว้' } })
    expect(textarea).toHaveValue('คำถามที่กำลังพิมพ์ค้างไว้')

    // Redundant mini width toggle should NOT appear when controlled by Top Bar
    expect(screen.queryByTitle('มุมมองขยายเต็มจอ')).not.toBeInTheDocument()

    // Switch to Board Focus via Alt+3 hotkey
    fireEvent.keyDown(window, { key: '3', altKey: true })
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()
    expect(screen.getByPlaceholderText(/ปรึกษาการลงทุน/i)).toHaveValue('คำถามที่กำลังพิมพ์ค้างไว้')

    // Collapse & reopen Hermes Copilot Dock -> draft still intact
    fireEvent.click(screen.getByRole('button', { name: 'ซ่อน Hermes Copilot Dock' }))
    expect(screen.queryByTestId('board-copilot-dock')).not.toBeInTheDocument()
    fireEvent.click(screen.getByTestId('toggle-copilot-dock-btn'))
    expect(screen.getByPlaceholderText(/ปรึกษาการลงทุน/i)).toHaveValue('คำถามที่กำลังพิมพ์ค้างไว้')

    // Switch back to Split Desk via Alt+2 -> draft preserved and no extra listKanbanCards remount fetch
    fireEvent.keyDown(window, { key: '2', altKey: true })
    expect(screen.getByPlaceholderText(/ปรึกษาการลงทุน/i)).toHaveValue('คำถามที่กำลังพิมพ์ค้างไว้')
    expect(api.listKanbanCards).toHaveBeenCalledTimes(1)
  })

  it('renders reloaded persisted pinned-card messages as compact card chips instead of raw text walls', async () => {
    vi.mocked(api.getAdvisorMessages).mockResolvedValue([
      {
        id: 'msg_reloaded_1',
        session_id: 'session_1',
        role: 'user',
        content:
          '[บริบทจากการ์ดบอร์ดงานที่แนบ]\n- การ์ด #AG-12: เจาะลึก Valuation หุ้น MSFT (สถานะ: done, Flow: equity)\nสรุปผลวิจัยล่าสุด:\nMSFT Azure เติบโตแข็งแกร่ง\n\n[คำถามของผู้ใช้]\nสรุปความเสี่ยงหลักที่ต้องจับตา',
        citations: ['@Portfolio'],
        created_at: '2026-10-31T00:00:00Z',
      },
    ])

    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    const cardContextBlock = await screen.findByTestId('chat-attached-card-context')
    expect(cardContextBlock).toHaveTextContent('#AG-12')
    expect(cardContextBlock).toHaveTextContent('เจาะลึก Valuation หุ้น MSFT')
    expect(screen.getByText('ดูบริบทการ์ดที่ส่งให้ AI')).toBeInTheDocument()
    expect(screen.getByText('สรุปความเสี่ยงหลักที่ต้องจับตา')).toBeInTheDocument()
  })

  it('avoids nested <main> landmarks, closes floating Board Copilot Dock on Escape, and auto-collapses dock when opening Inspector on < 2xl', async () => {
    const nowSec = Math.floor(Date.now() / 1000)
    vi.mocked(api.listKanbanCards).mockResolvedValue([
      {
        card_id: 'card-ap-dock',
        title: 'รีวิวพอร์ตก่อนปรับสมดุล',
        prompt: 'ตรวจสอบสัดส่วน 3 ถัง',
        flow: 'manager',
        scope: 'both',
        column_name: 'approval',
        display_seq: 19,
        discord_notify: false,
        is_verified: true,
        created_at: nowSec - 60,
        updated_at: nowSec - 30,
        job_id: 'job-ap-dock',
      },
    ])

    const { container } = render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    // Must not render nested <main> landmark inside Layout's <main id="main-content">
    expect(container.querySelectorAll('main')).toHaveLength(0)

    await waitFor(() => {
      expect(screen.getByTestId('unified-action-strip')).toBeInTheDocument()
    })

    // Enter Board Focus on default jsdom width (1024px < 1536px)
    fireEvent.click(screen.getByRole('button', { name: /Board Focus/i }))
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()

    // Pressing Escape collapses the floating Hermes Copilot Dock on < 2xl
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByTestId('board-copilot-dock')).not.toBeInTheDocument()

    // Re-open dock, then click "ตรวจแผน" from Action Strip -> auto-collapses floating dock so Inspector is visible
    fireEvent.click(screen.getByTestId('toggle-copilot-dock-btn'))
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'ตรวจแผน' }))
    expect(screen.queryByTestId('board-copilot-dock')).not.toBeInTheDocument()
    expect(await screen.findByTestId('kanban-slideover-inspector')).toBeInTheDocument()
  })

  it('auto-opens collapsed Hermes Copilot Dock in Board Focus when triggering a specialist from Trinity Swarm', async () => {
    vi.mocked(streamAdvisorChat).mockImplementation(async () => {})

    render(
      <MemoryRouter>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    // Wait for initial session load before dispatching quick specialist query
    await screen.findByText('ภาพรวมพอร์ตเป็นอย่างไรบ้าง?')

    // Switch to Board Focus and collapse Hermes Copilot Dock
    fireEvent.click(screen.getByRole('button', { name: /Board Focus/i }))
    fireEvent.click(screen.getByRole('button', { name: 'ซ่อน Hermes Copilot Dock' }))
    expect(screen.queryByTestId('board-copilot-dock')).not.toBeInTheDocument()

    // Switch to Trinity Swarm tab and trigger Macro Quant specialist
    fireEvent.click(screen.getByText('Trinity Swarm'))
    fireEvent.click(screen.getByRole('button', { name: 'สั่งวิเคราะห์ด้วย Macro Quant' }))

    // Hermes Copilot Dock should automatically reopen so user sees the streaming reply
    expect(screen.getByTestId('board-copilot-dock')).toBeInTheDocument()
    await waitFor(() => {
      expect(streamAdvisorChat).toHaveBeenCalledWith(
        'session_1',
        expect.stringContaining('Macro Quant'),
        ['@Portfolio', '@Macro'],
        expect.any(Function),
        expect.any(Function),
        expect.any(Function),
        expect.any(AbortSignal),
        expect.any(Function),
        expect.any(Function),
        expect.any(Function)
      )
    })
  })

  it('opens Slide-Over Inspector directly on requested card and log tab from URL deep-link (?view=kanban&card=...&tab=log)', async () => {
    localStorage.setItem('trinity_advisor_workspace_mode', 'chat')
    const nowSec = Math.floor(Date.now() / 1000)
    vi.mocked(api.listKanbanCards).mockResolvedValue([
      {
        card_id: 'card-deep-55',
        title: 'วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Analysis)',
        prompt: 'UNIQUE_MACRO_DEEP_LINK_PROMPT',
        flow: 'manager',
        scope: 'both',
        column_name: 'approval',
        display_seq: 55,
        discord_notify: false,
        is_verified: true,
        created_at: nowSec - 10,
        updated_at: nowSec - 10,
        job_id: 'job-deep-55',
      },
    ])

    render(
      <MemoryRouter initialEntries={['/manager?view=kanban&card=card-deep-55&job=job-deep-55&tab=log']}>
        <ManagerAdvisor />
      </MemoryRouter>
    )

    // Overrides saved 'chat' mode into Split Desk and opens Glass Slide-Over Inspector directly in Live Pipeline Log tab
    const inspector = await screen.findByTestId('kanban-slideover-inspector')
    expect(inspector).toBeInTheDocument()
    expect(inspector).toHaveTextContent('#AG-55')
    expect(inspector).toHaveTextContent('วิเคราะห์ภาวะเศรษฐกิจมหภาค (Macro Analysis)')
    // Prompt body is hidden because deep-link opened directly on 'log' tab
    expect(screen.queryByText('UNIQUE_MACRO_DEEP_LINK_PROMPT')).not.toBeInTheDocument()

    // Closing via Escape keeps inspector closed without re-opening from stale search params
    fireEvent.keyDown(window, { key: 'Escape' })
    await waitFor(() => {
      expect(screen.queryByTestId('kanban-slideover-inspector')).not.toBeInTheDocument()
    })
  })
})
