import { render, screen, waitFor, fireEvent, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import PvdAllocationStudio from './PvdAllocationStudio'
import { api } from '../../../api/client'
import type { PvdPlanConfigDTO, PvdRecommendationResponseDTO } from '../../../api/types'

vi.mock('../../../api/client', () => ({
  api: {
    getPvdMenu: vi.fn(),
    savePvdMenu: vi.fn(),
    seedPvdMenu: vi.fn(),
    searchPvdProxyFunds: vi.fn(),
    bulkParsePvdMenu: vi.fn(),
    recommendPvdQuant: vi.fn(),
    recommendPvdAiAssisted: vi.fn(),
    getFundConstituents: vi.fn(),
    exportPvdToNotebookLM: vi.fn(),
    getLatestPvdNotebookLMExport: vi.fn(),
    getPvdNotebookLMExport: vi.fn(),
    retryPvdNotebookLMExport: vi.fn(),
  },
}))

const SAMPLE_MENU: PvdPlanConfigDTO = {
  schema_version: 1,
  plan_name: 'BBLAM SINSA',
  funds: [
    {
      fund_code: 'PVD_SINSA_GLOB',
      display_name: 'ตราสารทุนทั่วโลก',
      proxy_symbol: 'B-GLOBAL',
      asset_class: 'EQUITY_GLOBAL',
      region: 'Global',
      fx_hedged: 'hedged',
      selection_mode: 'include',
      min_weight_pct: 0,
      max_weight_pct: 100,
    },
    {
      fund_code: 'PVD_SINSA_BTP',
      display_name: 'หุ้นไทย',
      proxy_symbol: 'BTP',
      asset_class: 'EQUITY_TH',
      region: 'Thailand',
      fx_hedged: 'thb',
      selection_mode: 'include',
      min_weight_pct: 0,
      max_weight_pct: 100,
    },
  ],
  constraints: {
    step_size_pct: 1,
    default_scope: 'total_wealth',
    default_strategy: 'macro_tilted',
    risk_profile: 'axis',
    included_portfolio_ids: null,
    min_active_weight_pct: 5,
    max_active_funds: 5,
    use_macro_tilt: true,
    min_switch_drift_pct: 5,
    monthly_contribution_thb: 15000,
  },
}

const SAMPLE_EXPOSURE = {
  scope: 'total_wealth' as const,
  total_evaluated_nav_thb: 1000000,
  pvd_volatility_pct: 12.4,
  hhi: 0.5,
  effective_funds_count: 2.0,
  equity_pct: 80,
  fixed_income_pct: 20,
  gold_pct: 0,
  sector_weights_pct: { Technology: 28 },
  top_stock_weights_pct: { MSFT: 4.5 },
  crowded_sectors: [],
  risk_contributions_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
}

const SAMPLE_QUANT_REC: PvdRecommendationResponseDTO = {
  portfolio_id: 'port_pvd',
  mode: 'quant',
  evaluated_at: '2026-12-06T10:00:00Z',
  state_hash: 'hash_quant',
  is_valid: true,
  blocking_errors: [],
  warnings: [],
  data_readiness: {
    has_investor_axis: true,
    has_macro_strategy: true,
    macro_regime: 'Goldilocks',
    has_sector_rotation: false,
    external_portfolios_count: 1,
    funds_with_look_through_count: 2,
    funds_with_nav_history_count: 2,
    equity_sidecars_matched_count: 0,
    theses_matched_count: 0,
  },
  available_external_portfolios: [
    { portfolio_id: 'default', name: 'พอร์ตหลัก', nav_thb: 2000000, included: true },
  ],
  active_share_pct: 15,
  switch_recommended: true,
  switch_reason: 'Active Share 15% คุ้มค่าสับเปลี่ยน',
  recommendations: [
    {
      fund_code: 'PVD_SINSA_GLOB',
      display_name: 'ตราสารทุนทั่วโลก',
      proxy_symbol: 'B-GLOBAL',
      asset_class: 'EQUITY_GLOBAL',
      region: 'Global',
      fx_hedged: 'hedged',
      selection_mode: 'include',
      current_weight_pct: 60,
      current_value_thb: 600000,
      recommended_weight_pct: 75,
      monthly_dca_weight_pct: 75,
      delta_weight_pct: 15,
      delta_value_thb: 150000,
      monthly_dca_amount_thb: 11250,
      action_code: 'INCREASE',
      annualized_vol_pct: 14.5,
      is_vol_estimated: false,
      risk_contribution_pct: 75,
      attribution: {
        saa_base_pct: 70,
        macro_tilt_pct: 5,
        ai_tilt_pct: 0,
        overlap_adjustment_pct: 0,
        risk_parity_adjustment_pct: 0,
        final_weight_pct: 75,
        summary_reason: 'ฐาน 70% · Macro +5%',
      },
      ai_signal: null,
      return_basis: 'TOTAL_RETURN',
      dividend_data_quality: 'COMPLETE',
      dividend_note: null,
    },
    {
      fund_code: 'PVD_SINSA_BTP',
      display_name: 'หุ้นไทย',
      proxy_symbol: 'BTP',
      asset_class: 'EQUITY_TH',
      region: 'Thailand',
      fx_hedged: 'thb',
      selection_mode: 'include',
      current_weight_pct: 40,
      current_value_thb: 400000,
      recommended_weight_pct: 25,
      monthly_dca_weight_pct: 25,
      delta_weight_pct: -15,
      delta_value_thb: -150000,
      monthly_dca_amount_thb: 3750,
      action_code: 'REDUCE',
      annualized_vol_pct: 15.0,
      is_vol_estimated: false,
      risk_contribution_pct: 25,
      attribution: {
        saa_base_pct: 25,
        macro_tilt_pct: 0,
        ai_tilt_pct: 0,
        overlap_adjustment_pct: 0,
        risk_parity_adjustment_pct: 0,
        final_weight_pct: 25,
        summary_reason: 'ฐาน 25%',
      },
      ai_signal: null,
      return_basis: 'TOTAL_RETURN',
      dividend_data_quality: 'COMPLETE',
      dividend_note: null,
    },
  ],
  existing_weights_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
  monthly_dca_weights_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
  before_exposure: SAMPLE_EXPOSURE,
  after_exposure: SAMPLE_EXPOSURE,
  ai_signals: {},
  ai_summary: null,
}

describe('PvdAllocationStudio', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.savePvdMenu).mockImplementation(async (cfg) => cfg)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)
    vi.mocked(api.getLatestPvdNotebookLMExport).mockResolvedValue(null)
  })

  it('labels only funds whose dividend data is partial or missing', async () => {
    const [glob, btp] = SAMPLE_QUANT_REC.recommendations!
    vi.mocked(api.recommendPvdQuant).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      recommendations: [
        { ...glob!, dividend_data_quality: 'PARTIAL', dividend_note: 'ผลตอบแทนปี 2024 ไม่ตรงกับแหล่งอ้างอิง' },
        btp!,
        {
          ...btp!,
          fund_code: 'PVD_SINSA_X',
          return_basis: 'NAV_PRICE_ONLY',
          dividend_data_quality: 'UNAVAILABLE',
          dividend_note: 'ดึงประวัติปันผลไม่ได้',
        },
      ],
    })
    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    expect(await screen.findAllByText('ข้อมูลปันผลอาจไม่ครบ')).toHaveLength(1)
    expect(screen.getByText('ข้อมูลปันผลอาจไม่ครบ')).toHaveAttribute('title', 'ผลตอบแทนปี 2024 ไม่ตรงกับแหล่งอ้างอิง')
    expect(screen.getAllByText('ผลตอบแทนไม่รวมปันผล')).toHaveLength(1)
  })

  it('keeps the fund cards behind a button on a phone', async () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
    try {
      render(<PvdAllocationStudio portfolioId="port_pvd" />)
      const toggle = await screen.findByRole('button', { name: /ดูและปรับกองทุนทั้ง/ })
      expect(screen.queryByRole('button', { name: 'ไม่รวม' })).not.toBeInTheDocument()
      fireEvent.click(toggle)
      expect(screen.getAllByRole('button', { name: 'ไม่รวม' }).length).toBeGreaterThan(1)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('loads bank menu and quant recommendations, and allows excluding a fund', async () => {
    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => {
      expect(screen.getByText('รายการกองทุนที่ธนาคารให้เลือก')).toBeInTheDocument()
      expect(screen.getByText('ฐาน 70% · Macro +5%')).toBeInTheDocument()
    })

    // Toggle the second fund (PVD_SINSA_BTP) to Exclude ("ไม่รวม")
    const excludeButtons = screen.getAllByRole('button', { name: 'ไม่รวม' })
    expect(excludeButtons[1]).toBeDefined()
    fireEvent.click(excludeButtons[1]!)

    await waitFor(() => {
      expect(api.savePvdMenu).toHaveBeenCalledTimes(1)
    })
    const firstCall = vi.mocked(api.savePvdMenu).mock.calls[0]
    expect(firstCall).toBeDefined()
    expect(firstCall![0].funds?.[1]?.selection_mode).toBe('exclude')
    expect(api.recommendPvdQuant).toHaveBeenCalledTimes(2)
  })

  it('supports Progressive Disclosure Plan Rules, Finnomena Add Fund, Bulk Paste, and AI-Assisted call', async () => {
    vi.mocked(api.searchPvdProxyFunds).mockResolvedValue([
      {
        symbol: 'SCBS&P500',
        name: 'ไทยพาณิชย์ หุ้นยูเอส เอสแอนด์พี500',
        fund_id: 'F_SP500',
        inferred_asset_class: 'EQUITY_US',
        inferred_region: 'USA',
        inferred_fx_hedged: 'unknown',
        inferred_equity_ratio: null,
      },
    ])
    vi.mocked(api.bulkParsePvdMenu).mockResolvedValue({
      parsed_funds: [
        {
          fund_code: 'PVD_GOLD',
          display_name: 'กองทองคำ',
          proxy_symbol: 'GOLD-99.99',
          asset_class: 'GOLD',
          region: 'Global',
          fx_hedged: 'unhedged',
          selection_mode: 'include',
          min_weight_pct: 0,
          max_weight_pct: 100,
        },
      ],
      unmatched_lines: [],
    })
    vi.mocked(api.recommendPvdAiAssisted).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      mode: 'ai_assisted',
      quant_baseline_weights_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
      existing_weights_pct: { PVD_SINSA_GLOB: 80, PVD_SINSA_BTP: 20 },
      ai_summary: 'AI แนะนำเพิ่ม PVD_SINSA_GLOB เป็น 80%',
      ai_signals: {
        PVD_SINSA_GLOB: {
          fund_code: 'PVD_SINSA_GLOB',
          conviction_tilt_pct: 4,
          fx_alignment: 'favorable',
          rationale: 'สอดคล้อง Macro Goldilocks',
          risk_flags: [],
          evidence_refs: ['Macro_Strategy_Latest'],
        },
      },
    })

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() => expect(screen.getByText('ตั้งค่าแผน (Plan Rules)')).toBeInTheDocument())

    // 1. Progressive Disclosure: Plan Rules hidden initially, visible on click
    expect(screen.queryByText('Step Size')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'ตั้งค่าแผน (Plan Rules)' }))
    expect(screen.getByText('Step Size')).toBeInTheDocument()

    // 2. Add single fund via Finnomena search
    fireEvent.click(screen.getByRole('button', { name: '+ เพิ่มกองทุน' }))
    const searchInput = screen.getByLabelText(/ค้นหากองทุนอ้างอิงจาก Finnomena/i)
    fireEvent.change(searchInput, { target: { value: 'SP500' } })
    await waitFor(() => expect(screen.getByText(/SCBS&P500/)).toBeInTheDocument())
    fireEvent.click(screen.getByText(/SCBS&P500/))
    fireEvent.click(screen.getByRole('button', { name: 'เพิ่มเข้า List กองทุน' }))
    await waitFor(() => expect(api.savePvdMenu).toHaveBeenCalledTimes(1))

    // 3. Bulk Quick-Paste
    fireEvent.click(screen.getByRole('button', { name: 'วางหลายกอง' }))
    const textarea = screen.getByPlaceholderText(/PVD_SP500/i)
    fireEvent.change(textarea, { target: { value: 'PVD_GOLD | กองทองคำ' } })
    fireEvent.click(screen.getByRole('button', { name: 'วิเคราะห์รายชื่อ' }))
    await waitFor(() => expect(screen.getByRole('button', { name: /เพิ่มเข้า List \(1\)/ })).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /เพิ่มเข้า List \(1\)/ }))
    await waitFor(() => expect(api.savePvdMenu).toHaveBeenCalledTimes(2))

    // 4. AI-Assisted button
    fireEvent.click(screen.getByRole('button', { name: 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน' }))
    await waitFor(() => expect(api.recommendPvdAiAssisted).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: /AI Signals/i }))
    await waitFor(() => expect(screen.getByText('AI แนะนำเพิ่ม PVD_SINSA_GLOB เป็น 80%')).toBeInTheDocument())
  })

  it('renders saved funds immediately while recommendPvdQuant is still pending', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    let resolveRec!: (rec: PvdRecommendationResponseDTO) => void
    vi.mocked(api.recommendPvdQuant).mockImplementation(
      () =>
        new Promise<PvdRecommendationResponseDTO>((resolve) => {
          resolveRec = resolve
        }),
    )

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => {
      expect(screen.getByText('PVD_SINSA_GLOB')).toBeInTheDocument()
      expect(screen.getByText('PVD_SINSA_BTP')).toBeInTheDocument()
    })
    expect(screen.queryByText(/ยังไม่มีรายชื่อกองทุนในแผน PVD/)).not.toBeInTheDocument()

    resolveRec(SAMPLE_QUANT_REC)
    await waitFor(() => expect(screen.getByText('ฐาน 70% · Macro +5%')).toBeInTheDocument())
  })

  it('shows loading state and disables constraint controls until menu loads to prevent empty wipe', async () => {
    let resolveMenu!: (menu: PvdPlanConfigDTO) => void
    let resolveRec!: (rec: PvdRecommendationResponseDTO) => void
    vi.mocked(api.getPvdMenu).mockImplementation(
      () =>
        new Promise<PvdPlanConfigDTO>((resolve) => {
          resolveMenu = resolve
        }),
    )
    vi.mocked(api.recommendPvdQuant).mockImplementation(
      () =>
        new Promise<PvdRecommendationResponseDTO>((resolve) => {
          resolveRec = resolve
        }),
    )

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    expect(screen.getByText('กำลังโหลดรายชื่อกองทุน...')).toBeInTheDocument()
    expect(screen.getByText('กำลังโหลดรายชื่อกองทุน PVD...')).toBeInTheDocument()
    expect(screen.queryByText(/ทั้งหมด 0 กอง/)).not.toBeInTheDocument()

    const standaloneBtn = screen.getByRole('button', { name: 'Standalone PVD' })
    const strategicBtn = screen.getByRole('button', { name: 'Strategic' })
    expect(standaloneBtn).toBeDisabled()
    expect(strategicBtn).toBeDisabled()

    fireEvent.click(standaloneBtn)
    fireEvent.click(strategicBtn)
    expect(api.savePvdMenu).not.toHaveBeenCalled()

    resolveMenu(SAMPLE_MENU)
    await waitFor(() => {
      expect(screen.getByText('PVD_SINSA_GLOB')).toBeInTheDocument()
      expect(standaloneBtn).not.toBeDisabled()
    })

    resolveRec(SAMPLE_QUANT_REC)
    await waitFor(() => expect(screen.getByText('ฐาน 70% · Macro +5%')).toBeInTheDocument())
  })

  it('shows seeded funds immediately and clears saving indicator while follow-up recommend is pending', async () => {
    const emptyMenu: PvdPlanConfigDTO = { ...SAMPLE_MENU, funds: [] }
    vi.mocked(api.getPvdMenu).mockResolvedValue(emptyMenu)
    vi.mocked(api.seedPvdMenu).mockResolvedValue(SAMPLE_MENU)

    let resolveFollowupRec!: (rec: PvdRecommendationResponseDTO) => void
    vi.mocked(api.recommendPvdQuant)
      .mockResolvedValueOnce({ ...SAMPLE_QUANT_REC, is_valid: false, recommendations: [] })
      .mockImplementationOnce(
        () =>
          new Promise<PvdRecommendationResponseDTO>((resolve) => {
            resolveFollowupRec = resolve
          }),
      )

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'ใช้ Preset BBLAM SINSA (8 กอง)' })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: 'ใช้ Preset BBLAM SINSA (8 กอง)' }))

    await waitFor(() => {
      expect(screen.getByText('PVD_SINSA_GLOB')).toBeInTheDocument()
      expect(screen.queryByText('กำลังบันทึก...')).not.toBeInTheDocument()
    })

    resolveFollowupRec(SAMPLE_QUANT_REC)
    await waitFor(() => expect(screen.getByText('ฐาน 70% · Macro +5%')).toBeInTheDocument())
  })

  it('shows recalculating spinner overlay and disables copy button while switching scope', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    let resolveScopeRec!: (rec: PvdRecommendationResponseDTO) => void
    vi.mocked(api.recommendPvdQuant)
      .mockResolvedValueOnce(SAMPLE_QUANT_REC)
      .mockImplementationOnce(
        () =>
          new Promise<PvdRecommendationResponseDTO>((resolve) => {
            resolveScopeRec = resolve
          }),
      )

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => expect(screen.getByText('ฐาน 70% · Macro +5%')).toBeInTheDocument())
    expect(screen.queryByText('กำลังคำนวณสัดส่วนและ Look-Through ใหม่...')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Standalone PVD' }))

    await waitFor(() => {
      expect(screen.getByText('กำลังคำนวณสัดส่วนและ Look-Through ใหม่...')).toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'คัดลอกสัดส่วน' })).toBeDisabled()
    })

    resolveScopeRec({
      ...SAMPLE_QUANT_REC,
      state_hash: 'hash_standalone',
    })

    await waitFor(() => {
      expect(screen.queryByText('กำลังคำนวณสัดส่วนและ Look-Through ใหม่...')).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: 'คัดลอกสัดส่วน' })).not.toBeDisabled()
    })
  })

  it('auto-fills PVD_SINSA_ASEN and proxy B-ASEAN when searching SINSA_ASEN in Add Fund modal', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.searchPvdProxyFunds).mockResolvedValue([
      {
        symbol: 'B-ASEAN',
        name: 'หุ้นอาเซียน (Bualuang ASEAN Equity) (PVD_SINSA_ASEN)',
        fund_id: 'F_BASEAN',
        inferred_asset_class: 'EQUITY_ASIA_EM',
        inferred_region: 'Asia',
        inferred_fx_hedged: 'hedged',
        inferred_equity_ratio: null,
      },
    ])

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() => expect(screen.getByRole('button', { name: '+ เพิ่มกองทุน' })).toBeInTheDocument())

    fireEvent.click(screen.getByRole('button', { name: '+ เพิ่มกองทุน' }))
    const searchInput = screen.getByLabelText(/ค้นหากองทุนอ้างอิงจาก Finnomena/i)
    fireEvent.change(searchInput, { target: { value: 'SINSA_ASEN' } })

    await waitFor(() => expect(screen.getByText(/B-ASEAN/)).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /B-ASEAN/i }))

    expect(screen.getByDisplayValue('PVD_SINSA_ASEN')).toBeInTheDocument()
    expect(screen.getByDisplayValue('B-ASEAN')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'เพิ่มเข้า List กองทุน' }))
    await waitFor(() => expect(api.savePvdMenu).toHaveBeenCalledTimes(1))
    const savedArg = vi.mocked(api.savePvdMenu).mock.calls[0]?.[0]
    expect(savedArg?.funds?.some((f) => f.fund_code === 'PVD_SINSA_ASEN' && f.proxy_symbol === 'B-ASEAN')).toBe(
      true,
    )
  })

  it('sorts bank funds by code or name and allows deleting a held fund with confirmation', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() => expect(screen.getByLabelText('เรียงลำดับกองทุน')).toBeInTheDocument())

    const sortSelect = screen.getByLabelText('เรียงลำดับกองทุน')

    // Sort by fund code A -> Z: PVD_SINSA_BTP before PVD_SINSA_GLOB
    fireEvent.change(sortSelect, { target: { value: 'code_asc' } })
    const btpEl = screen.getAllByText('PVD_SINSA_BTP')[0]!
    const globEl = screen.getAllByText('PVD_SINSA_GLOB')[0]!
    expect(Boolean(btpEl.compareDocumentPosition(globEl) & Node.DOCUMENT_POSITION_FOLLOWING)).toBe(true)

    // Sort by display name Thai: ตราสารทุนทั่วโลก before หุ้นไทย
    fireEvent.change(sortSelect, { target: { value: 'name_asc' } })
    const globName = screen.getAllByText('ตราสารทุนทั่วโลก')[0]!
    const btpName = screen.getAllByText('หุ้นไทย')[0]!
    expect(Boolean(globName.compareDocumentPosition(btpName) & Node.DOCUMENT_POSITION_FOLLOWING)).toBe(true)

    // Delete a held fund (PVD_SINSA_GLOB currently 60%) via inline confirm
    fireEvent.change(sortSelect, { target: { value: 'original' } })
    const deleteButtons = screen.getAllByRole('button', { name: 'ลบ' })
    expect(deleteButtons).toHaveLength(2)
    fireEvent.click(deleteButtons[0]!)
    expect(screen.getByRole('button', { name: 'ยืนยันลบ' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'ยืนยันลบ' }))
    await waitFor(() => expect(api.savePvdMenu).toHaveBeenCalledTimes(1))
    const afterDelete = vi.mocked(api.savePvdMenu).mock.calls[0]?.[0]
    expect(afterDelete?.funds?.map((f) => f.fund_code)).toEqual(['PVD_SINSA_BTP'])
  })

  it('allows editing Proxy Finnomena from expanded fund card and notifies onMenuPersisted', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)
    vi.mocked(api.searchPvdProxyFunds).mockResolvedValue([
      {
        symbol: 'B-GLOBAL',
        name: 'บัวหลวง โกลบอล อิควิตี้',
        fund_id: 'F_BGLOBAL',
        inferred_asset_class: 'EQUITY_GLOBAL',
        inferred_region: 'Global',
        inferred_fx_hedged: 'hedged',
        inferred_equity_ratio: null,
      },
      {
        symbol: 'K-CHANGE-A(A)',
        name: 'เค พอสซิทีฟ เชนจ์ หุ้นทุน',
        fund_id: 'F_KCHANGE',
        inferred_asset_class: 'EQUITY_GLOBAL',
        inferred_region: 'Global',
        inferred_fx_hedged: 'hedged',
        inferred_equity_ratio: null,
      },
    ])
    const onMenuPersisted = vi.fn()

    render(<PvdAllocationStudio portfolioId="port_pvd" onMenuPersisted={onMenuPersisted} />)
    await waitFor(() => expect(screen.getAllByText('PVD_SINSA_GLOB').length).toBeGreaterThan(0))

    const moreButtons = screen.getAllByRole('button', { name: 'เพิ่มเติม' })
    fireEvent.click(moreButtons[0]!)

    const proxyInput = screen.getByLabelText('Proxy Finnomena PVD_SINSA_GLOB')
    expect(proxyInput).toHaveValue('B-GLOBAL')
    fireEvent.change(proxyInput, { target: { value: 'K-CHANGE' } })

    await waitFor(() => {
      expect(api.searchPvdProxyFunds).toHaveBeenCalledWith('K-CHANGE', 12)
      expect(screen.getByText(/K-CHANGE-A\(A\)/)).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: /K-CHANGE-A\(A\)/i }))
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก Mapping' }))

    await waitFor(() => {
      expect(api.savePvdMenu).toHaveBeenCalledTimes(1)
      expect(onMenuPersisted).toHaveBeenCalledTimes(1)
    })

    const savedPayload = vi.mocked(api.savePvdMenu).mock.calls[0]?.[0]
    expect(savedPayload?.funds?.find((f) => f.fund_code === 'PVD_SINSA_GLOB')?.proxy_symbol).toBe('K-CHANGE-A(A)')
  })

  it('opens Look-Through Drawer from PVD Allocation tab, switches between bank funds, and edits proxy mapping', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)
    vi.mocked(api.getFundConstituents)
      .mockResolvedValueOnce({
        fund_id: 'F_BGLOBAL',
        symbol: 'B-GLOBAL',
        as_of_date: '2026-12-01',
        master_fund_name: 'Wellington Global Quality Growth',
        master_fund_ticker: 'WGQG',
        top_holdings: [{ ticker: 'MSFT', name: 'Microsoft Corp', percent: 5.5 }],
        sector_breakdown: [{ sector_name_en: 'Technology', sector_name_th: 'เทคโนโลยี', percent: 26.0 }],
        asset_allocation: { equity: 99.0 },
      })
      .mockResolvedValueOnce({
        fund_id: 'F_BTP',
        symbol: 'BTP',
        as_of_date: '2026-12-01',
        master_fund_name: 'Bualuang Top Ten',
        master_fund_ticker: 'BTP',
        top_holdings: [{ ticker: 'PTT', name: 'PTT PCL', percent: 9.2 }],
        sector_breakdown: [{ sector_name_en: 'Energy', sector_name_th: 'พลังงาน', percent: 22.0 }],
        asset_allocation: { equity: 97.5 },
      })
      .mockResolvedValueOnce({
        fund_id: 'F_KCHANGE',
        symbol: 'K-CHANGE-A(A)',
        as_of_date: '2026-12-02',
        master_fund_name: 'Baillie Gifford Positive Change',
        master_fund_ticker: 'BGPC',
        top_holdings: [{ ticker: 'TSMC', name: 'Taiwan Semiconductor', percent: 7.4 }],
        sector_breakdown: [],
        asset_allocation: { equity: 98.5 },
      })
    vi.mocked(api.searchPvdProxyFunds).mockResolvedValue([
      {
        symbol: 'K-CHANGE-A(A)',
        name: 'เค พอสซิทีฟ เชนจ์',
        fund_id: 'F_KCHANGE',
        inferred_asset_class: 'EQUITY_GLOBAL',
        inferred_region: 'Global',
        inferred_fx_hedged: 'hedged',
        inferred_equity_ratio: null,
      },
    ])
    const onMenuPersisted = vi.fn()

    render(<PvdAllocationStudio portfolioId="port_pvd" onMenuPersisted={onMenuPersisted} />)
    await waitFor(() => expect(screen.getByRole('button', { name: 'ดูไส้ใน PVD_SINSA_GLOB' })).toBeInTheDocument())

    // 1. Open Look-Through Drawer from PvdFundMenuPanel
    fireEvent.click(screen.getByRole('button', { name: 'ดูไส้ใน PVD_SINSA_GLOB' }))

    await waitFor(() => {
      expect(screen.getByRole('dialog')).toBeInTheDocument()
      expect(api.getFundConstituents).toHaveBeenCalledWith('B-GLOBAL', 'port_pvd')
      expect(screen.getByText('Microsoft Corp')).toBeInTheDocument()
    })

    // 2. Switch to another bank fund via drawer Quick Switcher bar
    const drawer = within(screen.getByRole('dialog'))
    const quickSwitchBtn = drawer.getByRole('button', { name: 'PVD_SINSA_BTP' })
    fireEvent.click(quickSwitchBtn)

    await waitFor(() => {
      expect(api.getFundConstituents).toHaveBeenCalledWith('BTP', 'port_pvd')
      expect(screen.getByText('PTT PCL')).toBeInTheDocument()
    })

    // 3. Switch back to PVD_SINSA_GLOB and edit Proxy Mapping inside drawer
    fireEvent.click(drawer.getByRole('button', { name: 'PVD_SINSA_GLOB' }))
    await waitFor(() => expect(screen.getByText('Microsoft Corp')).toBeInTheDocument())

    fireEvent.click(screen.getByRole('button', { name: 'แก้ Mapping' }))
    fireEvent.change(screen.getByLabelText('Proxy Finnomena PVD_SINSA_GLOB'), {
      target: { value: 'K-CHANGE' },
    })

    await waitFor(() => expect(screen.getByText(/เค พอสซิทีฟ เชนจ์/)).toBeInTheDocument())
    fireEvent.click(screen.getByRole('button', { name: /K-CHANGE-A\(A\)/i }))
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก Mapping' }))

    await waitFor(() => {
      expect(api.savePvdMenu).toHaveBeenCalledTimes(1)
      expect(onMenuPersisted).toHaveBeenCalledTimes(1)
      expect(api.recommendPvdQuant).toHaveBeenCalledTimes(2)
      expect(api.getFundConstituents).toHaveBeenCalledWith('K-CHANGE-A(A)', 'port_pvd', true)
      expect(screen.getByText('Taiwan Semiconductor')).toBeInTheDocument()
    })
  })

  it('preserves default-excluded emergency fund when toggling another external portfolio with included_portfolio_ids null', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      available_external_portfolios: [
        { portfolio_id: 'default', name: 'พอร์ตลงทุนหลัก', nav_thb: 571447, included: true },
        { portfolio_id: 'port_emg', name: 'เงินสำรองฉุกเฉิน', nav_thb: 100000, included: false },
      ],
    })
    vi.mocked(api.savePvdMenu).mockResolvedValue(SAMPLE_MENU)

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => {
      expect(screen.getByText('เงินสำรองฉุกเฉิน')).toBeInTheDocument()
    })

    const emgCheckbox = screen.getByRole('checkbox', { name: /เงินสำรองฉุกเฉิน/ })
    const mainCheckbox = screen.getByRole('checkbox', { name: /พอร์ตลงทุนหลัก/ })
    expect(emgCheckbox).not.toBeChecked()
    expect(mainCheckbox).toBeChecked()

    // Opt in emergency fund -> included_portfolio_ids keeps 'default' and adds 'port_emg'
    fireEvent.click(emgCheckbox)
    await waitFor(() => expect(api.savePvdMenu).toHaveBeenCalledTimes(1))
    const savedCall = vi.mocked(api.savePvdMenu).mock.calls[0]?.[0]
    expect(savedCall?.constraints?.included_portfolio_ids).toEqual(['default', 'port_emg'])
  })

  it('displays active strategy description and expands comparison of Macro-Tilted, Strategic, and Risk-Parity', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)

    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    await waitFor(() => {
      expect(screen.getByText(/ปรับตามภาวะเศรษฐกิจ \(Tactical Macro\)/)).toBeInTheDocument()
    })

    const toggleBtn = screen.getByRole('button', { name: 'เปรียบเทียบ 3 โหมด' })
    fireEvent.click(toggleBtn)

    expect(screen.getByText(/ยึดสัดส่วนระยะยาว \(Buy & Hold\)/)).toBeInTheDocument()
    expect(screen.getByText(/กระจายความเสี่ยงสมดุล \(ERC Risk-Balanced\)/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ซ่อนคำอธิบาย' })).toBeInTheDocument()
  })

  it('displays AI summary banner and per-fund AI rationale directly on main allocation tab', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)
    vi.mocked(api.recommendPvdAiAssisted).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      mode: 'ai_assisted',
      quant_baseline_weights_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
      existing_weights_pct: { PVD_SINSA_GLOB: 80, PVD_SINSA_BTP: 20 },
      ai_summary: 'AI ปรับลดกลุ่ม Tech ที่แพงและเพิ่มกลุ่ม Healthcare เพื่อรับภาวะ Reflation',
      recommendations: (SAMPLE_QUANT_REC.recommendations ?? []).map((r) =>
        r.fund_code === 'PVD_SINSA_GLOB'
          ? {
              ...r,
              recommended_weight_pct: 80,
              ai_signal: {
                fund_code: 'PVD_SINSA_GLOB',
                conviction_tilt_pct: -2.5,
                fx_alignment: 'neutral',
                rationale: 'ลดน้ำหนักเล็กน้อยเพราะกระจุกในหุ้นเทคโนโลยีสหรัฐ',
                risk_flags: ['High Tech Concentration'],
                evidence_refs: ['MSFT', 'NVDA'],
              },
            }
          : r,
      ),
      ai_signals: {
        PVD_SINSA_GLOB: {
          fund_code: 'PVD_SINSA_GLOB',
          conviction_tilt_pct: -2.5,
          fx_alignment: 'neutral',
          rationale: 'ลดน้ำหนักเล็กน้อยเพราะกระจุกในหุ้นเทคโนโลยีสหรัฐ',
          risk_flags: ['High Tech Concentration'],
          evidence_refs: ['MSFT', 'NVDA'],
        },
      },
    })

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน' })).toBeInTheDocument(),
    )

    fireEvent.click(screen.getByRole('button', { name: 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน' }))

    await waitFor(() => {
      expect(screen.getByText('เหตุผลสรุปจากการวิเคราะห์ด้วย AI')).toBeInTheDocument()
    })
    expect(screen.getByText('AI ปรับลดกลุ่ม Tech ที่แพงและเพิ่มกลุ่ม Healthcare เพื่อรับภาวะ Reflation')).toBeInTheDocument()
    expect(screen.getByText(/ลดน้ำหนักเล็กน้อยเพราะกระจุกในหุ้นเทคโนโลยีสหรัฐ/)).toBeInTheDocument()
    expect(screen.getByText('อ้างอิง: MSFT')).toBeInTheDocument()
    expect(screen.getByText('ระวัง: High Tech Concentration')).toBeInTheDocument()

    // Clicking the banner link switches directly to the AI Signals & หลักฐาน tab
    fireEvent.click(screen.getByRole('button', { name: /ดูสัญญาณและหลักฐานรายกอง/ }))
    expect(screen.getByText('สรุปการวิเคราะห์จากข้อมูลในระบบ (AI-Assisted)')).toBeInTheDocument()
  })

  it('folds untouched 0% rows by default and supports filtering funds in the menu', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue({
      ...SAMPLE_MENU,
      funds: [
        ...SAMPLE_MENU.funds!,
        {
          fund_code: 'PVD_SINSA_ZERO',
          display_name: 'กองทุนไม่ได้เลือก',
          proxy_symbol: 'B-ZERO',
          asset_class: 'EQUITY_ASIA_EM',
          region: 'Asia',
          fx_hedged: 'hedged',
          selection_mode: 'include',
          min_weight_pct: 0,
          max_weight_pct: 100,
          risk_level: 6,
        },
      ],
    })
    vi.mocked(api.recommendPvdQuant).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      recommendations: [
        ...(SAMPLE_QUANT_REC.recommendations ?? []),
        {
          fund_code: 'PVD_SINSA_ZERO',
          display_name: 'กองทุนไม่ได้เลือก',
          proxy_symbol: 'B-ZERO',
          asset_class: 'EQUITY_ASIA_EM',
          region: 'Asia',
          fx_hedged: 'hedged',
          selection_mode: 'include',
          current_weight_pct: 0,
          current_value_thb: 0,
          recommended_weight_pct: 0,
          monthly_dca_weight_pct: 0,
          delta_weight_pct: 0,
          delta_value_thb: 0,
          monthly_dca_amount_thb: 0,
          action_code: 'KEEP',
          annualized_vol_pct: 15,
          is_vol_estimated: false,
          risk_contribution_pct: null,
          attribution: {
            saa_base_pct: 0,
            macro_tilt_pct: 0,
            ai_tilt_pct: 0,
            overlap_adjustment_pct: 0,
            risk_parity_adjustment_pct: 0,
            final_weight_pct: 0,
            summary_reason: 'ตัดออกเพื่อคุมจำนวนกอง',
          },
          ai_signal: null,
          dividend_data_quality: 'COMPLETE',
        },
      ],
    })

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'แสดงกองทุนที่ไม่ได้เลือก (0%) อีก 1 กอง' })).toBeInTheDocument()
    })

    // 0% untouched fund is hidden in the allocation table initially
    expect(screen.queryByText('ตัดออกเพื่อคุมจำนวนกอง')).not.toBeInTheDocument()

    // Expanding reveals it
    fireEvent.click(screen.getByRole('button', { name: 'แสดงกองทุนที่ไม่ได้เลือก (0%) อีก 1 กอง' }))
    expect(screen.getByText('ตัดออกเพื่อคุมจำนวนกอง')).toBeInTheDocument()

    // Filtering fund menu narrows down visible cards
    const filterInput = screen.getByLabelText('ค้นหากองทุนในเมนู')
    fireEvent.change(filterInput, { target: { value: 'ZERO' } })
    expect(screen.getByText('แสดง 1 กองทุน')).toBeInTheDocument()
  })

  it('persists AI allocation across remount and toggles cleanly between Quant and AI comparison', async () => {
    vi.mocked(api.getPvdMenu).mockResolvedValue(SAMPLE_MENU)
    vi.mocked(api.recommendPvdQuant).mockResolvedValue(SAMPLE_QUANT_REC)
    vi.mocked(api.recommendPvdAiAssisted).mockResolvedValue({
      ...SAMPLE_QUANT_REC,
      mode: 'ai_assisted',
      quant_baseline_weights_pct: { PVD_SINSA_GLOB: 75, PVD_SINSA_BTP: 25 },
      existing_weights_pct: { PVD_SINSA_GLOB: 80, PVD_SINSA_BTP: 20 },
      ai_summary: 'AI ปรับน้ำหนัก Global +5% ตามแนวโน้มกำไร',
      recommendations: (SAMPLE_QUANT_REC.recommendations ?? []).map((r) =>
        r.fund_code === 'PVD_SINSA_GLOB'
          ? {
              ...r,
              recommended_weight_pct: 80,
              ai_signal: {
                fund_code: 'PVD_SINSA_GLOB',
                conviction_tilt_pct: 3,
                fx_alignment: 'favorable',
                rationale: 'หุ้นหลักในพอร์ตแข็งแกร่ง',
                risk_flags: [],
                evidence_refs: ['MSFT'],
              },
            }
          : { ...r, recommended_weight_pct: 20 },
      ),
      ai_signals: {
        PVD_SINSA_GLOB: {
          fund_code: 'PVD_SINSA_GLOB',
          conviction_tilt_pct: 3,
          fx_alignment: 'favorable',
          rationale: 'หุ้นหลักในพอร์ตแข็งแกร่ง',
          risk_flags: [],
          evidence_refs: ['MSFT'],
        },
      },
    })

    const { unmount } = render(<PvdAllocationStudio portfolioId="port_pvd" />)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน' })).toBeInTheDocument(),
    )

    fireEvent.click(screen.getByRole('button', { name: 'ให้ AI วิเคราะห์ข้อมูลในระบบช่วยจัดสัดส่วน' }))
    await waitFor(() => expect(screen.getByText('AI 80%')).toBeInTheDocument())
    expect(screen.getByText('ปกติ 75%')).toBeInTheDocument()
    expect(screen.getByText('+5%')).toBeInTheDocument()

    // Simulate closing/switching tabs and reopening the PVD page
    unmount()
    render(<PvdAllocationStudio portfolioId="port_pvd" />)

    // Persisted AI view and result are restored without losing data or re-calling AI
    await waitFor(() => expect(screen.getByText('AI 80%')).toBeInTheDocument())
    expect(screen.getByText('AI ปรับน้ำหนัก Global +5% ตามแนวโน้มกำไร')).toBeInTheDocument()
    expect(api.recommendPvdAiAssisted).toHaveBeenCalledTimes(1)

    // User can toggle back to Normal Quant view and back to AI view cleanly
    fireEvent.click(screen.getByRole('button', { name: 'จัดสรรปกติ (Quant)' }))
    await waitFor(() => expect(screen.getByText('กำลังแสดง: จัดสรรปกติ (Quant)')).toBeInTheDocument())
    expect(screen.queryByText('AI 80%')).not.toBeInTheDocument()
    expect(screen.getByText('บันทึกไว้แล้ว')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /จัดสรรด้วย AI/ }))
    await waitFor(() => expect(screen.getByText('AI 80%')).toBeInTheDocument())
    expect(api.recommendPvdAiAssisted).toHaveBeenCalledTimes(1)
  })

  it('triggers PVD NotebookLM export and displays open link with 5-source checklist when ready', async () => {
    vi.mocked(api.exportPvdToNotebookLM).mockResolvedValue({
      export_id: 'pvd_exp_1',
      portfolio_id: 'port_pvd',
      job_id: 'job_1',
      state: 'queued',
      stage: 'dispatched',
      message: 'frozen',
    })
    vi.mocked(api.getPvdNotebookLMExport).mockResolvedValue({
      export_id: 'pvd_exp_1',
      portfolio_id: 'port_pvd',
      job_id: 'job_1',
      mode: 'all_retained',
      state: 'ready',
      stage: 'completed',
      snapshot_at: '2026-12-13T11:45:00Z',
      bundle_hash: 'hash_pvd_123456',
      notebooks: [
        {
          notebook_id: 'nb_pvd_1',
          title: 'PVD Allocation (port_pvd)',
          url: 'https://notebooklm.google.com/notebook/nb_pvd_1',
          status: 'ready',
          source_count: 5,
        },
      ],
      counts: {},
      source_results: [
        { file_name: '00-research-guide.md', title: '00', status: 'ready', source_id: 's0', error: null },
        { file_name: '01-allocation-plan.md', title: '01', status: 'ready', source_id: 's1', error: null },
        { file_name: '02-fund-menu-and-metrics.md', title: '02', status: 'ready', source_id: 's2', error: null },
        { file_name: '03-total-wealth-and-context.md', title: '03', status: 'ready', source_id: 's3', error: null },
        { file_name: '04-structured-appendix.md', title: '04', status: 'ready', source_id: 's4', error: null },
      ],
      coverage: {
        total_funds: 2,
        active_quant_funds: 2,
        has_ai_overlay: false,
        external_portfolios_included: 0,
        look_through_funds: 2,
        nav_history_funds: 2,
        strategy_modes_simulated: 6,
      },
      warnings: [],
      error_code: null,
      error: null,
      can_retry: false,
    })

    render(<PvdAllocationStudio portfolioId="port_pvd" />)
    const exportBtn = await screen.findByRole('button', { name: 'ส่งข้อมูล PVD ไป NotebookLM' })
    fireEvent.click(exportBtn)

    await waitFor(() => {
      expect(api.exportPvdToNotebookLM).toHaveBeenCalledWith('port_pvd', { mode: 'all_retained' })
      expect(screen.getByRole('link', { name: /เปิด NotebookLM เพื่อค้นคว้า/ })).toHaveAttribute(
        'href',
        'https://notebooklm.google.com/notebook/nb_pvd_1',
      )
    })
    expect(screen.getByText('5/5 แหล่ง')).toBeInTheDocument()
  })
})
