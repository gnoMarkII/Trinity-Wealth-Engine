import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, expect, it, vi, beforeEach } from 'vitest'
import DimeSyncModal from './DimeSyncModal'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: {
    getDimeEmails: vi.fn(),
    scanDimeEmail: vi.fn(),
    scanDimeUpload: vi.fn(),
    commitDimeTrades: vi.fn(),
    streamBatchDimeSync: vi.fn(),
    fetchDimePdfBlob: vi.fn().mockResolvedValue(new Blob(['%PDF-1.4'], { type: 'application/pdf' })),
    getDimePdfText: vi.fn(),
    getWealthXEmails: vi.fn(),
    scanWealthXEmail: vi.fn(),
    scanWealthXUpload: vi.fn(),
    commitWealthXTrades: vi.fn(),
    streamBatchWealthXSync: vi.fn(),
    fetchWealthXPdfBlob: vi.fn().mockResolvedValue(new Blob(['%PDF-1.4'], { type: 'application/pdf' })),
    getWealthXPdfText: vi.fn(),
    getScbEmails: vi.fn(),
    scanScbEmail: vi.fn(),
    commitScbTrades: vi.fn(),
    streamBatchScbSync: vi.fn(),
    getArrGoldEmails: vi.fn(),
    scanArrGoldEmail: vi.fn(),
    commitArrGoldTrades: vi.fn(),
    streamBatchArrGoldSync: vi.fn(),
    getActualPortfolioState: vi.fn(),
    getScbEmailHtmlUrl: vi.fn(() => '/api/portfolio/scb/emails/test_msg/html'),
  },
}))


describe('DimeSyncModal', () => {
  const onClose = vi.fn()
  const onSuccess = vi.fn()

  const openOptions = () => fireEvent.click(screen.getByRole('button', { name: 'ตัวเลือกเพิ่มเติม' }))

  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(api.fetchDimePdfBlob).mockResolvedValue(new Blob(['%PDF-1.4'], { type: 'application/pdf' }))
  })

  it('opens on Gmail with one main button and the rest folded away', () => {
    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    expect(screen.getByRole('dialog', { name: 'ดึงรายการซื้อขายจาก Gmail' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Dime!/ })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก Dime!' })).toBeEnabled()
    expect(screen.queryByLabelText('รหัสเปิดไฟล์ PDF')).toBeNull()
  })

  it('offers only the options the chosen broker has', () => {
    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)
    openOptions()
    const shown = () => [
      screen.queryByLabelText('รหัสเปิดไฟล์ PDF') !== null,
      screen.queryByRole('button', { name: 'เลือกไฟล์' }) !== null,
      screen.queryByLabelText('สแกนอีเมลเก่าซ้ำทั้งหมด') !== null,
      screen.queryByLabelText('เลือกอีเมลทีละฉบับ') !== null,
    ]

    expect(shown()).toEqual([true, true, true, true])
    fireEvent.click(screen.getByRole('button', { name: /^WealthX/ }))
    expect(shown()).toEqual([true, true, true, true])
    fireEvent.click(screen.getByRole('button', { name: /^SCB/ }))
    expect(shown()).toEqual([false, false, false, true])
    fireEvent.click(screen.getByRole('button', { name: /^ARR Gold/ }))
    expect(shown()).toEqual([false, false, true, true])
  })

  it('sends the options to a full Gmail sync and never carries them to another broker', async () => {
    render(<DimeSyncModal portfolioId="p1" onClose={onClose} onSuccess={onSuccess} />)
    openOptions()
    fireEvent.change(screen.getByLabelText('รหัสเปิดไฟล์ PDF'), { target: { value: ' secret ' } })
    fireEvent.click(screen.getByLabelText('สแกนอีเมลเก่าซ้ำทั้งหมด'))
    fireEvent.click(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก Dime!' }))
    await waitFor(() => expect(screen.getByRole('button', { name: /^ARR Gold/ })).toBeEnabled())
    expect(vi.mocked(api.streamBatchDimeSync).mock.calls[0]![0]).toEqual({
      password: 'secret', force_rescan: true, portfolio_id: 'p1',
    })

    fireEvent.click(screen.getByRole('button', { name: /^WealthX/ }))
    fireEvent.click(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก WealthX' }))
    await waitFor(() => expect(api.streamBatchWealthXSync).toHaveBeenCalled())
    expect(vi.mocked(api.streamBatchWealthXSync).mock.calls[0]![0]).toEqual({
      password: undefined, force_rescan: false, portfolio_id: 'p1',
    })
  })

  it('shows progress and locks the broker choice while syncing', async () => {
    let finish = () => {}
    vi.mocked(api.streamBatchArrGoldSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onProgress?.({ current: 3, total: 12, percent: 25 })
      await new Promise<void>((resolve) => { finish = resolve })
      callbacks.onComplete?.({ items: [], already_in_portfolio_count: 12 } as never)
    })
    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)
    fireEvent.click(screen.getByRole('button', { name: /^ARR Gold/ }))
    fireEvent.click(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก ARR Gold' }))

    expect(await screen.findByText('กำลังอ่านฉบับที่ 3 จาก 12')).toBeInTheDocument()
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '25')
    expect(screen.getByRole('button', { name: /^Dime!/ })).toBeDisabled()

    finish()
    expect(await screen.findByText('ไม่มีรายการใหม่ มีในพอร์ตแล้วทั้ง 12 รายการ')).toBeInTheDocument()
  })

  it('opens the password field when a PDF turns out to be locked', async () => {
    vi.mocked(api.streamBatchDimeSync).mockRejectedValue(new Error('ไฟล์ถูกเข้ารหัส กรุณาระบุรหัสผ่าน'))
    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)
    fireEvent.click(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก Dime!' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('กรุณาระบุรหัสผ่าน')
    expect(screen.getByLabelText('รหัสเปิดไฟล์ PDF')).toBeInTheDocument()
  })

  it('shows set-aside confirmations even when nothing new was found', async () => {
    vi.mocked(api.streamBatchDimeSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onWarning?.({ subject: 'Old note', reason: 'missing Order ID' })
      callbacks.onComplete?.({ scan_id: '', item_count: 0, items: [], warnings: [], skipped_synced_count: 0 })
    })
    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)
    fireEvent.click(screen.getByRole('button', { name: 'ดึงรายการใหม่จาก Dime!' }))

    expect(await screen.findByText('พักไว้ 1 ฉบับที่ต้องตรวจเอง')).toBeInTheDocument()
    expect(screen.getByText('missing Order ID')).toBeInTheDocument()
    expect(screen.getByText('ไม่พบรายการใหม่')).toBeInTheDocument()
  })

  it('searches Gmail emails and triggers email analysis', async () => {
    vi.mocked(api.getDimeEmails).mockResolvedValue({
      emails: [
        {
          message_id: 'msg_001',
          attachment_id: 'att_001',
          subject: 'Confirmation Note - Dime',
          sender: 'confirm@dime.co.th',
          received_at: '2026-09-01 10:00:00',
          filename: 'confirm_001.pdf',
          size_bytes: 45000,
        },
      ],
    })

    vi.mocked(api.scanDimeEmail).mockResolvedValue({
      scan_id: 'scan_email_123',
      item_count: 1,
      items: [
        {
          item_id: 'item_1',
          trade_date: '2026-09-01',
          symbol: 'AAPL',
          action: 'BUY',
          units: '10',
          price: '150.00',
          gross_amount: '1500.00',
          fees: {
            commission: '1.50',
            vat: '0.11',
            other_fees: '0.00',
            fee_currency: 'USD',
          },
          net_amount: '1501.61',
          currency: 'USD',
          confirmation_no: 'CONF_AAPL_01',
          source: 'DIME',
          fingerprint: 'fp_aapl_01',
          line_index: 0,
          cash_adjusted: true,
        },
      ],
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    openOptions()
    fireEvent.click(screen.getByRole('button', { name: 'ค้นหา' }))

    await waitFor(() => {
      expect(screen.getByText('Confirmation Note - Dime')).toBeInTheDocument()
    })

    // Click Analyze
    fireEvent.click(screen.getByRole('button', { name: 'เปิดรายการ' }))

    await waitFor(() => {
      expect(screen.getByText('พบ 1 รายการจาก Dime!')).toBeInTheDocument()
      expect(screen.getByText('AAPL')).toBeInTheDocument()
      expect(screen.getByText('1,501.61 USD')).toBeInTheDocument()
    })
  })

  it('commits staged items successfully', async () => {
    const mockState = {
      holdings: [],
      summary: {},
      allocation_targets: [],
      fx_rates: {},
    } as any

    vi.mocked(api.scanDimeUpload).mockResolvedValue({
      scan_id: 'scan_upload_456',
      item_count: 1,
      items: [
        {
          item_id: 'item_2',
          trade_date: '2026-09-01',
          symbol: 'TSLA',
          action: 'BUY',
          units: '5',
          price: '200.00',
          gross_amount: '1000.00',
          fees: {
            commission: '1.00',
            vat: '0.07',
            other_fees: '0.00',
            fee_currency: 'USD',
          },
          net_amount: '1001.07',
          currency: 'USD',
          confirmation_no: 'CONF_TSLA_02',
          source: 'DIME',
          fingerprint: 'fp_tsla_02',
          line_index: 0,
          cash_adjusted: true,
        },
      ],
    })

    vi.mocked(api.commitDimeTrades).mockResolvedValue({
      ok: true,
      imported_count: 1,
      state: mockState,
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    openOptions()
    const file = new File(['%PDF-1.4 mock content'], 'test.pdf', { type: 'application/pdf' })
    fireEvent.change(screen.getByLabelText('ไฟล์ PDF'), { target: { files: [file] } })

    const save = await screen.findByRole('button', { name: 'บันทึก 1 รายการ' })
    expect(api.scanDimeUpload).toHaveBeenCalledWith(file, undefined)
    fireEvent.click(save)

    expect(await screen.findByText('บันทึกแล้ว 1 รายการ')).toBeInTheDocument()
    expect(api.commitDimeTrades).toHaveBeenCalledWith('scan_upload_456', 'default', ['item_2'])
    // Cannot be saved again while the dialog waits to close
    expect(screen.getByRole('button', { name: 'กำลังบันทึก...' })).toBeDisabled()
    await waitFor(() => expect(onSuccess).toHaveBeenCalledWith(mockState), { timeout: 2000 })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('triggers 1-click batch sync and renders progress and items', async () => {
    vi.mocked(api.streamBatchDimeSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onProgress?.({
        current: 10,
        total: 50,
        percent: 20,
        items_found: 5,
        subject: 'Confirmation Note - Test',
      })
      callbacks.onWarning?.({
        subject: 'Confirmation Note - Old',
        reason: 'Quarantined due to missing Order ID',
      })
      callbacks.onComplete?.({
        scan_id: 'batch_scan_999',
        item_count: 1,
        items: [
          {
            item_id: 'item_batch_1',
            trade_date: '2026-09-02',
            symbol: 'NVDA',
            action: 'BUY',
            units: '2',
            price: '120.00',
            gross_amount: '240.00',
            fees: {
              commission: '0.50',
              vat: '0.04',
              other_fees: '0.00',
              fee_currency: 'USD',
            },
            net_amount: '240.54',
            currency: 'USD',
            confirmation_no: 'CONF_NVDA_01',
            order_id: 'ORD_NVDA_01',
            source: 'DIME',
            fingerprint: 'fp_nvda_01',
            line_index: 0,
            cash_adjusted: true,
          },
        ],
        warnings: [
          {
            message_id: 'msg_old_1',
            attachment_id: 'att_old_1',
            filename: 'confirm_old.pdf',
            subject: 'Confirmation Note - Old',
            reason: 'Quarantined due to missing Order ID',
            can_preview: true,
          },
        ],
        skipped_synced_count: 10,
      })
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    // Trigger Sync All
    fireEvent.click(screen.getByRole('button', { name: /^ดึงรายการใหม่จาก/ }))

    await waitFor(() => {
      expect(screen.getByText('พบ 1 รายการจาก Dime!')).toBeInTheDocument()
      expect(screen.getByText('NVDA')).toBeInTheDocument()
      expect(screen.getByText('ORD_NVDA_01')).toBeInTheDocument()
      expect(screen.getByText('พักไว้ 1 ฉบับที่ต้องตรวจเอง')).toBeInTheDocument()
      expect(screen.getByText('ดูเอกสาร')).toBeInTheDocument()
    })

    // Click "ดูเอกสาร" to open inspection modal
    fireEvent.click(screen.getByText('ดูเอกสาร'))
    expect(screen.getByRole('heading', { name: 'confirm_old.pdf' })).toBeInTheDocument()
    expect(screen.getAllByText(/Quarantined due to missing Order ID/).length).toBeGreaterThanOrEqual(2)
  })

  it('switches to WealthX and executes WealthX batch sync', async () => {
    vi.mocked(api.streamBatchWealthXSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onComplete?.({
        scan_id: 'wealthx_scan_777',
        item_count: 1,
        items: [
          {
            item_id: 'item_wx_1',
            trade_date: '2026-06-12',
            symbol: 'TLWORLD-X',
            action: 'BUY',
            units: '898.3838',
            price: '11.1311',
            gross_amount: '10000.00',
            fees: {
              commission: '9.97',
              vat: '0.00',
              other_fees: '0.00',
              fee_currency: 'THB',
            },
            net_amount: '10000.00',
            currency: 'THB',
            confirmation_no: 'DN 202606150001',
            order_id: '2392606120000001',
            source: 'WEALTHX',
            fingerprint: 'fp_wx_01',
            line_index: 0,
            cash_adjusted: true,
            asset_type: 'Fund',
          },
        ],
        warnings: [],
        skipped_synced_count: 0,
      })
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    // Click WealthX card
    fireEvent.click(screen.getByRole('button', { name: /^WealthX/ }))

    // Trigger Sync All
    fireEvent.click(screen.getByRole('button', { name: /^ดึงรายการใหม่จาก/ }))

    await waitFor(() => {
      expect(screen.getByText('พบ 1 รายการจาก WealthX')).toBeInTheDocument()
      expect(screen.getByText('TLWORLD-X')).toBeInTheDocument()
      expect(screen.getByText('2392606120000001')).toBeInTheDocument()
      expect(screen.getAllByText('10,000.00 THB')).toHaveLength(2)
    })
  })

  it('switches to SCB (Thai Funds) and executes SCBAM batch sync', async () => {
    vi.mocked(api.streamBatchScbSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onComplete?.({
        scan_id: 'scb_scan_888',
        item_count: 1,
        items: [
          {
            item_id: 'item_scb_1',
            trade_date: '2025-12-26',
            settlement_date: '2025-12-29',
            symbol: 'SCBS&P500E',
            action: 'BUY',
            units: '198.2116',
            price: '40.3609',
            gross_amount: '8000.00',
            fees: {
              commission: '0.00',
              vat: '0.00',
              other_fees: '0.00',
              fee_currency: 'THB',
            },
            net_amount: '8000.00',
            currency: 'THB',
            confirmation_no: 'SCB-FC-9801452654-20251229',
            order_id: 'SCB-ADV-2025-12-26-10.00.00.000001',
            source: 'SCB',
            fingerprint: 'scb_ADV-2025-12-26-10.00.00.000001',
            line_index: 0,
            cash_adjusted: true,
            asset_type: 'Mutual Fund',
          },
        ],
        warnings: [],
        skipped_synced_count: 0,
      })
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    // Click SCB card
    fireEvent.click(screen.getByRole('button', { name: /^SCB/ }))

    // Trigger Sync All
    fireEvent.click(screen.getByRole('button', { name: /^ดึงรายการใหม่จาก/ }))

    await waitFor(() => {
      expect(screen.getByText('พบ 1 รายการจาก SCB')).toBeInTheDocument()
      expect(screen.getByText('SCBS&P500E')).toBeInTheDocument()
      expect(screen.getByText('SCB-ADV-2025-12-26-10.00.00.000001')).toBeInTheDocument()
      expect(screen.getAllByText('8,000.00 THB')).toHaveLength(2)
    })
  })

  it('supports partial item selection and passes selectedItemIds on commit for Dime & WealthX', async () => {
    const mockState = {
      holdings: [],
      summary: {},
      allocation_targets: [],
      fx_rates: {},
    } as any

    vi.mocked(api.streamBatchDimeSync).mockImplementation(async (_payload, callbacks) => {
      callbacks.onComplete?.({
        scan_id: 'scan_partial_123',
        item_count: 2,
        items: [
          {
            item_id: 'item_1',
            trade_date: '2026-08-01',
            settlement_date: '2026-08-03',
            symbol: 'AAPL',
            action: 'BUY',
            units: '10',
            price: '150',
            gross_amount: '1500',
            fees: { commission: '0', vat: '0', other_fees: '0', fee_currency: 'USD' },
            net_amount: '1500',
            currency: 'USD',
            confirmation_no: 'CONF_1',
            order_id: 'ORD_1',
            source: 'DIME',
            fingerprint: 'fp_1',
            line_index: 0,
            cash_adjusted: true,
            asset_type: 'Stock',
          },
          {
            item_id: 'item_2',
            trade_date: '2026-08-02',
            settlement_date: '2026-08-04',
            symbol: 'MSFT',
            action: 'BUY',
            units: '5',
            price: '300',
            gross_amount: '1500',
            fees: { commission: '0', vat: '0', other_fees: '0', fee_currency: 'USD' },
            net_amount: '1500',
            currency: 'USD',
            confirmation_no: 'CONF_2',
            order_id: 'ORD_2',
            source: 'DIME',
            fingerprint: 'fp_2',
            line_index: 0,
            cash_adjusted: true,
            asset_type: 'Stock',
          },
        ],
        warnings: [],
        skipped_synced_count: 0,
      })
    })

    vi.mocked(api.commitDimeTrades).mockResolvedValue({
      ok: true,
      imported_count: 1,
      state: mockState,
    })

    render(<DimeSyncModal portfolioId="default" onClose={onClose} onSuccess={onSuccess} />)

    // Trigger Sync All
    fireEvent.click(screen.getByRole('button', { name: /^ดึงรายการใหม่จาก/ }))

    await waitFor(() => {
      expect(screen.getByText('พบ 2 รายการจาก Dime!')).toBeInTheDocument()
      expect(screen.getByText('บันทึก 2 รายการ')).toBeInTheDocument()
    })

    // Uncheck MSFT (item_2)
    const msftCheckbox = screen.getByLabelText('เลือก MSFT 2 ส.ค. 2026')
    fireEvent.click(msftCheckbox)

    // Now button should show 1 item
    expect(screen.getByText('บันทึก 1 รายการ')).toBeInTheDocument()

    // Click commit
    const commitBtn = screen.getByRole('button', { name: /บันทึก 1 รายการ/ })
    fireEvent.click(commitBtn)

    await waitFor(() => {
      expect(api.commitDimeTrades).toHaveBeenCalledWith('scan_partial_123', 'default', ['item_1'])
    })
  })
})


