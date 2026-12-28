import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { ActualHoldingDTO, DividendRoundDTO } from '../../api/types'
import { waitingDividends } from '../../lib/dividendRounds'
import CoopDividendRates from './CoopDividendRates'
import DividendsToConfirm from './DividendsToConfirm'

vi.mock('../../api/client', () => ({ api: { setCoopDividendYear: vi.fn(), removeCoopDividendYear: vi.fn(), confirmDividend: vi.fn() } }))

const round = (year: string, over: Partial<DividendRoundDTO> = {}): DividendRoundDTO => ({
  symbol: 'COOP_DEMO', ex_date: `${year}-12-31`, pay_date: `${Number(year) + 1}-02-15`, dps: 0.5, currency: 'THB', units_held: 1200,
  status: 'upcoming', gross_thb: 600, tax_rate: 0, net_thb: 600, net_native: 600, fx_rate: 1,
  coop_year: { year_end: `${year}-12-31`, rate_percent: 5, pay_date: `${Number(year) + 1}-02-15` }, ...over,
})
const coop = (dividend_rounds: DividendRoundDTO[]) => ({ symbol: 'COOP_DEMO', asset_type: 'Coop', units: 1200, dividend_rounds }) as ActualHoldingDTO
const show = (holdings: ActualHoldingDTO[]) => {
  const onSuccess = vi.fn()
  render(<CoopDividendRates holdings={holdings} portfolioId="default" onSuccess={onSuccess} />)
  return onSuccess
}

describe('CoopDividendRates', () => {
  beforeEach(() => vi.clearAllMocks())

  it('is not there without cooperative shares', () => {
    show([{ symbol: 'AAA', asset_type: 'Stock', units: 1 } as ActualHoldingDTO])
    expect(screen.queryByRole('region')).not.toBeInTheDocument()
  })

  it('asks for the rate of the current accounting year and sends its last day', async () => {
    const state = { holdings: [] } as any
    vi.mocked(api.setCoopDividendYear).mockResolvedValue(state)
    const onSuccess = show([coop([])])
    expect(screen.getByText('ปีบัญชีปัจจุบันยังไม่มีอัตราปันผล')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'เพิ่มปีบัญชี' }))
    fireEvent.change(screen.getByLabelText('เดือนสิ้นปีบัญชี'), { target: { value: '2027-02' } })
    fireEvent.change(screen.getByLabelText('อัตราปันผล (%)'), { target: { value: '5.25' } })
    fireEvent.change(screen.getByLabelText('วันที่คาดว่าจ่าย'), { target: { value: '2027-04-10' } })
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก' }))
    await waitFor(() => expect(onSuccess).toHaveBeenCalledWith(state))
    expect(api.setCoopDividendYear).toHaveBeenCalledWith('COOP_DEMO', '2027-02-28', { rate_percent: 5.25, pay_date: '2027-04-10' }, 'default')
  })

  it('lets a waiting year be changed but not one already received', async () => {
    vi.mocked(api.setCoopDividendYear).mockRejectedValue(new Error('วันจ่ายไม่ถูกต้อง'))
    show([coop([round('2098', { status: 'received', net_thb: 590 }), round('2099')])])
    expect(screen.queryByText('ปีบัญชีปัจจุบันยังไม่มีอัตราปันผล')).not.toBeInTheDocument()
    expect(screen.getByText('฿590.00')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^แก้ปีบัญชี/ })) // only one of the two
    expect(screen.getByLabelText('เดือนสิ้นปีบัญชี')).toBeDisabled()
    expect(screen.getByLabelText('อัตราปันผล (%)')).toHaveValue(5)
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('วันจ่ายไม่ถูกต้อง')
  })

  it('takes a year back once confirmed', async () => {
    vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true)
    vi.mocked(api.removeCoopDividendYear).mockResolvedValue({} as any)
    show([coop([round('2099')])])
    fireEvent.click(screen.getByRole('button', { name: /^ลบปีบัญชี/ }))
    expect(api.removeCoopDividendYear).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: /^ลบปีบัญชี/ }))
    await waitFor(() => expect(api.removeCoopDividendYear).toHaveBeenCalledWith('COOP_DEMO', '2099-12-31', 'default'))
  })

  it('waits only for an estimate that comes to something', () => {
    const state = { holdings: [coop([round('2098'), round('2099', { net_thb: 0 })])] } as any
    expect(waitingDividends(state).map((r) => r.ex_date)).toEqual(['2098-12-31'])
  })

  it('marks the amount to confirm as an estimate', () => {
    render(<DividendsToConfirm rounds={[round('2025'), round('2025', { symbol: 'AAA', coop_year: null })]} portfolioId="default" onSuccess={vi.fn()} />)
    expect(screen.getAllByText(/ยอดประมาณการ/)).toHaveLength(1)
  })
})
