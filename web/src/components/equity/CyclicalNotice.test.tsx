import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { MarginCycleDTO } from '../../api/types'
import { CyclicalNotice } from './CyclicalNotice'

type Earnings = MarginCycleDTO['earnings']
const fall = { high_end: '2020-03-31', high_pct: 50, known_on: null, low_end: '2020-12-31', low_pct: 10, is_over: true, price_after_year_pct: null, price_lowest_pct: null }
const answer = (earnings: Earnings, is_cyclical = true) => vi.spyOn(api, 'getMarginCycle').mockResolvedValue({
  ticker: 'T01', status: 'ok', basis: 'gross', beats_pct: 50, is_cyclical, missing: [], checked_at: '', is_old: false, margins: [], prices: [], falls: [fall, fall], earnings,
})
const show = (market = 'US', onShowPast = vi.fn()) => render(<CyclicalNotice ticker="T01" market={market} onShowPast={onShowPast} />)

describe('CyclicalNotice', () => {
  afterEach(() => vi.restoreAllMocks())

  it('warns in yellow when the P/E looks cheap only because the profit is high', async () => {
    answer({ pe_now: 6.1, pe_at_average_profit: 27.1, pe_at_usual_margin: 19.1, profit_now: 'above_usual' })
    const past = vi.fn()
    show('US', past)
    const notice = await screen.findByRole('region', { name: 'ลักษณะธุรกิจ' })
    expect(notice).toHaveTextContent('หุ้นวัฏจักร · กำไรสูงกว่าปกติ')
    expect(notice).toHaveTextContent('P/E 6.1 เท่าอาจดูถูกเกินจริง ถ้ากำไรกลับสู่ระดับปกติ P/E จะเป็น 19.1–27.1 เท่า')
    expect(notice).toHaveTextContent('เคยลดแรงมาแล้ว 2 ครั้ง')
    expect(notice).toHaveClass('bg-amber-50')
    fireEvent.click(screen.getByRole('button', { name: 'ดูรอบที่ผ่านมา' }))
    expect(past).toHaveBeenCalledOnce()
  })

  it.each([
    [{ pe_now: 20, pe_at_average_profit: 20, pe_at_usual_margin: 22, profit_now: 'near_usual' } as const, 'หุ้นวัฏจักร · กำไรใกล้ระดับปกติ'],
    [{ pe_now: 68.4, pe_at_average_profit: 11.1, pe_at_usual_margin: null, profit_now: 'below_usual' } as const, 'P/E 68.4 เท่าอาจดูแพงเกินจริง ถ้ากำไรกลับสู่ระดับปกติ P/E จะเป็น 11.1 เท่า'],
    [{ pe_now: null, pe_at_average_profit: null, pe_at_usual_margin: null, profit_now: 'loss' } as const, 'หุ้นวัฏจักร · ตอนนี้ขาดทุนใช้ P/E ไม่ได้ในช่วงนี้'],
    [null, 'หุ้นวัฏจักรอัตรากำไร'],
  ])('stays grey otherwise', async (earnings, text) => {
    answer(earnings)
    show()
    const notice = await screen.findByRole('region')
    expect(notice).toHaveTextContent(text)
    expect(notice).not.toHaveClass('bg-amber-50')
  })

  it('says nothing about other stocks and does not ask for Thai ones', async () => {
    const asked = answer(null, false)
    const { container } = show()
    await vi.waitFor(() => expect(asked).toHaveBeenCalledOnce())
    await Promise.resolve()
    expect(container).toBeEmptyDOMElement()
    show('TH')
    expect(asked).toHaveBeenCalledOnce()
  })
})
