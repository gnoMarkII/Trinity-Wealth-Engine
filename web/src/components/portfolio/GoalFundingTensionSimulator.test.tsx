import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { GoalSimulationDTO } from '../../api/types'
import GoalFundingTensionSimulator from './GoalFundingTensionSimulator'

const levers = {
  save_more_monthly_thb: 31318.06,
  total_monthly_savings_needed_thb: 51318.06,
  extend_timeline_months: 91,
  total_months_needed: 212,
  downsized_target_thb: 4581383.52,
  required_risk_cagr_pct: 19.29,
}
const late: GoalSimulationDTO = {
  status: 'late',
  months_to_reach: 212,
  projected_amount_thb: 4581383.52,
  shortfall_thb: 5418616.48,
  total_saved_thb: 2420000,
  monthly_savings_needed_thb: 51318.06,
  required_return_pct: 19.29,
}

describe('GoalFundingTensionSimulator', () => {
  const simulate = vi.spyOn(api, 'simulateGoal')
  beforeEach(() => {
    simulate.mockReset().mockResolvedValue(late)
  })
  const show = (changes: Partial<React.ComponentProps<typeof GoalFundingTensionSimulator>> = {}) =>
    render(
      <GoalFundingTensionSimulator
        goalName="พอร์ตลงทุนเอง"
        targetAmountThb={10_000_000}
        currentAmountThb={566658.57}
        monthlySavingsThb={20000}
        deadlineDaysLeft={3659}
        requiredReturnPct={19.29}
        tensionLevel="CRITICAL_TENSION"
        adjustmentLevers={levers}
        defaultExpanded
        {...changes}
      />,
    )
  const asked = () => simulate.mock.calls.at(-1)?.[0]

  it('asks nothing while closed', () => {
    show({ defaultExpanded: false })
    expect(screen.getByText('เป้านี้ต้องการผลตอบแทนสูงมาก')).toBeInTheDocument()
    expect(screen.queryByRole('slider')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { expanded: false }))
    expect(screen.getAllByRole('slider')).toHaveLength(4)
  })

  it('starts from the real plan, with the months the backend counts', async () => {
    show()
    expect(await screen.findByText(/ช้ากว่าเวลาที่ตั้งไว้ 7 ปี 7 เดือน/)).toBeInTheDocument()
    expect(asked()).toEqual({
      current_amount: 566658.57, target_amount: 10_000_000, monthly_savings: 20000, months: 121, annual_return_pct: 7,
    })
    expect(screen.getByRole('button', { name: 'กลับไปแผนเดิม' })).toBeDisabled()
  })

  it('a preset changes one thing of the real plan and dragging builds on it', async () => {
    show()
    fireEvent.click(screen.getByRole('button', { name: /ออมเพิ่ม/ }))
    await waitFor(() => expect(asked()).toMatchObject({ monthly_savings: 51318.06, months: 121 }))
    expect(screen.getByRole('button', { name: /ออมเพิ่ม/ })).toHaveAttribute('aria-pressed', 'true')

    fireEvent.change(screen.getByRole('slider', { name: 'ระยะเวลา' }), { target: { value: '150' } })
    await waitFor(() => expect(asked()).toMatchObject({ monthly_savings: 51318.06, months: 150 }))
    expect(screen.getByText(/^แผนเดิม\s*10 ปี 1 เดือน$/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /ยืดเวลา/ }))
    await waitFor(() => expect(asked()).toMatchObject({ monthly_savings: 20000, months: 212 }))
    fireEvent.click(screen.getByRole('button', { name: 'กลับไปแผนเดิม' }))
    await waitFor(() => expect(asked()).toMatchObject({ monthly_savings: 20000, months: 121 }))
  })

  it.each([
    [{ status: 'never', months_to_reach: null }, /ไปไม่ถึงเป้า/],
    [{ status: 'already_reached', months_to_reach: 0 }, /ถึงเป้าแล้ว/],
    [{ status: 'on_time', months_to_reach: 121 }, /ทันเวลาที่ตั้งไว้/],
    [{ status: 'on_time', months_to_reach: 109 }, /เร็วกว่าเวลาที่ตั้งไว้ 1 ปี/],
  ] as const)('says how the plan ends: %o', async (changes, text) => {
    simulate.mockResolvedValue({ ...late, ...changes })
    show()
    expect(await screen.findByText(text)).toBeInTheDocument()
  })

  it('does not call a plan short that is on time but for rounding', async () => {
    simulate.mockResolvedValue({ ...late, status: 'on_time', months_to_reach: 121, projected_amount_thb: 9999999.27, shortfall_thb: 0.73 })
    show()
    expect(await screen.findByText(/ทันเวลาที่ตั้งไว้/)).toBeInTheDocument()
    expect(screen.queryByText(/0\.73/)).not.toBeInTheDocument()
    expect(screen.queryByText('ต้องออมเดือนละเท่าไรจึงทัน')).not.toBeInTheDocument()
  })

  it('warns about a return above the usual assumption', () => {
    show()
    expect(screen.queryByText(/ต้องรับความเสี่ยงขาดทุนมากขึ้น/)).not.toBeInTheDocument()
    fireEvent.change(screen.getByRole('slider', { name: 'ผลตอบแทนต่อปี' }), { target: { value: '12' } })
    expect(screen.getByText(/ต้องรับความเสี่ยงขาดทุนมากขึ้น/)).toBeInTheDocument()
  })

  it('offers no preset that would change nothing or that cannot be tried', () => {
    show({
      tensionLevel: 'BALANCED',
      requiredReturnPct: 0,
      adjustmentLevers: { ...levers, save_more_monthly_thb: 0, extend_timeline_months: 0, downsized_target_thb: 12_000_000 },
    })
    expect(screen.getByText('ลองปรับแผนของเป้านี้')).toBeInTheDocument()
    expect(screen.queryByText('ปรับเพียงอย่างเดียวให้ถึงเป้า')).not.toBeInTheDocument()
  })
})
