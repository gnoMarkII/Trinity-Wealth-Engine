import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import type { AiBudgetDTO, AiCostLineDTO, AiCostsDTO, DataHealthDTO, DataSourceDTO } from '../api/types'
import Sidebar from '../components/Sidebar'
import SystemStatus from './SystemStatus'

vi.mock('../auth/useAuth', () => ({ useAuth: () => ({ logout: vi.fn() }) }))

const DAY = { day: '2026-12-24', ok: 0, empty: 0, saved: 0, half: 0, suspect: 0, failed: 0 }

function source(id: string, name: string, over: Partial<DataSourceDTO>): DataSourceDTO {
  return {
    id, name, provider: 'Yahoo Finance', pages: ['portfolio'], impact: 'มูลค่าพอร์ตเป็นราคาเดิม', called: 'เปิดหน้า Macro', status: 'ok', needs_attention: false,
    last_ok_at: '2026-12-24T02:00:00+00:00', last_report_at: '2026-12-24T02:00:00+00:00', problems: [], history: [{ ...DAY, ok: 3 }], ...over,
  }
}

const HEALTH: DataHealthDTO = {
  generated_at: '2026-12-24T03:00:00+00:00',
  problem_count: 1,
  pages: [{ id: 'portfolio', name: 'All-Asset Portfolio' }, { id: 'macro', name: 'Macroeconomic' }],
  sources: [
    source('portfolio.prices', 'ราคาหุ้น', {
      status: 'partial', needs_attention: true, history: [{ ...DAY, ok: 3, failed: 2 }],
      problems: [
        { item: 'UNH', outcome: 'failed', reason: 'ReadTimeout', since: '2026-12-24T01:00:00+00:00', times: 2 },
        { item: 'PEP', outcome: 'suspect', reason: 'moved -45%', since: '2026-12-24T01:00:00+00:00', times: 1 },
      ],
    }),
    source('macro.fred', 'ตัวเลข FRED', { pages: ['macro'] }),
    source('macro.new', 'แหล่งใหม่', { pages: ['macro'], status: 'unknown', last_ok_at: null, history: [DAY] }),
    source('web.tradingview', 'กราฟฝัง', { pages: ['macro'], status: 'unchecked', last_ok_at: null, history: [DAY] }),
  ],
}

function open(path = '/data-status') {
  render(<MemoryRouter initialEntries={[path]}><SystemStatus /></MemoryRouter>)
}

describe('Data sources', () => {
  beforeEach(() => vi.restoreAllMocks())

  it('shows what is missing, why and what it affects', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    open()
    const trouble = (await screen.findByRole('heading', { name: 'ต้องดู (1)' })).closest('section')!
    expect(within(trouble).getByText(/มูลค่าพอร์ตเป็นราคาเดิม/)).toBeInTheDocument()
    expect(within(trouble).getByText('UNH').closest('li')).toHaveTextContent('ดึงไม่ได้ (ตอบช้าเกินกำหนด)')
    expect(within(trouble).getByText('PEP').closest('li')).toHaveTextContent('ค่าน่าสงสัย (เปลี่ยน -45% จากค่าก่อนหน้า)')
    expect(within(trouble).getByRole('img')).toHaveAccessibleName('30 วันล่าสุด มีปัญหา 1 จาก 1 วันที่ใช้งาน')
  })

  it('counts the answers that came without a part of them', async () => {
    const halves = source('equity.quotes', 'ข้อมูลสรุปรายหุ้น', {
      status: 'partial', history: [{ ...DAY, ok: 3, half: 1200 }, { ...DAY, day: '2026-12-25', half: 34 }],
      problems: [{ item: 'AAA', outcome: 'half', reason: '', since: '2026-12-24T01:00:00+00:00', times: 1 }],
    })
    vi.spyOn(api, 'getDataHealth').mockResolvedValue({ ...HEALTH, sources: [halves] })
    open()
    expect((await screen.findByText('AAA')).closest('li')).toHaveTextContent('ได้มาไม่ครบ')
    expect(screen.getByText('แหล่งข้อมูลส่งมาไม่ครบ 1,234 ครั้ง')).toBeInTheDocument()
    expect(screen.getByRole('img')).toHaveAccessibleName('30 วันล่าสุด ใช้งาน 2 วัน ดึงได้ทุกวัน')
  })

  it('says which figure is far from what the company filed', async () => {
    const compared = source('equity.second_source', 'เทียบกับงบที่บริษัทส่ง', {
      status: 'partial', needs_attention: true,
      problems: [{ item: 'AAA', outcome: 'suspect', reason: 'against filing: newer 2026-11-30, revenue +28%, operating_profit +6%, cash_flow -7%, shares -1200%', since: '2026-12-24T01:00:00+00:00', times: 1 }],
    })
    vi.spyOn(api, 'getDataHealth').mockResolvedValue({ ...HEALTH, sources: [compared] })
    open()
    expect((await screen.findByText('AAA')).closest('li')).toHaveTextContent(
      'ค่าน่าสงสัย (บริษัทส่งงบถึง 30 พ.ย. แล้ว แต่ยังใช้งบงวดก่อน, รายได้สูงกว่างบที่บริษัทส่ง 28%, กำไรดำเนินงานสูงกว่างบที่บริษัทส่ง 6%, กระแสเงินสดจากการดำเนินงานต่ำกว่างบที่บริษัทส่ง 7%, จำนวนหุ้นต่ำกว่างบที่บริษัทส่ง 1,200%)',
    )
  })

  it('gives the share of answering sources that work, leaving out the silent ones', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    open()
    const card = (await screen.findByRole('heading', { name: 'แหล่งข้อมูลที่ใช้งานได้ปกติ' })).parentElement!
    expect(card).toHaveTextContent('50%')
    expect(card).toHaveTextContent('ปกติ 1 จาก 2 แหล่งที่มีผลแล้ว ไม่นับอีก 2 แหล่งที่ยังไม่รู้ผล')
  })

  it('does not call a source fine before it has answered', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    open()
    const quiet = (await screen.findByText('ยังไม่ถูกเรียกใช้ช่วงนี้ (1)')).closest('details')!
    expect(within(quiet).getByText('ยังไม่มีข้อมูล')).toBeInTheDocument()
    expect(within(quiet).getByText('ยังไม่เคยได้ข้อมูล')).toBeInTheDocument()
    expect(within(quiet).getByText('จะมีผลเมื่อเปิดหน้า Macro')).toBeInTheDocument()
    expect(screen.getByText('ระบบตรวจไม่ได้ (1)')).toBeInTheDocument()
  })

  it('narrows the list to one page', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    open()
    await screen.findByText('ราคาหุ้น')
    fireEvent.change(screen.getByLabelText('หน้าเว็บ'), { target: { value: 'macro' } })
    expect(screen.queryByText('ราคาหุ้น')).not.toBeInTheDocument()
    expect(screen.getByText('ไม่พบปัญหาในแหล่งข้อมูลที่มีผลแล้ว 1 แหล่ง')).toBeInTheDocument()
  })

  it('does not say all is well while a source has just failed', async () => {
    const failing = source('macro.policy_rates', 'ดอกเบี้ยนโยบาย', { status: 'partial', last_ok_at: null })
    vi.spyOn(api, 'getDataHealth').mockResolvedValue({ ...HEALTH, problem_count: 0, sources: [failing] })
    open()
    expect(await screen.findByText('ยังไม่มีแหล่งที่ขัดข้องต่อเนื่อง มี 1 แหล่งที่เพิ่งสะดุด')).toBeInTheDocument()
    expect(screen.queryByText(/ไม่พบปัญหา/)).not.toBeInTheDocument()
    expect(screen.getByText('ล้มเหลว')).toBeInTheDocument()
  })

  it('does not say all is well when nothing has answered yet', async () => {
    const silent = source('macro.new', 'แหล่งใหม่', { status: 'unknown', last_ok_at: null, history: [DAY] })
    vi.spyOn(api, 'getDataHealth').mockResolvedValue({ ...HEALTH, problem_count: 0, sources: [silent] })
    open()
    expect(await screen.findByText('ยังไม่มีผลการดึงข้อมูลให้แสดง')).toBeInTheDocument()
    expect(screen.queryByText(/ไม่พบปัญหา/)).not.toBeInTheDocument()
  })

  it('says when the status itself cannot be loaded', async () => {
    vi.spyOn(api, 'getDataHealth').mockRejectedValue(new Error('x'))
    open()
    expect(await screen.findByRole('alert')).toHaveTextContent('โหลดสถานะข้อมูลไม่สำเร็จ')
    expect(screen.queryByText(/ไม่พบปัญหา/)).not.toBeInTheDocument()
  })
})

describe('AI work', () => {
  beforeEach(() => vi.restoreAllMocks())
  const CHECKS = {
    total_events: 64, resolved_rate: 0.9688, issue_counts: {},
    first_pass: { equity: { passed: 55, checked: 56 }, macro: { passed: 0, checked: 0 } },
    top_recurring_issues: [['COVERAGE_WARNING_INCOMPLETE', 5], ['บทสรุปสั้นเกินไป', 1]] as [string, number][],
  }

  it('opens from its tab and says in Thai what went wrong', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    vi.spyOn(api, 'getHarnessTelemetry').mockResolvedValue(CHECKS)
    open()
    fireEvent.click(screen.getByRole('tab', { name: 'คุณภาพงาน AI' }))
    expect((await screen.findByText('ยังไม่ผ่านหลังให้แก้')).parentElement).toHaveTextContent('2 ครั้ง')
    expect(screen.getByText('ผ่านเกณฑ์ให้ใช้ต่อ').parentElement).toHaveTextContent('62 ครั้ง')
    expect(screen.getByText('ให้มุมมองไม่ครบสินทรัพย์หลัก 5 กลุ่ม').closest('li')).toHaveTextContent('5 ครั้ง')
    expect(screen.getByText('บทสรุปสั้นเกินไป')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'บทวิเคราะห์หุ้น' }).parentElement).toHaveTextContent('98%')
    expect(screen.getByRole('heading', { name: 'มุมมองเศรษฐกิจ' }).parentElement).toHaveTextContent('ยังไม่มี %')
  })

  it('moves between tabs with the arrow keys', async () => {
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    vi.spyOn(api, 'getHarnessTelemetry').mockResolvedValue(CHECKS)
    open('/data-status?tab=ai')
    await screen.findByText('ปัญหาที่พบ')
    fireEvent.keyDown(screen.getByRole('tab', { name: 'คุณภาพงาน AI' }), { key: 'ArrowLeft' })
    expect(screen.getByRole('tab', { name: 'แหล่งข้อมูล' })).toHaveFocus()
    expect(await screen.findByText('ราคาหุ้น')).toBeInTheDocument()
  })

  it.each([
    ['the request fails', () => Promise.reject(new Error('x'))],
    ['the server cannot read its record', () => Promise.resolve({ ...CHECKS, total_events: 0, error: 'x' })],
  ])('says it could not load when %s', async (_, answer) => {
    vi.spyOn(api, 'getHarnessTelemetry').mockImplementation(answer)
    open('/data-status?tab=ai')
    expect(await screen.findByRole('alert')).toHaveTextContent('โหลดผลตรวจงาน AI ไม่สำเร็จ')
    expect(screen.queryByText(/ครั้ง/)).not.toBeInTheDocument()
  })

  it('does not call it fine before anything was checked', async () => {
    vi.spyOn(api, 'getHarnessTelemetry').mockResolvedValue({ total_events: 0, resolved_rate: 0, issue_counts: {}, top_recurring_issues: [], first_pass: CHECKS.first_pass })
    open('/data-status?tab=ai')
    expect(await screen.findByText('ยังไม่มีผลตรวจงาน AI')).toBeInTheDocument()
  })
})

function line(name: string, over: Partial<AiCostLineDTO> = {}): AiCostLineDTO {
  return { name, calls: 1, unpriced_calls: 0, tokens_in: 0, tokens_out: 0, cost: 0, real: 0, trial: 0, ...over }
}
const NEAR: AiBudgetDTO = { usd: 5, spent_usd: 4.2, used_pct: 84, level: 'near' }
const COSTS: AiCostsDTO = {
  month: '2027-01', this_month: '2027-01', months: ['2027-01', '2026-12'], counted_since: null, unreadable_lines: 0,
  total: line('2027-01', { calls: 40, unpriced_calls: 2, cost: 4.2, real: 1.2, trial: 3 }),
  by_task: [line('ผู้แข่งในสนามแข่งหุ้น', { calls: 30, cost: 4.195, real: 1.195, trial: 3 }), line('คัดข่าว', { calls: 8, cost: 0.005, real: 0.005 }), line('อื่น ๆ', { calls: 2, unpriced_calls: 2 })],
  by_model: [line('gemini-3.5-flash-lite', { calls: 40, unpriced_calls: 2, cost: 4.2, real: 1.2, trial: 3 })],
  by_day: [line('2027-01-04', { cost: 1.2, real: 1.2 }), line('2027-01-09', { cost: 3, trial: 3 })],
  budget: NEAR, thb_per_usd: 32, prices_checked_on: '2026-12-29', prices_are_old: false,
}

describe('AI costs', () => {
  beforeEach(() => vi.restoreAllMocks())

  it('shows the month, what cost most, what is not known and a warning near the budget', async () => {
    vi.spyOn(api, 'getAiCosts').mockResolvedValue(COSTS)
    open('/data-status?tab=cost')
    expect(await screen.findByRole('heading', { name: 'มกราคม 2027' })).toBeInTheDocument()
    expect(screen.getByText('ราว 134 บาท')).toBeInTheDocument()
    expect(screen.getByText('ใช้จริง $1.20 และทดลอง $3.00 จากการถาม AI 40 ครั้ง')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('ใกล้เต็มงบเดือนนี้แล้ว')
    expect(screen.getByText('คัดข่าว').closest('li')).toHaveTextContent('ไม่ถึง $0.01')
    expect(screen.getByText('อื่น ๆ').closest('li')).toHaveTextContent('ไม่รู้ราคา')
    expect(screen.getByText(/มี 2 ครั้งที่ไม่รู้ราคา/)).toBeInTheDocument()
    expect(screen.getByRole('img')).toHaveAccessibleName('ค่า AI รายวัน สูงสุดวันที่ 9 ม.ค. 2027 $3.00')
  })

  it('goes to the month before, which has no budget', async () => {
    const asked = vi.spyOn(api, 'getAiCosts').mockImplementation(async (month) =>
      month ? { ...COSTS, month, budget: null, counted_since: '2026-12-29' } : COSTS)
    open('/data-status?tab=cost')
    expect(await screen.findByRole('button', { name: 'เดือนถัดไป' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'เดือนก่อน' }))
    expect(await screen.findByRole('heading', { name: 'ธันวาคม 2026' })).toBeInTheDocument()
    expect(asked).toHaveBeenLastCalledWith('2026-12')
    expect(screen.queryByRole('button', { name: 'แก้งบ' })).not.toBeInTheDocument()
    expect(screen.getByText(/เริ่มจดเมื่อ 29 ธ.ค. 2026/)).toBeInTheDocument()
  })

  it('saves a budget, refuses a wrong one and tells the menu at once', async () => {
    vi.spyOn(api, 'getAiCosts').mockResolvedValue({ ...COSTS, budget: { usd: null, spent_usd: 4.2, used_pct: null, level: 'none' } })
    vi.spyOn(api, 'getAiBudget').mockResolvedValue({ usd: null, spent_usd: 4.2, used_pct: null, level: 'none' })
    vi.spyOn(api, 'getDataProblemCount').mockResolvedValue({ problem_count: 0 })
    const saved = vi.spyOn(api, 'setAiBudget').mockResolvedValue({ usd: 4, spent_usd: 4.2, used_pct: 105, level: 'over' })
    render(<MemoryRouter initialEntries={['/data-status?tab=cost']}><Sidebar /><SystemStatus /></MemoryRouter>)
    fireEvent.click(await screen.findByRole('button', { name: 'ตั้งงบ' }))
    const input = screen.getByLabelText('งบต่อเดือน (ดอลลาร์)')
    for (const wrong of ['', '0', '-1', '1e3', '10001']) {
      fireEvent.change(input, { target: { value: wrong } })
      fireEvent.click(screen.getByRole('button', { name: 'บันทึก' }))
      expect(screen.getByRole('alert')).toBeInTheDocument()
    }
    expect(saved).not.toHaveBeenCalled()
    fireEvent.change(input, { target: { value: '4' } })
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก' }))
    expect(await screen.findByRole('status')).toHaveTextContent('ใช้ครบงบเดือนนี้แล้ว AI ยังทำงานต่อ')
    expect(saved).toHaveBeenCalledWith(4)
    expect(screen.getByRole('link', { name: 'สถานะระบบ ค่า AI ใช้ไป 105% ของงบ' })).toHaveAttribute('href', '/data-status?tab=cost')
  })

  it('keeps what was typed when saving fails, and can stop using a budget', async () => {
    vi.spyOn(api, 'getAiCosts').mockResolvedValue(COSTS)
    const saved = vi.spyOn(api, 'setAiBudget').mockRejectedValueOnce(new Error('x')).mockResolvedValue({ usd: null, spent_usd: 4.2, used_pct: null, level: 'none' })
    open('/data-status?tab=cost')
    fireEvent.click(await screen.findByRole('button', { name: 'แก้งบ' }))
    fireEvent.click(screen.getByRole('button', { name: 'บันทึก' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('บันทึกงบไม่สำเร็จ')
    expect(screen.getByLabelText('งบต่อเดือน (ดอลลาร์)')).toHaveValue('5')
    fireEvent.click(screen.getByRole('button', { name: 'เลิกใช้งบ' }))
    expect(await screen.findByText('ยังไม่ได้ตั้งงบต่อเดือน')).toBeInTheDocument()
    expect(saved).toHaveBeenLastCalledWith(null)
  })

  it('says so when nothing was used or it cannot load', async () => {
    const asked = vi.spyOn(api, 'getAiCosts').mockResolvedValue({ ...COSTS, total: line('2027-01', { calls: 0 }), by_task: [], by_model: [], by_day: [] })
    open('/data-status?tab=cost')
    expect(await screen.findByText('ยังไม่มีการใช้ AI ในเดือนนี้')).toBeInTheDocument()
    cleanup()
    asked.mockRejectedValue(new Error('x'))
    open('/data-status?tab=cost')
    expect(await screen.findByRole('alert')).toHaveTextContent('โหลดค่า AI ไม่สำเร็จ')
  })

  it('moves through three tabs with the arrow keys', async () => {
    vi.spyOn(api, 'getAiCosts').mockResolvedValue(COSTS)
    vi.spyOn(api, 'getDataHealth').mockResolvedValue(HEALTH)
    open('/data-status?tab=cost')
    fireEvent.keyDown(screen.getByRole('tab', { name: 'ค่า AI' }), { key: 'ArrowRight' })
    expect(screen.getByRole('tab', { name: 'แหล่งข้อมูล' })).toHaveFocus()
    fireEvent.keyDown(screen.getByRole('tab', { name: 'แหล่งข้อมูล' }), { key: 'ArrowLeft' })
    expect(screen.getByRole('tab', { name: 'ค่า AI' })).toHaveFocus()
  })
})

describe('Sidebar', () => {
  beforeEach(() => vi.restoreAllMocks())

  it('names both the data problems and the AI budget', async () => {
    vi.spyOn(api, 'getDataProblemCount').mockResolvedValue({ problem_count: 1 })
    vi.spyOn(api, 'getAiBudget').mockResolvedValue(NEAR)
    render(<MemoryRouter><Sidebar /></MemoryRouter>)
    const link = await screen.findByRole('link', { name: 'สถานะระบบ มีแหล่งข้อมูลที่ต้องดู 1 แหล่ง ค่า AI ใช้ไป 84% ของงบ' })
    expect(link).toHaveAttribute('href', '/data-status')
    expect(link).toHaveTextContent('AI 84%')
  })

  it.each([[0, 'สถานะระบบ'], [2, 'สถานะระบบ มีแหล่งข้อมูลที่ต้องดู 2 แหล่ง']])('with %i problems the menu reads "%s"', async (count, name) => {
    const asked = vi.spyOn(api, 'getDataProblemCount').mockResolvedValue({ problem_count: count })
    vi.spyOn(api, 'getAiBudget').mockResolvedValue({ ...NEAR, used_pct: 79, level: 'ok' })
    render(<MemoryRouter><Sidebar /></MemoryRouter>)
    expect(await screen.findByRole('link', { name })).toHaveAttribute('href', '/data-status')
    expect(asked).toHaveBeenCalledTimes(1)
  })
})
