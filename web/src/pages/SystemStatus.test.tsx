import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import type { DataHealthDTO, DataSourceDTO } from '../api/types'
import Sidebar from '../components/Sidebar'
import SystemStatus from './SystemStatus'

vi.mock('../auth/useAuth', () => ({ useAuth: () => ({ logout: vi.fn() }) }))

const DAY = { day: '2026-12-24', ok: 0, empty: 0, saved: 0, suspect: 0, failed: 0 }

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

describe('Sidebar', () => {
  beforeEach(() => vi.restoreAllMocks())

  it.each([[0, 'สถานะระบบ'], [2, 'สถานะระบบ มีแหล่งข้อมูลที่ต้องดู 2 แหล่ง']])('with %i problems the menu reads "%s"', async (count, name) => {
    const asked = vi.spyOn(api, 'getDataProblemCount').mockResolvedValue({ problem_count: count })
    render(<MemoryRouter><Sidebar /></MemoryRouter>)
    expect(await screen.findByRole('link', { name })).toHaveAttribute('href', '/data-status')
    expect(asked).toHaveBeenCalledTimes(1)
  })
})
