import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import type { CompanyProfileDTO } from '../../api/types'
import { Advantage } from './Advantage'

type Past = NonNullable<CompanyProfileDTO['advantage']>
const RETURNS = [20, 16, 15, 14.6, -4.4, 31]
const PAST: Past = {
  level: 'clear', high_pct: 15, high_years: 4, high_years_without_goodwill: 4, is_estimate: false, is_falling: false, margin_middle_pct: 26.4, margin_lowest_pct: -2.1, sector_percentile: 96.97,
  years: RETURNS.map((return_pct, i) => ({ end: `${2022 + i}-01-31`, fiscal_year: 2021 + i, return_pct })),
}
const show = (more: Partial<Past> = {}) => render(<Advantage past={{ ...PAST, ...more }} />).container

describe('Advantage', () => {
  it('gives a level with the years behind it and up to when they go', () => {
    const box = show()
    expect(screen.getByText('เห็นชัดในตัวเลข')).toHaveClass('text-emerald-800')
    expect(box).toHaveTextContent('ถึง 15% ใน 4 จาก 6 ปี · เส้นประคือ 15% · ข้อมูลถึงปีบัญชี 2026 (สิ้นสุด 31 ม.ค. 2027)')
    expect(within(screen.getByRole('list', { name: 'ผลตอบแทนต่อเงินทุนรายปี' })).getAllByRole('listitem').map((l) => l.textContent)).toEqual([
      '20%2021', '16%2022', '15%2023', '14.6%2024', '−4%2025', '31%2026',
    ])
    expect(box).toHaveTextContent('ปีกลาง ๆ 26.4% ปีที่ต่ำสุด −2.1%')
    expect(box).toHaveTextContent('ดีกว่า 97% ของหุ้นสหรัฐฯ')
    expect(box).not.toHaveTextContent('ลดลงมาก')
    expect(box).toHaveTextContent('22 จาก 34 บริษัท')
    expect(box).not.toHaveTextContent('ค่าความนิยม')
    expect(box).not.toHaveTextContent('โดยประมาณ')
    expect(show({ is_estimate: true })).toHaveTextContent('ใช้กำไรดำเนินงานโดยประมาณ')
  })

  it('does not call a low return a lack of advantage, and tells of a fall', () => {
    const box = show({ level: 'not_seen', high_years_without_goodwill: 6, is_falling: true, sector_percentile: null, margin_middle_pct: null, margin_lowest_pct: null })
    expect(screen.getByText('ไม่เห็นในตัวเลข')).not.toHaveClass('text-emerald-800')
    expect(box).toHaveTextContent('ไม่ได้แปลว่าไม่มี')
    expect(box).toHaveTextContent('ถ้าไม่นับค่าความนิยมจากการซื้อกิจการ จะถึง 15% ใน 6 จาก 6 ปี (ไม่มีผลต่อระดับ)')
    expect(box).toHaveTextContent('15 จาก 79 บริษัท')
    expect(box).toHaveTextContent('3 ปีล่าสุดลดลงมาก')
    expect(box).not.toHaveTextContent('ในกลุ่มเดียวกัน')
    expect(box).not.toHaveTextContent('ปีที่ต่ำสุด')
  })

  it('sets the figures against the opinion of the AI and labels it', () => {
    const opinion = { origins: ['brand', 'cost'] as const, reason_th: 'ชื่อที่ลูกค้าไว้ใจ' }
    const box = show({ opinion: { ...opinion, origins: [...opinion.origins] } })
    const said = screen.getByRole('region', { name: /ความเห็นของ AI/ })
    expect(said).toHaveTextContent('แบรนด์ · ต้นทุนต่ำกว่าชื่อที่ลูกค้าไว้ใจตัวเลขไปทางเดียวกัน: ผลตอบแทนถึง 15% ใน 4 จาก 6 ปี และกำไรดำเนินงานต่อรายได้ปีกลาง ๆ 26.4%')
    expect(said).toHaveTextContent('ไม่มีผลต่อระดับ')
    expect(box).toHaveTextContent('เห็นชัดในตัวเลข')
  })

  it.each([['some', 'ยืนยันได้บางส่วน'], ['not_seen', 'ยังไม่ยืนยัน']] as const)('does not claim support at the level %s', (level, words) => {
    show({ level, opinion: { origins: ['network'], reason_th: 'ผู้ใช้เยอะ' } })
    expect(screen.getByRole('region', { name: /ความเห็นของ AI/ })).toHaveTextContent(words)
  })

  it('does not read an unclear opinion as no advantage, and shows none when there is none', () => {
    show({ opinion: { origins: [], reason_th: '' } })
    expect(screen.getByRole('region', { name: /ความเห็นของ AI/ })).toHaveTextContent('ไม่ได้แปลว่าไม่มี')
    expect(show().textContent).not.toContain('ความเห็นของ AI')
  })

  it.each([['few_years', 'ไม่ถึง 7 ปี'], ['no_measure', 'ธนาคารและประกัน']] as const)('says why there is no level: %s', (level, reason) => {
    const box = show({ level })
    expect(box).toHaveTextContent(reason)
    expect(screen.queryByRole('list')).toBeNull()
  })
})
