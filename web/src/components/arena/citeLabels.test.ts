import { expect, it } from 'vitest'
import { citeText } from './citeLabels'

it.each([
  ['pe', 19.5, 'P/E 19.5'],
  ['eps_estimate_change_30d_pct', -24, 'ประมาณการกำไรใน 30 วัน −24%'],
  ['insider_net_buying_usd_m', -85, 'ผู้บริหารซื้อสุทธิ −$85 ล้าน'],
  ['valuation.base_target_usd', 123, 'ราคาประเมินกรณีกลาง $123'],
  ['statements.revenue_usd_m_2026', 6000, 'รายได้ ปี 2026 $6,000 ล้าน'],
  ['treasury_10y_minus_2y_pts', 0.45, 'พันธบัตร 10 ปีลบ 2 ปี 0.45 จุด'],
  ['peers.Rule of 40 [%]', 47, 'Rule of 40 [%] 47'],
])('%s reads as %s', (name, value, text) => expect(citeText({ name, value })).toBe(text))
