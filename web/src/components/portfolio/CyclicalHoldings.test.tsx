import { render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { ActualHoldingDTO, MarginCycleDTO } from '../../api/types'
import CyclicalHoldings from './CyclicalHoldings'

const holding = (symbol: string, market_value_thb: number, asset_type = 'Stock', market = 'US') =>
  ({ symbol, asset_type, market, market_value_thb }) as ActualHoldingDTO
const HOLDINGS = [
  holding('T01', 200), holding('T02', 100), holding('T03', 300), holding('T04', 0), holding('T05', 150, 'Stock', 'TH'),
  holding('FUND', 250, 'Fund'),
]
const answer = (profits: Record<string, string>, down: string[] = []) =>
  vi.spyOn(api, 'getMarginCycle').mockImplementation(async (ticker) => {
    if (down.includes(ticker)) throw new Error('down')
    return { ticker, is_cyclical: ticker in profits, earnings: { profit_now: profits[ticker] } } as MarginCycleDTO
  })
const show = (holdings = HOLDINGS) => render(<MemoryRouter><CyclicalHoldings holdings={holdings} /></MemoryRouter>)

afterEach(() => vi.restoreAllMocks())

it('tells the share of the whole portfolio and whose profit is above its usual one', async () => {
  const asked = answer({ T01: 'above_usual', T02: 'near_usual' })
  show()
  const box = await screen.findByRole('group', { name: 'หุ้นวัฏจักรในพอร์ต' })
  expect(box).toHaveTextContent('หุ้นวัฏจักร 30.0% ของพอร์ต T01, T02')
  expect(box).toHaveTextContent('กำไรสูงกว่าปกติ: T01 · P/E อาจดูถูกเกินจริง')
  expect(box).not.toHaveTextContent('ยังอ่านงบไม่ได้')
  expect(screen.getAllByRole('link', { name: 'T01' })[0]).toHaveAttribute('href', '/equity/T01')
  expect(asked.mock.calls.map(([ticker]) => ticker).sort()).toEqual(['T01', 'T02', 'T03'])
})

it('has no warning without a high profit, and names what could not be read', async () => {
  answer({ T01: 'loss' }, ['T03'])
  show()
  const box = await screen.findByRole('group', { name: 'หุ้นวัฏจักรในพอร์ต' })
  expect(box).toHaveTextContent('ยังอ่านงบไม่ได้: T03')
  expect(box).not.toHaveTextContent('กำไรสูงกว่าปกติ')
})

it('says nothing when none was found', async () => {
  const asked = answer({})
  const { container } = show()
  await waitFor(() => expect(asked).toHaveBeenCalledTimes(3))
  expect(container).toBeEmptyDOMElement()
})
