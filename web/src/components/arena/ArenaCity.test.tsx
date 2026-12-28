import { useState } from 'react'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api/client'
import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaStandingDTO } from '../../api/types'
import ArenaCity from './ArenaCity'
import { createCity, type CityEvents } from './city/cityScene'
import type { DebateLine } from './debateLines'

vi.mock('./city/cityScene', () => ({ createCity: vi.fn() }))
vi.mock('../../api/client', () => ({ api: { getArenaContestant: vi.fn() } }))

const row = (id: string, gain: number, kind: ArenaStandingDTO['kind']): ArenaStandingDTO => ({
  id, name: id, kind, place: 1, value: 1, gain_pct: gain, excess_pct: 0, round_gain_pct: 0, worst_fall_pct: 0,
  beats_random_pct: 50, costs: 0, cash_pct: 0, rounds_won: 0, behind_monkey: false,
})
const arena: ArenaOverviewDTO = {
  weather: { storm: false, headline: null }, enabled: true, season: null, next_start: { practice: '2026-12-28', season: '2027-01-04' }, chart: null, halted: [],
  players: [{ id: 'ai-value', name: 'AI Value', kind: 'ai' }, { id: 'monkey', name: 'monkey', kind: 'monkey' }, { id: 'formula-value', name: 'v', kind: 'formula' }], rivals: [],
  rounds: [{ number: 1, month: '2027-01', fill_on: '2027-01-04', list_as_of: '2027-01-04', champion: null }],
  standings: [row('monkey', 5, 'monkey'), row('formula-value', -2, 'formula'), row('spy', 1, 'benchmark')],
}
const monkey: ArenaContestantDTO = {
  id: 'monkey', name: 'monkey', kind: 'monkey', value: 1, cash: 0, dividends: 0, costs: 0, stop_level_pct: null, stop_sold_all: false,
  holdings: [{ symbol: 'TST', name: 'Test Inc.', sector: null, shares: 1, price: 1, value: 1, weight_pct: 100, missing_sessions: 0, reason: '', cites: [] }],
  ordered: [], trades: [],
}
const city = { setData: vi.fn(), select: vi.fn(), setMood: vi.fn(), setHeadline: vi.fn(), talk: vi.fn(), zoom: vi.fn(), setCovered: vi.fn(), dispose: vi.fn() }
const onFail = vi.fn()

function Page({ line = null, weather = arena.weather }: { line?: DebateLine | null; weather?: ArenaOverviewDTO['weather'] }) {
  const [selected, setSelected] = useState<string | null>(null)
  return <ArenaCity arena={{ ...arena, weather }} version="1" selected={selected} onSelect={setSelected} line={line} header={<h1>สนาม</h1>} compact={false} onFail={onFail}><button type="button" onClick={() => setSelected(null)}>ดูทั้งเมือง</button></ArenaCity>
}
const events = () => vi.mocked(createCity).mock.calls.at(-1)![1] as CityEvents

describe('ArenaCity', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
    vi.mocked(createCity).mockReturnValue(city)
    vi.mocked(api.getArenaContestant).mockImplementation(async (id) => {
      if (id === 'monkey') return monkey
      throw new Error('offline')
    })
  })

  it('labels each tower with the return from the table and opens the one that is clicked', async () => {
    render(<Page />)
    await screen.findByRole('button', { name: 'กลางคืน' })
    placeLabels()
    expect(screen.getByRole('button', { name: /สูตร Value ?−2\.0%/ })).toBeInTheDocument()
    expect(screen.getByText('SPY +1.0%')).toBeInTheDocument()
    // The other contestants could not be read; their towers simply have no floors
    await waitFor(() => expect(city.setData.mock.lastCall![0].towers.map((t: { floors: unknown }) => t.floors === null)).toEqual([true, false]))
    await userEvent.click(screen.getByRole('button', { name: /ลิงปาเป้า ?\+5\.0%/ }))
    expect(city.select).toHaveBeenLastCalledWith('monkey')
    expect(screen.getByText('TST 100.0%')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'ดูทั้งเมือง' }))
    expect(city.select).toHaveBeenLastCalledWith(null)
  })

  it('puts the speaker on the stage at night and goes back afterwards', async () => {
    const { rerender } = render(<Page line={{ speaker: 'ai-value', symbol: 'TST', stance: 'against', text: 'หนี้สูง', cites: [] }} />)
    await waitFor(() => expect(city.talk).toHaveBeenLastCalledWith([{ id: 'ai-value', color: '#c2263c' }], 'ai-value'))
    expect(city.setMood).toHaveBeenLastCalledWith('night')
    expect(screen.getByText(/หนี้สูง/)).toBeInTheDocument()
    rerender(<Page />)
    expect(city.talk).toHaveBeenLastCalledWith([{ id: 'ai-value', color: '#c2263c' }], null)
    expect(city.setMood).toHaveBeenLastCalledWith('dusk')
  })

  it('storms after a market event until the user picks another sky, and flies the news', async () => {
    render(<Page weather={{ storm: true, headline: 'ตลาดแกว่งแรง' }} />)
    expect(await screen.findByRole('button', { name: 'พายุ' })).toHaveAttribute('aria-pressed', 'true')
    expect(city.setMood).toHaveBeenLastCalledWith('storm')
    expect(city.setHeadline).toHaveBeenLastCalledWith('ตลาดแกว่งแรง')
    await userEvent.click(screen.getByRole('button', { name: 'กลางวัน' }))
    expect(city.setMood).toHaveBeenLastCalledWith('day')
  })

  it('offers no storm on a quiet day', async () => {
    render(<Page />)
    expect(await screen.findByRole('button', { name: 'ยามเย็น' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.queryByRole('button', { name: 'พายุ' })).not.toBeInTheDocument()
  })

  it('cleans up every city it made', async () => {
    for (let i = 1; i <= 2; i += 1) {
      const { unmount } = render(<Page />)
      await screen.findByRole('button', { name: 'กลางคืน' })
      unmount()
      expect(createCity).toHaveBeenCalledTimes(i)
      expect(city.dispose).toHaveBeenCalledTimes(i)
    }
    // Switched off before the city has loaded: none is built
    render(<Page />).unmount()
    await import('./city/cityScene')
    expect(createCity).toHaveBeenCalledTimes(2)
  })

  it('reports a city that cannot be built or is lost later', async () => {
    vi.mocked(createCity).mockImplementationOnce(() => { throw new Error('no WebGL') })
    const { unmount } = render(<Page />)
    await waitFor(() => expect(onFail).toHaveBeenCalledTimes(1))
    unmount()
    render(<Page />)
    await screen.findByRole('button', { name: 'กลางคืน' })
    events().onLost()
    expect(onFail).toHaveBeenCalledTimes(2)
  })
})

/** The scene normally moves the labels into view */
function placeLabels() {
  for (const key of ['monkey', 'formula-value', '#index']) events().onPlace(key, { x: 1, y: 1, order: 1 })
}
