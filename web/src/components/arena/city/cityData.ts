import type { ArenaContestantDTO, ArenaOverviewDTO, ArenaReplayDTO } from '../../../api/types'
import { lookOf } from '../arenaLabels'

export interface CityFloor {
  label: string
  /** Null for cash, which the table shows in dollars. */
  weightPct: number | null
  /** Share of the tower's height, 0 to 1 */
  share: number
}

export interface CityTower {
  id: string
  color: string
  /** Null before the first day is booked */
  gainPct: number | null
  /** Null when the holdings are not known; the tower is then drawn without floors */
  floors: CityFloor[] | null
  /** Held by the champion of the latest round, or of the whole season */
  cup?: 'round' | 'season' | null
}

export interface CityModel {
  towers: CityTower[]
  indexGainPct: number | null
  /** Lowest and highest gain there will be, so that a replay keeps one scale throughout */
  range?: { worst: number; best: number }
}

/** Shown before there is a season */
export const PLAYERS = ['ai-value', 'ai-growth', 'ai-quality', 'ai-macro', 'formula-quality', 'formula-value', 'monkey']

/** Names of the labels that do not belong to a tower */
export const INDEX_LABEL = '#index'
export const WORDS_LABEL = '#words'
export const floorLabel = (index: number): string => `#floor${index}`

const START_HEIGHT = 34
const LOWEST = 12
const HIGHEST = 72
/** Makes a lead of one point easy to see, while a tenth of a point still looks like nothing */
const MOST_PER_POINT = 8

/** Cash below this is what rounding left over, not a decision */
const SMALLEST_CASH = 0.01

/** The largest holding is at the bottom, cash on top. */
export const floorsOf = (book: ArenaContestantDTO): CityFloor[] | null =>
  floorsFrom(book.holdings.length > 0 ? book.holdings : book.ordered)

function floorsFrom(stocks: { symbol: string; weight_pct: number }[]): CityFloor[] | null {
  const floors: CityFloor[] = stocks
    .filter((s) => s.weight_pct > 0)
    .sort((a, b) => b.weight_pct - a.weight_pct)
    .map((s) => ({ label: s.symbol, weightPct: s.weight_pct, share: s.weight_pct / 100 }))
  const cash = 1 - floors.reduce((sum, floor) => sum + floor.share, 0)
  if (cash > SMALLEST_CASH) floors.push({ label: 'เงินสด', weightPct: null, share: cash })
  const total = floors.reduce((sum, floor) => sum + floor.share, 0)
  return total > 0 ? floors.map((floor) => ({ ...floor, share: floor.share / total })) : null
}

export const playersOf = (arena: ArenaOverviewDTO): string[] =>
  arena.players.length > 0 ? arena.players.map((p) => p.id) : PLAYERS

/** Who has the cup after `rounds` finished rounds */
function cupOf(arena: ArenaOverviewDTO, rounds: number, isOver: boolean): { id: string; cup: 'round' | 'season' } | null {
  if (isOver) {
    const [first, second] = arena.standings.filter((row) => row.kind !== 'benchmark')
    return first && first.place !== second?.place ? { id: first.id, cup: 'season' } : null
  }
  const id = arena.rounds[rounds - 1]?.champion
  return id ? { id, cup: 'round' } : null
}

export function cityModel(arena: ArenaOverviewDTO, books: Record<string, ArenaContestantDTO>): CityModel {
  const players = arena.standings.filter((row) => row.kind !== 'benchmark')
  const holder = cupOf(arena, arena.season?.rounds_finished ?? 0, arena.season?.status === 'finished')
  const rows = players.length > 0 ? players.map((row) => ({ id: row.id, gain: row.gain_pct })) : playersOf(arena).map((id) => ({ id, gain: null }))
  return {
    towers: rows
      .map(({ id, gain }) => {
        const book = books[id]
        return { id, color: lookOf(id).color, gainPct: gain, floors: book ? floorsOf(book) : null, cup: holder?.id === id ? holder.cup : null }
      })
      // A tower keeps its plot when the ranking changes
      .sort((a, b) => a.id.localeCompare(b.id)),
    indexGainPct: arena.standings.find((row) => row.id === 'spy')?.gain_pct ?? null,
  }
}

/** One scale for every tower and the index ring, so their heights can be compared. */
export function heightScale(model: CityModel): (gainPct: number | null) => number {
  const gains = [...model.towers.map((t) => t.gainPct), model.indexGainPct].filter((gain) => gain != null)
  const best = model.range?.best ?? Math.max(0, ...gains)
  const worst = model.range?.worst ?? Math.min(0, ...gains)
  const perPoint = Math.min(
    MOST_PER_POINT,
    best > 0 ? (HIGHEST - START_HEIGHT) / best : Infinity,
    worst < 0 ? (START_HEIGHT - LOWEST) / -worst : Infinity,
  )
  return (gainPct) => START_HEIGHT + (gainPct ?? 0) * perPoint
}

export interface ReplayDay {
  day: string
  model: CityModel
  storm: boolean
  headline: string | null
}

/** Sessions for which a storm and a headline stay, as on the live page */
const STORM_FOR = 3
const HEADLINE_FOR = 5

/** The city as it stood at the end of one day of the chart. */
export function replayDay(arena: ArenaOverviewDTO, replay: ArenaReplayDTO, index: number): ReplayDay | null {
  const { chart } = arena
  const day = chart?.days[index]
  if (!chart || !day) return null
  const players = playersOf(arena).filter((id) => chart.lines[id])
  const all = [...players, 'spy'].flatMap((id) => chart.lines[id] ?? [])
  const book = replay.books.filter((b) => b.fill_on <= day).at(-1)
  const begun = arena.rounds.filter((r) => r.fill_on <= day).length
  const isOver = arena.season?.status === 'finished' && index === chart.days.length - 1
  const holder = cupOf(arena, begun - 1, isOver)
  const recent = (sessions: number) => {
    const since = chart.days[Math.max(0, index - sessions)]!
    return replay.events.filter((e) => e.day >= since && e.day <= day)
  }
  const news = recent(HEADLINE_FOR).sort((a, b) => Number(a.storm) - Number(b.storm) || a.day.localeCompare(b.day)).at(-1)
  return {
    day,
    storm: recent(STORM_FOR).some((e) => e.storm),
    headline: news?.headline ?? null,
    model: {
      towers: players
        .map((id) => {
          const held = book?.holdings[id]
          return { id, color: lookOf(id).color, gainPct: chart.lines[id]![index]!, floors: held ? floorsFrom(held) : null, cup: holder?.id === id ? holder.cup : null }
        })
        .sort((a, b) => a.id.localeCompare(b.id)),
      indexGainPct: chart.lines.spy?.[index] ?? null,
      range: { worst: Math.min(0, ...all), best: Math.max(0, ...all) },
    },
  }
}
