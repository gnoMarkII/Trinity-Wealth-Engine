// The simulated stock league.
import { request } from './request'

export const arenaApi = {
  getArena: () => request<import('./types').ArenaOverviewDTO>('/api/arena'),

  getArenaContestant: (id: string) =>
    request<import('./types').ArenaContestantDTO>(`/api/arena/contestants/${encodeURIComponent(id)}`),

  getArenaTalk: (round: number) => request<import('./types').ArenaTalkDTO>(`/api/arena/rounds/${round}/talk`),

  getArenaHistory: () => request<import('./types').ArenaHistoryDTO>('/api/arena/history'),

  getArenaTrail: (season: number, round: number, who: string) =>
    request<import('./types').ArenaTrailDTO>(`/api/arena/history/${season}/rounds/${round}/${encodeURIComponent(who)}`),

  getArenaStockTrail: (season: number, who: string, symbol: string) =>
    request<import('./types').ArenaStockTrailDTO>(`/api/arena/history/${season}/stocks/${encodeURIComponent(who)}/${encodeURIComponent(symbol)}`),

  getArenaEvents: () => request<import('./types').ArenaEventsDTO>('/api/arena/events'),

  getArenaCalendar: (month?: string) =>
    request<import('./types').ArenaCalendarDTO>(`/api/arena/calendar${month ? `?month=${month}` : ''}`),

  seeToArenaData: (wish: import('./types').ArenaReadinessRequest) =>
    request<void>('/api/arena/readiness', { method: 'POST', body: JSON.stringify(wish) }),

  runArena: () => request<void>('/api/arena/run', { method: 'POST' }),

  getArenaReview: () => request<import('./types').ArenaReviewDTO>('/api/arena/review'),

  announceArenaNews: (news: { title: string; detail: string; link: string }) =>
    request<import('./types').ArenaNewsDTO>('/api/arena/events', { method: 'POST', body: JSON.stringify(news) }),

  guessArenaRound: (guess: import('./types').ArenaGuessRequest) =>
    request<import('./types').ArenaGuessedDTO>('/api/arena/predictions', { method: 'POST', body: JSON.stringify(guess) }),

  startArenaSeason: (practice: boolean) =>
    request<import('./types').ArenaStartedDTO>('/api/arena/season', { method: 'POST', body: JSON.stringify({ practice }) }),

  stopArenaSeason: () => request<void>('/api/arena/season/stop', { method: 'POST' }),

  settleArenaStock: (settlement: { symbol: string; price: string; source: string }) =>
    request<import('./types').ArenaSettlementDTO>('/api/arena/settlements', { method: 'POST', body: JSON.stringify(settlement) }),
}
