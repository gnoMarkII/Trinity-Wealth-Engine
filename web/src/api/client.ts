// The only entrance to the server: one module per subject, put together here.
import { arenaApi } from './arena'
import { authApi } from './auth'
import { equityApi } from './equity'
import { fundsApi } from './funds'
import { investorApi } from './investor'
import { macroApi } from './macro'
import { managerApi } from './manager'
import { marketApi } from './market'
import { netWorthApi } from './netWorth'
import { portfolioApi } from './portfolio'
import { roundtableApi } from './roundtable'
import { screenerApi } from './screener'
import { statementsApi } from './statements'
import { systemApi } from './system'
import { workApi } from './work'

export { ApiError, apiCache, cachedGet, inFlightGet, invalidateApiCache, setUnauthorizedHandler } from './request'
export { streamAdvisorChat } from './manager'
export { streamRoundtableDebate } from './roundtable'
export type { RoundtableStreamCallbacks } from './roundtable'

export const api = {
  ...arenaApi,
  ...authApi,
  ...equityApi,
  ...fundsApi,
  ...investorApi,
  ...macroApi,
  ...managerApi,
  ...marketApi,
  ...netWorthApi,
  ...portfolioApi,
  ...roundtableApi,
  ...screenerApi,
  ...statementsApi,
  ...systemApi,
  ...workApi,

  prefetchEquityTicker: (ticker: string) => {
    if (!ticker) return
    void api.getEquityDetail(ticker).catch(() => {})
    void api.getEquityNews(ticker).catch(() => {})
  },
}
