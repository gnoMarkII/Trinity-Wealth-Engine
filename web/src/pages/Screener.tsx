import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../api/client'
import type { ActualWatchlistStateDTO, FundHeldRankingDTO, PortfolioFitDTO, PortfolioMetaDTO, ScreenerRankingDTO, ScreenerStockDTO } from '../api/types'
import { Toast } from '../components/common/Toast'
import RunEquityAnalysisModal from '../components/equity/RunEquityAnalysisModal'
import WatchlistModal, { type WatchlistDraft } from '../components/portfolio/Modals/WatchlistModal'
import BuzzTab from '../components/screener/BuzzTab'
import ScreenerMap from '../components/screener/ScreenerMap'
import ScreenerTable from '../components/screener/ScreenerTable'
import WatchlistTab from '../components/screener/WatchlistTab'
import { RECIPES, SECTORS, isRecipe, reasonLabel, symbolKey } from '../components/screener/screenerLabels'
import Button from '../components/ui/Button'
import { AlertTriangleIcon, RefreshIcon } from '../components/ui/AppIcons'
import { TopLoadingRibbon } from '../components/ui/FlowSkeleton'
import SegmentedControl from '../components/ui/SegmentedControl'
import { usePageVisibility } from '../hooks/usePageVisibility'
import { formatThaiShortDate } from '../lib/dateFormat'

const VIEW_OPTIONS = [
  { key: 'table', label: 'ตาราง' },
  { key: 'map', label: 'แผนที่' },
]
const POLL_MS = 5_000
const RECIPE_OPTIONS = Object.entries(RECIPES).map(([key, { label }]) => ({ key, label }))
const SELECT_CLASS =
  'rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-section-accent/45'

type ToastState = { message: string; type?: 'success' | 'error'; actionLabel?: string; onAction?: () => void }

function watchlistDraft(stock: ScreenerStockDTO, ranking: ScreenerRankingDTO): WatchlistDraft {
  return {
    symbol: stock.symbol,
    asset_type: 'Stock',
    target_currency: 'USD',
    notes: `คัดจากสูตร${RECIPES[ranking.recipe].label} ${ranking.recipe_version} อันดับ ${stock.rank} วันที่ ${formatThaiShortDate(ranking.as_of)}`,
    source_refs: [stock.tracking_ref],
    ask_reason: true,
  }
}

function Counts({ title, counts }: { title: string; counts?: Record<string, number> }) {
  const rows = Object.entries(counts ?? {}).sort((a, b) => b[1] - a[1])
  if (rows.length === 0) return null
  return (
    <div>
      <h3 className="font-bold text-slate-800">{title}</h3>
      <ul className="mt-1.5 space-y-1">
        {rows.map(([name, count]) => (
          <li key={name} className="flex justify-between gap-4">
            <span>{reasonLabel(name)}</span>
            <span className="font-mono tabular-nums">{count.toLocaleString()}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** Says how much of the funds is behind the list, and which of their stocks it cannot show. */
function FundHoldingsNote({ held, recipeLabel }: { held: FundHeldRankingDTO; recipeLabel: string }) {
  const leftOut = held.left_out ?? []
  const known = Math.round(held.fund_holdings_known_pct ?? 0)
  return (
    <>
      {held.has_funds && (
        <p className="text-xs text-slate-600">
          รายชื่อไม่ครบ เพราะกองทุนเปิดเผยหุ้นที่ถือราว {known}% ของเงินในกองทุน อันดับยังเทียบกับหุ้นทั้งตลาด
        </p>
      )}
      {held.has_funds && (held.funds_read_pct ?? 100) < 100 && (
        <p role="alert" className="text-xs font-semibold text-amber-900">
          อ่านข้อมูลกองทุนได้ {Math.floor(held.funds_read_pct ?? 0)}% ของเงินในกองทุน หุ้นบางตัวอาจหายไปจากรายการนี้
        </p>
      )}
      {leftOut.length > 0 && (
        <details className="rounded-2xl border border-edge bg-white px-4 py-3 text-xs text-slate-700">
          <summary className="cursor-pointer font-semibold text-slate-800">
            หุ้นในกองทุนที่ไม่มีอันดับในสูตร{recipeLabel} ({leftOut.length})
          </summary>
          <ul className="mt-2 space-y-1.5">
            {leftOut.map((s) => (
              <li key={`${s.symbol}:${s.name}`} className="flex flex-wrap justify-between gap-x-4">
                <span><strong className="text-slate-900">{s.symbol}</strong> {s.name} · {s.through_funds.join(', ')}</span>
                <span>{reasonLabel(s.reason)}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </>
  )
}

export default function Screener() {
  const [searchParams, setSearchParams] = useSearchParams()
  const portfolioId = searchParams.get('portfolio') || 'default'
  const tabParam = searchParams.get('tab')
  const tab = tabParam === 'watchlist' || tabParam === 'buzz' ? tabParam : 'search'
  const showWatchlist = tab === 'watchlist'
  const [portfolios, setPortfolios] = useState<PortfolioMetaDTO[]>([])
  const [watchlist, setWatchlist] = useState<ActualWatchlistStateDTO | 'failed' | null>(null)
  const [toast, setToast] = useState<ToastState | null>(null)
  const portfolioRef = useRef(portfolioId)
  portfolioRef.current = portfolioId
  const watchlistRequest = useRef(0)

  const setParam = useCallback(
    (name: string, value: string) =>
      setSearchParams(
        (current) => {
          const next = new URLSearchParams(current)
          if (value) next.set(name, value)
          else next.delete(name)
          return next
        },
        { replace: true },
      ),
    [setSearchParams],
  )

  useEffect(() => {
    api.listPortfolios().then(setPortfolios).catch(() => setPortfolios([]))
  }, [])

  const loadWatchlist = useCallback(async () => {
    const id = ++watchlistRequest.current
    setWatchlist(null)
    try {
      const state = await api.getActualWatchlist(portfolioId)
      if (watchlistRequest.current === id) setWatchlist(state)
    } catch {
      if (watchlistRequest.current === id) setWatchlist('failed')
    }
  }, [portfolioId])
  useEffect(() => void loadWatchlist(), [loadWatchlist])

  /** An answer for a portfolio that is no longer shown is dropped, and a load that is still running gives way to it. */
  const applyWatchlist = (changedPortfolio: string, state: ActualWatchlistStateDTO) => {
    if (portfolioRef.current !== changedPortfolio) return
    watchlistRequest.current++
    setWatchlist(state)
  }

  const items = watchlist && watchlist !== 'failed' ? watchlist.items : null
  const watchlisted = useMemo(() => new Set(items?.map((i) => symbolKey(i.symbol))), [items])

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2.5">
        <span id="screener-tab" className="sr-only">ส่วนของหน้า</span>
        <SegmentedControl
          options={[
            { key: 'search', label: 'ค้นหาหุ้น' },
            { key: 'buzz', label: 'คนพูดถึง' },
            { key: 'watchlist', label: items ? `Watchlist (${items.length})` : 'Watchlist' },
          ]}
          value={tab}
          onChange={(v) => setParam('tab', v === 'search' ? '' : v)}
          ariaLabelledby="screener-tab"
        />
        {tab !== 'buzz' && portfolios.length > 1 && (
          <select aria-label="พอร์ต" value={portfolioId} onChange={(e) => setParam('portfolio', e.target.value)} className={SELECT_CLASS}>
            {portfolios.map((p) => <option key={p.id} value={p.id}>พอร์ต: {p.name}</option>)}
          </select>
        )}
      </div>

      {watchlist === 'failed' && tab !== 'buzz' && (
        <div role="alert" className="flex flex-wrap items-center gap-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          <span>
            <strong>โหลด Watchlist ไม่สำเร็จ</strong>
            {!showWatchlist && ' หุ้นที่มีอยู่แล้วอาจไม่ขึ้นเครื่องหมาย'}
          </span>
          <Button size="sm" variant="secondary" onClick={() => void loadWatchlist()}>โหลด Watchlist อีกครั้ง</Button>
        </div>
      )}

      {tab === 'buzz' && <BuzzTab />}
      {tab === 'search' && (
        <StockSearch
          portfolioId={portfolioId}
          watchlisted={watchlisted}
          searchParams={searchParams}
          setParam={setParam}
          setToast={setToast}
          onWatchlistChanged={applyWatchlist}
        />
      )}
      {showWatchlist && watchlist === null && <TopLoadingRibbon label="กำลังโหลด Watchlist..." />}
      {showWatchlist && watchlist && watchlist !== 'failed' && (
        <WatchlistTab
          key={portfolioId}
          portfolioId={portfolioId}
          items={watchlist.items}
          lastUpdated={watchlist.last_updated}
          onSuccess={(state) => applyWatchlist(portfolioId, state)}
        />
      )}
      {toast && <Toast key={toast.message} {...toast} onClose={() => setToast(null)} />}
    </div>
  )
}

interface StockSearchProps {
  portfolioId: string
  watchlisted: ReadonlySet<string>
  searchParams: URLSearchParams
  setParam: (name: string, value: string) => void
  setToast: (toast: ToastState) => void
  onWatchlistChanged: (portfolioId: string, state: ActualWatchlistStateDTO) => void
}

function StockSearch({ portfolioId, watchlisted, searchParams, setParam, setToast, onWatchlistChanged }: StockSearchProps) {
  const navigate = useNavigate()
  const isVisible = usePageVisibility()
  const recipeParam = searchParams.get('recipe')
  const recipe = isRecipe(recipeParam) ? recipeParam : 'quality'
  const sector = searchParams.get('sector') ?? ''

  const fundsOnly = searchParams.get('held') === 'funds'

  const showMap = searchParams.get('view') === 'map'

  const [openStock, setOpenStock] = useState<{ list: string; symbol: string } | null>(null)
  const [ranking, setRanking] = useState<ScreenerRankingDTO | FundHeldRankingDTO | null>(null)
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  const [starting, setStarting] = useState(false)
  const [draft, setDraft] = useState<WatchlistDraft | null>(null)
  const [analyzing, setAnalyzing] = useState<string | null>(null)
  // The key says which portfolio and list a result belongs to, so an old one is never shown for a new choice.
  const [fit, setFit] = useState<{ key: string; result: PortfolioFitDTO | null } | null>(null)
  const requestRef = useRef(0)

  // Only the fund filter depends on the portfolio.
  const heldBy = fundsOnly ? portfolioId : null
  const load = useCallback(async () => {
    const id = ++requestRef.current
    try {
      const result = await (heldBy ? api.getFundHeldRanking(recipe, sector || undefined, heldBy) : api.getScreenerRanking(recipe, sector || undefined))
      if (requestRef.current !== id) return
      setRanking(result)
      setFailed(false)
    } catch {
      if (requestRef.current === id) setFailed(true)
    } finally {
      if (requestRef.current === id) setLoading(false)
    }
  }, [recipe, sector, heldBy])

  useEffect(() => {
    setLoading(true)
    void load()
  }, [load])

  const working = ranking?.status === 'building' || !!ranking?.refreshing
  useEffect(() => {
    if (!working || !isVisible) return
    const timer = window.setInterval(() => void load(), POLL_MS)
    return () => window.clearInterval(timer)
  }, [working, isVisible, load])

  const refresh = async () => {
    setStarting(true)
    try {
      await api.refreshScreener()
      await load()
    } catch {
      setToast({ message: 'เริ่มอัปเดตไม่สำเร็จ', type: 'error' })
    } finally {
      setStarting(false)
    }
  }

  const retry = () => {
    setLoading(true)
    void load()
  }

  // Results of the previous choice stay out of sight, so a rank is never read under the wrong recipe.
  const ready = !loading && !failed && ranking?.status === 'ready' ? ranking : null
  const dividendPaused = recipe === 'dividend' && ready?.dividend_growth_as_of === null
  const held = ready && 'has_funds' in ready ? (ready as FundHeldRankingDTO) : null
  const stocks = ready?.stocks ?? []
  const symbols = stocks.map((s) => s.symbol).join(',')
  const fitKey = symbols && `${portfolioId}|${ready?.built_at}|${symbols}`
  useEffect(() => {
    if (!fitKey) return
    let cancelled = false
    api
      .getScreenerPortfolioFit(symbols.split(','), portfolioId)
      .then((result) => !cancelled && setFit({ key: fitKey, result }))
      .catch(() => !cancelled && setFit({ key: fitKey, result: null }))
    return () => {
      cancelled = true
    }
  }, [fitKey, symbols, portfolioId])
  // Details stay open only within the list they were opened in.
  const listKey = `${recipe}:${sector}:${heldBy ?? ''}`
  const open = openStock?.list === listKey ? openStock.symbol : null
  const currentFit = fit?.key === fitKey ? fit : null
  const dropped = useMemo(() => Object.entries(ready?.dropped ?? {}), [ready])

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-lg font-extrabold tracking-tight text-slate-900">ค้นหาหุ้นสหรัฐ</h1>
          <p className="mt-0.5 text-xs text-slate-600">
            จัดอันดับโดยเทียบกับหุ้นใน sector เดียวกัน เพื่อหารายชื่อที่ควรศึกษาต่อ ไม่ใช่คำแนะนำซื้อ
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-600">
          {ready?.as_of && <span>ข้อมูลวันที่ {formatThaiShortDate(ready.as_of)} · สูตร {ready.recipe_version}</span>}
          <Button variant="secondary" size="sm" onClick={refresh} disabled={starting || working}>
            <span className="flex items-center gap-1.5">
              <RefreshIcon className={`h-3.5 w-3.5 ${working ? 'animate-spin' : ''}`} aria-hidden="true" />
              {working ? 'กำลังอัปเดต' : 'อัปเดตข้อมูล'}
            </span>
          </Button>
        </div>
      </header>

      <div className="flex flex-wrap items-center gap-2.5">
        <span id="screener-recipe" className="sr-only">สูตรคัดหุ้น</span>
        <SegmentedControl options={RECIPE_OPTIONS} value={recipe} onChange={(v) => setParam('recipe', v)} ariaLabelledby="screener-recipe" />
        <select aria-label="Sector" value={sector} onChange={(e) => setParam('sector', e.target.value)} className={SELECT_CLASS}>
          <option value="">ทุก sector</option>
          {Object.entries(SECTORS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
        <label className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-800">
          <input
            type="checkbox"
            checked={fundsOnly}
            onChange={(e) => setParam('held', e.target.checked ? 'funds' : '')}
            className="h-4 w-4 accent-sky-700"
          />
          เฉพาะหุ้นที่กองทุนของฉันถือ
        </label>
      </div>

      <p className="text-xs text-slate-700">{RECIPES[recipe].description}</p>

      {ready && !ready.returns_proven && (
        <p className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <AlertTriangleIcon className="mt-px h-4 w-4 shrink-0" aria-hidden="true" />
          <span><strong>ยังไม่พิสูจน์ผลตอบแทน:</strong> อันดับบอกลักษณะของหุ้นวันนี้ ยังไม่มีหลักฐานว่าสูตรนี้ชนะตลาด</span>
        </p>
      )}
      {ready && recipe === 'dividend' && ready.dividend_growth_as_of && ready.dividend_growth_as_of !== ready.as_of && (
        <p className="text-xs font-semibold text-amber-900">
          จำนวนปีที่ปันผลโตใช้ข้อมูลวันที่ {formatThaiShortDate(ready.dividend_growth_as_of)} เพราะ Yahoo ส่งข้อมูลล่าสุดมาไม่ครบ ส่วนอื่นเป็นข้อมูลล่าสุด
        </p>
      )}
      {ready && dividendPaused && (
        <p role="status" className="text-xs font-semibold text-amber-900">
          พักสูตรปันผลไว้ก่อน เพราะ Yahoo ส่งประวัติการจ่ายปันผลมาไม่พอ สูตรอื่นยังอัปเดตตามปกติ
        </p>
      )}
      {ready?.refresh_error && !working && (
        <p role="alert" className="text-xs font-semibold text-rose-700">
          อัปเดตล่าสุดไม่สำเร็จ กำลังแสดงข้อมูลวันที่ {formatThaiShortDate(ready.as_of)}
        </p>
      )}

      {loading && <TopLoadingRibbon label="กำลังโหลดอันดับหุ้น..." />}
      {!loading && !failed && ranking?.status === 'building' && (
        <TopLoadingRibbon label="กำลังสร้างอันดับครั้งแรก ใช้เวลาประมาณ 2-3 นาที หน้านี้จะแสดงผลเอง" />
      )}
      {!loading && failed && (
        <div role="alert" className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-center text-sm text-rose-800">
          <p className="font-bold">{fundsOnly ? 'โหลดหุ้นที่กองทุนของคุณถือไม่สำเร็จ' : 'โหลดอันดับหุ้นไม่สำเร็จ'}</p>
          <p className="mt-1 text-xs">แหล่งข้อมูลอาจไม่พร้อมใช้งานชั่วคราว</p>
          <Button className="mt-3" size="sm" variant="secondary" onClick={fundsOnly ? retry : refresh} disabled={starting}>ลองใหม่</Button>
        </div>
      )}

      {ready && stocks.length === 0 && !dividendPaused && (
        <p className="rounded-2xl border border-dashed border-edge bg-white p-8 text-center text-sm text-slate-600">
          {held && !held.has_funds
            ? 'พอร์ตนี้ยังไม่มีกองทุน'
            : held
              ? `ไม่มีหุ้นที่กองทุนของคุณถือในอันดับของสูตร${RECIPES[recipe].label}${sector ? 'ใน sector นี้' : ''}`
              : `ไม่มีหุ้นใน sector นี้ที่ผ่านเกณฑ์ขั้นต่ำของสูตร${RECIPES[recipe].label}`}
        </p>
      )}
      {ready && stocks.length > 0 && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <p className="text-xs text-slate-600">
              แสดง {stocks.length} จาก {ready.ranked_count.toLocaleString()} ตัวที่จัดอันดับได้ · "ผ่านเกณฑ์" คืออยู่ใน 20% แรกของ sector และคงอยู่จนกว่าจะหลุด 35% แรก
            </p>
            <span id="screener-view" className="sr-only">มุมมอง</span>
            <SegmentedControl
              options={VIEW_OPTIONS}
              value={showMap ? 'map' : 'table'}
              onChange={(v) => setParam('view', v === 'map' ? v : '')}
              ariaLabelledby="screener-view"
            />
          </div>
          {showMap && <ScreenerMap stocks={stocks} selected={open} onSelect={(symbol) => setOpenStock({ list: listKey, symbol })} />}
          {(!showMap || open) && <ScreenerTable
            stocks={showMap ? stocks.filter((s) => s.symbol === open) : stocks}
            open={open}
            onOpenChange={(symbol) => setOpenStock(symbol ? { list: listKey, symbol } : null)}
            watchlisted={watchlisted}
            portfolioFit={currentFit?.result ?? null}
            portfolioFitFailed={currentFit?.result === null}
            onAddToWatchlist={(s) => setDraft(watchlistDraft(s, ready))}
            onAnalyze={(s) => setAnalyzing(s.symbol)}
          />}
        </>
      )}

      {held && <FundHoldingsNote held={held} recipeLabel={RECIPES[recipe].label} />}

      {!!currentFit?.result?.written_exclusions.length && (
        <details className="rounded-2xl border border-edge bg-white px-4 py-3 text-xs text-slate-700">
          <summary className="cursor-pointer font-semibold text-slate-800">ข้อห้ามในหลักลงทุนของคุณที่ต้องดูเอง</summary>
          <p className="mt-2">ระบบตรวจให้ได้เฉพาะชื่อหุ้นและ sector ข้อที่เขียนเป็นข้อความต้องพิจารณาเอง</p>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            {currentFit.result.written_exclusions.map((text) => <li key={text}>{text}</li>)}
          </ul>
        </details>
      )}

      {ready && (
        <details className="rounded-2xl border border-edge bg-white px-4 py-3 text-xs text-slate-700">
          <summary className="cursor-pointer font-semibold text-slate-800">หุ้นที่ไม่อยู่ในอันดับ และหุ้นที่เพิ่งหลุดเกณฑ์</summary>
          <div className="mt-3 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
            <Counts title={`ไม่เข้าสูตร${RECIPES[recipe].label} (ทุก sector)`} counts={ready.not_ranked} />
            <Counts title="ไม่นำมาเทียบตั้งแต่แรก" counts={ready.excluded} />
            <div>
              <h3 className="font-bold text-slate-800">หลุดเกณฑ์ใน 30 วัน</h3>
              <p className="mt-1.5">
                {dropped.length === 0 ? 'ยังไม่มี' : dropped.map(([symbol, on]) => `${symbol} (${formatThaiShortDate(on)})`).join(', ')}
              </p>
            </div>
          </div>
        </details>
      )}

      {draft && (
        <WatchlistModal
          portfolioId={portfolioId}
          initialDraft={draft}
          onClose={() => setDraft(null)}
          onSuccess={(state) => {
            onWatchlistChanged(portfolioId, state)
            setToast({ message: `เพิ่ม ${draft.symbol} เข้า Watchlist แล้ว`, type: 'success' })
          }}
        />
      )}
      {analyzing && (
        <RunEquityAnalysisModal
          initialTicker={analyzing}
          initialMarket="US"
          onClose={() => setAnalyzing(null)}
          onDispatched={(jobId, cardId, ticker) => {
            const params = new URLSearchParams({ view: 'kanban', job: jobId })
            if (cardId) params.set('card', cardId)
            setToast({
              message: `ส่งคำขอวิเคราะห์ ${ticker} แล้ว กดยอมรับใน Kanban ก่อนเริ่มรัน`,
              actionLabel: 'ไปที่ Kanban',
              onAction: () => navigate(`/manager?${params.toString()}`),
            })
          }}
        />
      )}
    </div>
  )
}
