import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../../api/client'
import type {
  FundConstituentsDTO,
  PvdFundSearchItemDTO,
  PvdPlanConfigDTO,
  PvdPlanConstraintsDTO,
  PvdRecommendationResponseDTO,
  PvdSelectableFundDTO,
} from '../../../api/types'
import { Toast } from '../../common/Toast'
import FundLookThroughDrawer, { type AvailableFundItem } from '../FundLookThroughDrawer'
import PvdAllocationAdvisorPanel from './PvdAllocationAdvisorPanel'
import PvdFundMenuPanel from './PvdFundMenuPanel'

interface Props {
  portfolioId: string
  externalSyncVersion?: number
  onMenuPersisted?: () => void
}

const DEFAULT_CONSTRAINTS: PvdPlanConstraintsDTO = {
  step_size_pct: 1,
  default_scope: 'total_wealth',
  default_strategy: 'macro_tilted',
  risk_profile: 'axis',
  included_portfolio_ids: null,
  min_active_weight_pct: 5,
  max_active_funds: 5,
  use_macro_tilt: true,
  switch_quota_per_year: null,
  min_switch_drift_pct: 5,
  monthly_contribution_thb: 0,
}

type AdvisorViewMode = 'quant' | 'ai'

function aiRecStorageKey(portfolioId: string): string {
  return `pvd_ai_recommendation:${portfolioId}`
}

function viewModeStorageKey(portfolioId: string): string {
  return `pvd_advisor_view_mode:${portfolioId}`
}

function readStoredAiRec(portfolioId: string): PvdRecommendationResponseDTO | null {
  try {
    const raw = window.localStorage.getItem(aiRecStorageKey(portfolioId))
    if (!raw) return null
    const parsed = JSON.parse(raw) as PvdRecommendationResponseDTO
    return parsed && parsed.mode === 'ai_assisted' ? parsed : null
  } catch {
    return null
  }
}

function writeStoredAiRec(portfolioId: string, rec: PvdRecommendationResponseDTO): void {
  try {
    window.localStorage.setItem(aiRecStorageKey(portfolioId), JSON.stringify(rec))
  } catch {
    // Ignore quota/private-mode storage errors
  }
}

function readStoredViewMode(portfolioId: string): AdvisorViewMode {
  try {
    const raw = window.localStorage.getItem(viewModeStorageKey(portfolioId))
    return raw === 'ai' ? 'ai' : 'quant'
  } catch {
    return 'quant'
  }
}

function writeStoredViewMode(portfolioId: string, mode: AdvisorViewMode): void {
  try {
    window.localStorage.setItem(viewModeStorageKey(portfolioId), mode)
  } catch {
    // Ignore quota/private-mode storage errors
  }
}

export default function PvdAllocationStudio({
  portfolioId,
  externalSyncVersion = 0,
  onMenuPersisted,
}: Props) {
  const [menu, setMenu] = useState<PvdPlanConfigDTO>({
    schema_version: 1,
    plan_name: '',
    funds: [],
    constraints: DEFAULT_CONSTRAINTS,
  })
  const [quantRecommendation, setQuantRecommendation] = useState<PvdRecommendationResponseDTO | null>(null)
  const [aiRecommendation, setAiRecommendation] = useState<PvdRecommendationResponseDTO | null>(() =>
    readStoredAiRec(portfolioId),
  )
  const [whatIfRecommendation, setWhatIfRecommendation] = useState<PvdRecommendationResponseDTO | null>(null)
  const [viewMode, setViewMode] = useState<AdvisorViewMode>(() =>
    readStoredAiRec(portfolioId) && readStoredViewMode(portfolioId) === 'ai' ? 'ai' : 'quant',
  )
  const [menuLoading, setMenuLoading] = useState(true)
  const [recLoading, setRecLoading] = useState(true)
  const [menuLoaded, setMenuLoaded] = useState(false)
  const [saving, setSaving] = useState(false)
  const [aiLoading, setAiLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [drawerFundCode, setDrawerFundCode] = useState<string | null>(null)
  const [constituentsCache, setConstituentsCache] = useState<Record<string, FundConstituentsDTO>>({})
  const [constituentsLoading, setConstituentsLoading] = useState<Record<string, boolean>>({})
  const [toast, setToast] = useState<{ message: string; type: 'info' | 'success' | 'error' } | null>(
    null,
  )

  const fetchIdRef = useRef(0)
  const menuRef = useRef<PvdPlanConfigDTO>(menu)
  const menuLoadedRef = useRef(false)
  const constituentsCacheRef = useRef<Record<string, FundConstituentsDTO>>({})
  const constituentsLoadingRef = useRef<Record<string, boolean>>({})

  const applyMenu = useCallback((nextMenu: PvdPlanConfigDTO, loaded?: boolean) => {
    menuRef.current = nextMenu
    setMenu(nextMenu)
    if (loaded !== undefined) {
      menuLoadedRef.current = loaded
      setMenuLoaded(loaded)
    }
  }, [])

  const loadInitial = useCallback(async () => {
    const myId = ++fetchIdRef.current
    const storedAi = readStoredAiRec(portfolioId)
    const storedMode = readStoredViewMode(portfolioId)
    setAiRecommendation(storedAi)
    setWhatIfRecommendation(null)
    setViewMode(storedAi && storedMode === 'ai' ? 'ai' : 'quant')
    setMenuLoading(true)
    setRecLoading(true)
    menuLoadedRef.current = false
    setMenuLoaded(false)
    setError(null)

    const menuPromise = api
      .getPvdMenu(portfolioId)
      .then((loadedMenu) => {
        if (fetchIdRef.current !== myId) return
        applyMenu(loadedMenu, true)
        setMenuLoading(false)
      })
      .catch((err: unknown) => {
        if (fetchIdRef.current !== myId) return
        setError(err instanceof Error ? err.message : 'ไม่สามารถโหลดรายชื่อกองทุน PVD ได้')
        setMenuLoading(false)
      })

    const recPromise = api
      .recommendPvdQuant({}, portfolioId)
      .then((loadedRec) => {
        if (fetchIdRef.current !== myId) return
        setQuantRecommendation(loadedRec)
        setRecLoading(false)
        const hasVaultAi = Boolean(loadedRec.ai_summary || Object.keys(loadedRec.ai_signals ?? {}).length > 0)
        if (!storedAi && hasVaultAi) {
          void api
            .recommendPvdAiAssisted({ force_refresh_ai: false }, portfolioId)
            .then((cachedAiRec) => {
              if (fetchIdRef.current !== myId || cachedAiRec.mode !== 'ai_assisted') return
              setAiRecommendation(cachedAiRec)
              writeStoredAiRec(portfolioId, cachedAiRec)
              if (storedMode === 'ai') {
                setViewMode('ai')
              }
            })
            .catch(() => {
              // Ignore silent vault hydration failures
            })
        }
      })
      .catch((err: unknown) => {
        if (fetchIdRef.current !== myId) return
        setError((prev) => prev ?? (err instanceof Error ? err.message : 'ไม่สามารถโหลดข้อมูลการจัดสรร PVD ได้'))
        setRecLoading(false)
      })

    await Promise.allSettled([menuPromise, recPromise])
  }, [applyMenu, portfolioId])

  useEffect(() => {
    void loadInitial()
  }, [loadInitial])

  useEffect(() => {
    if (externalSyncVersion > 0) {
      constituentsCacheRef.current = {}
      setConstituentsCache({})
      void loadInitial()
    }
  }, [externalSyncVersion, loadInitial])

  const persistAndRecompute = useCallback(
    async (nextMenu: PvdPlanConfigDTO, successToast?: string) => {
      const myId = ++fetchIdRef.current
      setSaving(true)
      setRecLoading(true)
      setError(null)
      applyMenu(nextMenu)
      try {
        const saved = await api.savePvdMenu(nextMenu, portfolioId)
        if (fetchIdRef.current !== myId) return
        applyMenu(saved, true)
        setSaving(false)
        onMenuPersisted?.()

        const rec = await api.recommendPvdQuant({}, portfolioId)
        if (fetchIdRef.current !== myId) return
        setQuantRecommendation(rec)
        setWhatIfRecommendation(null)
        setRecLoading(false)
        if (successToast) {
          setToast({ message: successToast, type: 'success' })
        }
      } catch (err: unknown) {
        if (fetchIdRef.current !== myId) return
        const msg = err instanceof Error ? err.message : 'บันทึกแผน PVD ไม่สำเร็จ'
        setError(msg)
        setToast({ message: msg, type: 'error' })
      } finally {
        if (fetchIdRef.current === myId) {
          setSaving(false)
          setRecLoading(false)
        }
      }
    },
    [applyMenu, onMenuPersisted, portfolioId],
  )

  const handleSaveFunds = async (nextFunds: PvdSelectableFundDTO[]) => {
    if (!menuLoadedRef.current) return
    constituentsCacheRef.current = {}
    setConstituentsCache({})
    await persistAndRecompute(
      { ...menuRef.current, funds: nextFunds },
      'อัปเดตรายการกองทุนและคำนวณสัดส่วนใหม่แล้ว',
    )
  }

  const openLookThroughDrawer = useCallback(async (fundCode: string) => {
    setDrawerFundCode(fundCode)
    if (
      !constituentsCacheRef.current[fundCode] &&
      !constituentsLoadingRef.current[fundCode] &&
      typeof api.getFundConstituents === 'function'
    ) {
      constituentsLoadingRef.current = { ...constituentsLoadingRef.current, [fundCode]: true }
      setConstituentsLoading((prev) => ({ ...prev, [fundCode]: true }))
      try {
        const matchedFund = menuRef.current.funds?.find((f) => f.fund_code === fundCode)
        const fetchSym = matchedFund?.proxy_symbol?.trim() || fundCode
        const res = await api.getFundConstituents(fetchSym, portfolioId)
        if (res) {
          const nextEntry = { ...res, symbol: fundCode }
          constituentsCacheRef.current = { ...constituentsCacheRef.current, [fundCode]: nextEntry }
          setConstituentsCache((prev) => ({ ...prev, [fundCode]: nextEntry }))
        }
      } catch (err) {
        console.warn('Could not fetch PVD fund constituents:', err)
      } finally {
        constituentsLoadingRef.current = { ...constituentsLoadingRef.current, [fundCode]: false }
        setConstituentsLoading((prev) => ({ ...prev, [fundCode]: false }))
      }
    }
  }, [portfolioId])

  const handleSaveProxyFromDrawer = async (
    fundCode: string,
    nextProxy: string | null,
    pickedItem?: PvdFundSearchItemDTO,
  ) => {
    const currentFunds = menuRef.current.funds ?? []
    const nextFunds: PvdSelectableFundDTO[] = currentFunds.map((f) =>
      f.fund_code === fundCode
        ? {
            ...f,
            proxy_symbol: nextProxy,
            ...(pickedItem
              ? {
                  asset_class: pickedItem.inferred_asset_class,
                  region: pickedItem.inferred_region,
                  fx_hedged: pickedItem.inferred_fx_hedged,
                  ...(pickedItem.inferred_equity_ratio != null
                    ? { equity_ratio_override: pickedItem.inferred_equity_ratio }
                    : {}),
                }
              : {}),
          }
        : f,
    )

    await persistAndRecompute(
      { ...menuRef.current, funds: nextFunds },
      'อัปเดต Proxy Mapping และคำนวณสัดส่วนใหม่แล้ว',
    )

    const nextCache = { ...constituentsCacheRef.current }
    delete nextCache[fundCode]
    constituentsCacheRef.current = nextCache
    setConstituentsCache(nextCache)

    if (typeof api.getFundConstituents === 'function') {
      api.invalidateFundApiCache?.()
      constituentsLoadingRef.current = { ...constituentsLoadingRef.current, [fundCode]: true }
      setConstituentsLoading((prev) => ({ ...prev, [fundCode]: true }))
      try {
        const refreshed = await api.getFundConstituents(nextProxy || fundCode, portfolioId, true)
        if (refreshed) {
          const nextEntry = { ...refreshed, symbol: fundCode }
          constituentsCacheRef.current = { ...constituentsCacheRef.current, [fundCode]: nextEntry }
          setConstituentsCache((prev) => ({ ...prev, [fundCode]: nextEntry }))
        }
      } catch (err) {
        console.warn('Could not refresh fund constituents after proxy change:', err)
      } finally {
        constituentsLoadingRef.current = { ...constituentsLoadingRef.current, [fundCode]: false }
        setConstituentsLoading((prev) => ({ ...prev, [fundCode]: false }))
      }
    }
  }

  const handleUpdateConstraints = async (nextConstraints: PvdPlanConstraintsDTO) => {
    if (!menuLoadedRef.current) return
    await persistAndRecompute({ ...menuRef.current, constraints: nextConstraints })
  }

  const handleSeed = async (preset: 'statement' | 'bblam_sinsa' | 'both') => {
    const myId = ++fetchIdRef.current
    setSaving(true)
    setRecLoading(true)
    setError(null)
    try {
      const seeded = await api.seedPvdMenu({ preset, overwrite: false }, portfolioId)
      if (fetchIdRef.current !== myId) return
      applyMenu(seeded, true)
      setMenuLoading(false)
      setSaving(false)
      onMenuPersisted?.()
      setToast({ message: 'ดึงฐานกองทุน PVD เข้าแผนแล้ว', type: 'success' })

      const rec = await api.recommendPvdQuant({}, portfolioId)
      if (fetchIdRef.current !== myId) return
      setQuantRecommendation(rec)
      setWhatIfRecommendation(null)
      setRecLoading(false)
    } catch (err: unknown) {
      if (fetchIdRef.current !== myId) return
      setError(err instanceof Error ? err.message : 'ดึงฐานกองทุน PVD ไม่สำเร็จ')
    } finally {
      if (fetchIdRef.current === myId) {
        setSaving(false)
        setRecLoading(false)
      }
    }
  }

  const handleRunAiAssisted = async (forceRefresh: boolean) => {
    const myId = ++fetchIdRef.current
    setAiLoading(true)
    setError(null)
    try {
      const rec = await api.recommendPvdAiAssisted({ force_refresh_ai: forceRefresh }, portfolioId)
      if (fetchIdRef.current !== myId) return
      setWhatIfRecommendation(null)
      if (rec.mode === 'ai_assisted') {
        setAiRecommendation(rec)
        writeStoredAiRec(portfolioId, rec)
        setViewMode('ai')
        writeStoredViewMode(portfolioId, 'ai')
      } else {
        setQuantRecommendation(rec)
        setViewMode('quant')
        writeStoredViewMode(portfolioId, 'quant')
      }
      setToast({
        message:
          rec.mode === 'ai_assisted'
            ? 'AI วิเคราะห์ข้อมูลในระบบและบันทึกผลจัดสัดส่วนไว้เรียบร้อยแล้ว'
            : 'ไม่สามารถเชื่อม AI ได้ชั่วคราว ใช้ผลคำนวณ Quant Baseline',
        type: rec.mode === 'ai_assisted' ? 'success' : 'info',
      })
    } catch (err: unknown) {
      if (fetchIdRef.current !== myId) return
      setToast({
        message: err instanceof Error ? err.message : 'เรียก AI Signal ไม่สำเร็จ',
        type: 'error',
      })
    } finally {
      if (fetchIdRef.current === myId) {
        setAiLoading(false)
      }
    }
  }

  const handleSimulateWhatIf = async (customWeightsPct: Record<string, number>) => {
    const myId = ++fetchIdRef.current
    setRecLoading(true)
    try {
      const rec = await api.recommendPvdQuant({ custom_weights_pct: customWeightsPct }, portfolioId)
      if (fetchIdRef.current !== myId) return
      setWhatIfRecommendation(rec)
    } catch (err: unknown) {
      if (fetchIdRef.current !== myId) return
      setToast({
        message: err instanceof Error ? err.message : 'จำลอง What-If ไม่สำเร็จ',
        type: 'error',
      })
    } finally {
      if (fetchIdRef.current === myId) {
        setRecLoading(false)
      }
    }
  }

  const handleResetWhatIf = async () => {
    const myId = ++fetchIdRef.current
    setWhatIfRecommendation(null)
    setRecLoading(true)
    try {
      const rec = await api.recommendPvdQuant({}, portfolioId)
      if (fetchIdRef.current !== myId) return
      setQuantRecommendation(rec)
    } finally {
      if (fetchIdRef.current === myId) {
        setRecLoading(false)
      }
    }
  }

  const handleChangeViewMode = (nextMode: AdvisorViewMode) => {
    setWhatIfRecommendation(null)
    if (nextMode === 'ai' && !aiRecommendation) {
      void handleRunAiAssisted(false)
      return
    }
    setViewMode(nextMode)
    writeStoredViewMode(portfolioId, nextMode)
  }

  const activeRecommendation =
    whatIfRecommendation ?? (viewMode === 'ai' && aiRecommendation ? aiRecommendation : quantRecommendation)
  const quantBaselineWeights =
    quantRecommendation?.existing_weights_pct ?? aiRecommendation?.quant_baseline_weights_pct ?? null
  const isAiStale = Boolean(
    aiRecommendation && quantRecommendation && aiRecommendation.state_hash !== quantRecommendation.state_hash,
  )

  const activeConstraints = menu.constraints ?? DEFAULT_CONSTRAINTS
  const activeFunds = menu.funds ?? []
  const availableLookThroughFunds = useMemo<AvailableFundItem[]>(
    () =>
      (menu.funds ?? []).map((f) => ({
        symbol: f.fund_code,
        name: f.display_name,
        asset_type: 'PVD',
      })),
    [menu.funds],
  )
  const drawerCurrentProxy = drawerFundCode
    ? activeFunds.find((f) => f.fund_code === drawerFundCode)?.proxy_symbol ?? null
    : null

  return (
    <div className="space-y-4">
      {error && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-semibold text-rose-800">
          {error}
        </div>
      )}

      <div className="flex flex-col 2xl:grid 2xl:grid-cols-12 gap-5 items-start">
        <div className="order-2 2xl:order-1 2xl:col-span-4 w-full min-w-0">
          <PvdFundMenuPanel
            portfolioId={portfolioId}
            funds={activeFunds}
            recommendations={activeRecommendation?.recommendations ?? []}
            stepSizePct={activeConstraints.step_size_pct ?? 1}
            loading={menuLoading}
            saving={saving}
            onSaveFunds={handleSaveFunds}
            onSeed={handleSeed}
            onInspectFund={(code) => void openLookThroughDrawer(code)}
          />
        </div>

        <div className="order-1 2xl:order-2 2xl:col-span-8 w-full min-w-0">
          <PvdAllocationAdvisorPanel
            portfolioId={portfolioId}
            constraints={activeConstraints}
            funds={activeFunds}
            recommendation={activeRecommendation}
            viewMode={viewMode}
            hasAiResult={Boolean(aiRecommendation)}
            isAiStale={isAiStale}
            quantBaselineWeights={quantBaselineWeights}
            loading={recLoading}
            aiLoading={aiLoading}
            controlsDisabled={!menuLoaded || saving}
            onUpdateConstraints={handleUpdateConstraints}
            onRunAiAssisted={handleRunAiAssisted}
            onChangeViewMode={handleChangeViewMode}
            onSimulateWhatIf={handleSimulateWhatIf}
            onResetWhatIf={handleResetWhatIf}
            onCopySuccess={(msg) => setToast({ message: msg, type: 'success' })}
            onNotify={(message, type) => setToast({ message, type })}
            onInspectFund={(code) => void openLookThroughDrawer(code)}
          />
        </div>
      </div>

      <FundLookThroughDrawer
        isOpen={Boolean(drawerFundCode)}
        onClose={() => setDrawerFundCode(null)}
        selectedFundSymbol={drawerFundCode}
        onSelectFund={(sym) => void openLookThroughDrawer(sym)}
        availableFunds={availableLookThroughFunds}
        constituentsData={drawerFundCode ? constituentsCache[drawerFundCode] : null}
        loading={drawerFundCode ? Boolean(constituentsLoading[drawerFundCode]) : false}
        portfolioId={portfolioId}
        isPvdFund={true}
        currentProxySymbol={drawerCurrentProxy}
        onSaveProxyMapping={handleSaveProxyFromDrawer}
        savingProxy={saving}
      />

      {toast && (
        <Toast
          message={toast.message}
          type={toast.type}
          onClose={() => setToast(null)}
        />
      )}
    </div>
  )
}
