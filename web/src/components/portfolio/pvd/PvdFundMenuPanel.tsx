import { useEffect, useMemo, useState } from 'react'
import { api } from '../../../api/client'
import type {
  PvdFundRecommendationDTO,
  PvdFundSearchItemDTO,
  PvdSelectableFundDTO,
} from '../../../api/types'
import { PHONE_QUERY, useMediaQuery } from '../../../hooks/useMediaQuery'
import Modal from '../../ui/Modal'
import { ASSET_CLASS_LABELS, ASSET_CLASS_OPTIONS, FX_HEDGE_LABELS } from './pvdLabels'
import PvdProxySearchInput from './PvdProxySearchInput'

interface Props {
  portfolioId: string
  funds: PvdSelectableFundDTO[]
  recommendations: PvdFundRecommendationDTO[]
  stepSizePct: number
  loading?: boolean
  saving: boolean
  onSaveFunds: (nextFunds: PvdSelectableFundDTO[]) => Promise<void>
  onSeed: (preset: 'statement' | 'bblam_sinsa' | 'both') => Promise<void>
  onInspectFund?: (fundCode: string) => void
}

type FundSortMode = 'original' | 'name_asc' | 'name_desc' | 'code_asc' | 'code_desc' | 'weight_desc'

const QUICK_SEARCH_CHIPS = [
  'B-ASEAN',
  'B-CHINE-EQ',
  'B-NIPPON',
  'B-INNOTECH',
  'B-USPASSIVE',
  'B-VIETNAM',
  'B-INFRA',
  'SCBS&P500',
]

function inferPvdCodeFromSearch(rawQuery: string, fallbackSymbol: string): string {
  const clean = rawQuery.trim().toUpperCase().replace(/\s+/g, '_')
  if (/^(?:PVD_|SINSA[_-]|K_|SCB_|KF_)[A-Z0-9_-]+$/.test(clean)) {
    return clean.startsWith('SINSA') ? `PVD_${clean}` : clean
  }
  return fallbackSymbol
}

export default function PvdFundMenuPanel({
  portfolioId,
  funds,
  recommendations,
  stepSizePct,
  loading = false,
  saving,
  onSaveFunds,
  onSeed,
  onInspectFund,
}: Props) {
  const [expandedCode, setExpandedCode] = useState<string | null>(null)
  const [sortMode, setSortMode] = useState<FundSortMode>('original')
  const [filterQuery, setFilterQuery] = useState('')
  // Twenty tall cards on a phone, so they wait behind a button there
  const phone = useMediaQuery(PHONE_QUERY)
  const [listOpen, setListOpen] = useState(false)
  const [confirmDeleteCode, setConfirmDeleteCode] = useState<string | null>(null)
  const [showAddModal, setShowAddModal] = useState(false)
  const [showBulkModal, setShowBulkModal] = useState(false)

  // Add-Fund Modal State
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<PvdFundSearchItemDTO[]>([])
  const [searching, setSearching] = useState(false)
  const [addCode, setAddCode] = useState('')
  const [addName, setAddName] = useState('')
  const [addProxy, setAddProxy] = useState('')
  const [addAssetClass, setAddAssetClass] = useState('EQUITY_GLOBAL')
  const [addRegion, setAddRegion] = useState('Global')
  const [addFxHedged, setAddFxHedged] = useState<'hedged' | 'unhedged' | 'thb' | 'unknown'>('unknown')
  const [addEquityRatio, setAddEquityRatio] = useState<string>('')
  const [addError, setAddError] = useState<string | null>(null)

  // Bulk Paste Modal State
  const [bulkText, setBulkText] = useState('')
  const [bulkParsing, setBulkParsing] = useState(false)
  const [bulkPreview, setBulkPreview] = useState<PvdSelectableFundDTO[] | null>(null)
  const [bulkUnmatched, setBulkUnmatched] = useState<string[]>([])
  const [bulkError, setBulkError] = useState<string | null>(null)

  useEffect(() => {
    if (!showAddModal) return
    const trimmed = searchQuery.trim()
    if (!trimmed) {
      setSearchResults([])
      return
    }
    let cancelled = false
    const timer = setTimeout(() => {
      setSearching(true)
      api
        .searchPvdProxyFunds(trimmed, 12)
        .then((items) => {
          if (!cancelled) setSearchResults(items)
        })
        .catch(() => {
          if (!cancelled) setSearchResults([])
        })
        .finally(() => {
          if (!cancelled) setSearching(false)
        })
    }, 220)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [searchQuery, showAddModal])

  const recByCode = useMemo(
    () => new Map(recommendations.map((r) => [r.fund_code, r])),
    [recommendations],
  )
  const displayedFunds = useMemo(() => {
    const q = filterQuery.trim().toLowerCase()
    const base = q
      ? funds.filter(
          (f) =>
            f.fund_code.toLowerCase().includes(q) ||
            f.display_name.toLowerCase().includes(q) ||
            (f.proxy_symbol ?? '').toLowerCase().includes(q),
        )
      : funds
    if (sortMode === 'original') return base
    const copy = [...base]
    copy.sort((a, b) => {
      if (sortMode === 'name_asc') {
        return a.display_name.localeCompare(b.display_name, 'th') || a.fund_code.localeCompare(b.fund_code, 'en')
      }
      if (sortMode === 'name_desc') {
        return b.display_name.localeCompare(a.display_name, 'th') || a.fund_code.localeCompare(b.fund_code, 'en')
      }
      if (sortMode === 'code_asc') {
        return a.fund_code.localeCompare(b.fund_code, 'en')
      }
      if (sortMode === 'code_desc') {
        return b.fund_code.localeCompare(a.fund_code, 'en')
      }
      const wa = recByCode.get(a.fund_code)?.current_weight_pct ?? 0
      const wb = recByCode.get(b.fund_code)?.current_weight_pct ?? 0
      return wb - wa || a.fund_code.localeCompare(b.fund_code, 'en')
    })
    return copy
  }, [filterQuery, funds, recByCode, sortMode])

  const includeCount = funds.filter((f) => (f.selection_mode ?? 'include') === 'include').length
  const lockCount = funds.filter((f) => f.selection_mode === 'lock').length
  const excludeCount = funds.filter((f) => f.selection_mode === 'exclude').length

  const updateFund = (code: string, patch: Partial<PvdSelectableFundDTO>) => {
    const next = funds.map((f) => (f.fund_code === code ? { ...f, ...patch } : f))
    void onSaveFunds(next)
  }

  const removeFund = (code: string) => {
    setConfirmDeleteCode(null)
    const next = funds.filter((f) => f.fund_code !== code)
    void onSaveFunds(next)
  }

  const openAddModal = () => {
    setSearchQuery('')
    setSearchResults([])
    setAddCode('')
    setAddName('')
    setAddProxy('')
    setAddAssetClass('EQUITY_GLOBAL')
    setAddRegion('Global')
    setAddFxHedged('unknown')
    setAddEquityRatio('')
    setAddError(null)
    setShowAddModal(true)
  }

  const handlePickSearchItem = (item: PvdFundSearchItemDTO) => {
    setAddCode(inferPvdCodeFromSearch(searchQuery, item.symbol))
    setAddName(item.name)
    setAddProxy(item.symbol)
    setAddAssetClass(item.inferred_asset_class)
    setAddRegion(item.inferred_region)
    setAddFxHedged(item.inferred_fx_hedged)
    setAddEquityRatio(
      item.inferred_equity_ratio !== null && item.inferred_equity_ratio !== undefined
        ? String(item.inferred_equity_ratio)
        : '',
    )
    setAddError(null)
  }

  const handleUseCustomFromQuery = () => {
    const clean = searchQuery.trim().toUpperCase().replace(/\s+/g, '_')
    if (!clean) return
    const nextCode = clean.startsWith('SINSA') && !clean.startsWith('PVD_') ? `PVD_${clean}` : clean
    setAddCode(nextCode)
    setAddName((prev) => prev || clean)
    setAddProxy('')
    setAddError(null)
  }

  const handleConfirmAdd = async () => {
    const cleanCode = addCode.trim().toUpperCase()
    const cleanName = addName.trim()
    if (!cleanCode || !cleanName) {
      setAddError('กรุณาระบุรหัสกองทุนและชื่อกองทุน')
      return
    }
    if (funds.some((f) => f.fund_code === cleanCode)) {
      setAddError(`มีกองทุน ${cleanCode} อยู่ในรายการแล้ว`)
      return
    }
    const parsedEqRatio =
      addAssetClass === 'MIXED' && addEquityRatio.trim() !== ''
        ? Math.max(0, Math.min(1, Number(addEquityRatio)))
        : null

    const newFund: PvdSelectableFundDTO = {
      fund_code: cleanCode,
      display_name: cleanName,
      proxy_symbol: addProxy.trim().toUpperCase() || null,
      asset_class: addAssetClass,
      region: addRegion.trim() || 'Global',
      fx_hedged: addFxHedged,
      selection_mode: 'include',
      min_weight_pct: 0,
      max_weight_pct: 100,
      equity_ratio_override: Number.isFinite(parsedEqRatio as number) ? parsedEqRatio : null,
    }
    await onSaveFunds([...funds, newFund])
    setShowAddModal(false)
  }

  const openBulkModal = () => {
    setBulkText('')
    setBulkPreview(null)
    setBulkUnmatched([])
    setBulkError(null)
    setShowBulkModal(true)
  }

  const handleParseBulk = async () => {
    if (!bulkText.trim()) {
      setBulkError('กรุณาวางรายชื่อกองทุนอย่างน้อย 1 บรรทัด')
      return
    }
    setBulkParsing(true)
    setBulkError(null)
    try {
      const res = await api.bulkParsePvdMenu(bulkText, portfolioId)
      setBulkPreview(res.parsed_funds ?? [])
      setBulkUnmatched(res.unmatched_lines ?? [])
    } catch (err: unknown) {
      setBulkError(err instanceof Error ? err.message : 'ไม่สามารถวิเคราะห์รายชื่อได้')
    } finally {
      setBulkParsing(false)
    }
  }

  const handleImportBulk = async () => {
    if (!bulkPreview || bulkPreview.length === 0) return
    const existingCodes = new Set(funds.map((f) => f.fund_code))
    const newItems = bulkPreview.filter((f) => !existingCodes.has(f.fund_code))
    if (newItems.length > 0) {
      await onSaveFunds([...funds, ...newItems])
    }
    setShowBulkModal(false)
  }

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3 min-w-0">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-extrabold text-slate-900">รายการกองทุนที่ธนาคารให้เลือก</h2>
            {saving && <span className="text-[11px] font-semibold text-sky-600">กำลังบันทึก...</span>}
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            {loading && funds.length === 0
              ? 'กำลังโหลดรายชื่อกองทุน...'
              : `ทั้งหมด ${funds.length} กอง · รวม ${includeCount} · ล็อก ${lockCount} · ไม่รวม ${excludeCount}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => void onSeed('both')}
            disabled={saving || loading}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
          >
            ดึงฐานกองทุน
          </button>
          <button
            type="button"
            onClick={openBulkModal}
            disabled={saving || loading}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
          >
            วางหลายกอง
          </button>
          <button
            type="button"
            onClick={openAddModal}
            disabled={saving || loading}
            className="rounded-lg bg-sky-600 px-2.5 py-1.5 text-xs font-bold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            + เพิ่มกองทุน
          </button>
        </div>
      </div>

      {phone && funds.length > 0 && (
        <button
          type="button"
          aria-expanded={listOpen}
          onClick={() => setListOpen(!listOpen)}
          className="w-full rounded-lg border border-slate-200 text-xs font-semibold text-slate-700 hover:bg-slate-50"
        >
          {listOpen ? 'ซ่อนรายการกองทุน' : `ดูและปรับกองทุนทั้ง ${funds.length} กอง`}
        </button>
      )}

      {/* Loading / Empty state */}
      {funds.length === 0 && loading ? (
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-6 text-center space-y-2 animate-pulse">
          <p className="text-xs font-semibold text-slate-500">กำลังโหลดรายชื่อกองทุน PVD...</p>
        </div>
      ) : funds.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-5 text-center space-y-2">
          <p className="text-xs text-slate-600">
            ยังไม่มีรายชื่อกองทุนในแผน PVD — กด <strong>ดึงฐานกองทุน</strong> จาก Statement/Preset หรือ{' '}
            <strong>+ เพิ่มกองทุน</strong> ที่ธนาคารมีให้เลือกได้เลย
          </p>
          <div className="flex flex-wrap justify-center gap-2">
            <button
              type="button"
              onClick={() => void onSeed('statement')}
              disabled={saving || loading}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              ดึงเฉพาะที่ถือใน Statement
            </button>
            <button
              type="button"
              onClick={() => void onSeed('bblam_sinsa')}
              disabled={saving || loading}
              className="rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-sky-800 hover:bg-sky-100 disabled:opacity-50"
            >
              ใช้ Preset BBLAM SINSA (8 กอง)
            </button>
          </div>
        </div>
      ) : phone && !listOpen ? null : (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 min-w-0 flex-1">
              <span className="text-[11px] font-medium text-slate-500 shrink-0">
                แสดง {displayedFunds.length} กองทุน
              </span>
              <input
                type="search"
                aria-label="ค้นหากองทุนในเมนู"
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
                placeholder="ค้นหารหัสหรือชื่อกองทุน..."
                className="w-full sm:w-52 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 placeholder:text-slate-400 focus:border-sky-500 focus:outline-none"
              />
            </div>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
              <span>เรียงตาม:</span>
              <select
                aria-label="เรียงลำดับกองทุน"
                value={sortMode}
                onChange={(e) => setSortMode(e.target.value as FundSortMode)}
                className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs font-semibold text-slate-700 focus:border-sky-500 focus:outline-none"
              >
                <option value="original">เรียงตามลำดับเดิม</option>
                <option value="code_asc">รหัสกองทุน (A → Z)</option>
                <option value="code_desc">รหัสกองทุน (Z → A)</option>
                <option value="name_asc">ชื่อกองทุน (ก-ฮ / A-Z)</option>
                <option value="name_desc">ชื่อกองทุน (ฮ-ก / Z-A)</option>
                <option value="weight_desc">สัดส่วนเดิม (มาก → น้อย)</option>
              </select>
            </label>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 2xl:grid-cols-1 gap-2.5">
          {displayedFunds.map((fund) => {
            const rec = recByCode.get(fund.fund_code)
            const currentPct = rec?.current_weight_pct ?? 0
            const mode = fund.selection_mode ?? 'include'
            const isExcluded = mode === 'exclude'
            const isLocked = mode === 'lock'
            const isExpanded = expandedCode === fund.fund_code
            const fxLabel = FX_HEDGE_LABELS[fund.fx_hedged ?? 'unknown']

            return (
              <div
                key={fund.fund_code}
                className={`rounded-xl border p-3.5 space-y-2 transition ${
                  isExcluded ? 'border-slate-200 bg-slate-50/80 opacity-75' : 'border-slate-200 bg-white'
                }`}
              >
                {/* Top row */}
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-mono text-[13px] font-bold text-slate-900">{fund.fund_code}</span>
                      <button
                        type="button"
                        onClick={() => setExpandedCode(isExpanded ? null : fund.fund_code)}
                        title="คลิกเพื่อแก้ Proxy Finnomena"
                        className={
                          fund.proxy_symbol
                            ? 'rounded bg-sky-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-sky-800 border border-sky-200 hover:bg-sky-100'
                            : 'rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-500 hover:bg-slate-100'
                        }
                      >
                        {fund.proxy_symbol || 'Custom'}
                      </button>
                      <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px] text-slate-600">
                        {ASSET_CLASS_LABELS[fund.asset_class ?? 'EQUITY_GLOBAL'] ?? fund.asset_class}
                      </span>
                      <span className="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-500">
                        {fxLabel}
                      </span>
                    </div>
                    <p className="mt-0.5 truncate text-xs text-slate-600">{fund.display_name}</p>
                  </div>

                  <div className="shrink-0 text-right">
                    <div className="text-xs text-slate-500">
                      เดิม <span className="font-mono font-bold tabular-nums text-slate-800">{currentPct}%</span>
                    </div>
                    {confirmDeleteCode === fund.fund_code ? (
                      <div className="mt-1 flex items-center justify-end gap-1.5">
                        <button
                          type="button"
                          disabled={saving || loading}
                          onClick={() => removeFund(fund.fund_code)}
                          className="rounded bg-rose-600 px-1.5 py-0.5 text-[11px] font-bold text-white hover:bg-rose-700 disabled:opacity-50"
                        >
                          ยืนยันลบ
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteCode(null)}
                          className="rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[11px] font-semibold text-slate-600 hover:bg-slate-50"
                        >
                          ยกเลิก
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        disabled={saving || loading}
                        onClick={() => {
                          if (currentPct > 0) {
                            setConfirmDeleteCode(fund.fund_code)
                          } else {
                            removeFund(fund.fund_code)
                          }
                        }}
                        className="mt-0.5 text-[11px] font-semibold text-rose-600 hover:underline disabled:opacity-50"
                      >
                        ลบ
                      </button>
                    )}
                  </div>
                </div>

                {/* 3-State Control Row */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2">
                  <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => updateFund(fund.fund_code, { selection_mode: 'include', locked_weight_pct: null })}
                      aria-pressed={mode === 'include'}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${
                        mode === 'include'
                          ? 'bg-sky-600 text-white shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      รวม
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        updateFund(fund.fund_code, {
                          selection_mode: 'lock',
                          locked_weight_pct: fund.locked_weight_pct ?? (currentPct > 0 ? Math.round(currentPct) : 10),
                        })
                      }
                      aria-pressed={isLocked}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${
                        isLocked
                          ? 'bg-amber-500 text-white shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      ล็อก %
                    </button>
                    <button
                      type="button"
                      onClick={() => updateFund(fund.fund_code, { selection_mode: 'exclude', locked_weight_pct: null })}
                      aria-pressed={isExcluded}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${
                        isExcluded
                          ? 'bg-rose-600 text-white shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      ไม่รวม
                    </button>
                  </div>

                  <div className="flex items-center gap-2">
                    {isLocked && (
                      <label className="inline-flex items-center gap-1 text-xs">
                        <span className="text-slate-500">ล็อกที่</span>
                        <input
                          type="number"
                          aria-label={`ล็อกสัดส่วน ${fund.fund_code}`}
                          min={0}
                          max={100}
                          step={stepSizePct}
                          defaultValue={fund.locked_weight_pct ?? 10}
                          onBlur={(e) => {
                            const val = Math.max(0, Math.min(100, Number(e.target.value) || 0))
                            updateFund(fund.fund_code, { locked_weight_pct: val })
                          }}
                          className="w-16 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-right font-mono text-xs tabular-nums"
                        />
                        <span>%</span>
                      </label>
                    )}

                    {isExcluded && currentPct > 0 && (
                      <span className="rounded bg-rose-50 px-2 py-0.5 text-[11px] font-bold text-rose-700 border border-rose-200">
                        จะแนะนำสับเปลี่ยนออก 0%
                      </span>
                    )}

                    {onInspectFund && (
                      <button
                        type="button"
                        onClick={() => onInspectFund(fund.fund_code)}
                        aria-label={`ดูไส้ใน ${fund.fund_code}`}
                        className="rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-semibold text-sky-700 hover:bg-sky-100"
                      >
                        ดูไส้ใน
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setExpandedCode(isExpanded ? null : fund.fund_code)}
                      className="text-[11px] font-semibold text-slate-500 hover:text-slate-800"
                    >
                      {isExpanded ? 'ซ่อน' : 'เพิ่มเติม'}
                    </button>
                  </div>
                </div>

                {/* Collapsible Advanced Overrides */}
                {isExpanded && (
                  <div className="grid grid-cols-2 gap-2 border-t border-slate-100 pt-2 text-xs">
                    <div className="col-span-2 space-y-1">
                      <span className="text-[11px] font-semibold text-slate-600">
                        Proxy Finnomena (สำหรับดึงไส้ใน & NAV)
                      </span>
                      <PvdProxySearchInput
                        value={fund.proxy_symbol ?? ''}
                        fundCode={fund.fund_code}
                        disabled={saving || loading}
                        saving={saving}
                        onSave={(nextProxy, pickedItem) =>
                          updateFund(fund.fund_code, {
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
                          })
                        }
                      />
                    </div>

                    <label className="space-y-0.5">
                      <span className="text-[11px] text-slate-500">FX Hedge</span>
                      <select
                        value={fund.fx_hedged ?? 'unknown'}
                        onChange={(e) =>
                          updateFund(fund.fund_code, {
                            fx_hedged: e.target.value as 'hedged' | 'unhedged' | 'thb' | 'unknown',
                          })
                        }
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                      >
                        <option value="hedged">ป้องกันความเสี่ยง (Hedged)</option>
                        <option value="unhedged">ไม่ป้องกันฯ (Unhedged)</option>
                        <option value="thb">สินทรัพย์ไทย (THB)</option>
                        <option value="unknown">ไม่ระบุ</option>
                      </select>
                    </label>

                    <label className="space-y-0.5">
                      <span className="text-[11px] text-slate-500">กลุ่มสินทรัพย์</span>
                      <select
                        value={fund.asset_class ?? 'EQUITY_GLOBAL'}
                        onChange={(e) => updateFund(fund.fund_code, { asset_class: e.target.value })}
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                      >
                        {ASSET_CLASS_OPTIONS.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="space-y-0.5">
                      <span className="text-[11px] text-slate-500">Min %</span>
                      <input
                        type="number"
                        min={0}
                        max={100}
                        defaultValue={fund.min_weight_pct ?? 0}
                        onBlur={(e) =>
                          updateFund(fund.fund_code, {
                            min_weight_pct: Math.max(0, Math.min(100, Number(e.target.value) || 0)),
                          })
                        }
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                      />
                    </label>

                    <label className="space-y-0.5">
                      <span className="text-[11px] text-slate-500">Max %</span>
                      <input
                        type="number"
                        min={0}
                        max={100}
                        defaultValue={fund.max_weight_pct ?? 100}
                        onBlur={(e) =>
                          updateFund(fund.fund_code, {
                            max_weight_pct: Math.max(0, Math.min(100, Number(e.target.value) || 100)),
                          })
                        }
                        className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                      />
                    </label>
                  </div>
                )}
              </div>
            )
          })}
          </div>
          {displayedFunds.length === 0 && filterQuery.trim() !== '' && (
            <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
              ไม่พบกองทุนที่ตรงกับ &ldquo;{filterQuery.trim()}&rdquo;
            </div>
          )}
        </div>
      )}

      {/* Modal: Add Single Fund */}
      {showAddModal && (
        <Modal titleId="pvd-add-fund-title" onClose={() => setShowAddModal(false)}>
          <div className="space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <h3 id="pvd-add-fund-title" className="text-sm font-extrabold text-slate-900">
                เพิ่มกองทุน PVD ที่ธนาคารให้เลือก
              </h3>
              <button
                type="button"
                onClick={() => setShowAddModal(false)}
                className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
              >
                ปิด
              </button>
            </div>

            <div className="space-y-1.5 text-xs">
              <label htmlFor="pvd-finnomena-search" className="block font-semibold text-slate-700">
                1. ค้นหากองทุนอ้างอิงจาก Finnomena / รหัส PVD (Auto-Infer กลุ่มและ Look-Through)
              </label>
              <input
                id="pvd-finnomena-search"
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="พิมพ์รหัส PVD เช่น SINSA_ASEN, ชื่อไทย เช่น หุ้นอาเซียน, หรือรหัส Finnomena เช่น B-ASEAN..."
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs focus:border-sky-500 focus:outline-none"
              />
              {searchQuery.trim() === '' && (
                <div className="flex flex-wrap items-center gap-1 pt-0.5">
                  <span className="text-[11px] text-slate-500">ค้นหาด่วน:</span>
                  {QUICK_SEARCH_CHIPS.map((chip) => (
                    <button
                      key={chip}
                      type="button"
                      onClick={() => setSearchQuery(chip)}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700 hover:border-sky-300 hover:bg-sky-50 hover:text-sky-800"
                    >
                      {chip}
                    </button>
                  ))}
                </div>
              )}
              {searching && <div className="text-[11px] text-slate-500">กำลังค้นหา...</div>}
              {searchResults.length > 0 && (
                <div className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-1.5">
                  {searchResults.map((item) => (
                    <button
                      key={`${item.fund_id}-${item.symbol}`}
                      type="button"
                      onClick={() => handlePickSearchItem(item)}
                      className="flex w-full items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-left hover:border-sky-400"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-mono text-xs font-bold text-slate-900">
                          {item.symbol}{' '}
                          <span className="font-sans font-normal text-slate-600">· {item.name}</span>
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {ASSET_CLASS_LABELS[item.inferred_asset_class] ?? item.inferred_asset_class} ·{' '}
                          {FX_HEDGE_LABELS[item.inferred_fx_hedged]}
                        </div>
                      </div>
                      <span className="shrink-0 text-xs font-bold text-sky-700">เลือก</span>
                    </button>
                  ))}
                </div>
              )}
              {searchQuery.trim().length >= 2 && !searching && searchResults.length === 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900">
                  <span>
                    ไม่พบกองทุนที่ตรงกันใน Finnomena — ลองค้นด้วยชื่อภาษาไทย (เช่น อาเซียน, จีน, ญี่ปุ่น, สหรัฐ) หรือกดเติมเป็นกองทุนกำหนดเอง
                  </span>
                  <button
                    type="button"
                    onClick={handleUseCustomFromQuery}
                    className="shrink-0 rounded-md border border-amber-300 bg-white px-2 py-1 font-semibold text-amber-900 hover:bg-amber-100"
                  >
                    ใช้รหัสนี้กรอกด้านล่าง
                  </button>
                </div>
              )}
            </div>

            <div className="border-t border-slate-100 pt-3 space-y-2 text-xs">
              <div className="font-semibold text-slate-700">2. รายละเอียดกองทุน (แก้ไขหรือกรอกเองได้)</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-500">รหัสกองทุน PVD *</span>
                  <input
                    type="text"
                    value={addCode}
                    onChange={(e) => setAddCode(e.target.value)}
                    placeholder="เช่น PVD_SP500"
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-500">ชื่อกองทุน *</span>
                  <input
                    type="text"
                    value={addName}
                    onChange={(e) => setAddName(e.target.value)}
                    placeholder="เช่น แผนหุ้นสหรัฐ S&P 500"
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-500">Proxy Finnomena (ถ้ามี)</span>
                  <input
                    type="text"
                    value={addProxy}
                    onChange={(e) => setAddProxy(e.target.value)}
                    placeholder="เช่น SCBS&P500"
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-500">กลุ่มสินทรัพย์</span>
                  <select
                    value={addAssetClass}
                    onChange={(e) => setAddAssetClass(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  >
                    {ASSET_CLASS_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1">
                  <span className="text-slate-500">FX Hedge</span>
                  <select
                    value={addFxHedged}
                    onChange={(e) =>
                      setAddFxHedged(e.target.value as 'hedged' | 'unhedged' | 'thb' | 'unknown')
                    }
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  >
                    <option value="unknown">ไม่ระบุ</option>
                    <option value="hedged">Hedged</option>
                    <option value="unhedged">Unhedged</option>
                    <option value="thb">THB</option>
                  </select>
                </label>
                {addAssetClass === 'MIXED' && (
                  <label className="space-y-1">
                    <span className="text-slate-500">สัดส่วนหุ้นในกองผสม (0–1)</span>
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.05}
                      value={addEquityRatio}
                      onChange={(e) => setAddEquityRatio(e.target.value)}
                      placeholder="เช่น 0.30"
                      className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono text-xs"
                    />
                  </label>
                )}
              </div>

              {addError && <p className="text-xs font-semibold text-rose-600">{addError}</p>}

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => void handleConfirmAdd()}
                  className="rounded-lg bg-sky-600 px-4 py-1.5 text-xs font-bold text-white hover:bg-sky-700"
                >
                  เพิ่มเข้า List กองทุน
                </button>
              </div>
            </div>
          </div>
        </Modal>
      )}

      {/* Modal: Bulk Quick-Paste */}
      {showBulkModal && (
        <Modal titleId="pvd-bulk-paste-title" onClose={() => setShowBulkModal(false)}>
          <div className="space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <h3 id="pvd-bulk-paste-title" className="text-sm font-extrabold text-slate-900">
                วางรายชื่อกองทุนหลายกอง (Bulk Quick-Paste)
              </h3>
              <button
                type="button"
                onClick={() => setShowBulkModal(false)}
                className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
              >
                ปิด
              </button>
            </div>

            <p className="text-xs text-slate-600">
              วางรายชื่อ 1 บรรทัดต่อ 1 กอง (เช่น <code className="font-mono">SCBPVD-SP500 | แผนหุ้นสหรัฐ S&amp;P 500</code>)
              ระบบจะจับคู่ Finnomena และเดากลุ่มสินทรัพย์ให้อัตโนมัติ
            </p>

            <textarea
              rows={5}
              value={bulkText}
              onChange={(e) => setBulkText(e.target.value)}
              placeholder={'PVD_SP500 | แผนหุ้นสหรัฐ S&P 500\nPVD_MIX30 | กองผสมสมดุล 30/70'}
              className="w-full rounded-lg border border-slate-300 bg-slate-50 p-2.5 font-mono text-xs focus:border-sky-500 focus:outline-none"
            />

            {bulkError && <p className="text-xs font-semibold text-rose-600">{bulkError}</p>}

            {bulkPreview && (
              <div className="space-y-1.5 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs">
                <div className="font-bold text-slate-800">
                  พบ {bulkPreview.length} กองทุน ({bulkUnmatched.length} กองไม่พบคู่ Finnomena โดยตรง ใช้ค่ากลุ่มสินทรัพย์แทน)
                </div>
                <div className="max-h-32 space-y-1 overflow-y-auto">
                  {bulkPreview.map((item) => (
                    <div key={item.fund_code} className="flex items-center justify-between rounded bg-white px-2 py-1">
                      <span className="font-mono font-bold text-slate-900">{item.fund_code}</span>
                      <span className="truncate px-2 text-slate-600">{item.display_name}</span>
                      <span className="shrink-0 font-mono text-[11px] text-sky-700">
                        {item.proxy_symbol ?? (ASSET_CLASS_LABELS[item.asset_class ?? ''] ?? item.asset_class)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => void handleParseBulk()}
                disabled={bulkParsing}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                {bulkParsing ? 'กำลังวิเคราะห์...' : 'วิเคราะห์รายชื่อ'}
              </button>
              {bulkPreview && bulkPreview.length > 0 && (
                <button
                  type="button"
                  onClick={() => void handleImportBulk()}
                  className="rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-sky-700"
                >
                  เพิ่มเข้า List ({bulkPreview.length})
                </button>
              )}
            </div>
          </div>
        </Modal>
      )}
    </section>
  )
}
