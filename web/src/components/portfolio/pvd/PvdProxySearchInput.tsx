import { useEffect, useState } from 'react'
import { api } from '../../../api/client'
import type { PvdFundSearchItemDTO } from '../../../api/types'
import { ASSET_CLASS_LABELS, FX_HEDGE_LABELS } from './pvdLabels'

interface PvdProxySearchInputProps {
  value: string
  fundCode?: string
  disabled?: boolean
  saving?: boolean
  onSave: (nextProxy: string | null, pickedItem?: PvdFundSearchItemDTO) => Promise<void> | void
  onCancel?: () => void
}

export default function PvdProxySearchInput({
  value,
  fundCode,
  disabled = false,
  saving = false,
  onSave,
  onCancel,
}: PvdProxySearchInputProps) {
  const [draft, setDraft] = useState(value)
  const [hasTyped, setHasTyped] = useState(false)
  const [searching, setSearching] = useState(false)
  const [results, setResults] = useState<PvdFundSearchItemDTO[]>([])
  const [pickedItem, setPickedItem] = useState<PvdFundSearchItemDTO | null>(null)

  useEffect(() => {
    setDraft(value)
    setHasTyped(false)
    setResults([])
    setPickedItem(null)
  }, [value, fundCode])

  useEffect(() => {
    if (!hasTyped) {
      setResults([])
      return
    }
    const trimmed = draft.trim()
    if (!trimmed || typeof api.searchPvdProxyFunds !== 'function') {
      setResults([])
      return
    }
    let cancelled = false
    const timer = setTimeout(() => {
      setSearching(true)
      api
        .searchPvdProxyFunds(trimmed, 12)
        .then((items) => {
          if (!cancelled) setResults(items)
        })
        .catch(() => {
          if (!cancelled) setResults([])
        })
        .finally(() => {
          if (!cancelled) setSearching(false)
        })
    }, 220)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [draft, hasTyped])

  const normalizedDraft = draft.trim().toUpperCase() || null
  const normalizedValue = value.trim().toUpperCase() || null
  const isUnchanged = normalizedDraft === normalizedValue
  const isBusy = disabled || saving

  const handleSelectItem = (item: PvdFundSearchItemDTO) => {
    setDraft(item.symbol)
    setPickedItem(item)
    setHasTyped(false)
    setResults([])
  }

  const handleSave = () => {
    const matchedPick =
      pickedItem && pickedItem.symbol.trim().toUpperCase() === normalizedDraft ? pickedItem : undefined
    void onSave(normalizedDraft, matchedPick)
  }

  const handleResetDefault = () => {
    setDraft('')
    setPickedItem(null)
    setHasTyped(false)
    setResults([])
    void onSave(null, undefined)
  }

  return (
    <div className="space-y-1.5 text-xs">
      <div className="flex flex-wrap items-center gap-1.5">
        <input
          type="text"
          value={draft}
          disabled={isBusy}
          onChange={(e) => {
            setDraft(e.target.value)
            setHasTyped(true)
            if (pickedItem && e.target.value.trim().toUpperCase() !== pickedItem.symbol.trim().toUpperCase()) {
              setPickedItem(null)
            }
          }}
          placeholder="พิมพ์รหัสกองทุน Finnomena เช่น B-ASEAN, BFPVD, SCBS&P500..."
          aria-label={fundCode ? `Proxy Finnomena ${fundCode}` : 'Proxy Finnomena'}
          className="min-w-[200px] flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-sky-500 focus:outline-none disabled:bg-slate-100"
        />
        <button
          type="button"
          disabled={isBusy || isUnchanged}
          onClick={handleSave}
          className="rounded-lg bg-sky-600 px-2.5 py-1.5 text-xs font-bold text-white hover:bg-sky-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {saving ? 'กำลังบันทึก...' : 'บันทึก Mapping'}
        </button>
        {value.trim() !== '' && (
          <button
            type="button"
            disabled={isBusy}
            onClick={handleResetDefault}
            className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50 disabled:opacity-50"
          >
            ใช้ค่าเริ่มต้น
          </button>
        )}
        {onCancel && (
          <button
            type="button"
            disabled={saving}
            onClick={onCancel}
            className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50 disabled:opacity-50"
          >
            ยกเลิก
          </button>
        )}
      </div>

      {searching && <div className="text-[11px] text-slate-500">กำลังค้นหากองทุนจาก Finnomena...</div>}

      {results.length > 0 && (
        <div className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-1.5">
          {results.map((item) => (
            <button
              key={`${item.fund_id}-${item.symbol}`}
              type="button"
              onClick={() => handleSelectItem(item)}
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
    </div>
  )
}
