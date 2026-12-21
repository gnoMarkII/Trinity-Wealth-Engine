import { useEffect, useState, type RefObject } from 'react'
import { api } from '../../api/client'
import type { FundSearchItemDTO } from '../../api/types'
import { CloseIcon, SearchIcon } from '../ui/AppIcons'
import { COMPARE_COLORS } from './fundConstants'

interface QuickSuggestionItem {
  symbol: string
  name?: string
}

interface FundComparePickerProps {
  selectedSymbols: string[]
  onAddSymbol: (symbol: string) => void
  onRemoveSymbol: (symbol: string) => void
  maxFunds?: number
  inputRef?: RefObject<HTMLInputElement | null>
  containerRef?: RefObject<HTMLDivElement | null>
  highlighted?: boolean
  quickSuggestions?: QuickSuggestionItem[]
}

export default function FundComparePicker({
  selectedSymbols,
  onAddSymbol,
  onRemoveSymbol,
  maxFunds = 4,
  inputRef,
  containerRef,
  highlighted = false,
  quickSuggestions = [],
}: FundComparePickerProps) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<FundSearchItemDTO[]>([])
  const [searching, setSearching] = useState(false)

  useEffect(() => {
    const trimmed = query.trim()
    if (!trimmed) {
      setResults([])
      return
    }
    let cancelled = false
    const timer = window.setTimeout(() => {
      setSearching(true)
      api
        .searchFunds(trimmed, 10)
        .then((items) => {
          if (!cancelled) setResults(items)
        })
        .catch(() => {
          if (!cancelled) setResults([])
        })
        .finally(() => {
          if (!cancelled) setSearching(false)
        })
    }, 250)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [query])

  const isFull = selectedSymbols.length >= maxFunds
  const selectedUpper = new Set(selectedSymbols.map((s) => s.toUpperCase()))
  const availableQuickSuggestions = quickSuggestions.filter(
    (item) => !selectedUpper.has(item.symbol.toUpperCase()),
  )

  return (
    <div
      ref={containerRef}
      className={`rounded-xl border bg-white p-3.5 shadow-sm space-y-2.5 transition-all duration-200 ${
        highlighted
          ? 'border-sky-400 ring-2 ring-sky-400/50 bg-sky-50/30'
          : 'border-slate-200'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-bold text-slate-800">
          เปรียบเทียบกองทุน ({selectedSymbols.length}/{maxFunds})
        </span>
        {selectedSymbols.length < 2 && (
          <span className="text-[11px] font-medium text-sky-700">
            เลือกเพิ่มอีกอย่างน้อย {2 - selectedSymbols.length} กองทุนเพื่อเริ่มเปรียบเทียบ
          </span>
        )}
      </div>

      {/* Selected chips with matching line colors */}
      <div className="flex flex-wrap items-center gap-1.5">
        {selectedSymbols.map((sym, idx) => {
          const color = COMPARE_COLORS[idx % COMPARE_COLORS.length] ?? '#0284c7'
          return (
            <span
              key={sym}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-mono font-bold text-slate-900"
            >
              <span
                className="h-2.5 w-2.5 rounded-full shrink-0"
                style={{ backgroundColor: color }}
                aria-hidden="true"
              />
              <span>{sym}</span>
              <button
                type="button"
                onClick={() => onRemoveSymbol(sym)}
                aria-label={`ลบ ${sym} ออกจากการเปรียบเทียบ`}
                className="rounded p-0.5 text-slate-500 hover:bg-slate-200 hover:text-slate-900"
              >
                <CloseIcon className="h-3 w-3" aria-hidden="true" />
              </button>
            </span>
          )
        })}
      </div>

      {/* 1-click quick add from held/watchlisted funds */}
      {!isFull && availableQuickSuggestions.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] font-semibold text-slate-500">เลือกเร็ว:</span>
          {availableQuickSuggestions.slice(0, 6).map((item) => (
            <button
              key={item.symbol}
              type="button"
              onClick={() => onAddSymbol(item.symbol)}
              title={item.name || item.symbol}
              className="rounded-lg border border-dashed border-sky-300 bg-sky-50/60 px-2 py-0.5 text-[11px] font-mono font-semibold text-sky-800 hover:bg-sky-100 transition-colors"
            >
              + {item.symbol}
            </button>
          ))}
        </div>
      )}

      {/* Search to add more */}
      {!isFull && (
        <div className="relative">
          <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 focus-within:border-sky-400 focus-within:bg-white">
            <SearchIcon className="h-3.5 w-3.5 text-slate-400 shrink-0" aria-hidden="true" />
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="ค้นหารหัสหรือชื่อกองทุนเพื่อเพิ่มเทียบ..."
              aria-label="ค้นหากองทุนเพื่อเพิ่มเปรียบเทียบ"
              className="w-full bg-transparent text-xs text-slate-800 outline-none placeholder:text-slate-400"
            />
          </div>

          {query.trim() && (
            <div className="absolute left-0 right-0 z-20 mt-1 max-h-56 overflow-y-auto rounded-xl border border-slate-200 bg-white shadow-lg">
              {searching ? (
                <div className="px-3 py-2 text-xs text-slate-500">กำลังค้นหา...</div>
              ) : results.length === 0 ? (
                <div className="px-3 py-2 text-xs text-slate-500">ไม่พบกองทุนที่ตรงกับคำค้น</div>
              ) : (
                results.map((item) => {
                  const alreadyAdded = selectedUpper.has(item.symbol.toUpperCase())
                  return (
                    <button
                      key={item.fund_id || item.symbol}
                      type="button"
                      disabled={alreadyAdded}
                      onClick={() => {
                        onAddSymbol(item.symbol)
                        setQuery('')
                        setResults([])
                      }}
                      className="flex w-full items-start justify-between gap-2 px-3 py-2 text-left text-xs hover:bg-sky-50 disabled:opacity-50"
                    >
                      <div className="min-w-0">
                        <div className="font-mono font-bold text-slate-900">{item.symbol}</div>
                        <div className="truncate text-[11px] text-slate-500">{item.name}</div>
                      </div>
                      {alreadyAdded ? (
                        <span className="shrink-0 text-[10px] font-semibold text-slate-400">เพิ่มแล้ว</span>
                      ) : (
                        <span className="shrink-0 text-[10px] font-bold text-sky-600">+ เพิ่ม</span>
                      )}
                    </button>
                  )
                })
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
