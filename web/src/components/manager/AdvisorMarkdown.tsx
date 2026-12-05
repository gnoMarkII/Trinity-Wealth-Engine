import React, { Component, useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import type { Components } from 'react-markdown'
import TradingViewMiniWidget from '../TradingViewMiniWidget'
import { RadialGauge } from '../charts/RadialGauge'
import type { GaugeSubItem, GaugeZone } from '../charts/RadialGauge'

export type AdvisorActionHandler = (prompt: string, contextRefs?: string[]) => void

import {
  allocateDeterministicIntegerWeights,
  analyzeTableForChartsAndSimulator,
  distributeRemainingWeights,
  extractTableMetrics,
  parseNumericCell,
  parseTickerToken,
  splitMarkdownAndTables,
  type ContentSegment,
  type RebalanceTargetItem,
  type RowMetric,
  type TableData,
  type WidgetBlockData,
} from './advisorMarkdownHelpers'
export type { ContentSegment, RebalanceTargetItem, RowMetric, TableData, WidgetBlockData }

function renderWithEvidenceBadges(node: React.ReactNode): React.ReactNode {
  if (typeof node !== 'string') return node
  const pattern = /\[(DOCUMENTED|FACT|TESTED|MATH|INFERRED|UNVERIFIED)(?::\s*([^\]]+))?\]/g
  if (!pattern.test(node)) return node

  const parts: React.ReactNode[] = []
  let lastIndex = 0
  pattern.lastIndex = 0
  let match: RegExpExecArray | null

  while ((match = pattern.exec(node)) !== null) {
    if (match.index > lastIndex) {
      parts.push(node.substring(lastIndex, match.index))
    }
    const kind = match[1]?.toUpperCase()
    const detail = match[2]?.trim()

    if (kind === 'DOCUMENTED' || kind === 'FACT') {
      parts.push(
        <span
          key={match.index}
          className="inline-flex items-center gap-1 mx-1 px-2 py-0.5 rounded-md border border-emerald-200 bg-emerald-50 text-xs font-semibold text-emerald-800 shadow-sm"
          title={detail ? `Verified Primary Document: ${detail}` : 'Verified Primary Document'}
        >
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 shrink-0" />
          {detail ? `DOC: ${detail}` : 'DOCUMENTED'}
        </span>
      )
    } else if (kind === 'TESTED' || kind === 'MATH') {
      parts.push(
        <span
          key={match.index}
          className="inline-flex items-center gap-1 mx-1 px-2 py-0.5 rounded-md border border-sky-200 bg-sky-50 text-xs font-semibold text-sky-800 shadow-sm"
          title={detail ? `Deterministic Python Code: ${detail}` : 'Deterministic Python Code'}
        >
          <span className="w-1.5 h-1.5 rounded-full bg-sky-500 shrink-0" />
          {detail ? `MATH: ${detail}` : 'TESTED'}
        </span>
      )
    } else if (kind === 'INFERRED') {
      parts.push(
        <span
          key={match.index}
          className="inline-flex items-center gap-1 mx-1 px-2 py-0.5 rounded-md border border-sky-200 bg-sky-50 text-xs font-semibold text-blue-800 shadow-sm"
          title={detail ? `Analytical Deduction: ${detail}` : 'Analytical Deduction'}
        >
          <span className="w-1.5 h-1.5 rounded-full bg-sky-500 shrink-0" />
          {detail ? `INFERRED: ${detail}` : 'INFERRED'}
        </span>
      )
    } else {
      parts.push(
        <span
          key={match.index}
          className="inline-flex items-center gap-1 mx-1 px-2 py-0.5 rounded-md border border-amber-200 bg-amber-50 text-xs font-semibold text-amber-800 shadow-sm"
          title={detail ? `Unverified / Rumor: ${detail}` : 'Unverified Report'}
        >
          <span className="w-1.5 h-1.5 rounded-full bg-amber-500 shrink-0" />
          {detail ? `UNVERIFIED: ${detail}` : 'UNVERIFIED'}
        </span>
      )
    }
    lastIndex = pattern.lastIndex
  }

  if (lastIndex < node.length) {
    parts.push(node.substring(lastIndex))
  }

  return parts
}


function renderCellContent(
  cell: string,
  opts: {
    isTickerCol: boolean
    isWeightCol: boolean
    onTickerClick?: (ticker: string) => void
  }
) {
  const clean = cell.trim()

  // 1. Positive / Neutral / Zero Percentage (e.g. +71.86%, 60%, 0%)
  if (/^[+-]?\d+(?:\.\d+)?%$/.test(clean)) {
    const numVal = Number(clean.slice(0, -1))
    const isNegative = numVal < 0 || clean.startsWith('-')
    const isUnsigned = !clean.startsWith('+') && !isNegative
    if (isNegative && numVal !== 0) {
      return (
        <span className="inline-flex items-center rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 font-mono text-xs font-bold text-rose-700 shadow-sm">
          {clean}
        </span>
      )
    }
    if (numVal === 0 && !clean.startsWith('+')) {
      return (
        <span className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-xs font-semibold text-slate-700 shadow-sm">
          {clean}
        </span>
      )
    }
    if (isUnsigned && opts.isWeightCol) {
      return (
        <span className="inline-flex items-center rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-mono text-xs font-semibold text-sky-900 shadow-sm">
          {clean}
        </span>
      )
    }
    return (
      <span className="inline-flex items-center rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono text-xs font-bold text-emerald-700 shadow-sm">
        {clean.startsWith('+') ? clean : `+${clean}`}
      </span>
    )
  }

  // 2. Ticker pill (only in identified ticker column or explicit $TICKER notation)
  const sym = opts.isTickerCol
    ? parseTickerToken(clean, { requireExplicitOrCol: true })
    : clean.startsWith('$')
      ? parseTickerToken(clean, { requireExplicitOrCol: false })
      : undefined
  if (sym) {
    return (
      <button
        type="button"
        onClick={() => opts.onTickerClick?.(sym)}
        className="inline-flex items-center gap-1 rounded-lg border border-sky-200/90 bg-sky-50/80 px-2.5 py-0.5 font-mono text-xs font-bold text-sky-950 shadow-sm hover:border-sky-400 hover:bg-sky-100/90 hover:text-sky-900 transition-all cursor-pointer group"
        title={`คลิกเพื่อเปิดชาร์ตราคาและสั่งวิเคราะห์ $${sym}`}
      >
        <span>${sym}</span>
        <span className="text-[11px] text-sky-500 opacity-60 group-hover:opacity-100 transition-opacity">📈</span>
      </button>
    )
  }

  // 3. Currency or numeric values (e.g. 13,065.73, 100, -500.00 THB)
  const parsedNum = parseNumericCell(clean)
  if (parsedNum.kind === 'numeric') {
    const colorCls =
      parsedNum.value !== undefined && parsedNum.value < 0 ? 'text-rose-700' : 'text-slate-900'
    return <span className={`font-mono text-xs font-semibold tabular-nums ${colorCls}`}>{clean}</span>
  }

  // 4. Default markdown rendering for complex text inside cell (e.g. **BUY**, **HOLD**, notes)
  return (
    <span className="text-sm leading-relaxed text-slate-800">
      <ReactMarkdown>{clean}</ReactMarkdown>
    </span>
  )
}

function AdvisorTable({
  data,
  isStreaming,
  onActionClick,
}: {
  data: TableData
  isStreaming?: boolean
  onActionClick?: AdvisorActionHandler
}) {
  const { headers, alignments, rows } = data
  const [viewMode, setViewMode] = useState<'table' | 'chart' | 'simulator'>('table')
  const [selectedTicker, setSelectedTicker] = useState<string | null>(null)
  const [selectedMetricColIndex, setSelectedMetricColIndex] = useState<number | null>(null)

  const tableAnalysis = useMemo(() => analyzeTableForChartsAndSimulator(data), [data])
  const {
    tickerColIndex,
    weightColIndex,
    uniqueTickers,
    explicitWeightsByTicker,
    allTickersHaveExplicitWeight,
    metricColumns,
    defaultMetricColIndex,
  } = tableAnalysis

  const activeMetricColumn = useMemo(() => {
    if (selectedMetricColIndex !== null) {
      const explicit = metricColumns.find((c) => c.colIndex === selectedMetricColIndex)
      if (explicit) return explicit
    }
    return metricColumns.find((c) => c.colIndex === defaultMetricColIndex) ?? metricColumns[0] ?? null
  }, [metricColumns, selectedMetricColIndex, defaultMetricColIndex])

  const hasNumeric = metricColumns.length > 0

  const metricRows = useMemo(
    () => extractTableMetrics(data, activeMetricColumn?.colIndex),
    [data, activeMetricColumn]
  )

  const userEditedRef = useRef<Set<string>>(new Set())
  const prevTickersKeyRef = useRef<string>('')
  const prevWeightsSigRef = useRef<string>('')

  const tickersSignature = uniqueTickers.join('|')
  const explicitWeightSignature = uniqueTickers
    .map((t) => `${t}:${explicitWeightsByTicker[t] ?? ''}`)
    .join('|')

  const [weights, setWeights] = useState<Record<string, number>>(() =>
    allocateDeterministicIntegerWeights(uniqueTickers, explicitWeightsByTicker, allTickersHaveExplicitWeight)
  )

  useEffect(() => {
    const tickersChanged = tickersSignature !== prevTickersKeyRef.current
    const weightsSigChanged = explicitWeightSignature !== prevWeightsSigRef.current

    if (!tickersChanged && !weightsSigChanged) {
      return
    }

    prevTickersKeyRef.current = tickersSignature
    prevWeightsSigRef.current = explicitWeightSignature

    // Prune user-edited markers for tickers no longer present
    const validSet = new Set(uniqueTickers)
    for (const editedSym of Array.from(userEditedRef.current)) {
      if (!validSet.has(editedSym)) {
        userEditedRef.current.delete(editedSym)
      }
    }

    setWeights((prev) => {
      if (uniqueTickers.length === 0) return {}

      if (userEditedRef.current.size === 0) {
        return allocateDeterministicIntegerWeights(
          uniqueTickers,
          explicitWeightsByTicker,
          allTickersHaveExplicitWeight
        )
      }

      // Preserve user edits for remaining tickers and reconcile unedited/newly streamed tickers
      const next: Record<string, number> = {}
      const editedTickers: string[] = []
      const uneditedTickers: string[] = []

      for (const sym of uniqueTickers) {
        if (userEditedRef.current.has(sym) && typeof prev[sym] === 'number') {
          next[sym] = prev[sym]
          editedTickers.push(sym)
        } else {
          uneditedTickers.push(sym)
        }
      }

      const editedSum = editedTickers.reduce((acc, sym) => acc + (next[sym] ?? 0), 0)
      if (uneditedTickers.length > 0) {
        if (!tickersChanged && weightsSigChanged) {
          for (const sym of uneditedTickers) {
            if (typeof prev[sym] === 'number') {
              next[sym] = prev[sym]
            } else {
              next[sym] = 0
            }
          }
        } else {
          const remainder = Math.max(0, 100 - editedSum)
          const distributed = distributeRemainingWeights(uneditedTickers, remainder)
          for (const sym of uneditedTickers) {
            next[sym] = distributed[sym] ?? 0
          }
        }
      }

      return next
    })
  }, [
    tickersSignature,
    explicitWeightSignature,
    uniqueTickers,
    explicitWeightsByTicker,
    allTickersHaveExplicitWeight,
  ])

  const totalWeight = useMemo(
    () => uniqueTickers.reduce((acc, sym) => acc + (weights[sym] ?? 0), 0),
    [uniqueTickers, weights]
  )

  const maxAbsMetric = useMemo(() => {
    const vals = metricRows
      .filter((r) => r.numericValue !== undefined)
      .map((r) => Math.abs(r.numericValue as number))
    return vals.length > 0 ? Math.max(...vals, 1e-9) : 1
  }, [metricRows])

  const canSubmitSimulator =
    !isStreaming && uniqueTickers.length > 0 && totalWeight === 100 && typeof onActionClick === 'function'

  const handleApplySimulator = () => {
    if (!canSubmitSimulator || !onActionClick) return
    const summary = uniqueTickers.map((t) => `${t}: ${weights[t] ?? 0}%`).join(', ')
    onActionClick(
      `ช่วยคำนวณแผนการปรับสัดส่วนพอร์ต (Rebalance) ตามสัดส่วนเป้าหมายใหม่ดังนี้:\n${summary}\nโดยใช้ run_sandbox_calculation คิดคำนวณจำนวนหุ้นและมูลค่าเงินที่ต้องซื้อ/ขายด้วย Decimal`,
      ['@Portfolio']
    )
  }

  return (
    <div className="my-4 overflow-hidden rounded-2xl border border-sky-200/90 bg-white/80 shadow-[0_4px_20px_rgba(14,165,233,0.06)] backdrop-blur-md">
      {/* Table Header Controls / View Switcher */}
      {hasNumeric && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 bg-gradient-to-r from-sky-50/70 via-cyan-50/40 to-sky-50/70 px-4 py-2 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-sky-900">
            <span>📊 ตารางข้อมูลและการวิเคราะห์</span>
          </div>

          <div className="flex items-center rounded-lg bg-sky-100/70 p-0.5">
            <button
              type="button"
              onClick={() => setViewMode('table')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition-all ${
                viewMode === 'table'
                  ? 'bg-white text-sky-950 shadow-sm font-semibold'
                  : 'text-sky-700 hover:text-sky-900'
              }`}
            >
              📋 ตาราง
            </button>
            <button
              type="button"
              onClick={() => setViewMode('chart')}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition-all ${
                viewMode === 'chart'
                  ? 'bg-white text-sky-950 shadow-sm font-semibold'
                  : 'text-sky-700 hover:text-sky-900'
              }`}
            >
              📊 กราฟเปรียบเทียบ
            </button>
            {uniqueTickers.length > 0 && (
              <button
                type="button"
                onClick={() => setViewMode('simulator')}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-all ${
                  viewMode === 'simulator'
                    ? 'bg-white text-sky-950 shadow-sm font-semibold'
                    : 'text-sky-700 hover:text-sky-900'
                }`}
              >
                🎛️ จำลองสัดส่วน
              </button>
            )}
          </div>
        </div>
      )}

      {/* Mode 1: Table View */}
      {viewMode === 'table' && (
        <div className="overflow-x-auto custom-scrollbar">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-sky-100 bg-gradient-to-r from-sky-50/90 via-cyan-50/50 to-sky-50/90 text-sky-950">
                {headers.map((h, i) => (
                  <th
                    key={i}
                    className={`px-4 py-3 font-bold tracking-tight text-sky-950 text-sm ${
                      alignments[i] === 'right'
                        ? 'text-right'
                        : alignments[i] === 'center'
                          ? 'text-center'
                          : 'text-left'
                    }`}
                  >
                    <ReactMarkdown>{h}</ReactMarkdown>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-sky-100/60 bg-white/40">
              {rows.map((row, rIdx) => (
                <tr key={rIdx} className="hover:bg-sky-50/40 transition-colors">
                  {row.map((cell, cIdx) => (
                    <td
                      key={cIdx}
                      className={`px-4 py-3 text-sm ${
                        alignments[cIdx] === 'right'
                          ? 'text-right'
                          : alignments[cIdx] === 'center'
                            ? 'text-center'
                            : 'text-left'
                      }`}
                    >
                      {renderCellContent(cell, {
                        isTickerCol: cIdx === tickerColIndex,
                        isWeightCol: cIdx === weightColIndex,
                        onTickerClick: (sym) => setSelectedTicker((prev) => (prev === sym ? null : sym)),
                      })}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Mode 2: Interactive Comparison Chart View */}
      {viewMode === 'chart' && activeMetricColumn && (
        <div className="p-4 space-y-3 bg-white/50">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <p className="text-xs text-slate-500">
              เปรียบเทียบสัดส่วนและผลลัพธ์ของแต่ละรายการ:{' '}
              <span className="font-semibold text-sky-900">
                {activeMetricColumn.header}
                {activeMetricColumn.unit ? ` (${activeMetricColumn.unit})` : ''}
              </span>
            </p>
            {metricColumns.length > 1 && (
              <label className="flex items-center gap-1.5 text-xs text-slate-600">
                <span>ตัวชี้วัด:</span>
                <select
                  aria-label="เลือกคอลัมน์ตัวชี้วัด"
                  value={activeMetricColumn.colIndex}
                  onChange={(e) => setSelectedMetricColIndex(Number(e.target.value))}
                  className="rounded-lg border border-sky-200 bg-white px-2 py-1 text-xs font-medium text-sky-950"
                >
                  {metricColumns.map((col) => (
                    <option key={col.colIndex} value={col.colIndex}>
                      {col.header}
                      {col.hasMixedUnits ? ` (${col.mixedUnitLabels.join('/')})` : col.unit ? ` (${col.unit})` : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>

          {activeMetricColumn.hasMixedUnits ? (
            <div
              role="status"
              className="rounded-xl border border-amber-200 bg-amber-50/80 p-3 text-xs text-amber-900"
            >
              คอลัมน์ <strong>{activeMetricColumn.header}</strong> มีหน่วย/สกุลเงินผสมกัน (
              {activeMetricColumn.mixedUnitLabels.join(', ')}) จึงงดแสดงแถบเปรียบเทียบบนสเกลเดียวกัน
            </div>
          ) : (
            <div className="space-y-2.5">
              {metricRows.map((metric, idx) => {
                const val = metric.numericValue
                const isMissing = val === undefined
                const isPos = (val ?? 0) >= 0
                const widthPct =
                  isMissing || val === 0
                    ? 0
                    : Math.min(100, Math.max(2, Math.round((Math.abs(val) / maxAbsMetric) * 100)))

                const formattedValue = (() => {
                  if (isMissing) return 'ไม่มีข้อมูล'
                  if (activeMetricColumn.isPercentage) {
                    return val > 0 && !activeMetricColumn.isWeightColumn ? `+${val}%` : `${val}%`
                  }
                  const numStr = val.toLocaleString()
                  return activeMetricColumn.unit ? `${numStr} ${activeMetricColumn.unit}` : numStr
                })()

                const rowBody = (
                  <>
                    <div className="w-24 shrink-0 font-mono text-xs font-bold text-sky-950 truncate text-left">
                      {metric.label}
                    </div>
                    <div className="flex-1 bg-sky-50 h-6 rounded-lg overflow-hidden flex items-center p-0.5">
                      {isMissing ? (
                        <span className="px-2 text-[11px] italic text-slate-500">ไม่มีข้อมูล</span>
                      ) : (
                        <div
                          data-bar-width={widthPct}
                          style={{ width: `${widthPct}%` }}
                          className={`h-full rounded-md transition-all duration-500 ${
                            val === 0
                              ? 'bg-transparent'
                              : isPos
                                ? 'bg-emerald-500/80 shadow-sm'
                                : 'bg-rose-500/80 shadow-sm'
                          }`}
                        />
                      )}
                    </div>
                    <div className="w-28 shrink-0 text-right font-mono text-xs font-bold">
                      <span
                        className={
                          isMissing
                            ? 'text-slate-500 font-normal'
                            : val === 0
                              ? 'text-slate-600'
                              : isPos
                                ? 'text-emerald-700'
                                : 'text-rose-700'
                        }
                      >
                        {formattedValue}
                      </span>
                    </div>
                  </>
                )

                if (metric.ticker) {
                  return (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => {
                        setSelectedTicker((prev) => (prev === metric.ticker ? null : metric.ticker!))
                      }}
                      className="w-full flex items-center gap-3 p-2 rounded-xl transition-all hover:bg-sky-50/60 cursor-pointer focus:outline-none focus:ring-2 focus:ring-sky-300"
                    >
                      {rowBody}
                    </button>
                  )
                }

                return (
                  <div
                    key={idx}
                    className="flex items-center gap-3 p-2 rounded-xl transition-all"
                  >
                    {rowBody}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* Mode 3: Interactive Rebalance Simulator */}
      {viewMode === 'simulator' && (
        <div className="p-4 space-y-4 bg-white/60">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-bold text-sky-950 uppercase tracking-wider">
              🎛️ จำลองปรับสัดส่วนเป้าหมาย (Weight Simulator)
            </h4>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-mono font-bold ${
                totalWeight === 100
                  ? 'bg-emerald-100 text-emerald-800'
                  : 'bg-amber-100 text-amber-800'
              }`}
            >
              รวม: {totalWeight}%
            </span>
          </div>

          <div className="space-y-3.5">
            {uniqueTickers.map((sym) => {
              const currentW = weights[sym] ?? 0
              return (
                <div key={sym} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono font-bold text-sky-950">${sym}</span>
                    <span className="font-mono font-bold text-sky-700">{currentW}%</span>
                  </div>
                  <input
                    type="range"
                    aria-label={`สัดส่วนเป้าหมาย ${sym}`}
                    min="0"
                    max="100"
                    step="1"
                    disabled={Boolean(isStreaming)}
                    value={currentW}
                    onChange={(e) => {
                      const parsed = parseInt(e.target.value, 10)
                      const clamped = Number.isFinite(parsed) ? Math.max(0, Math.min(100, parsed)) : 0
                      userEditedRef.current.add(sym)
                      setWeights((prev) => ({ ...prev, [sym]: clamped }))
                    }}
                    className="w-full accent-sky-500 h-1.5 rounded-lg bg-sky-100 cursor-pointer disabled:opacity-50"
                  />
                </div>
              )
            })}
          </div>

          <div className="flex items-center justify-between gap-3 pt-2 border-t border-sky-100">
            <p className="text-xs text-slate-500">
              {isStreaming
                ? '⏳ รอข้อมูลสตรีมครบก่อนส่งคำนวณ'
                : !onActionClick
                  ? 'ℹ️ โหมดอ่านอย่างเดียว (ไม่สามารถส่งคำสั่งแชทได้)'
                  : totalWeight !== 100
                    ? '⚠️ สัดส่วนต้องรวมกันได้ 100%'
                    : '✅ สัดส่วนครบ 100% พร้อมส่งคำนวณ'}
            </p>
            <button
              type="button"
              disabled={!canSubmitSimulator}
              onClick={handleApplySimulator}
              className="rounded-xl border border-sky-300 bg-sky-600 hover:bg-sky-700 disabled:cursor-not-allowed disabled:opacity-50 text-white px-3.5 py-1.5 text-xs font-semibold shadow-sm transition-colors"
            >
              🚀 ส่งแผนสัดส่วนให้ Hermes คำนวณ
            </button>
          </div>
        </div>
      )}

      {/* Inline Stock Inspector Drawer (เมื่อคลิกที่ $TICKER) */}
      {selectedTicker && (
        <div className="border-t border-sky-100 bg-gradient-to-b from-sky-50/40 via-white to-sky-50/20 p-4 transition-all">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <span className="font-bold text-sky-950 text-base">${selectedTicker}</span>
              <span className="rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-medium text-sky-700">
                Interactive Chart Drawer
              </span>
            </div>
            <button
              type="button"
              onClick={() => setSelectedTicker(null)}
              className="text-slate-500 hover:text-slate-600 text-xs px-2 py-1 rounded-md hover:bg-sky-100/50"
            >
              ✕ ปิด
            </button>
          </div>

          <div className="mb-3">
            <TradingViewMiniWidget symbol={selectedTicker} title={`กราฟราคา ${selectedTicker}`} />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!onActionClick || Boolean(isStreaming)}
              onClick={() =>
                onActionClick?.(
                  `ช่วยวิเคราะห์เจาะลึก Valuation, DCF และความเสี่ยงของหุ้น ${selectedTicker}`,
                  ['@Portfolio', `$${selectedTicker}`]
                )
              }
              className="rounded-xl border border-sky-200 bg-sky-50 px-3 py-1.5 text-xs font-semibold text-sky-800 hover:bg-sky-100 disabled:opacity-50 disabled:cursor-not-allowed transition-colors shadow-sm"
            >
              🔬 วิเคราะห์ Valuation & DCF (${selectedTicker})
            </button>
            <button
              type="button"
              disabled={!onActionClick || Boolean(isStreaming)}
              onClick={() =>
                onActionClick?.(
                  `ช่วยตรวจสุขภาพ Thesis และติดตามสัญญาผู้บริหารของหุ้น ${selectedTicker}`,
                  ['@Portfolio', `$${selectedTicker}`]
                )
              }
              className="rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-sky-700 hover:bg-sky-50 disabled:opacity-50 disabled:cursor-not-allowed transition-colors shadow-sm"
            >
              🛡️ ตรวจสุขภาพ Thesis (${selectedTicker})
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

interface WidgetBoundaryProps {
  children: React.ReactNode
}

interface WidgetBoundaryState {
  hasError: boolean
}

class WidgetErrorBoundary extends Component<WidgetBoundaryProps, WidgetBoundaryState> {
  constructor(props: WidgetBoundaryProps) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(): WidgetBoundaryState {
    return { hasError: true }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="my-3 rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-900"
        >
          ไม่สามารถแสดงผล Interactive Widget นี้ได้ (ข้อผิดพลาดภายใน Widget)
        </div>
      )
    }
    return this.props.children
  }
}

function RebalanceSimulatorWidget({
  title,
  targets,
  isStreaming,
  onActionClick,
}: {
  title?: string
  targets: RebalanceTargetItem[]
  isStreaming?: boolean
  onActionClick?: AdvisorActionHandler
}) {
  const initialMap = useMemo(() => {
    const raw: Record<string, number> = {}
    targets.forEach((t) => {
      raw[t.symbol] = t.targetWeightPct
    })
    return allocateDeterministicIntegerWeights(
      targets.map((t) => t.symbol),
      raw,
      true
    )
  }, [targets])

  const [weights, setWeights] = useState<Record<string, number>>(initialMap)
  useEffect(() => {
    setWeights(initialMap)
  }, [initialMap])

  const totalWeight = useMemo(
    () => targets.reduce((acc, t) => acc + (weights[t.symbol] ?? 0), 0),
    [targets, weights]
  )
  const canSubmit = !isStreaming && totalWeight === 100 && typeof onActionClick === 'function'

  return (
    <div className="my-4 rounded-2xl border border-sky-200/80 bg-white/85 p-4 space-y-3 shadow-sm">
      <div className="flex items-center justify-between">
        <h4 className="text-xs font-bold text-sky-950">{title || '🎛️ จำลองปรับสัดส่วนพอร์ต'}</h4>
        <span
          className={`rounded-full px-2.5 py-0.5 text-xs font-mono font-bold ${
            totalWeight === 100 ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
          }`}
        >
          รวม: {totalWeight}%
        </span>
      </div>
      <div className="space-y-2.5">
        {targets.map((item) => {
          const w = weights[item.symbol] ?? 0
          return (
            <div key={item.symbol} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-bold text-sky-950">${item.symbol}</span>
                <span className="font-mono font-bold text-sky-700">{w}%</span>
              </div>
              <input
                type="range"
                aria-label={`Widget สัดส่วน ${item.symbol}`}
                min="0"
                max="100"
                step="1"
                disabled={Boolean(isStreaming)}
                value={w}
                onChange={(e) => {
                  const val = parseInt(e.target.value, 10)
                  setWeights((prev) => ({
                    ...prev,
                    [item.symbol]: Number.isFinite(val) ? Math.max(0, Math.min(100, val)) : 0,
                  }))
                }}
                className="w-full accent-sky-500 h-1.5 rounded-lg bg-sky-100 cursor-pointer"
              />
            </div>
          )
        })}
      </div>
      <div className="flex items-center justify-between pt-2 border-t border-sky-100">
        <span className="text-xs text-slate-500">
          {totalWeight !== 100 ? '⚠️ สัดส่วนต้องรวมกันได้ 100%' : '✅ พร้อมส่งคำนวณ'}
        </span>
        <button
          type="button"
          disabled={!canSubmit}
          onClick={() => {
            if (!canSubmit || !onActionClick) return
            const summary = targets.map((t) => `${t.symbol}: ${weights[t.symbol] ?? 0}%`).join(', ')
            onActionClick(
              `ช่วยคำนวณแผนการปรับสัดส่วนพอร์ต (Rebalance) ตามสัดส่วนเป้าหมายใหม่ดังนี้:\n${summary}\nโดยใช้ run_sandbox_calculation คิดคำนวณจำนวนหุ้นและมูลค่าเงินที่ต้องซื้อ/ขายด้วย Decimal`,
              ['@Portfolio']
            )
          }}
          className="rounded-xl border border-sky-300 bg-sky-600 hover:bg-sky-700 disabled:opacity-50 disabled:cursor-not-allowed text-white px-3 py-1.5 text-xs font-semibold"
        >
          🚀 ส่งแผนสัดส่วนให้ Hermes คำนวณ
        </button>
      </div>
    </div>
  )
}

function AdvisorWidgetBlock({
  segment,
  isStreaming,
  onActionClick,
}: {
  segment: Extract<ContentSegment, { type: 'widget' }>
  isStreaming?: boolean
  onActionClick?: AdvisorActionHandler
}) {
  if (!segment.isComplete) {
    if (isStreaming) {
      return (
        <div className="my-4 rounded-2xl border border-sky-200/80 bg-sky-50/50 p-4 animate-pulse">
          <div className="flex items-center gap-2 text-sky-800 text-xs font-medium">
            <span className="w-2 h-2 rounded-full bg-flow-blue animate-ping" />
            <span>กำลังสตรีม Interactive Widget...</span>
          </div>
          <div className="mt-3 h-28 bg-white/70 rounded-xl" />
        </div>
      )
    }
    return (
      <div
        role="alert"
        className="my-3 rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-900"
      >
        <p className="font-semibold">⚠️ ไม่สามารถแสดง Interactive Widget ได้ (ข้อมูลสตรีมไม่สมบูรณ์)</p>
      </div>
    )
  }

  if (!segment.isValid || !segment.data) {
    return (
      <div
        role="alert"
        className="my-3 rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-900"
      >
        <p className="font-semibold">
          {segment.title ? `${segment.title}: ` : ''}
          {segment.error || 'ไม่สามารถแสดง Interactive Widget ได้ (รูปแบบข้อมูลไม่ถูกต้อง)'}
        </p>
      </div>
    )
  }

  const { widgetType, title, payload } = segment.data

  if (widgetType === 'gauge') {
    const val = payload.value as number
    const min = typeof payload.min === 'number' ? payload.min : -3
    const max = typeof payload.max === 'number' ? payload.max : 3
    return (
      <WidgetErrorBoundary>
        <div className="my-4">
          <RadialGauge
            value={val}
            min={min}
            max={max}
            title={title || 'มาตรวัดดัชนี'}
            subtitle={typeof payload.subtitle === 'string' ? payload.subtitle : undefined}
            unit={typeof payload.unit === 'string' ? payload.unit : ''}
            zones={Array.isArray(payload.zones) ? (payload.zones as GaugeZone[]) : undefined}
            subItems={Array.isArray(payload.subItems) ? (payload.subItems as GaugeSubItem[]) : undefined}
            asOfDate={typeof payload.asOfDate === 'string' ? payload.asOfDate : undefined}
            dataLagNote={typeof payload.dataLagNote === 'string' ? payload.dataLagNote : undefined}
          />
        </div>
      </WidgetErrorBoundary>
    )
  }

  if (widgetType === 'rebalance_simulator') {
    const normalizedTargets = Array.isArray(payload.normalizedTargets)
      ? (payload.normalizedTargets as RebalanceTargetItem[])
      : []
    return (
      <WidgetErrorBoundary>
        <RebalanceSimulatorWidget
          title={title}
          targets={normalizedTargets}
          isStreaming={isStreaming}
          onActionClick={onActionClick}
        />
      </WidgetErrorBoundary>
    )
  }

  return null
}

const markdownComponents: Components = {
  h1: ({ children }) => (
    <h3 className="mt-5 mb-2.5 text-lg sm:text-xl font-bold text-sky-950 first:mt-0">
      {children}
    </h3>
  ),
  h2: ({ children }) => (
    <h4 className="mt-4 mb-2 text-base sm:text-lg font-bold text-sky-950 first:mt-0">
      {children}
    </h4>
  ),
  h3: ({ children }) => (
    <h5 className="mt-3.5 mb-1.5 text-sm sm:text-base font-bold text-sky-900 tracking-wide first:mt-0">
      {children}
    </h5>
  ),
  p: ({ children }) => (
    <p className="mt-2.5 text-sm sm:text-[15px] leading-relaxed text-slate-800 first:mt-0">
      {React.Children.map(children, renderWithEvidenceBadges)}
    </p>
  ),
  strong: ({ children }) => (
    <strong className="font-bold text-sky-950">
      {children}
    </strong>
  ),
  em: ({ children }) => (
    <em className="italic text-slate-600">
      {children}
    </em>
  ),
  ul: ({ children }) => (
    <ul className="my-2.5 space-y-2 pl-1">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="my-2.5 space-y-2 pl-4 list-decimal text-slate-800 text-sm sm:text-[15px]">
      {children}
    </ol>
  ),
  li: ({ children }) => (
    <li className="ml-4 list-disc pl-1 text-sm sm:text-[15px] leading-relaxed text-slate-800 marker:text-sky-400">
      {React.Children.map(children, renderWithEvidenceBadges)}
    </li>
  ),
  hr: () => (
    <hr className="my-4 border-t border-sky-100" />
  ),
  code: ({ children }) => {
    const isMultiLine = typeof children === 'string' && children.includes('\n')
    if (isMultiLine) {
      return (
        <pre className="my-3 overflow-x-auto rounded-xl border border-sky-100 bg-sky-50/50 p-3.5 font-mono text-xs sm:text-sm text-sky-950 custom-scrollbar">
          <code>{children}</code>
        </pre>
      )
    }
    return (
      <code className="rounded-md border border-sky-100 bg-sky-50/80 px-1.5 py-0.5 font-mono text-[0.88em] font-semibold text-sky-900">
        {children}
      </code>
    )
  },
  blockquote: ({ children }) => (
    <blockquote className="my-3 rounded-r-xl border-l-3 border-sky-400 bg-sky-50/40 py-2 pl-3.5 pr-2.5 text-sm italic leading-relaxed text-slate-700">
      {children}
    </blockquote>
  ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="font-medium text-sky-700 underline underline-offset-2 hover:text-sky-900 transition-colors"
    >
      {children}
    </a>
  ),
}

export default function AdvisorMarkdown({
  content,
  isStreaming,
  onActionClick,
}: {
  content: string
  isStreaming?: boolean
  onActionClick?: AdvisorActionHandler
}) {
  const segments = splitMarkdownAndTables(content)

  return (
    <div className="advisor-markdown break-words">
      {segments.map((seg, idx) => {
        if (seg.type === 'table') {
          return (
            <AdvisorTable
              key={idx}
              data={seg.data}
              isStreaming={isStreaming}
              onActionClick={onActionClick}
            />
          )
        }
        if (seg.type === 'widget') {
          return (
            <AdvisorWidgetBlock
              key={idx}
              segment={seg}
              isStreaming={isStreaming}
              onActionClick={onActionClick}
            />
          )
        }
        return (
          <ReactMarkdown key={idx} components={markdownComponents}>
            {seg.content}
          </ReactMarkdown>
        )
      })}
      {isStreaming && (
        <span className="inline-block h-4 w-1.5 translate-y-0.5 rounded-sm bg-flow-blue animate-stream-caret ml-1" />
      )}
    </div>
  )
}
