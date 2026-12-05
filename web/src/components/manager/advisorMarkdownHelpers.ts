export interface RebalanceTargetItem {
  symbol: string
  targetWeightPct: number
  currentWeightPct?: number
}

export interface WidgetBlockData {
  widgetType: 'gauge' | 'rebalance_simulator'
  title?: string
  payload: Record<string, unknown>
}

export interface TableData {
  headers: string[]
  alignments: ('left' | 'center' | 'right')[]
  rows: string[][]
}

export type ContentSegment =
  | { type: 'markdown'; content: string }
  | { type: 'table'; data: TableData }
  | {
      type: 'widget'
      data: WidgetBlockData | null
      isComplete: boolean
      isValid: boolean
      error?: string
      unsupportedType?: string
      title?: string
      raw: string
    }

export function parseTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '')
  return trimmed.split('|').map((c) => c.trim())
}

export function parseAlignment(cell: string): 'left' | 'center' | 'right' {
  const c = cell.trim()
  if (c.startsWith(':') && c.endsWith(':')) return 'center'
  if (c.endsWith(':')) return 'right'
  return 'left'
}

const NON_TICKER_WORDS = new Set([
  'BUY',
  'SELL',
  'HOLD',
  'TRIM',
  'ADD',
  'WAIT',
  'WATCH',
  'AVOID',
  'PASS',
  'FAIL',
  'HIGH',
  'LOW',
  'MEDIUM',
  'MODERATE',
  'STRONG',
  'WEAK',
  'CORE',
  'CASH',
  'THB',
  'USD',
  'EUR',
  'GBP',
  'JPY',
  'CNY',
  'BPS',
  'YES',
  'NO',
  'NA',
  'OK',
  'TBD',
  'NULL',
  'NONE',
])

const MISSING_VALUE_RE = /^(?:-|—|–|n\/a|na|null|none|unavailable|tbd|n\.a\.|ไม่มีข้อมูล|\?)$/i

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === 'object' && val !== null && !Array.isArray(val)
}

function parseValidatedWidgetBlock(raw: string): {
  data: WidgetBlockData | null
  isValid: boolean
  error?: string
  unsupportedType?: string
  title?: string
} {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return { data: null, isValid: false, error: 'รูปแบบ JSON ของ Widget ไม่ถูกต้อง' }
  }

  if (!isPlainRecord(parsed)) {
    return { data: null, isValid: false, error: 'ข้อมูล Widget ต้องเป็น JSON Object' }
  }

  const rawType =
    typeof parsed.widgetType === 'string'
      ? parsed.widgetType.trim()
      : typeof parsed.type === 'string'
        ? parsed.type.trim()
        : ''

  if (!rawType) {
    return { data: null, isValid: false, error: 'ไม่ได้ระบุประเภท Widget (widgetType)' }
  }

  if (parsed.title !== undefined && parsed.title !== null && typeof parsed.title !== 'string') {
    return { data: null, isValid: false, error: 'ฟิลด์ title ของ Widget ต้องเป็นข้อความ' }
  }
  const topTitle = typeof parsed.title === 'string' ? parsed.title : undefined

  let payload: Record<string, unknown>
  if ('payload' in parsed && parsed.payload !== undefined) {
    if (!isPlainRecord(parsed.payload)) {
      return { data: null, isValid: false, error: 'ฟิลด์ payload ของ Widget ต้องเป็น Object', title: topTitle }
    }
    payload = parsed.payload
  } else {
    payload = { ...parsed }
  }

  const optStr = (val: unknown, field: string): string | undefined | { invalid: string } => {
    if (val === undefined || val === null) return undefined
    if (typeof val !== 'string') return { invalid: `ฟิลด์ ${field} ต้องเป็นข้อความ` }
    return val
  }

  const pTitle = optStr(payload.title, 'payload.title')
  if (isPlainRecord(pTitle)) return { data: null, isValid: false, error: pTitle.invalid, title: topTitle }

  if (rawType === 'gauge') {
    const pSubtitle = optStr(payload.subtitle, 'subtitle')
    if (isPlainRecord(pSubtitle)) return { data: null, isValid: false, error: pSubtitle.invalid, title: topTitle || pTitle }
    const pUnit = optStr(payload.unit, 'unit')
    if (isPlainRecord(pUnit)) return { data: null, isValid: false, error: pUnit.invalid, title: topTitle || pTitle }
    const pAsOf = optStr(payload.asOfDate, 'asOfDate')
    if (isPlainRecord(pAsOf)) return { data: null, isValid: false, error: pAsOf.invalid, title: topTitle || pTitle }
    const pLag = optStr(payload.dataLagNote, 'dataLagNote')
    if (isPlainRecord(pLag)) return { data: null, isValid: false, error: pLag.invalid, title: topTitle || pTitle }

    if (typeof payload.value !== 'number' || !Number.isFinite(payload.value)) {
      return { data: null, isValid: false, error: 'ค่ามาตรวัด (value) ต้องเป็นตัวเลขจำกัด', title: topTitle || pTitle }
    }

    const min = payload.min !== undefined ? payload.min : -3
    const max = payload.max !== undefined ? payload.max : 3
    if (typeof min !== 'number' || !Number.isFinite(min) || typeof max !== 'number' || !Number.isFinite(max) || min >= max) {
      return { data: null, isValid: false, error: 'ช่วงค่า min/max ของมาตรวัดไม่ถูกต้อง', title: topTitle || pTitle }
    }

    if (payload.zones !== undefined) {
      if (!Array.isArray(payload.zones)) {
        return { data: null, isValid: false, error: 'ฟิลด์ zones ของมาตรวัดไม่ถูกต้อง', title: topTitle || pTitle }
      }
      for (const z of payload.zones) {
        if (
          !isPlainRecord(z) ||
          typeof z.from !== 'number' ||
          !Number.isFinite(z.from) ||
          typeof z.to !== 'number' ||
          !Number.isFinite(z.to) ||
          z.from > z.to ||
          typeof z.color !== 'string' ||
          typeof z.label !== 'string'
        ) {
          return { data: null, isValid: false, error: 'รูปแบบโซนของมาตรวัดไม่ถูกต้อง', title: topTitle || pTitle }
        }
      }
    }

    if (payload.subItems !== undefined) {
      if (!Array.isArray(payload.subItems)) {
        return { data: null, isValid: false, error: 'ฟิลด์ subItems ของมาตรวัดไม่ถูกต้อง', title: topTitle || pTitle }
      }
      for (const s of payload.subItems) {
        if (
          !isPlainRecord(s) ||
          typeof s.label !== 'string' ||
          typeof s.value !== 'number' ||
          !Number.isFinite(s.value) ||
          (s.unit !== undefined && s.unit !== null && typeof s.unit !== 'string')
        ) {
          return { data: null, isValid: false, error: 'รายการย่อย subItems ของมาตรวัดไม่ถูกต้อง', title: topTitle || pTitle }
        }
      }
    }

    return {
      data: {
        widgetType: 'gauge',
        title: topTitle || pTitle,
        payload,
      },
      isValid: true,
      title: topTitle || pTitle,
    }
  }

  if (rawType === 'rebalance_simulator') {
    const rawList = Array.isArray(payload.targets)
      ? payload.targets
      : Array.isArray(payload.holdings)
        ? payload.holdings
        : Array.isArray(payload.positions)
          ? payload.positions
          : null

    if (!rawList || rawList.length === 0) {
      return {
        data: null,
        isValid: false,
        error: 'Widget จำลองสัดส่วนไม่มีรายการหุ้นเป้าหมายที่ถูกต้อง',
        title: topTitle || pTitle,
      }
    }

    const normalizedTargets: RebalanceTargetItem[] = []
    for (const item of rawList) {
      if (!isPlainRecord(item) || typeof item.symbol !== 'string' || !item.symbol.trim()) {
        return {
          data: null,
          isValid: false,
          error: 'ข้อมูลสัญลักษณ์หุ้นใน Widget จำลองสัดส่วนไม่ถูกต้อง',
          title: topTitle || pTitle,
        }
      }
      const rawW = item.targetWeightPct ?? item.target_weight_pct ?? item.weight
      if (typeof rawW !== 'number' || !Number.isFinite(rawW) || rawW < 0 || rawW > 100) {
        return {
          data: null,
          isValid: false,
          error: 'ค่าสัดส่วนเป้าหมายใน Widget ต้องอยู่ระหว่าง 0 ถึง 100%',
          title: topTitle || pTitle,
        }
      }
      const rawCur = item.currentWeightPct ?? item.current_weight_pct
      if (rawCur !== undefined && (typeof rawCur !== 'number' || !Number.isFinite(rawCur))) {
        return {
          data: null,
          isValid: false,
          error: 'ค่าสัดส่วนปัจจุบันใน Widget ต้องเป็นตัวเลขจำกัด',
          title: topTitle || pTitle,
        }
      }
      normalizedTargets.push({
        symbol: item.symbol.trim().replace(/^\$/, ''),
        targetWeightPct: rawW,
        currentWeightPct: typeof rawCur === 'number' ? rawCur : undefined,
      })
    }

    return {
      data: {
        widgetType: 'rebalance_simulator',
        title: topTitle || pTitle,
        payload: { ...payload, normalizedTargets },
      },
      isValid: true,
      title: topTitle || pTitle,
    }
  }

  return {
    data: null,
    isValid: false,
    unsupportedType: rawType,
    error: `ไม่รองรับ Interactive Widget ประเภท "${rawType}"`,
    title: topTitle || pTitle,
  }
}

export function splitMarkdownAndTables(text: string): ContentSegment[] {
  const lines = text.split('\n')
  const segments: ContentSegment[] = []
  let currentMarkdownLines: string[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i] ?? ''
    const trimmed = line.trim()

    // 1. Detect Code Fence (``` or ~~~ of length >= 3) cleanly
    const openFenceMatch = line.match(/^\s*(`{3,}|~{3,})(.*)$/)
    if (openFenceMatch) {
      const marker = openFenceMatch[1] ?? '```'
      const openChar = marker[0] ?? '`'
      const openLen = marker.length
      const infoRaw = (openFenceMatch[2] ?? '').trim()
      const infoToken = (infoRaw.split(/\s+/)[0] ?? '').toLowerCase()
      const validBacktickInfo = openChar !== '`' || !infoRaw.includes('`')

      if (validBacktickInfo && (infoToken === 'widget' || infoToken === 'json:widget')) {
        if (currentMarkdownLines.length > 0) {
          segments.push({
            type: 'markdown',
            content: currentMarkdownLines.join('\n'),
          })
          currentMarkdownLines = []
        }
        i++
        const widgetLines: string[] = []
        let isClosed = false
        while (i < lines.length) {
          const wLine = lines[i] ?? ''
          const closeMatch = wLine.match(/^\s*(`{3,}|~{3,})\s*$/)
          if (closeMatch && (closeMatch[1]?.[0] ?? '') === openChar && (closeMatch[1]?.length ?? 0) >= openLen) {
            isClosed = true
            i++
            break
          }
          widgetLines.push(wLine)
          i++
        }

        const raw = widgetLines.join('\n')
        if (isClosed) {
          const parsedRes = parseValidatedWidgetBlock(raw)
          segments.push({
            type: 'widget',
            data: parsedRes.data,
            isComplete: true,
            isValid: parsedRes.isValid,
            error: parsedRes.error,
            unsupportedType: parsedRes.unsupportedType,
            title: parsedRes.title,
            raw,
          })
        } else {
          segments.push({
            type: 'widget',
            data: null,
            isComplete: false,
            isValid: false,
            raw,
          })
        }
        continue
      }

      if (validBacktickInfo) {
        // Ordinary non-widget code fence: consume intact until matching closing fence
        currentMarkdownLines.push(line)
        i++
        while (i < lines.length) {
          const codeLine = lines[i] ?? ''
          currentMarkdownLines.push(codeLine)
          const closeMatch = codeLine.match(/^\s*(`{3,}|~{3,})\s*$/)
          i++
          if (closeMatch && (closeMatch[1]?.[0] ?? '') === openChar && (closeMatch[1]?.length ?? 0) >= openLen) {
            break
          }
        }
        continue
      }
    }

    // 2. Detect Table Block
    const isTableLine = trimmed.startsWith('|') && trimmed.endsWith('|')
    if (isTableLine && i + 1 < lines.length) {
      const nextLine = (lines[i + 1] ?? '').trim()
      const isSeparator = /^\|(?:\s*:?-+:?\s*\|)+\s*$/.test(nextLine)

      if (isSeparator) {
        if (currentMarkdownLines.length > 0) {
          segments.push({
            type: 'markdown',
            content: currentMarkdownLines.join('\n'),
          })
          currentMarkdownLines = []
        }

        const headers = parseTableRow(line)
        const alignments = parseTableRow(nextLine).map(parseAlignment)
        const rows: string[][] = []
        i += 2

        while (i < lines.length) {
          const rowLine = (lines[i] ?? '').trim()
          if (!rowLine.startsWith('|') || !rowLine.endsWith('|')) {
            break
          }
          rows.push(parseTableRow(rowLine))
          i++
        }

        segments.push({
          type: 'table',
          data: { headers, alignments, rows },
        })
        continue
      }
    }

    currentMarkdownLines.push(line)
    i++
  }

  if (currentMarkdownLines.length > 0) {
    segments.push({
      type: 'markdown',
      content: currentMarkdownLines.join('\n'),
    })
  }

  return segments
}

export interface RowMetric {
  ticker?: string
  label: string
  numericValue?: number
  isPercentage: boolean
  unit?: string
  rawCells: string[]
}

interface ParsedCellNumeric {
  kind: 'numeric' | 'missing' | 'text'
  value?: number
  isPercentage: boolean
  unit: string
}

interface MetricColumnInfo {
  colIndex: number
  header: string
  unit: string
  hasMixedUnits: boolean
  mixedUnitLabels: string[]
  isPercentage: boolean
  isWeightColumn: boolean
  isReturnLike: boolean
  validCount: number
  values: (number | undefined)[]
}

function stripCellEmphasis(cell: string): string {
  return cell
    .trim()
    .replace(/^\*\*([\s\S]*)\*\*$/, '$1')
    .replace(/^\*([\s\S]*)\*$/, '$1')
    .replace(/^`([\s\S]*)`$/, '$1')
    .trim()
}

function inferUnitFromHeader(header: string): string {
  const h = header.trim()
  if (!h) return ''
  if (/\(%?\s*%|percentage|percent|สัดส่วน|กำไร\/ขาดทุน\s*\(%\)/i.test(h) || h.includes('%')) return '%'
  if (/\bTHB\b|บาท|฿/i.test(h)) return 'THB'
  if (/\bUSD\b|\$/i.test(h)) return 'USD'
  if (/\bEUR\b|€/i.test(h)) return 'EUR'
  if (/\bbps\b/i.test(h)) return 'bps'
  return ''
}

function normalizeCurrencyToken(raw?: string): string {
  if (!raw) return ''
  const upper = raw.trim().toUpperCase()
  if (upper === '฿' || upper === 'THB') return 'THB'
  if (upper === '$' || upper === 'USD') return 'USD'
  if (upper === '€' || upper === 'EUR') return 'EUR'
  if (upper === '£' || upper === 'GBP') return 'GBP'
  if (upper === 'BPS') return 'bps'
  if (upper === 'X') return 'x'
  return upper
}

export function parseNumericCell(cell: string, headerUnit: string = ''): ParsedCellNumeric {
  const clean = stripCellEmphasis(cell)
  if (MISSING_VALUE_RE.test(clean)) {
    return { kind: 'missing', isPercentage: false, unit: '' }
  }

  // Percentage e.g. +71.86%, -20.70%, 15%, 1,250.5%
  const pctMatch = clean.match(/^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*%$/)
  if (pctMatch && pctMatch[1]) {
    const val = Number(pctMatch[1].replace(/,/g, ''))
    if (Number.isFinite(val)) {
      return { kind: 'numeric', value: val, isPercentage: true, unit: '%' }
    }
    return { kind: 'text', isPercentage: false, unit: '' }
  }

  // Plain or currency/unit numbers (with or without commas), rejecting conflicting double signs
  const numMatch = clean.match(
    /^([+-]?)\s*(?:(THB|USD|EUR|GBP|JPY|CNY|[฿$€£])\s*)?([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(THB|USD|EUR|GBP|JPY|CNY|bps|x|X))?$/i
  )
  if (numMatch && numMatch[3]) {
    const leadSign = numMatch[1] ?? ''
    const body = numMatch[3]
    if (leadSign && (body.startsWith('+') || body.startsWith('-'))) {
      return { kind: 'text', isPercentage: false, unit: '' }
    }
    const rawNum = `${leadSign}${body}`.replace(/,/g, '')
    const val = Number(rawNum)
    if (!Number.isFinite(val)) {
      return { kind: 'text', isPercentage: false, unit: '' }
    }
    const prefixCur = normalizeCurrencyToken(numMatch[2])
    const suffixUnit = normalizeCurrencyToken(numMatch[4])
    if (prefixCur && suffixUnit && prefixCur !== suffixUnit) {
      return { kind: 'text', isPercentage: false, unit: '' }
    }
    const explicitUnit = prefixCur || suffixUnit
    const finalUnit = explicitUnit || headerUnit
    const isPct = finalUnit === '%'
    return { kind: 'numeric', value: val, isPercentage: isPct, unit: finalUnit }
  }

  return { kind: 'text', isPercentage: false, unit: '' }
}

function isTickerHeader(header: string): boolean {
  const h = header.trim().toLowerCase()
  if (!h) return false
  if (/action|status|rating|recommendation|signal|notes?|comment|คำแนะนำ|สถานะ|หมายเหตุ/.test(h)) {
    return false
  }
  return /ticker|symbol|asset|stock|holding|equity|fund|หลักทรัพย์|สัญลักษณ์|หุ้น|สินทรัพย์|ตัวย่อ/.test(h)
}

function isWeightHeader(header: string): boolean {
  const h = header.trim().toLowerCase()
  if (!h) return false
  if (/diff|drift|delta|change|ส่วนต่าง/.test(h)) return false
  return /weight|allocation|target|สัดส่วน|น้ำหนัก/.test(h)
}

function isReturnLikeHeader(header: string): boolean {
  const h = header.trim().toLowerCase()
  if (!h) return false
  return /return|pnl|p\/l|gain|loss|upside|yield|กำไร|ขาดทุน|ผลตอบแทน/.test(h)
}

export function parseTickerToken(cell: string, opts: { requireExplicitOrCol: boolean }): string | undefined {
  const clean = cell.trim()
  if (!clean) return undefined
  const boldMatch = clean.match(/^\*\*(\$?[A-Z0-9][A-Z0-9._-]{0,14})\*\*$/)
  const dollarMatch = clean.match(/^\$([A-Z0-9][A-Z0-9._-]{0,14})$/)
  const bareMatch = clean.match(/^([A-Z]{1,6}(?:\.[A-Z]{1,3})?)$/)

  let sym: string | undefined
  if (boldMatch && boldMatch[1]) {
    sym = boldMatch[1].replace(/^\$/, '')
  } else if (dollarMatch && dollarMatch[1]) {
    sym = dollarMatch[1]
  } else if (opts.requireExplicitOrCol && bareMatch && bareMatch[1]) {
    sym = bareMatch[1]
  }

  if (!sym) return undefined
  if (NON_TICKER_WORDS.has(sym.toUpperCase())) return undefined
  if (/^\d+(?:\.\d+)?$/.test(sym)) return undefined
  return sym
}

function identifyTickerColIndex(headers: string[], rows: string[][]): number {
  const explicitIdx = headers.findIndex(isTickerHeader)
  if (explicitIdx >= 0) return explicitIdx

  if (headers.length > 0 && rows.length > 0) {
    const firstHeader = (headers[0] ?? '').trim().toLowerCase()
    const col0IsForbidden = /action|status|rating|signal|คำแนะนำ|สถานะ/.test(firstHeader)
    if (!col0IsForbidden) {
      const explicitDollarOrBoldHits = rows.filter((r) => {
        const c = (r[0] ?? '').trim()
        return (/^\$\$?[A-Z]/.test(c) || /^\*\*[A-Z0-9._-]+\*\*$/.test(c)) && parseTickerToken(c, { requireExplicitOrCol: false })
      }).length
      if (explicitDollarOrBoldHits > 0 && explicitDollarOrBoldHits === rows.length) {
        return 0
      }
    }
  }
  return -1
}

export function analyzeTableForChartsAndSimulator(data: TableData): {
  tickerColIndex: number
  weightColIndex: number
  rowTickers: (string | undefined)[]
  uniqueTickers: string[]
  explicitWeightsByTicker: Record<string, number>
  allTickersHaveExplicitWeight: boolean
  metricColumns: MetricColumnInfo[]
  defaultMetricColIndex: number | null
} {
  const tickerColIndex = identifyTickerColIndex(data.headers, data.rows)
  const weightColIndex = data.headers.findIndex((h, idx) => idx !== tickerColIndex && isWeightHeader(h))

  const rowTickers = data.rows.map((row) =>
    tickerColIndex >= 0 ? parseTickerToken(row[tickerColIndex] ?? '', { requireExplicitOrCol: true }) : undefined
  )

  const uniqueTickers: string[] = []
  const seenTickers = new Set<string>()
  const explicitWeightsByTicker: Record<string, number> = {}
  const weightCountByTicker: Record<string, number> = {}

  data.rows.forEach((row, rIdx) => {
    const sym = rowTickers[rIdx]
    if (!sym) return
    if (!seenTickers.has(sym)) {
      seenTickers.add(sym)
      uniqueTickers.push(sym)
    }
    if (weightColIndex >= 0) {
      const parsedW = parseNumericCell(row[weightColIndex] ?? '', inferUnitFromHeader(data.headers[weightColIndex] ?? ''))
      if (parsedW.kind === 'numeric' && parsedW.value !== undefined && parsedW.value >= 0) {
        explicitWeightsByTicker[sym] = (explicitWeightsByTicker[sym] ?? 0) + parsedW.value
        weightCountByTicker[sym] = (weightCountByTicker[sym] ?? 0) + 1
      }
    }
  })

  const allTickersHaveExplicitWeight =
    uniqueTickers.length > 0 &&
    weightColIndex >= 0 &&
    uniqueTickers.every((sym) => (weightCountByTicker[sym] ?? 0) > 0)

  const metricColumns: MetricColumnInfo[] = []
  for (let cIdx = 0; cIdx < data.headers.length; cIdx++) {
    if (cIdx === tickerColIndex) continue
    const header = data.headers[cIdx] ?? `Column ${cIdx + 1}`
    const headerUnit = inferUnitFromHeader(header)
    const values: (number | undefined)[] = []
    const seenUnits = new Set<string>()
    let validCount = 0
    let pctCount = 0

    for (const row of data.rows) {
      const parsed = parseNumericCell(row[cIdx] ?? '', headerUnit)
      if (parsed.kind === 'numeric' && parsed.value !== undefined) {
        values.push(parsed.value)
        validCount++
        if (parsed.isPercentage) pctCount++
        if (parsed.unit) seenUnits.add(parsed.unit)
      } else {
        values.push(undefined)
      }
    }

    if (validCount === 0) continue

    const hasMixedUnits = seenUnits.size > 1
    const unit = hasMixedUnits ? '' : Array.from(seenUnits)[0] || headerUnit || ''
    const isPercentage = !hasMixedUnits && (unit === '%' || pctCount === validCount)

    metricColumns.push({
      colIndex: cIdx,
      header,
      unit,
      hasMixedUnits,
      mixedUnitLabels: Array.from(seenUnits),
      isPercentage,
      isWeightColumn: isWeightHeader(header),
      isReturnLike: isReturnLikeHeader(header),
      validCount,
      values,
    })
  }

  let defaultMetricColIndex: number | null = null
  if (metricColumns.length > 0) {
    const homogeneous = metricColumns.filter((c) => !c.hasMixedUnits)
    const pool = homogeneous.length > 0 ? homogeneous : metricColumns
    const ranked = [...pool].sort((a, b) => {
      const score = (c: MetricColumnInfo) =>
        (c.isReturnLike ? 40 : 0) + (c.isPercentage && !c.isWeightColumn ? 20 : 0) + (c.validCount === data.rows.length ? 10 : 0) + c.validCount
      const diff = score(b) - score(a)
      return diff !== 0 ? diff : a.colIndex - b.colIndex
    })
    defaultMetricColIndex = ranked[0]?.colIndex ?? null
  }

  return {
    tickerColIndex,
    weightColIndex,
    rowTickers,
    uniqueTickers,
    explicitWeightsByTicker,
    allTickersHaveExplicitWeight,
    metricColumns,
    defaultMetricColIndex,
  }
}

export function allocateDeterministicIntegerWeights(
  uniqueTickers: string[],
  explicitWeightsByTicker: Record<string, number>,
  useExplicit: boolean
): Record<string, number> {
  const result: Record<string, number> = {}
  const n = uniqueTickers.length
  if (n === 0) return result

  if (useExplicit) {
    const rawList = uniqueTickers.map((t) => Math.max(0, explicitWeightsByTicker[t] ?? 0))
    const rawSum = rawList.reduce((acc, w) => acc + w, 0)
    if (rawSum > 0 && Math.abs(rawSum - 100) <= 0.5) {
      // Hamilton largest-remainder rounding to guarantee exact 100% sum
      const scaled = rawList.map((w) => (w / rawSum) * 100)
      const floored = scaled.map((w) => Math.floor(w))
      let remainder = 100 - floored.reduce((acc, w) => acc + w, 0)
      const order = scaled
        .map((w, idx) => ({ idx, frac: w - (floored[idx] ?? 0) }))
        .sort((a, b) => (b.frac !== a.frac ? b.frac - a.frac : a.idx - b.idx))
      for (const item of order) {
        if (remainder <= 0) break
        floored[item.idx] = (floored[item.idx] ?? 0) + 1
        remainder--
      }
      uniqueTickers.forEach((t, idx) => {
        result[t] = floored[idx] ?? 0
      })
      return result
    }
    uniqueTickers.forEach((t, idx) => {
      result[t] = Math.round(rawList[idx] ?? 0)
    })
    return result
  }

  const base = Math.floor(100 / n)
  const remainder = 100 - base * n
  uniqueTickers.forEach((t, idx) => {
    result[t] = base + (idx < remainder ? 1 : 0)
  })
  return result
}

export function distributeRemainingWeights(
  tickers: string[],
  targetRemainder: number
): Record<string, number> {
  const out: Record<string, number> = {}
  const n = tickers.length
  if (n === 0) return out
  const safeRem = Math.max(0, Math.round(targetRemainder))
  const base = Math.floor(safeRem / n)
  const extra = safeRem - base * n
  tickers.forEach((t, idx) => {
    out[t] = base + (idx < extra ? 1 : 0)
  })
  return out
}

export function extractTableMetrics(data: TableData, selectedColumnIndex?: number): RowMetric[] {
  const analysis = analyzeTableForChartsAndSimulator(data)
  const chosenCol =
    analysis.metricColumns.find((c) => c.colIndex === selectedColumnIndex) ??
    analysis.metricColumns.find((c) => c.colIndex === analysis.defaultMetricColIndex)

  return data.rows.map((row, rIdx) => {
    const ticker = analysis.rowTickers[rIdx]
    const label = ticker ? `$${ticker}` : stripCellEmphasis(row[0] ?? '') || `Item ${rIdx + 1}`
    const numericValue = chosenCol && !chosenCol.hasMixedUnits ? chosenCol.values[rIdx] : undefined
    return {
      ticker,
      label,
      numericValue,
      isPercentage: Boolean(chosenCol?.isPercentage),
      unit: chosenCol?.unit || undefined,
      rawCells: row,
    }
  })
}
