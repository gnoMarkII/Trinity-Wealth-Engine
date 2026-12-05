import type { ChartInterval } from '../../api/types'

export const INTERVAL_OPTIONS: { key: ChartInterval; label: string }[] = [
  { key: '15m', label: '15m' },
  { key: '1h', label: '1H' },
  { key: '1d', label: '1D' },
  { key: '1wk', label: '1W' },
  { key: '1mo', label: '1M' },
]

export const INTERVAL_RANGES: Record<ChartInterval, { key: string; label: string }[]> = {
  '15m': [
    { key: '5d', label: '5D' },
    { key: '1mo', label: '1M' },
  ],
  '1h': [
    { key: '1mo', label: '1M' },
    { key: '3mo', label: '3M' },
    { key: '6mo', label: '6M' },
    { key: '1y', label: '1Y' },
    { key: '2y', label: '2Y' },
  ],
  '1d': [
    { key: '1mo', label: '1M' },
    { key: '3mo', label: '3M' },
    { key: '6mo', label: '6M' },
    { key: '1y', label: '1Y' },
    { key: '5y', label: '5Y' },
    { key: 'max', label: 'MAX' },
  ],
  '1wk': [
    { key: '1y', label: '1Y' },
    { key: '5y', label: '5Y' },
    { key: 'max', label: 'MAX' },
  ],
  '1mo': [
    { key: '5y', label: '5Y' },
    { key: 'max', label: 'MAX' },
  ],
}
