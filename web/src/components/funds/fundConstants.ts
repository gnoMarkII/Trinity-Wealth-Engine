export const FUND_TIMEFRAMES = ['3M', '6M', 'YTD', '1Y', '3Y', '5Y', 'MAX'] as const
export type FundTimeframe = (typeof FUND_TIMEFRAMES)[number]
export const COMPARE_COLORS = ['#0284c7', '#059669', '#d97706', '#7c3aed'] as const
