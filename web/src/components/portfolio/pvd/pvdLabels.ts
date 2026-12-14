export const ASSET_CLASS_LABELS: Record<string, string> = {
  EQUITY_GLOBAL: 'หุ้นโลก (Global Equity)',
  EQUITY_US: 'หุ้นสหรัฐ (US Equity)',
  EQUITY_THEMATIC: 'หุ้นเฉพาะกลุ่ม (Thematic)',
  EQUITY_ASIA_EM: 'หุ้นเอเชีย / EM',
  EQUITY_TH: 'หุ้นไทย (Thai Equity)',
  FIXED_INCOME: 'ตราสารหนี้ (Fixed Income)',
  MONEY_MARKET: 'ตลาดเงิน (Money Market)',
  GOLD: 'ทองคำ (Gold)',
  REIT: 'อสังหาฯ / REIT',
  MIXED: 'กองผสม (Mixed)',
}

export const ASSET_CLASS_OPTIONS: Array<{ value: string; label: string }> = Object.entries(
  ASSET_CLASS_OPTIONS_MAP(),
).map(([value, label]) => ({ value, label }))

function ASSET_CLASS_OPTIONS_MAP(): Record<string, string> {
  return ASSET_CLASS_LABELS
}

export const FX_HEDGE_LABELS: Record<'hedged' | 'unhedged' | 'thb' | 'unknown', string> = {
  hedged: 'Hedged',
  unhedged: 'Unhedged',
  thb: 'THB',
  unknown: 'ไม่ระบุ FX',
}

export function formatBaht(amount: number, showSign = false): string {
  const absFormatted = Math.abs(Math.round(amount)).toLocaleString('th-TH')
  if (amount < 0) return `-฿${absFormatted}`
  if (showSign && amount > 0) return `+฿${absFormatted}`
  return `฿${absFormatted}`
}
